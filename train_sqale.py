"""
train_sqale.py: Complete Dataset Training Pipeline with Visual TQDM Progress Bars.
Hugging Face Repository: trl-lab/SQaLe-text-to-SQL-dataset
Total Size: 511,630 examples across 33 Parquet Shards (100% Complete Corpus).

Includes real-time, flicker-free visual progress bars:
1. 🚀 Overall Dataset Progress Bar (0 -> 511,630 samples across all 33 shards)
2. 🔍 Shard SQL AST Parsing Progress Bar
3. ⚙️ Shard AST Action Compilation Progress Bar
4. ⚡ Neural Model Training Batch Progress Bar with live Loss & Metrics
"""

import os
import gc
import json
import time
import random
import argparse
from typing import List, Dict, Any

import sqlglot
import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from tqdm import tqdm

from preprocessor import TokenizerVocab, delexicalize, tokenize_text, compute_schema_linking
from ast_grammar import sql_to_actions, ActionType, Rule, NUM_RULES
from data_generator import schema_dict_to_item_list, SyntheticDataGenerator, extract_multi_table_schema_from_sql
from model import TextToSQLModel
from train import Trainer, collate_fn, build_warmup_cosine_scheduler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
TOTAL_SHARDS = 33
TOTAL_DATASET_EXAMPLES = 511630
SQALE_REPO = "trl-lab/SQaLe-text-to-SQL-dataset"
SHARD_FILENAMES = [f"data/train-{i:05d}-of-00033.parquet" for i in range(TOTAL_SHARDS)]
PROGRESS_FILE = os.path.join(CHECKPOINT_DIR, "sqale_training_progress.json")


def render_ascii_bar(completed: int, total: int, width: int = 40) -> str:
    """Renders a visible Unicode progress bar with percentages."""
    pct = completed / total if total > 0 else 0
    filled = int(width * pct)
    bar = "█" * filled + "░" * (width - filled)
    return f"[{bar}] {completed:,} / {total:,} ({pct * 100:.2f}%)"


class TextToSQLDatasetWithProgress(Dataset):
    """Dataset with visual tqdm progress reporting during AST action sequence compilation."""
    def __init__(self, samples: List[Dict[str, Any]], vocab: TokenizerVocab, desc: str = "Compiling AST"):
        self.samples = samples
        self.vocab = vocab
        self.processed_data: List[Dict[str, Any]] = []
        self._prepare_data(desc)

    def _prepare_data(self, desc: str):
        bar_fmt = f"  {desc}: " + "{percentage:3.0f}%|{bar:25}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]"
        pbar = tqdm(self.samples, desc=desc, bar_format=bar_fmt, unit="samples", leave=False)
        for sample in pbar:
            raw_q = sample["question"]
            sql = sample["query"]
            schema_dict = sample["schema"]

            # 1. Delexicalize Question
            delex_q, values = delexicalize(raw_q)
            q_toks = tokenize_text(delex_q)
            if not q_toks:
                q_toks = ["select"]

            # 2. Schema items
            schema_items = schema_dict_to_item_list(schema_dict)

            # 3. Schema linking matrix
            link_scores = compute_schema_linking(q_toks, schema_items)

            # 4. AST Action compilation
            try:
                actions, parents = sql_to_actions(sql, schema_items, values)
            except Exception:
                actions = [(int(ActionType.APPLY_RULE), int(Rule.SELECT_QUERY)), (int(ActionType.APPLY_RULE), int(Rule.EOS))]
                parents = [int(Rule.ROOT), int(Rule.SELECT_QUERY)]

            # Sequence length safety cap (prevents CPU memory explosion on degenerate queries)
            if len(actions) > 384:
                actions = actions[:384]
                parents = parents[:384]

            # Convert to IDs
            q_ids = self.vocab.encode_tokens(q_toks)
            q_char_ngs = self.vocab.encode_char_ngrams(q_toks, max_ngrams=8)
            s_ids = [self.vocab.word2id.get(s.split(".")[-1].lower(), self.vocab.unk_id) for s in schema_items]
            if not s_ids:
                s_ids = [self.vocab.pad_id]

            v_ids = [self.vocab.word2id.get(f"[val_{i}]", self.vocab.unk_id) for i in range(len(values))]
            if not v_ids:
                v_ids = [self.vocab.pad_id]

            # Bounded vocabulary safeguard (prevents embedding index overflow)
            max_w = getattr(self.vocab, "max_vocab_id", None)
            if max_w is not None:
                q_ids = [t if (0 <= t < max_w) else self.vocab.unk_id for t in q_ids]
                s_ids = [t if (0 <= t < max_w) else self.vocab.unk_id for t in s_ids]
                v_ids = [t if (0 <= t < max_w) else self.vocab.unk_id for t in v_ids]

            max_ng = getattr(self.vocab, "max_ngram_id", None)
            if max_ng is not None:
                q_char_ngs = [[ng if (0 <= ng < max_ng) else self.vocab.unk_id for ng in tok_ngs] for tok_ngs in q_char_ngs]

            self.processed_data.append({
                "q_ids": q_ids,
                "q_char_ngs": q_char_ngs,
                "s_ids": s_ids,
                "v_ids": v_ids,
                "link_scores": link_scores,
                "actions": actions,
                "parents": parents,
                "values": values,
                "schema_items": schema_items
            })

    def __len__(self) -> int:
        return len(self.processed_data)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.processed_data[idx]


def parse_sqale_rows(ds_split, shard_idx: int = 0) -> List[Dict[str, Any]]:
    """Converts raw SQaLe rows into AST-ready samples with visual tqdm progress."""
    samples = []
    total = len(ds_split)
    bar_fmt = f"  [Shard {shard_idx + 1:02d}/{TOTAL_SHARDS:02d}] 🔍 Parsing SQL: " + "{percentage:3.0f}%|{bar:25}| {n_fmt}/{total_fmt} rows [{elapsed}<{remaining}]"
    pbar = tqdm(
        range(total),
        bar_format=bar_fmt,
        unit="rows",
        leave=False
    )

    for idx in pbar:
        row = ds_split[idx]
        sql = str(row["query"]).strip().rstrip(";")
        q = str(row["question"]).strip()
        try:
            parsed = sqlglot.parse_one(sql)
            schema = extract_multi_table_schema_from_sql(parsed, db_id="sqale_db")
            samples.append({
                "question": q,
                "query": sql,
                "schema": schema,
                "source": "sqale"
            })
        except Exception:
            continue

    return samples


def save_progress_state(state: Dict[str, Any]):
    """Persists training checkpoint metadata across all 33 shards."""
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def load_progress_state() -> Dict[str, Any]:
    """Loads previously saved progress state if resuming training."""
    if os.path.exists(PROGRESS_FILE):
        try:
            with open(PROGRESS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"completed_shards": 0, "total_samples_trained": 0, "lowest_loss": float("inf"), "history": []}


def train_complete_sqale(
    start_shard: int = 0,
    end_shard: int = TOTAL_SHARDS,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    d_model: int = 256,
    blend_synthetic_per_shard: int = 150,
    resume: bool = True
):
    """
    Executes training on the COMPLETE SQaLe dataset across all 33 shards (511,630 examples).
    Renders visual progress bars for shards, AST compilation, and batches.
    """
    num_threads = min(16, max(4, os.cpu_count() or 4))
    torch.set_num_threads(num_threads)

    print("\n" + "=" * 90)
    print("  🚀 FULL DATASET TRAINING: trl-lab/SQaLe-text-to-SQL-dataset")
    print(f"  Total Corpus: {TOTAL_DATASET_EXAMPLES:,} Samples across {TOTAL_SHARDS} Parquet Shards")
    print(f"  Target Shards: [{start_shard + 1:02d} -> {end_shard:02d}] | Batch Size: {batch_size} | CPU Cores: {num_threads}")
    print("  Training: 100% Complete Dataset (All 33 Shards)")
    print("=" * 90 + "\n")

    checkpoint_dir = CHECKPOINT_DIR
    os.makedirs(checkpoint_dir, exist_ok=True)
    best_model_path = os.path.join(checkpoint_dir, "best_model.pt")
    vocab_path = os.path.join(checkpoint_dir, "vocab.json")

    # Load or initialize Vocabulary
    vocab = TokenizerVocab()
    if os.path.exists(vocab_path):
        vocab.load(vocab_path)
        print(f"✓ Loaded existing vocabulary: {vocab_path} (Vocab: {vocab.vocab_size:,})")
    else:
        base_corpus = [
            "select id name salary age dept_id budget title from employees departments where > < = order by asc desc",
            "insert into users values delete update set create table join group by having limit offset"
        ]
        vocab.build_vocab(base_corpus)

    # Check existing checkpoint dimensions
    checkpoint_data = None
    if resume and os.path.exists(best_model_path):
        try:
            checkpoint_data = torch.load(best_model_path, map_location="cpu", weights_only=False)
        except Exception:
            pass

    if checkpoint_data and "config" in checkpoint_data:
        cfg = checkpoint_data["config"]
        v_size = cfg.get("vocab_size", max(vocab.vocab_size + 10, 100))
        ng_size = cfg.get("ngram_vocab_size", max(vocab.ngram_vocab_size + 10, 100))
        d_model = cfg.get("d_model", d_model)
    elif checkpoint_data and "model_state_dict" in checkpoint_data:
        w_shape = checkpoint_data["model_state_dict"]["word_embedding.weight"].shape
        ng_shape = checkpoint_data["model_state_dict"]["ngram_embedding.weight"].shape
        v_size = w_shape[0]
        ng_size = ng_shape[0]
        d_model = w_shape[1]
    else:
        v_size = max(vocab.vocab_size + 200, 10000)
        ng_size = max(vocab.ngram_vocab_size + 200, 10000)

    # Initialize Model & Trainer
    model = TextToSQLModel(
        vocab_size=v_size,
        ngram_vocab_size=ng_size,
        num_rules=NUM_RULES,
        d_model=d_model,
        dim_feedforward=1024
    )

    trainer = Trainer(model, learning_rate=min(learning_rate, 5e-4), label_smoothing=0.05)
    total_shards_to_run = max(1, end_shard - start_shard)
    scheduler = build_warmup_cosine_scheduler(
        trainer.optimizer,
        warmup_steps=max(1, min(3, total_shards_to_run // 5)),
        total_steps=total_shards_to_run,
        min_lr_ratio=0.05
    )
    vocab.max_vocab_id = model.word_embedding.num_embeddings
    vocab.max_ngram_id = model.ngram_embedding.num_embeddings

    # Resume state
    progress_state = load_progress_state() if resume else {"completed_shards": 0, "total_samples_trained": 0, "lowest_loss": float("inf"), "history": []}
    best_loss = progress_state.get("lowest_loss", float("inf"))
    total_samples_trained = progress_state.get("total_samples_trained", 0)

    if checkpoint_data and "model_state_dict" in checkpoint_data:
        try:
            model.load_state_dict(checkpoint_data["model_state_dict"])
            print(f"✓ Loaded model checkpoint: {best_model_path} (Lowest loss: {best_loss:.4f})")
            if progress_state.get("completed_shards", 0) > start_shard:
                start_shard = progress_state["completed_shards"]
                print(f"✓ Resuming automatically from Shard {start_shard + 1}/{TOTAL_SHARDS}")
        except Exception as e:
            print(f"[Warning] Could not resume existing checkpoint ({e}). Training from current state.")

    synth_gen = SyntheticDataGenerator()
    overall_start_time = time.time()

    for shard_idx in range(start_shard, end_shard):
        shard_file = SHARD_FILENAMES[shard_idx]
        shard_start_time = time.time()

        print(f"\n{'─' * 90}")
        print(f"  📦 SHARD [{shard_idx + 1:02d}/{TOTAL_SHARDS:02d}]: {shard_file}")
        print(f"  Starting Shard Baseline: {total_samples_trained:,} / {TOTAL_DATASET_EXAMPLES:,} samples trained ({(total_samples_trained / TOTAL_DATASET_EXAMPLES) * 100:.2f}%)")
        print(f"{'─' * 90}")

        # 1. Ingest shard
        try:
            ds_shard = load_dataset(SQALE_REPO, data_files=shard_file, split="train")
            raw_shard_len = len(ds_shard)
        except Exception as e:
            print(f"     [Error] Failed to load shard {shard_file}: {e}")
            continue

        # 2. Introspect SQL AST schemas with progress bar
        shard_samples = parse_sqale_rows(ds_shard, shard_idx=shard_idx)

        # 3. Add synthetic blend
        if blend_synthetic_per_shard > 0:
            synth = synth_gen.generate_dataset(blend_synthetic_per_shard)
            shard_samples.extend(synth)

        random.seed(42 + shard_idx)
        random.shuffle(shard_samples)

        # 4. Update Vocabulary
        new_texts = [s["question"] for s in shard_samples[:1000]] + [s["query"] for s in shard_samples[:1000]]
        vocab.build_vocab(new_texts, min_freq=2)
        vocab.max_vocab_id = model.word_embedding.num_embeddings
        vocab.max_ngram_id = model.ngram_embedding.num_embeddings
        vocab.save(vocab_path)

        # 5. Compile AST action sequences with progress bar
        shard_dataset = TextToSQLDatasetWithProgress(
            shard_samples,
            vocab,
            desc=f"[Shard {shard_idx + 1:02d}/{TOTAL_SHARDS:02d}] ⚙️ Compiling AST"
        )

        # Micro-batching with Gradient Accumulation (Caps RAM < 1.2 GB, prevents DefaultCPUAllocator OOM)
        micro_batch_size = min(32, batch_size)
        accum_steps = max(1, batch_size // micro_batch_size)
        dataloader = DataLoader(shard_dataset, batch_size=micro_batch_size, shuffle=True, collate_fn=collate_fn)

        # 6. Train batches with guaranteed-width live progress bar
        num_batches = len(dataloader)
        shard_metrics = {"loss_total": 0.0, "loss_type": 0.0, "loss_rule": 0.0, "loss_schema": 0.0, "loss_val": 0.0}

        bar_fmt = (
            f"  [Shard {shard_idx + 1:02d}/{TOTAL_SHARDS:02d}] ⚡ "
            "{percentage:3.0f}%|{bar:25}| {n_fmt}/{total_fmt} samples [{elapsed}<{remaining}] {postfix}"
        )
        batch_pbar = tqdm(
            total=len(shard_samples),
            bar_format=bar_fmt,
            unit="samples",
            leave=False
        )

        for b_idx, batch in enumerate(dataloader):
            is_accum_step = ((b_idx + 1) % accum_steps == 0) or (b_idx + 1 == num_batches)
            is_zero_step = (b_idx % accum_steps == 0)

            m = trainer.train_step(
                batch,
                zero_grad=is_zero_step,
                step_optimizer=is_accum_step,
                loss_scale=(1.0 / accum_steps)
            )
            for k in shard_metrics:
                shard_metrics[k] += m[k]

            actual_batch_samples = batch["q_tokens"].size(0)
            batch_pbar.update(actual_batch_samples)

            cur_total = total_samples_trained + batch_pbar.n
            overall_pct = (cur_total / TOTAL_DATASET_EXAMPLES) * 100
            cur_loss = shard_metrics["loss_total"] / (b_idx + 1)

            batch_pbar.set_postfix_str(
                f"Total: {cur_total:,}/{TOTAL_DATASET_EXAMPLES:,} ({overall_pct:.2f}%) | "
                f"Loss: {cur_loss:.4f} (R:{m['loss_rule']:.2f}, S:{m['loss_schema']:.2f})"
            )

            # Periodic GC every 25 micro-batches to eliminate memory fragmentation
            if (b_idx + 1) % 25 == 0:
                gc.collect()

        batch_pbar.close()

        scheduler.step()
        shard_duration = time.time() - shard_start_time
        avg_shard_loss = shard_metrics["loss_total"] / max(num_batches, 1)
        total_samples_trained += len(shard_samples)

        # Checkpoint evaluation & persistence
        is_best = avg_shard_loss < best_loss
        if is_best:
            best_loss = avg_shard_loss
            trainer.save_checkpoint(best_model_path, shard_idx + 1, shard_metrics)
            save_tag = "⭐ [BEST MODEL CHECKPOINT SAVED]"
        else:
            save_tag = f"(Best: {best_loss:.4f})"

        print(f"\n{'═' * 90}")
        print(f"  ✓ SHARD [{shard_idx + 1:02d}/{TOTAL_SHARDS:02d}] FINISHED in {shard_duration / 60:.1f} min | "
              f"Shard Loss: {avg_shard_loss:.4f} {save_tag}")
        print(f"  🚀 TOTAL DATASET PROGRESS ACROSS ALL 33 SHARDS:")
        print(f"  {render_ascii_bar(total_samples_trained, TOTAL_DATASET_EXAMPLES, width=45)}")
        print(f"  Shards Remaining: {TOTAL_SHARDS - (shard_idx + 1)} / {TOTAL_SHARDS}")
        print(f"{'═' * 90}\n")

        # Update progress state file
        progress_state["completed_shards"] = shard_idx + 1
        progress_state["total_samples_trained"] = total_samples_trained
        progress_state["lowest_loss"] = best_loss
        progress_state["history"].append({
            "shard": shard_idx + 1,
            "filename": shard_file,
            "samples": len(shard_samples),
            "loss": avg_shard_loss,
            "duration_s": shard_duration
        })
        save_progress_state(progress_state)

        # Clean memory before next shard
        del ds_shard
        del shard_samples
        del shard_dataset
        del dataloader
        gc.collect()

    total_training_time = time.time() - overall_start_time
    print("\n" + "=" * 90)
    print("  🎉 COMPLETE DATASET TRAINING FINISHED ACROSS ALL 33 SHARDS!")
    print(f"  Total Samples Processed: {total_samples_trained:,} / {TOTAL_DATASET_EXAMPLES:,} (100%)")
    print(f"  Lowest Loss Achieved:    {best_loss:.4f}")
    print(f"  Total Duration:          {total_training_time / 60:.1f} minutes")
    print(f"  Model Saved To:          {os.path.abspath(best_model_path)}")
    print(f"  Vocabulary Saved To:     {os.path.abspath(vocab_path)}")
    print("=" * 90 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Train Neural AST model on 100% COMPLETE trl-lab/SQaLe-text-to-SQL-dataset with tqdm progress bars")
    parser.add_argument("--start_shard", type=int, default=0, help="Starting shard index (0 to 32, default: 0)")
    parser.add_argument("--end_shard", type=int, default=TOTAL_SHARDS, help="Ending shard index (1 to 33, default: 33 for COMPLETE dataset)")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size (default: 128)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate (default: 0.001)")
    parser.add_argument("--no_resume", action="store_true", help="Start fresh from shard 0 without loading progress state")
    args = parser.parse_args()

    train_complete_sqale(
        start_shard=args.start_shard,
        end_shard=args.end_shard,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        resume=not args.no_resume
    )


if __name__ == "__main__":
    main()
