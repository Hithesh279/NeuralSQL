"""
train_datasets.py: Production training pipeline for custom downloaded datasets with real-time visual progress tracking.
Ingests:
1. spider_text_sql.csv (8,034 real-world natural language to SQL pairs)
2. merged_data.csv (205 instruction/query pairs with database schema metadata)
+ Optional synthetic data blending for CTE and window functions.
"""

import os
import sys
import ast
import argparse
import random
import time
from typing import List, Dict, Any

import pandas as pd
import sqlglot
import torch
from torch.utils.data import Dataset, DataLoader

from preprocessor import delexicalize, tokenize_text, compute_schema_linking, TokenizerVocab
from ast_grammar import sql_to_actions, ActionType, Rule, NUM_RULES
from data_generator import schema_dict_to_item_list, SyntheticDataGenerator, extract_multi_table_schema_from_sql
from model import TextToSQLModel
from train import Trainer, collate_fn

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class TextToSQLDatasetWithProgress(Dataset):
    """Dataset with progress reporting during AST action sequence compilation."""
    def __init__(self, samples: List[Dict[str, Any]], vocab: TokenizerVocab):
        self.samples = samples
        self.vocab = vocab
        self.processed_data: List[Dict[str, Any]] = []
        self._prepare_data()

    def _prepare_data(self):
        total = len(self.samples)
        t_start = time.time()
        for idx, sample in enumerate(self.samples):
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

            if len(actions) > 1024:
                actions = actions[:1024]
                parents = parents[:1024]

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

            # Real-time progress during AST compilation
            if (idx + 1) % 500 == 0 or (idx + 1) == total:
                pct = int(((idx + 1) / total) * 100)
                elapsed = time.time() - t_start
                sys.stdout.write(f"\r  -> Compiling AST action sequences: {idx+1:,}/{total:,} samples ({pct}%) [{elapsed:.1f}s]")
                sys.stdout.flush()

        sys.stdout.write("\n")
        sys.stdout.flush()

    def __len__(self) -> int:
        return len(self.processed_data)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.processed_data[idx]


def load_merged_data(csv_path: str) -> List[Dict[str, Any]]:
    """Loads and formats merged_data.csv."""
    if not os.path.exists(csv_path):
        print(f"[Warning] File not found: {csv_path}")
        return []

    df = pd.read_csv(csv_path)
    samples = []
    for _, row in df.iterrows():
        try:
            instruction = str(row["instruction"]).strip()
            query = str(row["query"]).strip().rstrip(";")
            db_raw = str(row["database"]).strip()
            db_meta = ast.literal_eval(db_raw)
            tbl = db_meta.get("table", "records")
            cols = db_meta.get("columns", [])

            schema = {
                "db_id": "merged_db",
                "tables": {
                    tbl: {
                        "columns": [(c, "VARCHAR(100)") for c in cols],
                        "primary_key": cols[0] if cols else "id"
                    }
                },
                "foreign_keys": {}
            }
            samples.append({
                "question": instruction,
                "query": query,
                "schema": schema
            })
        except Exception:
            continue

    print(f"Loaded {len(samples):,} valid samples from {os.path.basename(csv_path)}")
    return samples


def load_spider_data(csv_path: str, max_samples: int = None) -> List[Dict[str, Any]]:
    """Loads and formats spider_text_sql.csv using AST schema introspection with progress."""
    if not os.path.exists(csv_path):
        print(f"[Warning] File not found: {csv_path}")
        return []

    print(f"Reading {os.path.basename(csv_path)}...")
    df = pd.read_csv(csv_path)
    total_raw = len(df)
    if max_samples and max_samples < len(df):
        df = df.sample(n=max_samples, random_state=42)

    total_target = len(df)
    print(f"Parsing SQL queries into AST schemas (target: {total_target:,} / {total_raw:,} rows)...")

    samples = []
    t_start = time.time()
    for idx, (_, row) in enumerate(df.iterrows()):
        sql = str(row["sql_command"]).strip().rstrip(";")
        q = str(row["text_query"]).strip()
        try:
            parsed = sqlglot.parse_one(sql)
            schema = extract_multi_table_schema_from_sql(parsed, db_id="spider_db")
            samples.append({
                "question": q,
                "query": sql,
                "schema": schema
            })
        except Exception:
            continue

        if (idx + 1) % 500 == 0 or (idx + 1) == total_target:
            pct = int(((idx + 1) / total_target) * 100)
            elapsed = time.time() - t_start
            sys.stdout.write(f"\r  -> Introspecting Spider AST: {idx+1:,}/{total_target:,} ({pct}%) [{elapsed:.1f}s]")
            sys.stdout.flush()

    sys.stdout.write("\n")
    print(f"Loaded {len(samples):,} valid samples from {os.path.basename(csv_path)}")
    return samples


def load_sqale_data(
    max_samples: int = 2500,
    dataset_name: str = "trl-lab/SQaLe-text-to-SQL-dataset",
    shard_file: str = "data/train-00000-of-00033.parquet",
    streaming: bool = False
) -> List[Dict[str, Any]]:
    """
    Loads and formats the SQaLe text-to-SQL dataset from Hugging Face
    ('trl-lab/SQaLe-text-to-SQL-dataset') using AST schema introspection with progress.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("[Warning] 'datasets' package is required. Install via: pip install datasets")
        return []

    print(f"Loading SQaLe dataset from Hugging Face ({dataset_name})...")
    t_start = time.time()
    try:
        if streaming:
            ds = load_dataset(dataset_name, split="train", streaming=True)
            print("Streaming SQaLe samples directly from Hugging Face Hub...")
            samples = []
            target_count = max_samples if max_samples and max_samples > 0 else 2500
            for idx, row in enumerate(ds):
                sql = str(row["query"]).strip().rstrip(";")
                q = str(row["question"]).strip()
                try:
                    parsed = sqlglot.parse_one(sql)
                    tables = [t.name.lower() for t in parsed.find_all(sqlglot.exp.Table)]
                    cols = [c.name.lower() for c in parsed.find_all(sqlglot.exp.Column)]
                    tbl_name = tables[0] if tables else "table1"
                    schema = {
                        "db_id": "sqale_db",
                        "tables": {
                            tbl_name: {
                                "columns": [(c, "VARCHAR(100)") for c in set(cols)],
                                "primary_key": cols[0] if cols else "id"
                            }
                        },
                        "foreign_keys": {}
                    }
                    samples.append({"question": q, "query": sql, "schema": schema})
                except Exception:
                    continue

                if (len(samples)) % 250 == 0 or len(samples) >= target_count:
                    elapsed = time.time() - t_start
                    pct = int((len(samples) / target_count) * 100)
                    sys.stdout.write(f"\r  -> Streaming & Introspecting SQaLe AST: {len(samples):,}/{target_count:,} ({pct}%) [{elapsed:.1f}s]")
                    sys.stdout.flush()

                if len(samples) >= target_count:
                    break

            sys.stdout.write("\n")
            print(f"Loaded {len(samples):,} valid samples from SQaLe ({dataset_name}) [streaming]")
            return samples
        else:
            if max_samples is not None and max_samples <= 0:
                # 0 means ALL 33 shards (100% Complete Dataset: 511,630 rows)
                print("Loading ALL 33 shards of SQaLe complete dataset (511,630 samples)...")
                shard_files = [f"data/train-{i:05d}-of-00033.parquet" for i in range(33)]
                ds = load_dataset(dataset_name, data_files=shard_files, split="train")
            elif shard_file:
                ds = load_dataset(dataset_name, data_files=shard_file, split="train")
            else:
                ds = load_dataset(dataset_name, split="train")
    except Exception as e:
        print(f"[Warning] Failed to load SQaLe dataset ({e}). Falling back to streaming mode...")
        return load_sqale_data(max_samples=max_samples, dataset_name=dataset_name, streaming=True)

    total_avail = len(ds)
    target_count = total_avail if max_samples is None or max_samples <= 0 else min(max_samples, total_avail)
    print(f"Parsing SQaLe SQL queries into AST schemas (target: {target_count:,} / {total_avail:,} rows)...")

    samples = []
    for idx in range(target_count):
        row = ds[idx]
        sql = str(row["query"]).strip().rstrip(";")
        q = str(row["question"]).strip()
        try:
            parsed = sqlglot.parse_one(sql)
            tables = [t.name.lower() for t in parsed.find_all(sqlglot.exp.Table)]
            cols = [c.name.lower() for c in parsed.find_all(sqlglot.exp.Column)]
            tbl_name = tables[0] if tables else "table1"

            schema = {
                "db_id": "sqale_db",
                "tables": {
                    tbl_name: {
                        "columns": [(c, "VARCHAR(100)") for c in set(cols)],
                        "primary_key": cols[0] if cols else "id"
                    }
                },
                "foreign_keys": {}
            }
            samples.append({
                "question": q,
                "query": sql,
                "schema": schema
            })
        except Exception:
            continue

        if (idx + 1) % 500 == 0 or (idx + 1) == target_count:
            pct = int(((idx + 1) / target_count) * 100)
            elapsed = time.time() - t_start
            sys.stdout.write(f"\r  -> Introspecting SQaLe AST: {idx+1:,}/{target_count:,} ({pct}%) [{elapsed:.1f}s]")
            sys.stdout.flush()

    sys.stdout.write("\n")
    print(f"Loaded {len(samples):,} valid samples from SQaLe ({dataset_name})")
    return samples


def prepare_training_dataset(
    spider_path: str,
    merged_path: str,
    max_spider_samples: int = None,
    sqale_samples: int = 2500,
    synthetic_blend: int = 300,
    include_sqale: bool = True
) -> List[Dict[str, Any]]:
    """Loads, cleans, and blends datasets for robust AST generalization."""
    all_samples = []

    # 1. Merged data
    merged_samples = load_merged_data(merged_path)
    all_samples.extend(merged_samples)

    # 2. Spider data
    spider_samples = load_spider_data(spider_path, max_samples=max_spider_samples)
    all_samples.extend(spider_samples)

    # 3. SQaLe dataset from Hugging Face
    if include_sqale and sqale_samples > 0:
        sqale_samples_list = load_sqale_data(max_samples=sqale_samples)
        all_samples.extend(sqale_samples_list)

    # 4. Synthetic Tier 1-5 samples (CTEs, Window Functions, Auto-Joins)
    if synthetic_blend > 0:
        print(f"Generating {synthetic_blend} synthetic benchmark samples (CTEs & Window Functions)...")
        gen = SyntheticDataGenerator()
        synth_samples = gen.generate_dataset(synthetic_blend)
        all_samples.extend(synth_samples)

    random.seed(42)
    random.shuffle(all_samples)
    print(f"\n" + "=" * 65)
    print(f"  TOTAL COMBINED TRAINING DATASET: {len(all_samples):,} SAMPLES")
    print("=" * 65 + "\n")
    return all_samples


def train_custom_model(
    samples: List[Dict[str, Any]],
    epochs: int = 15,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    d_model: int = 256,
    checkpoint_dir: str = os.path.join(BASE_DIR, "checkpoints")
):
    """Executes the PyTorch AST model training loop with real-time visual progress."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    best_model_path = os.path.join(checkpoint_dir, "best_model.pt")
    vocab_path = os.path.join(checkpoint_dir, "vocab.json")

    # 1. Build Vocabulary
    print("Building vocabulary across questions, schemas, and queries...")
    corpus = [s["question"] for s in samples] + [s["query"] for s in samples]
    vocab = TokenizerVocab()
    vocab.build_vocab(corpus)
    vocab.save(vocab_path)
    print(f"Saved vocabulary to {vocab_path} (Vocab size: {vocab.vocab_size:,}, N-Grams: {vocab.ngram_vocab_size:,})")

    # 2. Create Dataset & DataLoader
    print("\nCompiling AST action sequences into PyTorch tensors...")
    dataset = TextToSQLDatasetWithProgress(samples, vocab)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)

    # 3. Initialize Model
    model = TextToSQLModel(
        vocab_size=max(vocab.vocab_size + 10, 100),
        ngram_vocab_size=max(vocab.ngram_vocab_size + 10, 100),
        num_rules=NUM_RULES,
        d_model=d_model,
        dim_feedforward=1024
    )

    trainer = Trainer(model, learning_rate=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(trainer.optimizer, T_max=epochs, eta_min=1e-5)

    num_batches = len(dataloader)
    total_training_steps = epochs * num_batches

    print(f"\n" + "=" * 80)
    print(f"  STARTING MULTI-TASK NEURAL AST TRAINING")
    print(f"  Device: {trainer.device.type.upper()} | Epochs: {epochs} | Batch Size: {batch_size} | Batches/Epoch: {num_batches:,}")
    print(f"  Total Optimization Steps: {total_training_steps:,}")
    print("=" * 80 + "\n")

    best_loss = float("inf")
    total_start_time = time.time()

    for epoch in range(1, epochs + 1):
        ep_start_time = time.time()
        total_metrics = {"loss_total": 0.0, "loss_type": 0.0, "loss_rule": 0.0, "loss_schema": 0.0, "loss_val": 0.0}

        # Train batches with live progress bar
        for b_idx, batch in enumerate(dataloader):
            m = trainer.train_step(batch)
            for k in total_metrics:
                total_metrics[k] += m[k]

            # Update live progress bar every batch (or every 2 batches)
            if (b_idx + 1) % 2 == 0 or (b_idx + 1) == num_batches:
                running_loss = total_metrics["loss_total"] / (b_idx + 1)
                pct = (b_idx + 1) / num_batches
                bar_len = 20
                filled = int(bar_len * pct)
                bar = "█" * filled + "░" * (bar_len - filled)

                elapsed_ep = time.time() - ep_start_time
                rate = (b_idx + 1) / max(elapsed_ep, 0.001)
                eta_ep = (num_batches - (b_idx + 1)) / max(rate, 0.001)

                # Overall completion percentage across all epochs
                cur_global_step = (epoch - 1) * num_batches + (b_idx + 1)
                overall_pct = (cur_global_step / total_training_steps) * 100
                total_elapsed = time.time() - total_start_time
                total_eta = (total_training_steps - cur_global_step) / max(cur_global_step / max(total_elapsed, 0.001), 0.001)

                sys.stdout.write(
                    f"\r[Epoch {epoch:02d}/{epochs:02d}] |{bar}| {int(pct*100):3d}% "
                    f"({b_idx+1:,}/{num_batches:,}) | Loss: {running_loss:.4f} | "
                    f"ETA: {int(eta_ep):2d}s | Overall: {overall_pct:5.1f}% (Total ETA: {int(total_eta//60)}m {int(total_eta%60):02d}s)"
                )
                sys.stdout.flush()

        sys.stdout.write("\n")
        sys.stdout.flush()

        scheduler.step()
        ep_duration = time.time() - ep_start_time
        ep_metrics = {k: v / num_batches for k, v in total_metrics.items()}
        cur_loss = ep_metrics["loss_total"]
        lr_cur = scheduler.get_last_lr()[0]

        is_best = cur_loss < best_loss
        if is_best:
            best_loss = cur_loss
            trainer.save_checkpoint(best_model_path, epoch, ep_metrics)
            best_tag = "⭐ [BEST CHECKPOINT SAVED]"
        else:
            best_tag = f"(Best: {best_loss:.4f})"

        print(f"  ✓ Epoch {epoch:02d}/{epochs:02d} Done in {ep_duration:.1f}s | LR: {lr_cur:.6f} | Avg Loss: {cur_loss:.4f} "
              f"[Type: {ep_metrics['loss_type']:.3f}, Rule: {ep_metrics['loss_rule']:.3f}, Schema: {ep_metrics['loss_schema']:.3f}, Val: {ep_metrics['loss_val']:.3f}] {best_tag}\n")

    total_duration = time.time() - total_start_time
    print("=" * 80)
    print(f"  🎉 TRAINING SUCCESSFULLY FINISHED in {total_duration / 60:.1f} minutes!")
    print(f"  Lowest Loss Achieved: {best_loss:.4f}")
    print(f"  Weights saved to:     {os.path.abspath(best_model_path)}")
    print(f"  Vocabulary saved to:  {os.path.abspath(vocab_path)}")
    print("=" * 80)
    print("\n👉 To run your web app with the newly trained model, execute:")
    print("   python server.py\n")


def main():
    parser = argparse.ArgumentParser(description="Train Neural Text-to-SQL on downloaded datasets (Spider, Merged, SQaLe) with live visual progress")
    parser.add_argument("--spider", type=str, default=os.path.join(BASE_DIR, "spider_text_sql.csv"), help="Path to spider_text_sql.csv")
    parser.add_argument("--merged", type=str, default=os.path.join(BASE_DIR, "merged_data.csv"), help="Path to merged_data.csv")
    parser.add_argument("--max_spider", type=int, default=0, help="Max spider samples to use (default: 0 for ALL 8,034 samples)")
    parser.add_argument("--sqale_samples", type=int, default=2500, help="Max SQaLe samples from trl-lab/SQaLe-text-to-SQL-dataset (0 for 100% COMPLETE 511,630 dataset)")
    parser.add_argument("--all_sqale", action="store_true", help="Train on 100% COMPLETE SQaLe dataset across all 33 shards (511,630 examples)")
    parser.add_argument("--no_sqale", action="store_true", help="Disable SQaLe dataset")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs (default: 15)")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size (default: 32)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate (default: 0.001)")
    args = parser.parse_args()

    spider_path = args.spider if os.path.exists(args.spider) else os.path.join(BASE_DIR, "spider_text_sql.csv")
    merged_path = args.merged if os.path.exists(args.merged) else os.path.join(BASE_DIR, "merged_data.csv")

    max_spider = None if args.max_spider <= 0 else args.max_spider
    if args.all_sqale:
        sqale_cnt = 0
    else:
        sqale_cnt = args.sqale_samples
    include_sqale = not args.no_sqale

    samples = prepare_training_dataset(
        spider_path=spider_path,
        merged_path=merged_path,
        max_spider_samples=max_spider,
        sqale_samples=sqale_cnt,
        synthetic_blend=300,
        include_sqale=include_sqale
    )

    train_custom_model(
        samples=samples,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr
    )


if __name__ == "__main__":
    main()
