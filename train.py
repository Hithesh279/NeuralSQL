"""
train.py: Complete multi-task PyTorch training loop with masked cross-entropy loss
across all 4 heads (ActionType, Rule, SchemaPointer, ValuePointer), linear LR warmup +
cosine decay, validation split, gradient clipping, and best-checkpoint saving.
"""

import os
import math
from typing import List, Dict, Any, Tuple, Optional
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from preprocessor import delexicalize, tokenize_text, compute_schema_linking, TokenizerVocab
from ast_grammar import sql_to_actions, ActionType, Rule, NUM_RULES
from data_generator import schema_dict_to_item_list, SyntheticDataGenerator
from model import TextToSQLModel

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ==============================================================================
# PYTORCH DATASET & CUSTOM COLLATE FUNCTION
# ==============================================================================

class TextToSQLDataset(Dataset):
    """Dataset converting (question, schema, sql) into neural model inputs and action targets."""
    def __init__(self, samples: List[Dict[str, Any]], vocab: TokenizerVocab):
        self.samples = samples
        self.vocab = vocab
        self.processed_data: List[Dict[str, Any]] = []
        self._prepare_data()

    def _prepare_data(self):
        for sample in self.samples:
            raw_q = sample["question"]
            sql = sample["query"]
            schema_dict = sample["schema"]

            delex_q, values = delexicalize(raw_q)
            q_toks = tokenize_text(delex_q) or ["select"]
            schema_items = schema_dict_to_item_list(schema_dict)
            link_scores = compute_schema_linking(q_toks, schema_items)

            try:
                actions, parents = sql_to_actions(sql, schema_items, values)
            except Exception:
                actions = [(int(ActionType.APPLY_RULE), int(Rule.SELECT_QUERY)), (int(ActionType.APPLY_RULE), int(Rule.EOS))]
                parents = [int(Rule.ROOT), int(Rule.SELECT_QUERY)]

            if len(actions) > 1024:
                actions = actions[:1024]
                parents = parents[:1024]

            q_ids = self.vocab.encode_tokens(q_toks)
            q_char_ngs = self.vocab.encode_char_ngrams(q_toks, max_ngrams=8)

            s_ids = [self.vocab.word2id.get(s.split(".")[-1].lower(), self.vocab.unk_id) for s in schema_items]
            if not s_ids:
                s_ids = [self.vocab.pad_id]

            v_ids = [self.vocab.word2id.get(f"[val_{i}]", self.vocab.unk_id) for i in range(len(values))]
            if not v_ids:
                v_ids = [self.vocab.pad_id]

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


def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    """Collates and pads variable-length sequences in a batch."""
    B = len(batch)
    max_q = max(len(b["q_ids"]) for b in batch)
    max_s = max(len(b["s_ids"]) for b in batch)
    max_v = max(len(b["v_ids"]) for b in batch)
    max_t = max(len(b["actions"]) for b in batch)

    q_tokens = torch.zeros((B, max_q), dtype=torch.long)
    q_char_ngrams = torch.zeros((B, max_q, 8), dtype=torch.long)
    q_mask = torch.ones((B, max_q), dtype=torch.bool)

    schema_tokens = torch.zeros((B, max_s), dtype=torch.long)
    schema_mask = torch.ones((B, max_s), dtype=torch.bool)

    val_tokens = torch.zeros((B, max_v), dtype=torch.long)
    val_mask = torch.ones((B, max_v), dtype=torch.bool)

    link_scores = torch.zeros((B, max_q, max_s), dtype=torch.float32)

    prev_action_types = torch.zeros((B, max_t), dtype=torch.long)
    prev_action_targets = torch.zeros((B, max_t), dtype=torch.long)
    parent_rule_ids = torch.zeros((B, max_t), dtype=torch.long)
    dec_mask = torch.ones((B, max_t), dtype=torch.bool)

    tgt_action_types = torch.zeros((B, max_t), dtype=torch.long)
    tgt_rules = torch.zeros((B, max_t), dtype=torch.long)
    tgt_schema_ptrs = torch.zeros((B, max_t), dtype=torch.long)
    tgt_val_ptrs = torch.zeros((B, max_t), dtype=torch.long)
    target_active_mask = torch.zeros((B, max_t), dtype=torch.bool)

    for i, b in enumerate(batch):
        q_len = len(b["q_ids"])
        q_tokens[i, :q_len] = torch.tensor(b["q_ids"], dtype=torch.long)
        q_char_ngrams[i, :q_len] = torch.tensor(b["q_char_ngs"], dtype=torch.long)
        q_mask[i, :q_len] = False

        s_len = len(b["s_ids"])
        schema_tokens[i, :s_len] = torch.tensor(b["s_ids"], dtype=torch.long)
        schema_mask[i, :s_len] = False

        v_len = len(b["v_ids"])
        val_tokens[i, :v_len] = torch.tensor(b["v_ids"], dtype=torch.long)
        val_mask[i, :v_len] = False

        ls = b["link_scores"]
        link_scores[i, :ls.shape[0], :ls.shape[1]] = torch.tensor(ls, dtype=torch.float32)

        acts = b["actions"]
        parents = b["parents"]
        t_len = len(acts)

        target_active_mask[i, :t_len] = True
        dec_mask[i, :t_len] = False

        for t in range(t_len):
            a_type, a_tgt = acts[t]
            tgt_action_types[i, t] = a_type
            parent_rule_ids[i, t] = parents[t]

            if a_type == ActionType.APPLY_RULE:
                tgt_rules[i, t] = a_tgt
            elif a_type == ActionType.PICK_SCHEMA:
                tgt_schema_ptrs[i, t] = a_tgt
            elif a_type == ActionType.PICK_VALUE:
                tgt_val_ptrs[i, t] = a_tgt

            if t == 0:
                prev_action_types[i, t] = int(ActionType.APPLY_RULE)
                prev_action_targets[i, t] = int(Rule.ROOT)
            else:
                prev_action_types[i, t] = acts[t - 1][0]
                prev_action_targets[i, t] = acts[t - 1][1]

    return {
        "q_tokens": q_tokens,
        "q_char_ngrams": q_char_ngrams,
        "schema_tokens": schema_tokens,
        "val_tokens": val_tokens,
        "link_scores": link_scores,
        "q_mask": q_mask,
        "schema_mask": schema_mask,
        "val_mask": val_mask,
        "prev_action_types": prev_action_types,
        "prev_action_targets": prev_action_targets,
        "parent_rule_ids": parent_rule_ids,
        "dec_mask": dec_mask,
        "tgt_action_types": tgt_action_types,
        "tgt_rules": tgt_rules,
        "tgt_schema_ptrs": tgt_schema_ptrs,
        "tgt_val_ptrs": tgt_val_ptrs,
        "target_active_mask": target_active_mask
    }


# ==============================================================================
# MULTI-TASK MASKED LOSS FUNCTION & WARMUP SCHEDULER
# ==============================================================================

def compute_multitask_loss(
    action_type_logits: torch.Tensor,
    rule_logits: torch.Tensor,
    schema_ptr_logits: torch.Tensor,
    val_ptr_logits: torch.Tensor,
    tgt_action_types: torch.Tensor,
    tgt_rules: torch.Tensor,
    tgt_schema_ptrs: torch.Tensor,
    tgt_val_ptrs: torch.Tensor,
    target_active_mask: torch.Tensor,
    label_smoothing: float = 0.0
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Computes masked multi-task loss so each pointer head only receives gradients on active timesteps.
    """
    active_tokens = target_active_mask.sum().clamp(min=1)
    loss_action_type = F.cross_entropy(
        action_type_logits.view(-1, 3),
        tgt_action_types.view(-1),
        reduction="none",
        label_smoothing=label_smoothing
    )
    loss_action_type = (loss_action_type * target_active_mask.view(-1)).sum() / active_tokens

    rule_mask = target_active_mask & (tgt_action_types == int(ActionType.APPLY_RULE))
    num_rule_tokens = rule_mask.sum().clamp(min=1)
    loss_rule = F.cross_entropy(
        rule_logits.view(-1, rule_logits.size(-1)),
        tgt_rules.view(-1),
        reduction="none",
        label_smoothing=label_smoothing
    )
    loss_rule = (loss_rule * rule_mask.view(-1)).sum() / num_rule_tokens

    schema_mask = target_active_mask & (tgt_action_types == int(ActionType.PICK_SCHEMA))
    num_schema_tokens = schema_mask.sum().clamp(min=1)
    loss_schema = F.cross_entropy(
        schema_ptr_logits.view(-1, schema_ptr_logits.size(-1)),
        tgt_schema_ptrs.view(-1),
        reduction="none"
    )
    loss_schema = (loss_schema * schema_mask.view(-1)).sum() / num_schema_tokens

    val_mask = target_active_mask & (tgt_action_types == int(ActionType.PICK_VALUE))
    num_val_tokens = val_mask.sum().clamp(min=1)
    loss_val = F.cross_entropy(
        val_ptr_logits.view(-1, val_ptr_logits.size(-1)),
        tgt_val_ptrs.view(-1),
        reduction="none"
    )
    loss_val = (loss_val * val_mask.view(-1)).sum() / num_val_tokens

    total_loss = loss_action_type + loss_rule + loss_schema + loss_val

    metrics = {
        "loss_total": total_loss.item(),
        "loss_type": loss_action_type.item(),
        "loss_rule": loss_rule.item(),
        "loss_schema": loss_schema.item(),
        "loss_val": loss_val.item()
    }
    return total_loss, metrics


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.05
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup followed by cosine decay to prevent from-scratch Transformer divergence."""
    warmup_steps = max(1, warmup_steps)
    total_steps = max(warmup_steps + 1, total_steps)

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ==============================================================================
# TRAINING ENGINE
# ==============================================================================

class Trainer:
    """Multi-task PyTorch training loop with lr scheduling, validation, gradient clipping, and checkpointing."""

    def __init__(
        self,
        model: TextToSQLModel,
        learning_rate: float = 5e-4,
        weight_decay: float = 1e-4,
        max_grad_norm: float = 1.0,
        label_smoothing: float = 0.0,
        device: Optional[torch.device] = None
    ):
        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        self.model = model.to(self.device)
        self.max_grad_norm = max_grad_norm
        self.label_smoothing = label_smoothing

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
        zero_grad: bool = True,
        step_optimizer: bool = True,
        loss_scale: float = 1.0
    ) -> Dict[str, float]:
        self.model.train()
        if zero_grad:
            self.optimizer.zero_grad(set_to_none=True)

        b = {k: v.to(self.device) for k, v in batch.items()}

        act_logits, rule_logits, s_ptr, v_ptr = self.model(
            q_tokens=b["q_tokens"],
            q_char_ngrams=b["q_char_ngrams"],
            schema_tokens=b["schema_tokens"],
            val_tokens=b["val_tokens"],
            link_scores=b["link_scores"],
            prev_action_types=b["prev_action_types"],
            prev_action_targets=b["prev_action_targets"],
            parent_rule_ids=b["parent_rule_ids"],
            q_mask=b["q_mask"],
            schema_mask=b["schema_mask"],
            val_mask=b["val_mask"],
            dec_mask=b["dec_mask"]
        )

        loss, metrics = compute_multitask_loss(
            act_logits, rule_logits, s_ptr, v_ptr,
            b["tgt_action_types"], b["tgt_rules"], b["tgt_schema_ptrs"], b["tgt_val_ptrs"],
            b["target_active_mask"],
            label_smoothing=self.label_smoothing
        )

        scaled_loss = loss * loss_scale if loss_scale != 1.0 else loss
        scaled_loss.backward()

        if step_optimizer:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            self.optimizer.step()

        del act_logits, rule_logits, s_ptr, v_ptr, b, loss, scaled_loss
        return metrics

    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader) -> Dict[str, float]:
        """Evaluates multi-task loss on a validation DataLoader."""
        self.model.eval()
        total_metrics = {"loss_total": 0.0, "loss_type": 0.0, "loss_rule": 0.0, "loss_schema": 0.0, "loss_val": 0.0}
        num_batches = max(len(dataloader), 1)
        for batch in dataloader:
            b = {k: v.to(self.device) for k, v in batch.items()}
            act_logits, rule_logits, s_ptr, v_ptr = self.model(
                q_tokens=b["q_tokens"],
                q_char_ngrams=b["q_char_ngrams"],
                schema_tokens=b["schema_tokens"],
                val_tokens=b["val_tokens"],
                link_scores=b["link_scores"],
                prev_action_types=b["prev_action_types"],
                prev_action_targets=b["prev_action_targets"],
                parent_rule_ids=b["parent_rule_ids"],
                q_mask=b["q_mask"],
                schema_mask=b["schema_mask"],
                val_mask=b["val_mask"],
                dec_mask=b["dec_mask"]
            )
            _, m = compute_multitask_loss(
                act_logits, rule_logits, s_ptr, v_ptr,
                b["tgt_action_types"], b["tgt_rules"], b["tgt_schema_ptrs"], b["tgt_val_ptrs"],
                b["target_active_mask"]
            )
            for k in total_metrics:
                total_metrics[k] += m[k]
        return {k: v / num_batches for k, v in total_metrics.items()}

    def train_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        total_metrics = {"loss_total": 0.0, "loss_type": 0.0, "loss_rule": 0.0, "loss_schema": 0.0, "loss_val": 0.0}
        num_batches = max(len(dataloader), 1)

        for batch in dataloader:
            m = self.train_step(batch)
            for k in total_metrics:
                total_metrics[k] += m[k]

        return {k: v / num_batches for k, v in total_metrics.items()}

    def save_checkpoint(self, filepath: str, epoch: int, metrics: Dict[str, float]):
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        torch.save({
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "metrics": metrics,
            "config": self.model.get_config()
        }, filepath)

    def load_checkpoint(self, filepath: str):
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        return checkpoint.get("epoch", 0), checkpoint.get("metrics", {})


def run_training_pipeline(
    num_samples: int = 300,
    epochs: int = 30,
    batch_size: int = 16,
    d_model: int = 256,
    val_split: float = 0.1,
    checkpoint_path: str = os.path.join(BASE_DIR, "checkpoints", "best_model.pt")
) -> Tuple[TextToSQLModel, TokenizerVocab, List[float]]:
    """Runs end-to-end synthetic dataset generation and PyTorch training pipeline with validation."""
    print(f"Generating synthetic dataset of {num_samples} samples across 5 SQL tiers...")
    gen = SyntheticDataGenerator()
    samples = gen.generate_dataset(num_samples)

    corpus = [s["question"] for s in samples] + [s["query"] for s in samples]
    vocab = TokenizerVocab()
    vocab.build_vocab(corpus)
    print(f"Vocab size: {vocab.vocab_size}, N-Gram vocab size: {vocab.ngram_vocab_size}")

    n_val = max(1, int(len(samples) * val_split)) if len(samples) >= 10 else 0
    train_samples = samples[n_val:] if n_val > 0 else samples
    val_samples = samples[:n_val] if n_val > 0 else []

    train_dataset = TextToSQLDataset(train_samples, vocab)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(TextToSQLDataset(val_samples, vocab), batch_size=batch_size, shuffle=False, collate_fn=collate_fn) if val_samples else None

    model = TextToSQLModel(
        vocab_size=max(vocab.vocab_size + 10, 100),
        ngram_vocab_size=max(vocab.ngram_vocab_size + 10, 100),
        num_rules=NUM_RULES,
        d_model=d_model,
        dim_feedforward=1024
    )

    trainer = Trainer(model, learning_rate=5e-4, label_smoothing=0.05)
    scheduler = build_warmup_cosine_scheduler(trainer.optimizer, warmup_steps=max(2, epochs // 6), total_steps=epochs)
    loss_history = []
    best_val_loss = float("inf")

    print(f"Starting training loop for {epochs} epochs on {trainer.device}...")
    for epoch in range(1, epochs + 1):
        metrics = trainer.train_epoch(train_loader)
        scheduler.step()
        loss_history.append(metrics["loss_total"])

        eval_loss = metrics["loss_total"]
        if val_loader is not None:
            val_metrics = trainer.evaluate(val_loader)
            eval_loss = val_metrics["loss_total"]

        if eval_loss < best_val_loss:
            best_val_loss = eval_loss
            trainer.save_checkpoint(checkpoint_path, epoch, metrics)

        if epoch % 5 == 0 or epoch == 1:
            lr_cur = scheduler.get_last_lr()[0]
            val_str = f" | Val: {eval_loss:.4f}" if val_loader is not None else ""
            print(f"Epoch {epoch:02d}/{epochs:02d} | LR: {lr_cur:.6f} | Train: {metrics['loss_total']:.4f}{val_str} | Rule: {metrics['loss_rule']:.4f} | Schema: {metrics['loss_schema']:.4f}")

    vocab_path = os.path.join(os.path.dirname(os.path.abspath(checkpoint_path)), "vocab.json")
    vocab.save(vocab_path)
    print(f"Saved best checkpoint (loss {best_val_loss:.4f}) to {checkpoint_path} and vocabulary to {vocab_path}")
    return model, vocab, loss_history


if __name__ == "__main__":
    run_training_pipeline(num_samples=300, epochs=30, batch_size=16)
