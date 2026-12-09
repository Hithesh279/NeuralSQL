"""
model.py: PyTorch Relation-Aware Transformer Encoder + 4-Head Autoregressive
AST Tree Decoder (ActionTypeHead, RuleHead, SchemaPointerHead, ValuePointerHead).
~10M-20M parameters, random weight initialization, zero external pre-trained LLM weights.
"""

import os
import math
from typing import Dict, Optional, Tuple, Any
import torch
import torch.nn as nn

from ast_grammar import NUM_RULES, ActionType


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding with dynamic length extension."""
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.d_model = d_model

        pe = self._generate_pe(max_len, d_model)
        self.register_buffer("pe", pe)

    @staticmethod
    def _generate_pe(length: int, d_model: int, device: Optional[torch.device] = None) -> torch.Tensor:
        position = torch.arange(0, length, dtype=torch.float, device=device).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float, device=device) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, length, d_model, device=device)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        return pe

    def _extend_pe(self, length: int, device: torch.device):
        new_len = max(length, self.pe.size(1) * 2)
        new_pe = self._generate_pe(new_len, self.d_model, device=device)
        self.pe = new_pe

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        key = prefix + "pe"
        if key in state_dict:
            loaded_pe = state_dict[key]
            if self.pe.shape != loaded_pe.shape:
                self.pe = loaded_pe.clone()
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, d_model]
        seq_len = x.size(1)
        if seq_len > self.pe.size(1):
            self._extend_pe(seq_len, x.device)
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)


class TextToSQLModel(nn.Module):
    """
    Relation-Aware Transformer Encoder with Schema Linking Fusion +
    Autoregressive AST Grammar Decoder with 4 Output Heads.
    """
    def __init__(
        self,
        vocab_size: int,
        ngram_vocab_size: int,
        num_rules: int = NUM_RULES,
        d_model: int = 256,
        nhead: int = 4,
        num_encoder_layers: int = 4,
        num_decoder_layers: int = 4,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        max_seq_len: int = 512
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.ngram_vocab_size = ngram_vocab_size
        self.d_model = d_model
        self.nhead = nhead
        self.num_encoder_layers = num_encoder_layers
        self.num_decoder_layers = num_decoder_layers
        self.dim_feedforward = dim_feedforward
        self.dropout_rate = dropout
        self.max_seq_len = max_seq_len
        self.num_rules = num_rules

        # ----------------------------------------------------------------------
        # ENCODER EMBEDDINGS
        # ----------------------------------------------------------------------
        self.word_embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.ngram_embedding = nn.Embedding(ngram_vocab_size, d_model, padding_idx=0)
        self.segment_embedding = nn.Embedding(3, d_model)  # 0: Question, 1: Schema, 2: Values

        self.pos_encoder = PositionalEncoding(d_model, max_len=max_seq_len, dropout=dropout)

        # Schema Linking Fusion projection
        self.link_proj = nn.Sequential(
            nn.Linear(1, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, d_model)
        )

        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        # ----------------------------------------------------------------------
        # DECODER EMBEDDINGS
        # ----------------------------------------------------------------------
        self.action_type_embedding = nn.Embedding(3, d_model // 2)
        self.rule_embedding = nn.Embedding(num_rules + 1, d_model // 2, padding_idx=num_rules)
        self.action_proj = nn.Linear(d_model, d_model)

        self.parent_rule_embedding = nn.Embedding(num_rules + 1, d_model, padding_idx=num_rules)
        self.pos_decoder = PositionalEncoding(d_model, max_len=max_seq_len, dropout=dropout)

        # Transformer Decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)

        # ----------------------------------------------------------------------
        # FOUR PREDICTION HEADS
        # ----------------------------------------------------------------------
        # Head 1: Predict ActionType (APPLY_RULE=0, PICK_SCHEMA=1, PICK_VALUE=2)
        self.action_type_head = nn.Linear(d_model, 3)

        # Head 2: Predict Rule ID (when action_type == 0)
        self.rule_head = nn.Linear(d_model, num_rules)

        # Head 3: Schema Pointer Attention (when action_type == 1)
        self.schema_ptr_query = nn.Linear(d_model, d_model)
        self.schema_ptr_key = nn.Linear(d_model, d_model)

        # Head 4: Value Pointer Attention (when action_type == 2)
        self.val_ptr_query = nn.Linear(d_model, d_model)
        self.val_ptr_key = nn.Linear(d_model, d_model)

        # Weight Initialization (Xavier uniform)
        self._init_weights()

    def get_config(self) -> Dict[str, Any]:
        """Returns full architecture configuration for exact checkpoint reconstruction."""
        return {
            "vocab_size": self.word_embedding.num_embeddings,
            "ngram_vocab_size": self.ngram_embedding.num_embeddings,
            "num_rules": self.num_rules,
            "d_model": self.d_model,
            "nhead": self.nhead,
            "num_encoder_layers": self.num_encoder_layers,
            "num_decoder_layers": self.num_decoder_layers,
            "dim_feedforward": self.dim_feedforward,
            "dropout": self.dropout_rate,
            "max_seq_len": self.max_seq_len,
        }

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encode(
        self,
        q_tokens: torch.Tensor,
        q_char_ngrams: torch.Tensor,
        schema_tokens: torch.Tensor,
        val_tokens: torch.Tensor,
        link_scores: torch.Tensor,
        q_mask: Optional[torch.Tensor] = None,
        schema_mask: Optional[torch.Tensor] = None,
        val_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Encodes Question, Schema, and Extracted Values into unified relation-aware representations.
        Returns:
            memory: [B, Q + S + V, d_model]
            schema_mem: [B, S, d_model]
            val_mem: [B, V, d_model]
            enc_mask: [B, Q + S + V]
        """
        B, Q = q_tokens.size()
        S = schema_tokens.size(1)
        V = val_tokens.size(1)

        # 1. Question Embedding (Word + Masked Mean-Pooled Character 3-grams)
        q_word_emb = self.word_embedding(q_tokens)  # [B, Q, d_model]
        q_char_emb = self.ngram_embedding(q_char_ngrams)  # [B, Q, C, d_model]
        ng_valid = (q_char_ngrams != 0).unsqueeze(-1).float()  # [B, Q, C, 1]
        ng_counts = ng_valid.sum(dim=2).clamp(min=1.0)  # [B, Q, 1]
        q_char_pooled = (q_char_emb * ng_valid).sum(dim=2) / ng_counts  # [B, Q, d_model]
        q_emb = q_word_emb + q_char_pooled

        # 2. Schema Embedding
        s_emb = self.word_embedding(schema_tokens)  # [B, S, d_model]

        # 3. Value Embedding
        v_emb = self.word_embedding(val_tokens)  # [B, V, d_model]

        # 4. Masked Schema Linking Fusion
        # link_scores: [B, Q, S]
        if link_scores is not None and S > 0 and Q > 0:
            link_feat = self.link_proj(link_scores.unsqueeze(-1))  # [B, Q, S, d_model]
            if schema_mask is not None:
                s_valid = (~schema_mask).unsqueeze(1).unsqueeze(-1).float()  # [B, 1, S, 1]
                q_link = (link_feat * s_valid).sum(dim=2) / s_valid.sum(dim=2).clamp(min=1.0)
            else:
                q_link = link_feat.mean(dim=2)

            if q_mask is not None:
                q_valid = (~q_mask).unsqueeze(2).unsqueeze(-1).float()  # [B, Q, 1, 1]
                s_link = (link_feat * q_valid).sum(dim=1) / q_valid.sum(dim=1).clamp(min=1.0)
            else:
                s_link = link_feat.mean(dim=1)

            q_emb = q_emb + q_link
            s_emb = s_emb + s_link

        # Segment Embeddings: 0 for Q, 1 for S, 2 for V
        seg_q = self.segment_embedding(torch.zeros_like(q_tokens))
        seg_s = self.segment_embedding(torch.ones_like(schema_tokens))
        seg_v = self.segment_embedding(torch.full_like(val_tokens, 2))

        q_input = self.pos_encoder(q_emb + seg_q)
        s_input = self.pos_encoder(s_emb + seg_s)
        v_input = self.pos_encoder(v_emb + seg_v)

        # Concatenate: [Question; Schema; Values]
        full_input = torch.cat([q_input, s_input, v_input], dim=1)  # [B, Q + S + V, d_model]

        # Combine Padding Masks (True = padding in PyTorch Transformer)
        masks = [
            q_mask if q_mask is not None else torch.zeros((B, Q), dtype=torch.bool, device=q_tokens.device),
            schema_mask if schema_mask is not None else torch.zeros((B, S), dtype=torch.bool, device=schema_tokens.device),
            val_mask if val_mask is not None else torch.zeros((B, V), dtype=torch.bool, device=val_tokens.device),
        ]
        full_mask = torch.cat(masks, dim=1)  # [B, Q + S + V]

        # Pass through Transformer Encoder
        memory = self.transformer_encoder(full_input, src_key_padding_mask=full_mask)

        # Slice back schema and value memories for pointer networks
        schema_mem = memory[:, Q:Q+S, :]
        val_mem = memory[:, Q+S:Q+S+V, :]

        return memory, schema_mem, val_mem, full_mask

    def decode(
        self,
        prev_action_types: torch.Tensor,
        prev_action_targets: torch.Tensor,
        parent_rule_ids: torch.Tensor,
        memory: torch.Tensor,
        schema_mem: torch.Tensor,
        val_mem: torch.Tensor,
        enc_mask: Optional[torch.Tensor] = None,
        dec_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Autoregressive Tree Decoder with parent rule injection and 4 output heads.
        Returns:
            action_type_logits: [B, T, 3]
            rule_logits: [B, T, num_rules]
            schema_ptr_logits: [B, T, S]
            val_ptr_logits: [B, T, V]
        """
        B, T = prev_action_types.size()

        # Previous Action Embeddings: mask non-rule targets (PICK_SCHEMA / PICK_VALUE)
        # to padding_idx=num_rules so pointer indices never alias onto grammar rules.
        safe_types = prev_action_types.clamp(0, 2)
        is_rule_action = (safe_types == int(ActionType.APPLY_RULE))
        safe_rule_targets = torch.where(
            is_rule_action,
            prev_action_targets.clamp(0, self.num_rules),
            torch.full_like(prev_action_targets, self.num_rules)
        )

        type_emb = self.action_type_embedding(safe_types)  # [B, T, d_model//2]
        rule_emb = self.rule_embedding(safe_rule_targets)  # [B, T, d_model//2]
        act_emb = self.action_proj(torch.cat([type_emb, rule_emb], dim=-1))  # [B, T, d_model]

        # Parent AST Rule Injection
        parent_emb = self.parent_rule_embedding(parent_rule_ids.clamp(0, self.num_rules))  # [B, T, d_model]

        dec_input = self.pos_decoder(act_emb + parent_emb)  # [B, T, d_model]

        # Causal Attention Mask
        causal_mask = nn.Transformer.generate_square_subsequent_mask(T, device=dec_input.device).bool()

        # Decode
        dec_out = self.transformer_decoder(
            tgt=dec_input,
            memory=memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=dec_mask,
            memory_key_padding_mask=enc_mask
        )  # [B, T, d_model]

        # ----------------------------------------------------------------------
        # HEAD PREDICTIONS
        # ----------------------------------------------------------------------
        action_type_logits = self.action_type_head(dec_out)  # [B, T, 3]
        rule_logits = self.rule_head(dec_out)  # [B, T, num_rules]

        # Head 3: Scaled Dot-Product Pointer Attention over Schema
        if schema_mem.size(1) > 0:
            s_q = self.schema_ptr_query(dec_out)
            s_k = self.schema_ptr_key(schema_mem)
            schema_ptr_logits = torch.bmm(s_q, s_k.transpose(1, 2)) / math.sqrt(self.d_model)
        else:
            schema_ptr_logits = torch.zeros((B, T, 1), device=dec_out.device)

        # Head 4: Scaled Dot-Product Pointer Attention over Values
        if val_mem.size(1) > 0:
            v_q = self.val_ptr_query(dec_out)
            v_k = self.val_ptr_key(val_mem)
            val_ptr_logits = torch.bmm(v_q, v_k.transpose(1, 2)) / math.sqrt(self.d_model)
        else:
            val_ptr_logits = torch.zeros((B, T, 1), device=dec_out.device)

        return action_type_logits, rule_logits, schema_ptr_logits, val_ptr_logits

    def forward(
        self,
        q_tokens: torch.Tensor,
        q_char_ngrams: torch.Tensor,
        schema_tokens: torch.Tensor,
        val_tokens: torch.Tensor,
        link_scores: torch.Tensor,
        prev_action_types: torch.Tensor,
        prev_action_targets: torch.Tensor,
        parent_rule_ids: torch.Tensor,
        q_mask: Optional[torch.Tensor] = None,
        schema_mask: Optional[torch.Tensor] = None,
        val_mask: Optional[torch.Tensor] = None,
        dec_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full forward pass."""
        memory, schema_mem, val_mem, enc_mask = self.encode(
            q_tokens, q_char_ngrams, schema_tokens, val_tokens, link_scores,
            q_mask, schema_mask, val_mask
        )
        return self.decode(
            prev_action_types, prev_action_targets, parent_rule_ids,
            memory, schema_mem, val_mem, enc_mask, dec_mask
        )


def load_model_from_checkpoint(
    vocab,
    checkpoint_path: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints", "best_model.pt"),
    default_d_model: int = 256,
    default_dim_feedforward: int = 1024,
    map_location: str = "cpu"
) -> Tuple[TextToSQLModel, bool, Optional[str]]:
    """
    Shared checkpoint loader used by server.py, app.py, demo.py, and training scripts.
    Infers exact model dimensions from checkpoint config or state_dict tensors.
    Returns (model, loaded_weights: bool, info_message: Optional[str]).
    """
    checkpoint_data = None
    load_err = None
    if checkpoint_path and os.path.exists(checkpoint_path):
        try:
            checkpoint_data = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
        except Exception as e:
            load_err = str(e)

    v_size = max(vocab.vocab_size + 10, 100)
    ng_size = max(vocab.ngram_vocab_size + 10, 100)
    d_model = default_d_model
    dim_ff = default_dim_feedforward
    nhead = 4
    num_enc = 4
    num_dec = 4

    if checkpoint_data and "config" in checkpoint_data:
        cfg = checkpoint_data["config"]
        v_size = cfg.get("vocab_size", v_size)
        ng_size = cfg.get("ngram_vocab_size", ng_size)
        d_model = cfg.get("d_model", d_model)
        dim_ff = cfg.get("dim_feedforward", dim_ff)
        nhead = cfg.get("nhead", nhead)
        num_enc = cfg.get("num_encoder_layers", num_enc)
        num_dec = cfg.get("num_decoder_layers", num_dec)

    if checkpoint_data and "model_state_dict" in checkpoint_data:
        sd = checkpoint_data["model_state_dict"]
        if "word_embedding.weight" in sd:
            v_size = sd["word_embedding.weight"].shape[0]
            d_model = sd["word_embedding.weight"].shape[1]
        if "ngram_embedding.weight" in sd:
            ng_size = sd["ngram_embedding.weight"].shape[0]
        if "transformer_encoder.layers.0.linear1.weight" in sd:
            dim_ff = sd["transformer_encoder.layers.0.linear1.weight"].shape[0]

    model = TextToSQLModel(
        vocab_size=v_size,
        ngram_vocab_size=ng_size,
        num_rules=NUM_RULES,
        d_model=d_model,
        nhead=nhead,
        num_encoder_layers=num_enc,
        num_decoder_layers=num_dec,
        dim_feedforward=dim_ff
    )

    loaded = False
    if checkpoint_data and "model_state_dict" in checkpoint_data:
        try:
            model.load_state_dict(checkpoint_data["model_state_dict"])
            loaded = True
            return model, True, f"Loaded weights from {checkpoint_path}"
        except Exception as e:
            load_err = str(e)

    return model, loaded, load_err
