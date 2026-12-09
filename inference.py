"""Batched Beam Search Decoder with grammar masking, EG sandbox, and Dual-Brain routing."""

import os
import re
import sqlite3
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple

if TYPE_CHECKING:
    import torch
    from model import TextToSQLModel

from ast_grammar import ActionType, NUM_RULES, Rule, actions_to_sql
from data_generator import schema_dict_to_item_list
from database import find_matching_db_values
from preprocessor import (
    COMMON_ABBREVIATIONS,
    TokenizerVocab,
    compute_schema_linking,
    delexicalize,
    tokenize_text,
)
from qwen_helper import compute_col_stats, generate_qwen_sql_candidates
from router import (
    COMPLEX_NATURAL_PATTERNS,
    CONSTRUCT_GUARDS,
    EXTRA_COMPLEX_NATURAL_PATTERNS,
    EXTRA_CONSTRUCT_GUARDS,
    _GENERIC_COLUMN_NAMES,
    _METRIC_SYNONYMS,
    _STOP_WORDS,
    _expand_query_abbreviations,
    _get_col_meta,
    _get_numeric_cols,
    _get_table_label_col,
    _is_bool_type,
    _is_date_type,
    _is_numeric_type,
    _normalize_quantity_idioms,
    _score_col_relevance,
    check_construct_guards,
    detect_best_database,
    needs_consensus_mode,
    should_force_qwen,
)
from sandbox_audit import (
    _AUDIT_STOP_WORDS,
    _LEXICAL_STOPWORDS,
    _audit_brain1_sql,
    _constraint_missing_count,
    brain1_token_coverage,
    create_sqlite_sandbox,
    execute_dry_run,
    execute_dry_run_with_rows,
    has_range_or_metric_mismatch,
    is_vacuous_range_predicate,
)
from synthesizers import (
    _bfs_join_chain,
    _emit_folded_filters,
    _emit_single_filter_actions,
    _iter_fk_edges,
    _resolve_schema_col,
    _resolve_window_table,
    generate_advanced_sql_query,
    generate_anti_join_query,
    generate_computed_query,
    generate_dual_fk_route_query,
    generate_self_join_query,
    generate_subquery,
    generate_window_query,
    synthesize_exact_actions,
)

_FAST_REGRESSION_SKIP_CONSENSUS = False


def is_skip_torch() -> bool:
    """Returns True when SKIP_TORCH=1 (lightweight deterministic Brain #1 without PyTorch)."""
    return os.environ.get("SKIP_TORCH", "0").strip().lower() in ("1", "true", "yes")


def is_brain1_only() -> bool:
    """Returns True when BRAIN1_ONLY=1 (skips Brain #2 Ollama/Qwen escalation)."""
    return os.environ.get("BRAIN1_ONLY", "0").strip().lower() in ("1", "true", "yes")


def get_grammar_mask(
    actions: List[Tuple[int, int]],
    schema_items: List[str],
    num_values: int
) -> Tuple[Set[int], Set[int], Set[int], Set[int]]:
    """
    Deterministic grammar state machine: returns allowed sets for:
    - allowed_action_types: {0, 1, 2}
    - allowed_rules: subset of Rule enum
    - allowed_schema_indices: indices in schema_items
    - allowed_val_indices: indices in values
    """
    num_schemas = len(schema_items)
    all_schemas = set(range(num_schemas))
    table_indices = {i for i, s in enumerate(schema_items) if "." not in s} or all_schemas
    col_indices = {i for i, s in enumerate(schema_items) if "." in s} or all_schemas
    all_values = set(range(num_values)) if num_values > 0 else set()

    if len(actions) == 0:
        root_rules = {
            int(Rule.SELECT_QUERY), int(Rule.INSERT_QUERY), int(Rule.UPDATE_QUERY),
            int(Rule.DELETE_QUERY), int(Rule.CREATE_TABLE_QUERY), int(Rule.ALTER_TABLE_QUERY),
            int(Rule.DROP_TABLE_QUERY), int(Rule.TRUNCATE_QUERY), int(Rule.WITH_QUERY),
            int(Rule.UNION_QUERY), int(Rule.UNION_ALL_QUERY), int(Rule.BEGIN_QUERY),
            int(Rule.COMMIT_QUERY), int(Rule.ROLLBACK_QUERY)
        }
        return {int(ActionType.APPLY_RULE)}, root_rules, set(), set()

    last_type, last_tgt = actions[-1]

    if last_type == ActionType.APPLY_RULE and last_tgt in (Rule.BEGIN_QUERY, Rule.COMMIT_QUERY, Rule.ROLLBACK_QUERY):
        return {int(ActionType.APPLY_RULE)}, {int(Rule.EOS)}, set(), set()

    if last_type == ActionType.APPLY_RULE and last_tgt == Rule.SELECT_QUERY:
        return {int(ActionType.APPLY_RULE)}, {int(Rule.CLAUSE_SELECT), int(Rule.CLAUSE_DISTINCT)}, set(), set()

    if last_type == ActionType.APPLY_RULE and last_tgt == Rule.CLAUSE_DISTINCT:
        return {int(ActionType.APPLY_RULE)}, {int(Rule.CLAUSE_SELECT)}, set(), set()

    if last_type == ActionType.APPLY_RULE and last_tgt == Rule.CLAUSE_SELECT:
        allowed_rules = {int(Rule.STAR), int(Rule.FUNC_COUNT_STAR), int(Rule.FUNC_COUNT), int(Rule.FUNC_COUNT_DISTINCT), int(Rule.FUNC_SUM), int(Rule.FUNC_AVG), int(Rule.FUNC_MIN), int(Rule.FUNC_MAX)}
        return {int(ActionType.PICK_SCHEMA), int(ActionType.APPLY_RULE)}, allowed_rules, col_indices, set()

    if last_type == ActionType.APPLY_RULE and last_tgt in (Rule.FUNC_COUNT, Rule.FUNC_COUNT_DISTINCT, Rule.FUNC_SUM, Rule.FUNC_AVG, Rule.FUNC_MIN, Rule.FUNC_MAX):
        return {int(ActionType.PICK_SCHEMA)}, set(), col_indices, set()

    clause_select_idx = -1
    clause_from_idx = -1
    for idx, (at, tg) in enumerate(actions):
        if at == ActionType.APPLY_RULE and tg == Rule.CLAUSE_SELECT:
            clause_select_idx = idx
        elif at == ActionType.APPLY_RULE and tg == Rule.CLAUSE_FROM:
            clause_from_idx = idx

    if clause_select_idx != -1 and clause_from_idx == -1:
        if last_type == ActionType.PICK_SCHEMA or (last_type == ActionType.APPLY_RULE and last_tgt in (Rule.STAR, Rule.FUNC_COUNT_STAR)):
            return {int(ActionType.PICK_SCHEMA), int(ActionType.APPLY_RULE)}, {int(Rule.END_LIST), int(Rule.STAR)}, col_indices, set()
        if last_type == ActionType.APPLY_RULE and last_tgt == Rule.END_LIST:
            return {int(ActionType.APPLY_RULE)}, {int(Rule.CLAUSE_FROM)}, set(), set()

    if last_type == ActionType.APPLY_RULE and last_tgt == Rule.CLAUSE_FROM:
        return {int(ActionType.PICK_SCHEMA)}, set(), table_indices, set()

    if last_type == ActionType.PICK_SCHEMA and len(actions) >= 2 and actions[-2] == (int(ActionType.APPLY_RULE), int(Rule.CLAUSE_FROM)):
        next_rules = {int(Rule.EOS), int(Rule.CLAUSE_ORDER_BY), int(Rule.CLAUSE_GROUP_BY)}
        if num_values > 0:
            next_rules.add(int(Rule.CLAUSE_WHERE))
            next_rules.add(int(Rule.CLAUSE_LIMIT))
        if len(table_indices) > 1:
            next_rules.add(int(Rule.CLAUSE_JOIN))
        return {int(ActionType.APPLY_RULE)}, next_rules, set(), set()

    comparison_ops = {int(Rule.OP_EQ), int(Rule.OP_NEQ), int(Rule.OP_GT), int(Rule.OP_GTE), int(Rule.OP_LT), int(Rule.OP_LTE), int(Rule.OP_LIKE)}
    if last_type == ActionType.APPLY_RULE and last_tgt == Rule.CLAUSE_WHERE:
        ops = set(comparison_ops) | {int(Rule.OP_IS_NULL), int(Rule.OP_IS_NOT_NULL)}
        if num_values > 1:
            ops.add(int(Rule.OP_AND))
            ops.add(int(Rule.OP_OR))
            ops.add(int(Rule.OP_BETWEEN))
        return {int(ActionType.APPLY_RULE)}, ops, set(), set()

    if last_type == ActionType.APPLY_RULE and last_tgt in (Rule.OP_AND, Rule.OP_OR):
        return {int(ActionType.APPLY_RULE)}, set(comparison_ops), set(), set()

    if last_type == ActionType.APPLY_RULE and last_tgt in comparison_ops:
        return {int(ActionType.PICK_SCHEMA)}, set(), col_indices, set()

    if last_type == ActionType.PICK_SCHEMA and len(actions) >= 2 and actions[-2][0] == ActionType.APPLY_RULE and actions[-2][1] in comparison_ops:
        if num_values > 0:
            return {int(ActionType.PICK_VALUE), int(ActionType.PICK_SCHEMA)}, set(), col_indices, all_values
        return {int(ActionType.PICK_SCHEMA)}, set(), col_indices, set()

    if last_type == ActionType.PICK_VALUE and len(actions) >= 3 and actions[-3][0] == ActionType.APPLY_RULE and actions[-3][1] in comparison_ops:
        next_rules = {int(Rule.EOS), int(Rule.CLAUSE_ORDER_BY)}
        if num_values > 1:
            next_rules.update({int(Rule.CLAUSE_LIMIT), int(Rule.OP_AND), int(Rule.OP_OR)})
        return {int(ActionType.APPLY_RULE)}, next_rules, set(), set()

    if last_type == ActionType.APPLY_RULE and last_tgt == Rule.CLAUSE_ORDER_BY:
        return {int(ActionType.APPLY_RULE)}, {int(Rule.ORDER_ASC), int(Rule.ORDER_DESC)}, set(), set()

    if last_type == ActionType.APPLY_RULE and last_tgt in (Rule.ORDER_ASC, Rule.ORDER_DESC):
        return {int(ActionType.PICK_SCHEMA)}, set(), col_indices, set()

    if last_type == ActionType.PICK_SCHEMA and len(actions) >= 2 and actions[-2][0] == ActionType.APPLY_RULE and actions[-2][1] in (Rule.ORDER_ASC, Rule.ORDER_DESC):
        return {int(ActionType.APPLY_RULE)}, {int(Rule.END_LIST)}, set(), set()

    if last_type == ActionType.APPLY_RULE and last_tgt == Rule.END_LIST and len(actions) >= 4:
        next_rules = {int(Rule.EOS)}
        if num_values > 0:
            next_rules.add(int(Rule.CLAUSE_LIMIT))
        return {int(ActionType.APPLY_RULE)}, next_rules, set(), set()

    if last_type == ActionType.APPLY_RULE and last_tgt == Rule.CLAUSE_LIMIT:
        if num_values > 0:
            return {int(ActionType.PICK_VALUE)}, set(), set(), all_values
        return {int(ActionType.APPLY_RULE)}, {int(Rule.EOS)}, set(), set()

    if last_type == ActionType.PICK_VALUE and len(actions) >= 2 and actions[-2] == (int(ActionType.APPLY_RULE), int(Rule.CLAUSE_LIMIT)):
        return {int(ActionType.APPLY_RULE)}, {int(Rule.EOS)}, set(), set()

    allowed_types = {int(ActionType.APPLY_RULE), int(ActionType.PICK_SCHEMA)}
    if num_values > 0:
        allowed_types.add(int(ActionType.PICK_VALUE))
    return allowed_types, set(range(NUM_RULES)), all_schemas, all_values


class BeamHypothesis:
    """Represents a single decoding candidate beam during search."""
    def __init__(
        self,
        actions: List[Tuple[int, int]],
        parents: List[int],
        parent_stack: List[int],
        score: float,
        is_finished: bool = False
    ):
        self.actions = actions
        self.parents = parents
        self.parent_stack = parent_stack
        self.score = score
        self.is_finished = is_finished

    def current_parent(self) -> int:
        return self.parent_stack[-1] if self.parent_stack else int(Rule.ROOT)


class BeamSearchDecoder:
    """
    Batched Top-K Beam Search Decoder with Grammar Masking and Execution Guidance.
    Thread-safe: accepts per-call beam_size without mutating shared instance state.
    """
    def __init__(
        self,
        model: Optional["TextToSQLModel"],
        vocab: TokenizerVocab,
        beam_size: int = 5,
        max_steps: int = 35,
        device: Optional["torch.device"] = None
    ):
        self.vocab = vocab
        self.beam_size = beam_size
        self.max_steps = max_steps
        if model is None or is_skip_torch():
            self.device = None
            self.model = None
        else:
            import torch
            self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
            self.model = model.to(self.device)
            self.model.eval()

    def _run_neural_beams(
        self,
        q_tokens: List[str],
        schema_items: List[str],
        values: List[Any],
        active_beam_size: int,
    ) -> List["BeamHypothesis"]:
        """Runs grammar-constrained PyTorch beam search when rule synthesizers yield no candidates."""
        if self.model is None or is_skip_torch():
            return []
        import torch
        import torch.nn.functional as F
        link_scores = compute_schema_linking(q_tokens, schema_items)

        max_w = getattr(self.model.word_embedding, "num_embeddings", None)
        max_ng = getattr(self.model.ngram_embedding, "num_embeddings", None)

        raw_q_ids = self.vocab.encode_tokens(q_tokens)
        if max_w is not None:
            raw_q_ids = [t if (0 <= t < max_w) else self.vocab.unk_id for t in raw_q_ids]
        q_ids = torch.tensor([raw_q_ids], dtype=torch.long, device=self.device)

        raw_q_ngs = self.vocab.encode_char_ngrams(q_tokens, max_ngrams=8)
        if max_ng is not None:
            raw_q_ngs = [[ng if (0 <= ng < max_ng) else self.vocab.unk_id for ng in tok_ngs] for tok_ngs in raw_q_ngs]
        q_char_ngs = torch.tensor([raw_q_ngs], dtype=torch.long, device=self.device)

        s_ids = [self.vocab.word2id.get(s.split(".")[-1].lower(), self.vocab.unk_id) for s in schema_items]
        if max_w is not None:
            s_ids = [t if (0 <= t < max_w) else self.vocab.unk_id for t in s_ids]
        if not s_ids:
            s_ids = [self.vocab.pad_id]
        schema_tokens = torch.tensor([s_ids], dtype=torch.long, device=self.device)

        v_ids = [self.vocab.word2id.get(f"[val_{i}]", self.vocab.unk_id) for i in range(len(values))]
        if max_w is not None:
            v_ids = [t if (0 <= t < max_w) else self.vocab.unk_id for t in v_ids]
        if not v_ids:
            v_ids = [self.vocab.pad_id]
        val_tokens = torch.tensor([v_ids], dtype=torch.long, device=self.device)

        link_tensor = torch.tensor(link_scores, dtype=torch.float32, device=self.device).unsqueeze(0)

        with torch.no_grad():
            memory, schema_mem, val_mem, enc_mask = self.model.encode(
                q_tokens=q_ids,
                q_char_ngrams=q_char_ngs,
                schema_tokens=schema_tokens,
                val_tokens=val_tokens,
                link_scores=link_tensor
            )

        beams: List[BeamHypothesis] = [
            BeamHypothesis(actions=[], parents=[], parent_stack=[int(Rule.ROOT)], score=0.0, is_finished=False)
        ]

        for _ in range(self.max_steps):
            new_candidates: List[BeamHypothesis] = []
            active_hyps: List[BeamHypothesis] = []

            for hyp in beams:
                if hyp.is_finished:
                    new_candidates.append(hyp)
                else:
                    active_hyps.append(hyp)

            if not active_hyps:
                break

            batch_prev_types = []
            batch_prev_tgts = []
            batch_parents = []
            for hyp in active_hyps:
                if len(hyp.actions) == 0:
                    batch_prev_types.append([int(ActionType.APPLY_RULE)])
                    batch_prev_tgts.append([int(Rule.ROOT)])
                    batch_parents.append([int(Rule.ROOT)])
                else:
                    batch_prev_types.append([int(ActionType.APPLY_RULE)] + [a[0] for a in hyp.actions])
                    batch_prev_tgts.append([int(Rule.ROOT)] + [a[1] for a in hyp.actions])
                    batch_parents.append(hyp.parents + [hyp.current_parent()])

            B_act = len(active_hyps)
            prev_types_t = torch.tensor(batch_prev_types, dtype=torch.long, device=self.device)
            prev_tgts_t = torch.tensor(batch_prev_tgts, dtype=torch.long, device=self.device)
            parents_t = torch.tensor(batch_parents, dtype=torch.long, device=self.device)

            mem_exp = memory.expand(B_act, -1, -1)
            smem_exp = schema_mem.expand(B_act, -1, -1)
            vmem_exp = val_mem.expand(B_act, -1, -1)
            emask_exp = enc_mask.expand(B_act, -1)

            with torch.no_grad():
                act_logits_b, rule_logits_b, s_ptr_b, v_ptr_b = self.model.decode(
                    prev_action_types=prev_types_t,
                    prev_action_targets=prev_tgts_t,
                    parent_rule_ids=parents_t,
                    memory=mem_exp,
                    schema_mem=smem_exp,
                    val_mem=vmem_exp,
                    enc_mask=emask_exp
                )

            for idx, hyp in enumerate(active_hyps):
                cur_act_logits = act_logits_b[idx, -1].clone()
                cur_rule_logits = rule_logits_b[idx, -1].clone()
                cur_s_ptr = s_ptr_b[idx, -1].clone()
                cur_v_ptr = v_ptr_b[idx, -1].clone()

                allowed_types, allowed_rules, allowed_schemas, allowed_vals = get_grammar_mask(
                    hyp.actions, schema_items, len(values)
                )

                for at_idx in range(3):
                    if at_idx not in allowed_types:
                        cur_act_logits[at_idx] = -1e9

                if allowed_rules:
                    max_r = min(NUM_RULES, cur_rule_logits.size(0))
                    for r_idx in range(max_r):
                        if r_idx not in allowed_rules:
                            cur_rule_logits[r_idx] = -1e9

                if allowed_schemas:
                    max_s = min(len(schema_items), cur_s_ptr.size(0))
                    for s_idx in range(max_s):
                        if s_idx not in allowed_schemas:
                            cur_s_ptr[s_idx] = -1e9

                if allowed_vals:
                    max_v = min(len(values), cur_v_ptr.size(0))
                    for v_idx in range(max_v):
                        if v_idx not in allowed_vals:
                            cur_v_ptr[v_idx] = -1e9

                log_p_act = F.log_softmax(cur_act_logits, dim=-1)
                log_p_rule = F.log_softmax(cur_rule_logits, dim=-1)
                log_p_schema = F.log_softmax(cur_s_ptr, dim=-1)
                log_p_val = F.log_softmax(cur_v_ptr, dim=-1)

                if cur_act_logits[int(ActionType.APPLY_RULE)] > -1e8:
                    p_act_0 = log_p_act[int(ActionType.APPLY_RULE)].item()
                    valid_rules = [r for r in range(NUM_RULES) if cur_rule_logits[r] > -1e8]
                    if valid_rules:
                        rule_scores = sorted(((log_p_rule[r].item(), r) for r in valid_rules), reverse=True)
                        for r_logp, r_id_int in rule_scores[:active_beam_size]:
                            new_score = hyp.score + p_act_0 + r_logp
                            is_eos = (r_id_int == int(Rule.EOS))
                            new_actions = hyp.actions + [(int(ActionType.APPLY_RULE), r_id_int)]
                            new_parents = hyp.parents + [hyp.current_parent()]
                            new_stack = list(hyp.parent_stack)
                            if not is_eos:
                                new_stack.append(r_id_int)
                            new_candidates.append(BeamHypothesis(new_actions, new_parents, new_stack, new_score, is_eos))

                if cur_act_logits[int(ActionType.PICK_SCHEMA)] > -1e8 and len(schema_items) > 0:
                    p_act_1 = log_p_act[int(ActionType.PICK_SCHEMA)].item()
                    valid_schemas = [s for s in range(len(schema_items)) if cur_s_ptr[s] > -1e8]
                    if valid_schemas:
                        schema_scores = sorted(((log_p_schema[s].item(), s) for s in valid_schemas), reverse=True)
                        for s_logp, s_id_int in schema_scores[:active_beam_size]:
                            new_score = hyp.score + p_act_1 + s_logp
                            new_actions = hyp.actions + [(int(ActionType.PICK_SCHEMA), s_id_int)]
                            new_parents = hyp.parents + [hyp.current_parent()]
                            new_candidates.append(BeamHypothesis(new_actions, new_parents, list(hyp.parent_stack), new_score, False))

                if cur_act_logits[int(ActionType.PICK_VALUE)] > -1e8 and len(values) > 0:
                    p_act_2 = log_p_act[int(ActionType.PICK_VALUE)].item()
                    valid_vals = [v for v in range(len(values)) if cur_v_ptr[v] > -1e8]
                    if valid_vals:
                        val_scores = sorted(((log_p_val[v].item(), v) for v in valid_vals), reverse=True)
                        for v_logp, v_id_int in val_scores[:active_beam_size]:
                            new_score = hyp.score + p_act_2 + v_logp
                            new_actions = hyp.actions + [(int(ActionType.PICK_VALUE), v_id_int)]
                            new_parents = hyp.parents + [hyp.current_parent()]
                            new_candidates.append(BeamHypothesis(new_actions, new_parents, list(hyp.parent_stack), new_score, False))

            if not new_candidates:
                break

            new_candidates.sort(key=lambda h: h.score, reverse=True)
            beams = new_candidates[:active_beam_size]

            if all(h.is_finished for h in beams):
                break
        return beams

    def decode(
        self,
        question: str,
        schema_dict: Dict[str, Any],
        use_execution_guidance: bool = True,
        beam_size: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Translates a natural language question into a SQL query.
        Returns dictionary with predicted SQL, candidate beams, and execution status.
        """
        active_beam_size = beam_size if beam_size is not None else self.beam_size

        delex_q, values = delexicalize(_normalize_quantity_idioms(question))
        q_tokens = tokenize_text(delex_q)
        if not q_tokens:
            q_tokens = ["select"]

        schema_items = schema_dict_to_item_list(schema_dict)
        fks = schema_dict.get("foreign_keys", {})
        candidates = []

        preferred = {
            t.lower() for t in schema_dict.get("tables", {})
            if t.lower() in question.lower() or t.rstrip("s").lower() in question.lower()
        }

        try:
            subquery_sql = generate_subquery(question, schema_dict)
            if subquery_sql:
                candidates.append({"sql": subquery_sql, "score": 20.0})
        except Exception:
            pass

        try:
            anti_sql = generate_anti_join_query(question, schema_dict)
            if anti_sql:
                candidates.append({"sql": anti_sql, "score": 22.0})
        except Exception:
            pass

        try:
            self_join_sql = generate_self_join_query(question, schema_dict)
            if self_join_sql:
                candidates.append({"sql": self_join_sql, "score": 23.0})
        except Exception:
            pass

        try:
            window_sql = generate_window_query(question, schema_dict)
            if window_sql:
                candidates.append({"sql": window_sql, "score": 25.0})
        except Exception:
            pass

        try:
            dual_fk_sql = generate_dual_fk_route_query(question, schema_dict)
            if dual_fk_sql:
                candidates.append({"sql": dual_fk_sql, "score": 24.5})
        except Exception:
            pass

        try:
            comp_sql = generate_computed_query(question, schema_dict)
            if comp_sql:
                candidates.append({"sql": comp_sql, "score": 21.5})
        except Exception:
            pass

        db_matches_for_q = find_matching_db_values(question, schema_dict, db_name=schema_dict.get("db_name"))
        try:
            adv_sql = generate_advanced_sql_query(question, schema_dict, db_matches=db_matches_for_q)
            if adv_sql:
                candidates.append({"sql": adv_sql, "score": 23.5})
        except Exception:
            pass

        is_explicit_dml_ddl = bool(re.match(
            r"^\s*(?:create\s+table|drop\s+table|alter\s+table|truncate\s+table)\b",
            question.strip().lower()
        ))

        if not is_explicit_dml_ddl:
            try:
                exact_meta: Dict[str, Any] = {}
                exact_acts, _, exact_vals, resolved_tbls = synthesize_exact_actions(question, schema_dict, out_meta=exact_meta)
                merged_preferred = preferred | resolved_tbls
                exact_sql = actions_to_sql(
                    exact_acts,
                    schema_items,
                    exact_vals,
                    foreign_keys=fks,
                    preferred_tables=merged_preferred,
                    preferred_fk_cols=exact_meta.get("preferred_fk_cols"),
                )
                if exact_sql.strip():
                    candidates.append({"sql": exact_sql, "score": 10.0, "_is_exact_synth": True})
            except Exception:
                pass

        beams: List[BeamHypothesis] = []
        if (not candidates or not use_execution_guidance) and self.model is not None and not is_skip_torch():
            beams = self._run_neural_beams(q_tokens, schema_items, values, active_beam_size)

        for h in beams:
            acts = list(h.actions)
            if not h.is_finished:
                acts.append((int(ActionType.APPLY_RULE), int(Rule.EOS)))
            try:
                sql_str = actions_to_sql(acts, schema_items, values, foreign_keys=fks, preferred_tables=preferred)
                if sql_str.strip() and not any(c["sql"] == sql_str for c in candidates):
                    candidates.append({"sql": sql_str, "score": h.score})
            except Exception:
                continue

        if not candidates:
            candidates.append({"sql": f"SELECT * FROM {schema_items[0]}", "score": -999.0})

        candidates.sort(key=lambda c: c["score"], reverse=True)

        chosen_cand: Dict[str, Any] = candidates[0]
        best_sql = chosen_cand["sql"]
        best_score = chosen_cand.get("score", 0.0)
        eg_passed = False
        best_rows = 0
        best_missing = _constraint_missing_count(best_sql, question, schema_dict, db_matches_for_q, values)
        best_audit: List[str] = []
        b1_range: List[str] = []
        complex_tags: List[str] = []
        used_qwen_pass = False

        if use_execution_guidance:
            conn = create_sqlite_sandbox(schema_dict)
            try:
                col_stats = compute_col_stats(schema_dict, eg_conn=conn)
                complex_tags = should_force_qwen(question)
                db_id_q = (schema_dict.get("db_name") or "").strip().lower()
                for cand in candidates:
                    cand["_orig_score"] = cand.get("score", 0.0)
                    audit_issues = _audit_brain1_sql(
                        question, cand["sql"], schema_dict, db_matches_for_q, values, conn=conn
                    )
                    audit_issues.extend(has_range_or_metric_mismatch(cand["sql"], question, col_stats))
                    if cand.get("_is_exact_synth") and complex_tags:
                        audit_issues.extend([f"complex_router:{t}" for t in complex_tags])
                    if audit_issues:
                        cand["audit_issues"] = list(dict.fromkeys(audit_issues))
                        if cand.get("_is_exact_synth") or cand.get("score", 0.0) <= 21.5:
                            cand["score"] = 8.5
                candidates.sort(key=lambda c: c["score"], reverse=True)
                best_cand = candidates[0]
                best_sql = best_cand["sql"]
                best_score = best_cand.get("score", 0.0)
                best_missing = _constraint_missing_count(best_sql, question, schema_dict, db_matches_for_q, values)

                for cand in candidates:
                    cand_sql = cand["sql"]
                    passed, _, r_cnt = execute_dry_run_with_rows(conn, cand_sql)
                    if passed:
                        best_cand = cand
                        chosen_cand = cand
                        best_sql = cand_sql
                        best_score = cand.get("score", 0.0)
                        eg_passed = True
                        best_rows = r_cnt
                        best_missing = _constraint_missing_count(cand_sql, question, schema_dict, db_matches_for_q, values)
                        break

                best_audit = best_cand.get("audit_issues", []) if candidates else []
                b1_range = has_range_or_metric_mismatch(best_sql, question, col_stats) if eg_passed else ["exec_fail"]
                b1_cov = brain1_token_coverage(question, best_sql, db_id_q, schema_dict)
                is_inj_attempt = bool(re.search(r";\s*(?:drop|delete|alter|truncate)\b", question, re.I))
                consensus_needed = needs_consensus_mode(
                    best_sql, best_rows if eg_passed else 0, b1_cov, complex_tags, b1_range, best_audit, best_missing,
                    skip_trivial_consensus=bool(_FAST_REGRESSION_SKIP_CONSENSUS),
                )
                should_escalate_qwen = (not is_brain1_only()) and (not eg_passed or consensus_needed or best_score < 10.0)
                if should_escalate_qwen and not is_inj_attempt:
                    b1_cand_arg = None
                    if eg_passed and best_sql.strip().lower().startswith(("select", "with")):
                        b1_cand_arg = {
                            "sql": best_sql,
                            "orig_score": best_cand.get("_orig_score", best_score),
                            "_is_exact_synth": bool(best_cand.get("_is_exact_synth")),
                            "audit_issues": list(dict.fromkeys(list(best_audit) + list(b1_range))),
                            "cov": b1_cov,
                            "force_qwen": bool(complex_tags) and bool(best_cand.get("_is_exact_synth")),
                        }
                    try:
                        qwen_cands = generate_qwen_sql_candidates(
                            question,
                            schema_dict,
                            db_matches=db_matches_for_q,
                            eg_conn=conn,
                            dry_run_fn=execute_dry_run,
                            score_base=12.0,
                            brain1_candidate=b1_cand_arg,
                        )
                        valid_qcands: List[Dict[str, Any]] = []
                        for qc in qwen_cands:
                            qsql = qc["sql"]
                            if ";" in qsql.strip().rstrip(";"):
                                continue
                            if re.match(r"^\s*(?:drop|alter|truncate|create)\b", qsql, re.I) and not is_explicit_dml_ddl:
                                continue
                            candidates.append(qc)
                            valid_qcands.append(qc)

                        if b1_cand_arg is not None and valid_qcands:
                            for qc in valid_qcands:
                                qsql = qc["sql"]
                                q_ok, _, q_rows = execute_dry_run_with_rows(conn, qsql)
                                if q_ok:
                                    chosen_cand = qc
                                    best_sql = qsql
                                    best_score = qc.get("score", 12.0)
                                    eg_passed = True
                                    best_rows = q_rows
                                    best_missing = _constraint_missing_count(qsql, question, schema_dict, db_matches_for_q, values)
                                    used_qwen_pass = True
                                    break
                        else:
                            for qc in valid_qcands:
                                qsql = qc["sql"]
                                q_ok, _, q_rows = execute_dry_run_with_rows(conn, qsql)
                                if q_ok:
                                    q_miss = _constraint_missing_count(qsql, question, schema_dict, db_matches_for_q, values)
                                    q_flaws = qc.get("flaws", [])
                                    q_guard_cnt = q_miss + len(check_construct_guards(question, qsql))
                                    b_guard_cnt = best_missing + len(best_audit)
                                    q_wins = (
                                        not eg_passed
                                        or q_guard_cnt < b_guard_cnt
                                        or (q_guard_cnt == b_guard_cnt and best_score < 10.0)
                                        or (q_guard_cnt == b_guard_cnt and not q_flaws and (q_rows > 0 or best_rows == 0))
                                    )
                                    if q_wins:
                                        chosen_cand = qc
                                        best_sql = qsql
                                        best_score = qc.get("score", 12.0)
                                        eg_passed = True
                                        best_rows = q_rows
                                        best_missing = q_miss
                                        used_qwen_pass = True
                                        if q_guard_cnt == 0 and (q_rows > 0 or best_rows == 0):
                                            break
                    except Exception:
                        pass
            finally:
                conn.close()

        if (
            "left join" in best_sql.lower()
            and "coalesce(" not in best_sql.lower()
            and re.search(r"\b(?:0|zero|empty|none|unreviewed)\b", question.lower())
        ):
            if "sum(" in best_sql.lower():
                best_sql = re.sub(r"\bSUM\(([^()]+)\)", r"COALESCE(SUM(\1), 0)", best_sql, flags=re.I)
            if "avg(" in best_sql.lower():
                best_sql = re.sub(r"\bAVG\(([^()]+)\)", r"COALESCE(AVG(\1), 0)", best_sql, flags=re.I)

        chosen_src = str(chosen_cand.get("source", "brain1"))
        chosen_flaws = list(chosen_cand.get("flaws") or [])
        expects_empty_ok = bool(re.search(r"\b(?:no|none|null|never|without|zero|0|except|neither|nor|same)\b", question or "", re.I))
        if eg_passed and chosen_cand.get("consensus_short_circuit") and not chosen_flaws:
            confidence = "high"
            confidence_reason = "Dual-brain consensus: Brain #1 and Qwen Pass 1 agreed on execution results with 0 AST warnings."
        elif (
            eg_passed
            and not used_qwen_pass
            and best_rows > 0
            and not best_audit
            and not b1_range
            and best_missing == 0
            and not complex_tags
        ):
            confidence = "high"
            confidence_reason = "Clean zero-warning Brain #1 query verified in SQLite sandbox."
        elif (
            eg_passed
            and "_repaired" not in chosen_src
            and not chosen_flaws
            and best_missing == 0
            and (best_rows > 0 or expects_empty_ok)
        ):
            confidence = "medium"
            confidence_reason = "Resolved cleanly by Brain #2 (Qwen-SQL-Writer) on Pass 1 with 0 AST warnings."
        else:
            confidence = "verify"
            confidence_reason = (
                "Pass-2 repair, candidate disagreement, 0 rows, or AST/audit warning detected — review or refine SQL."
            )

        return {
            "predicted_sql": best_sql,
            "candidates": candidates,
            "execution_guided_passed": eg_passed,
            "extracted_values": values,
            "confidence": confidence,
            "confidence_reason": confidence_reason,
        }


__all__ = [
    "BeamHypothesis",
    "BeamSearchDecoder",
    "COMPLEX_NATURAL_PATTERNS",
    "CONSTRUCT_GUARDS",
    "EXTRA_COMPLEX_NATURAL_PATTERNS",
    "EXTRA_CONSTRUCT_GUARDS",
    "brain1_token_coverage",
    "check_construct_guards",
    "create_sqlite_sandbox",
    "detect_best_database",
    "execute_dry_run",
    "execute_dry_run_with_rows",
    "generate_advanced_sql_query",
    "generate_anti_join_query",
    "generate_computed_query",
    "generate_dual_fk_route_query",
    "generate_self_join_query",
    "generate_subquery",
    "generate_window_query",
    "get_grammar_mask",
    "has_range_or_metric_mismatch",
    "is_vacuous_range_predicate",
    "needs_consensus_mode",
    "should_force_qwen",
    "synthesize_exact_actions",
]
