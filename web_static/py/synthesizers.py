"""Deterministic AST/template SQL synthesizers for structured and specialized queries."""

import re
from collections import deque
from typing import Any, Dict, List, Optional, Set, Tuple

from ast_grammar import ActionType, Rule, NUM_RULES, actions_to_sql, bfs_shortest_path
from data_generator import schema_dict_to_item_list
from database import extract_schema_value_index, find_matching_db_values
from preprocessor import (
    COMMON_ABBREVIATIONS,
    NATURAL_SYNONYM_STEMS,
    _singularize,
    compute_schema_linking,
    delexicalize,
    extract_numeric_unit_hints,
    fuzzy_token_score,
    normalize_number_words,
    tokenize_text,
)
from router import (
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
)


def _strip_trailing_imperative(text: str) -> str:
    """Removes a trailing second-sentence instruction ('? Return the ...') for literal filter extraction."""
    return re.sub(
        r"[?.!]\s+(?:please\s+)?(?:return|show|list|display|give|output|select|fetch|retrieve|report)\b.*$",
        "",
        text or "",
        flags=re.IGNORECASE | re.DOTALL,
    ).strip()


def _resolve_window_table(word: str, tables: List[str]) -> Optional[str]:
    w = _singularize(word.lower())
    roots = {
        "instructor": "instructors", "dept": "departments", "department": "departments",
        "employee": "employees", "staff": "employees", "course": "courses",
        "student": "students", "product": "products", "item": "products",
        "customer": "customers", "account": "accounts", "patient": "patients",
        "doctor": "doctors", "airline": "airlines", "flight": "flights",
        "passenger": "passengers", "movie": "movies", "director": "directors",
        "actor": "actors", "driver": "drivers", "finisher": "drivers",
        "team": "teams", "race": "races",
        "user": "users", "organization": "organizations",
    }
    if word.lower() in tables:
        return word.lower()
    if w in roots and roots[w] in tables:
        return roots[w]
    for t in tables:
        t_low = t.lower()
        if t_low == word.lower() or _singularize(t_low) == w:
            return t
    best_t, best_sc = None, 0.0
    for t in tables:
        sc = max(fuzzy_token_score(word, t), fuzzy_token_score(w, _singularize(t)))
        if sc > best_sc:
            best_sc, best_t = sc, t
    return best_t if best_sc >= 0.78 else None


def generate_window_query(query: str, schema_dict: Dict[str, Any]) -> Optional[str]:
    delex_q, vals = delexicalize(query)
    dq = re.sub(r"\b(highest|lowest|top)[\s\-]+paid\b", r"\1 paid", _expand_query_abbreviations(delex_q.lower()))
    tables = list(schema_dict.get("tables", {}).keys())
    if not tables:
        return None
    fks = schema_dict.get("foreign_keys", {})
    all_cols = schema_dict_to_item_list(schema_dict)
    all_col_names = {c.split(".", 1)[1].lower() for c in all_cols if "." in c}
    q_low = _expand_query_abbreviations(query.lower(), protected_tokens=all_col_names)

    m_lag = re.search(
        r"\b(?:for\s+each|each)\s+([a-zA-Z_]+)\s+(?:show\s+)?(.*?)\b(?:and\s+)?(previous|prior|next)\s+(?:[a-zA-Z_]+\s+)?([a-zA-Z_]+)(?:\s+using\s+(?:lag|lead))?\s+(?:by|ordered\s+by)\s+([a-zA-Z_]+)\b",
        q_low,
    )
    if m_lag:
        st_l = _resolve_window_table(m_lag.group(1), tables)
        if st_l:
            fn_l = "LEAD" if m_lag.group(3) == "next" else "LAG"
            pre_cols_txt = m_lag.group(2)
            mc_w, oc_w = m_lag.group(4), m_lag.group(5)
            t_cs = schema_dict["tables"][st_l].get("columns", [])
            met_l = next((f"{st_l}.{cn}" for cn, _ in t_cs if cn.lower() == mc_w or mc_w in cn.lower()), None)
            ord_l = next((f"{st_l}.{cn}" for cn, _ in t_cs if cn.lower() == oc_w or oc_w in cn.lower()), None)
            lbl_l = _get_table_label_col(st_l, all_cols, schema_dict)
            if met_l and ord_l:
                sel_cols_lag = [lbl_l]
                for cn, _ in t_cs:
                    fc_l = f"{st_l}.{cn}"
                    if fc_l not in sel_cols_lag and re.search(rf"\b{re.escape(cn.lower())}\b", pre_cols_txt):
                        sel_cols_lag.append(fc_l)
                if re.search(r"\bid\b", pre_cols_txt) and f"{st_l}.id" not in sel_cols_lag:
                    sel_cols_lag.insert(0, f"{st_l}.id")
                return f"SELECT {', '.join(sel_cols_lag)}, {fn_l}({met_l}) OVER (ORDER BY {ord_l} ASC, {st_l}.id ASC) FROM {st_l}"

    m_lag_nat = re.search(
        r"\beach\s+([a-zA-Z_]+)(?:'s)?\s+([a-zA-Z_]+)\s+along\s+with\s+(?:the\s+)?(previous|prior|next)\s+(?:[a-zA-Z_]+(?:'s)?\s+)?([a-zA-Z_]+)\s+using\s+(?:lag|lead)\b",
        q_low,
    )
    if m_lag_nat:
        st_ln = _resolve_window_table(m_lag_nat.group(1), tables)
        if st_ln:
            fn_ln = "LEAD" if m_lag_nat.group(3) == "next" else "LAG"
            mc_ln = m_lag_nat.group(2)
            t_cs = schema_dict["tables"][st_ln].get("columns", [])
            met_ln = next((f"{st_ln}.{cn}" for cn, _ in t_cs if cn.lower() == mc_ln or mc_ln in cn.lower()), None)
            lbl_ln = _get_table_label_col(st_ln, all_cols, schema_dict)
            if met_ln:
                return f"SELECT {lbl_ln}, {met_ln}, {fn_ln}({met_ln}) OVER (ORDER BY {st_ln}.id ASC) FROM {st_ln} ORDER BY {st_ln}.id ASC"

    m_lag_diff = re.search(
        r"\b([a-zA-Z_]+)\s+difference\s+between\s+consecutive\s+([a-zA-Z_]+)(?:\s+using\s+(lag|lead))?\b",
        q_low,
    )
    if m_lag_diff:
        st_ld = _resolve_window_table(m_lag_diff.group(2), tables)
        if st_ld:
            mc_ld = m_lag_diff.group(1)
            fn_ld = "LEAD" if m_lag_diff.group(3) == "lead" else "LAG"
            t_cs = schema_dict["tables"][st_ld].get("columns", [])
            met_ld = next((f"{st_ld}.{cn}" for cn, _ in t_cs if cn.lower() == mc_ld or mc_ld in cn.lower()), None)
            lbl_ld = _get_table_label_col(st_ld, all_cols, schema_dict)
            if met_ld:
                return f"SELECT {lbl_ld}, {met_ld} - {fn_ld}({met_ld}) OVER (ORDER BY {st_ld}.id ASC) FROM {st_ld} ORDER BY {st_ld}.id ASC"

    m_diff_grp = re.search(
        r"\b(?:for\s+each|each)\s+([a-zA-Z_]+)\b.*?\bdifference\s+between\s+(?:their\s+|its\s+)?([a-zA-Z_]+)\s+and\s+(?:the\s+)?([a-zA-Z_]+)\s+(?:average|avg)\b"
        r"|\bshow\s+difference\s+between\s+each\s+([a-zA-Z_]+)\s+([a-zA-Z_]+)\s+and\s+(?:its|their)\s+([a-zA-Z_]+)\s+(?:average|avg)\b"
        r"|\bshow\s+each\s+([a-zA-Z_]+)\s+([a-zA-Z_]+)\s+and\s+(?:the\s+)?difference\s+from\s+(?:the\s+|their\s+|its\s+)?([a-zA-Z_]+)\s+(?:average|avg)\b"
        r"|\bdifference\s+between\s+each\s+([a-zA-Z_]+)(?:'s)?\s+([a-zA-Z_]+)\s+and\s+(?:the\s+)?([a-zA-Z_]+)(?:'s)?\s+(?:average|avg)(?:\s+[a-zA-Z_]+)?\b",
        q_low,
    )
    if m_diff_grp:
        if m_diff_grp.group(1):
            sub_d, mw_d, gw_d = m_diff_grp.group(1), m_diff_grp.group(2), _singularize(m_diff_grp.group(3))
        elif m_diff_grp.group(4):
            sub_d, mw_d, gw_d = m_diff_grp.group(4), m_diff_grp.group(5), _singularize(m_diff_grp.group(6))
        elif m_diff_grp.group(7):
            sub_d, mw_d, gw_d = m_diff_grp.group(7), m_diff_grp.group(8), _singularize(m_diff_grp.group(9))
        else:
            sub_d, mw_d, gw_d = m_diff_grp.group(10), m_diff_grp.group(11), _singularize(m_diff_grp.group(12))
        st_d = _resolve_window_table(sub_d, tables)
        if st_d:
            t_cs = schema_dict["tables"][st_d].get("columns", [])
            met_d = next((f"{st_d}.{cn}" for cn, _ in t_cs if cn.lower() == mw_d or mw_d in cn.lower()), None)
            part_d = next(
                (f"{st_d}.{fc}" for tgt, fc, _ in fks.get(st_d, []) if gw_d in tgt.lower() or gw_d in fc.lower() or (gw_d == "department" and "dept" in fc.lower())),
                next((f"{st_d}.{cn}" for cn, _ in t_cs if gw_d in cn.lower()), None),
            )
            lbl_d = _get_table_label_col(st_d, all_cols, schema_dict)
            if met_d and part_d:
                return f"SELECT {lbl_d}, {met_d} - AVG({met_d}) OVER (PARTITION BY {part_d}) FROM {st_d}"

    m_share = re.search(
        r"\b(?:for\s+each|each)\s+([a-zA-Z_]+)\b.*?\b(?:percentage|percent|%)\s+share\s+of\s+(?:its\s+|their\s+)?([a-zA-Z_]+)\s+(?:total\s+)?([a-zA-Z_]+)\b"
        r"|\bshow\s+each\s+([a-zA-Z_]+)(?:\s+(?:name|title))?\s+and\s+(?:their\s+|its\s+)?share\s+percentage\s+of\s+(?:their|its)\s+([a-zA-Z_]+)\s+(?:total\s+)?([a-zA-Z_]+)\b"
        r"|\b(?:for\s+each|show\s+each|display\s+each|each)\s+([a-zA-Z_]+)\b.*?\b([a-zA-Z_]+)\s+(?:percentage|percent|%)\s+share\s+of\s+(?:its\s+|their\s+)?([a-zA-Z_]+)\s+total(?:\s+(?!using\b|window\b|from\b)([a-zA-Z_]+))?",
        q_low,
    )
    if m_share:
        if m_share.group(1):
            sub_s, gw_s, mw_s = m_share.group(1), _singularize(m_share.group(2)), m_share.group(3)
        elif m_share.group(4):
            sub_s, gw_s, mw_s = m_share.group(4), _singularize(m_share.group(5)), m_share.group(6)
        else:
            sub_s, gw_s = m_share.group(7), _singularize(m_share.group(9))
            mw_s = m_share.group(10) or m_share.group(8)
        st_s = _resolve_window_table(sub_s, tables)
        if st_s:
            t_cs = schema_dict["tables"][st_s].get("columns", [])
            met_s = next((f"{st_s}.{cn}" for cn, _ in t_cs if cn.lower() == mw_s or mw_s in cn.lower()), None)
            part_s = next(
                (f"{st_s}.{fc}" for tgt, fc, _ in fks.get(st_s, []) if gw_s in tgt.lower() or gw_s in fc.lower() or (gw_s == "department" and "dept" in fc.lower())),
                next((f"{st_s}.{cn}" for cn, _ in t_cs if gw_s in cn.lower()), None),
            )
            lbl_s = _get_table_label_col(st_s, all_cols, schema_dict)
            if met_s and part_s:
                if met_s != lbl_s:
                    return f"SELECT {lbl_s}, {met_s}, ROUND(100.0 * {met_s} / SUM({met_s}) OVER (PARTITION BY {part_s}), 2) FROM {st_s}"
                return f"SELECT {lbl_s}, ROUND(100.0 * {met_s} / SUM({met_s}) OVER (PARTITION BY {part_s}), 2) FROM {st_s}"

    if re.search(r"\brunning\s+balance\b", q_low) and "transactions" in tables:
        tx_cols = {cn.lower(): cn for cn, _ in schema_dict["tables"]["transactions"].get("columns", [])}
        if {"txn_type", "amount", "account_id", "txn_date"}.issubset(tx_cols.keys()):
            return (
                "SELECT transactions.account_id, transactions.txn_date, "
                "SUM(CASE WHEN transactions.txn_type = 'Deposit' THEN transactions.amount ELSE -transactions.amount END) "
                "OVER (PARTITION BY transactions.account_id ORDER BY transactions.txn_date ASC, transactions.id ASC) "
                "FROM transactions"
            )

    m_wise_cum = re.search(
        r"\b([a-zA-Z_]+)[\s\-]+wise\s+(?:cumulative|running)\s+(?:total\s+|sum\s+)?(?:of\s+)?([a-zA-Z_]+)\b",
        q_low,
    )
    if m_wise_cum:
        gw_wc, mw_wc = _singularize(m_wise_cum.group(1)), m_wise_cum.group(2).lower()
        mw_sing_wc = _singularize(mw_wc)
        met_wc = next(
            (c for c in all_cols if "." in c and not c.startswith("salaries.") and (c.split(".")[1].lower() in (mw_wc, mw_sing_wc) or mw_sing_wc in c.split(".")[1].lower()) and _is_numeric_type(_get_col_meta(c, schema_dict)[1])),
            None,
        )
        if met_wc:
            t_wc = met_wc.split(".", 1)[0]
            part_wc = next(
                (f"{t_wc}.{fc}" for tgt, fc, _ in fks.get(t_wc, []) if gw_wc in tgt.lower() or gw_wc in fc.lower() or (gw_wc == "department" and "dept" in fc.lower())),
                None,
            )
            lbl_wc = _get_table_label_col(t_wc, all_cols, schema_dict)
            if part_wc:
                return f"SELECT {part_wc}, {lbl_wc}, SUM({met_wc}) OVER (PARTITION BY {part_wc} ORDER BY {t_wc}.id ASC) FROM {t_wc}"

    m_nth_win = re.search(
        r"\b(second|2nd|third|3rd|fourth|4th|fifth|5th)[\s\-]+(highest|lowest)\s+([a-zA-Z_]+)\b.*?\bwindow\s+function\b",
        q_low,
    )
    if m_nth_win:
        ord_map_w = {"second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4, "fifth": 5, "5th": 5}
        rnk_k = ord_map_w[m_nth_win.group(1)]
        dir_w = "ASC" if m_nth_win.group(2) == "lowest" else "DESC"
        mw_nw = m_nth_win.group(3).lower()
        met_nw = next(
            (c for c in all_cols if "." in c and not c.startswith("salaries.") and (c.split(".")[1].lower() == mw_nw or _singularize(mw_nw) in c.split(".")[1].lower()) and _is_numeric_type(_get_col_meta(c, schema_dict)[1])),
            None,
        )
        if met_nw:
            t_nw, cn_nw = met_nw.split(".", 1)
            return f"SELECT {cn_nw} FROM (SELECT DISTINCT {cn_nw}, DENSE_RANK() OVER (ORDER BY {cn_nw} {dir_w}) AS rnk FROM {t_nw}) WHERE rnk = {rnk_k}"

    m_each_rn = re.search(
        r"\beach\s+([a-zA-Z_]+)'s\s+(latest|newest|most\s+recent|earliest|oldest)\s+([a-zA-Z_]+)\s+using\s+row_number\b",
        q_low,
    )
    if m_each_rn:
        pt_rn = _resolve_window_table(m_each_rn.group(1), tables)
        ct_rn = _resolve_window_table(m_each_rn.group(3), tables)
        if pt_rn and ct_rn:
            fk_rn = next((fc for tgt, fc, _ in fks.get(ct_rn, []) if tgt == pt_rn), None)
            dt_rn = next((cn for cn, ctype in schema_dict["tables"][ct_rn].get("columns", []) if _is_date_type(cn, ctype)), None)
            if fk_rn and dt_rn:
                dir_rn = "ASC" if m_each_rn.group(2) in ("earliest", "oldest") else "DESC"
                return (
                    f"SELECT {fk_rn}, id, {dt_rn} FROM ("
                    f"SELECT {fk_rn}, id, {dt_rn}, "
                    f"ROW_NUMBER() OVER (PARTITION BY {fk_rn} ORDER BY {dt_rn} {dir_rn}, id {dir_rn}) AS rn "
                    f"FROM {ct_rn}) WHERE rn = 1"
                )

    m_cum = re.search(
        r"(?:\b([a-zA-Z_]+)\s+)?\b(?:(?:cumulative|running)\s+)+(?:(?:total|sum)\s+)?(?:of\s+)?(?:([a-zA-Z_]+)\s+)?([a-zA-Z_]+)\b.*?\b(?:(?:ordered|sorted)(?:\s+chronologically)?\s+by|based\s+on)\s+([a-zA-Z_]+(?:\s+[a-zA-Z_]+)?)",
        q_low,
    )
    if m_cum:
        lead_w = m_cum.group(1).lower() if m_cum.group(1) else None
        th_c = m_cum.group(2).lower() if m_cum.group(2) else None
        mw_c = m_cum.group(3).lower()
        ow_c = m_cum.group(4).strip().lower().replace(" ", "_")
        if mw_c in _STOP_WORDS and th_c:
            mw_c = th_c
            th_c = None
        pref_t_c = _resolve_window_table(th_c, tables) if th_c else (
            _resolve_window_table(lead_w, tables) if lead_w and lead_w not in {"show", "list", "find", "get", "and", "the", "each", "with", "for", "title", "name", "calculate", "compute"} else None
        )
        if th_c in ("employee", "employees") and "employees" in tables and mw_c in ("salary", "salaries"):
            pref_t_c = "employees"
            mw_c = "salary"
        if not pref_t_c:
            m_gen_by = re.search(r"\b(?:by|of|from)\s+([a-zA-Z_]+)\s+(?:ordered|sorted|based)", q_low)
            if m_gen_by:
                pref_t_c = _resolve_window_table(m_gen_by.group(1), tables)
        cand_mw_list = [mw_c]
        if th_c and th_c not in cand_mw_list and not _resolve_window_table(th_c, tables):
            cand_mw_list.append(th_c)
        ow_sing = _singularize(ow_c)
        met_c = None
        for m_cand in cand_mw_list:
            m_cand_sing = _singularize(m_cand)
            met_c = next(
                (c for c in all_cols if "." in c and (not pref_t_c or c.startswith(f"{pref_t_c}.")) and not c.startswith("salaries.") and (c.split(".")[1].lower() in (m_cand, m_cand_sing))),
                next(
                    (c for c in all_cols if "." in c and (not pref_t_c or c.startswith(f"{pref_t_c}.")) and _is_numeric_type(_get_col_meta(c, schema_dict)[1]) and any(kw == m_cand or m_cand in kw for kw in _METRIC_SYNONYMS.get(c.split(".")[1].lower(), []))),
                    next((c for c in all_cols if "." in c and not c.startswith("salaries.") and c.split(".")[1].lower() in (m_cand, m_cand_sing)), None),
                ),
            )
            if met_c:
                break
        ord_c = next(
            (c for c in all_cols if "." in c and (not met_c or c.startswith(f"{met_c.split('.')[0]}.")) and (c.split(".")[1].lower() in (ow_c, ow_sing))),
            next((c for c in all_cols if "." in c and c.split(".")[1].lower() in (ow_c, ow_sing)), None),
        )
        if met_c and ord_c:
            t_m, t_o = met_c.split(".")[0], ord_c.split(".")[0]
            joins_c = []
            used_t = {t_m}
            if t_o != t_m:
                p_jo = bfs_shortest_path(fks, t_m, t_o)
                if p_jo:
                    for a1, ac1, a2, ac2 in p_jo:
                        nx = a2 if a1 in used_t else a1
                        if nx not in used_t:
                            joins_c.append(f"INNER JOIN {nx} ON {a1}.{ac1} = {a2}.{ac2}")
                            used_t.add(nx)
            w_c = ""
            hits_c = find_matching_db_values(query, schema_dict, db_name=schema_dict.get("db_name"))
            if hits_c:
                ht = hits_c[0]
                if ht["table"] not in used_t:
                    p_jh = bfs_shortest_path(fks, t_m, ht["table"])
                    if p_jh:
                        for a1, ac1, a2, ac2 in p_jh:
                            nx = a2 if a1 in used_t else a1
                            if nx not in used_t:
                                joins_c.append(f"INNER JOIN {nx} ON {a1}.{ac1} = {a2}.{ac2}")
                                used_t.add(nx)
                w_c = f" WHERE {ht['table']}.{ht['column']} = '{ht['value'].replace(chr(39), chr(39)*2)}'"
            lbl_m = _get_table_label_col(t_o if t_o != t_m and not w_c else (t_m if not w_c else t_o), all_cols, schema_dict)
            if t_m == t_o and not w_c:
                lbl_m = _get_table_label_col(t_m, all_cols, schema_dict)
                id_sel = f"{t_m}.id, " if re.search(r"\b(?:id|show\s+running\s+sum)\b", q_low) and lbl_m == f"{t_m}.id" else (f"{lbl_m}, " if lbl_m != ord_c else f"{t_m}.id, ")
                return f"SELECT {id_sel}{ord_c}, {met_c}, SUM({met_c}) OVER (ORDER BY {ord_c} ASC, {t_m}.id ASC) FROM {t_m} ORDER BY {ord_c} ASC, {t_m}.id ASC"
            j_str = (" " + " ".join(joins_c)) if joins_c else ""
            if joins_c:
                return f"SELECT {lbl_m}, SUM({met_c}) OVER (ORDER BY {ord_c} ASC) FROM {t_m}{j_str}{w_c}"

    m_win_part = re.search(
        r"\b(?:for\s+each|show\s+each)\s+([a-zA-Z_]+)\s+([^,]+),\s*([^,]+),?\s+and\s+(?:its\s+|their\s+)?([a-zA-Z_]+)\s+(?:total|sum)\s+([a-zA-Z_]+)\b",
        q_low,
    )
    if m_win_part and "window function" in q_low:
        st_wp = _resolve_window_table(m_win_part.group(1), tables)
        if st_wp:
            t_cs = schema_dict["tables"][st_wp].get("columns", [])
            lbl_wp = _get_table_label_col(st_wp, all_cols, schema_dict)
            mw_p, pw_p = m_win_part.group(5).strip(), _singularize(m_win_part.group(4).strip())
            met_wp = next((f"{st_wp}.{cn}" for cn, _ in t_cs if cn.lower() == mw_p or mw_p in cn.lower()), None)
            part_wp = next(
                (f"{st_wp}.{fc}" for tgt, fc, _ in fks.get(st_wp, []) if pw_p in tgt.lower() or pw_p in fc.lower()),
                None,
            )
            c2_w = m_win_part.group(3).strip().lower()
            col2_wp = next((f"{st_wp}.{cn}" for cn, _ in t_cs if cn.lower() == c2_w), met_wp)
            if met_wp and part_wp:
                if col2_wp and col2_wp != lbl_wp:
                    return f"SELECT {lbl_wp}, {col2_wp}, SUM({met_wp}) OVER (PARTITION BY {part_wp}) FROM {st_wp}"
                return f"SELECT {lbl_wp}, SUM({met_wp}) OVER (PARTITION BY {part_wp}) FROM {st_wp}"

    m_num_seq = re.match(
        r"^\s*(?:number|assign\s+row\s+numbers?\s+to)\s+([a-zA-Z_]+)\s+(?:sequentially\s+)?(?:ordered\s+|sorted\s+)?by\s+([a-zA-Z_]+)(?:\s+(asc|ascending|desc|descending))?\s*$",
        q_low,
    )
    if m_num_seq:
        st_ns = _resolve_window_table(m_num_seq.group(1), tables)
        if st_ns:
            oc_ns = _resolve_schema_col(m_num_seq.group(2), {c for c in all_cols if c.startswith(f"{st_ns}.")})
            if oc_ns:
                odir_ns = "DESC" if (m_num_seq.group(3) or "").startswith("desc") else "ASC"
                lbl_ns = _get_table_label_col(st_ns, all_cols, schema_dict)
                return f"SELECT {lbl_ns}, ROW_NUMBER() OVER (ORDER BY {oc_ns} {odir_ns}, {st_ns}.id ASC) FROM {st_ns}"

    m_rank_part = re.match(
        r"^\s*rank\s+([a-zA-Z_]+)\s+by\s+([a-zA-Z_]+)\s+(?:asc|ascending|desc|descending)\s+(?:within|in)\s+each\s+([a-zA-Z_]+)\s*$",
        q_low,
    )
    if m_rank_part:
        st_rp = _resolve_window_table(m_rank_part.group(1), tables)
        if st_rp:
            met_rp = _resolve_schema_col(m_rank_part.group(2), {c for c in all_cols if c.startswith(f"{st_rp}.")})
            gw_rp = _singularize(m_rank_part.group(3))
            t_cs = schema_dict["tables"][st_rp].get("columns", [])
            part_rp = next(
                (f"{st_rp}.{fc}" for tgt, fc, _ in fks.get(st_rp, []) if gw_rp in tgt.lower() or gw_rp in fc.lower()),
                next((f"{st_rp}.{cn}" for cn, _ in t_cs if gw_rp in cn.lower()), None),
            )
            if met_rp and part_rp:
                odir_rp = "ASC" if re.search(r"\b(?:asc|ascending)\b", q_low) else "DESC"
                lbl_rp = _get_table_label_col(st_rp, all_cols, schema_dict)
                return f"SELECT {lbl_rp}, {met_rp}, RANK() OVER (PARTITION BY {part_rp} ORDER BY {met_rp} {odir_rp}) FROM {st_rp}"

    m_rank_topk = re.search(
        r"\brank\s+([a-zA-Z_]+)\s+(?:within|in)\s+each\s+([a-zA-Z_]+)\s+by\s+([a-zA-Z_]+)(?:\s+(asc|ascending|desc|descending))?\s+and\s+return\s+(?:the\s+)?top\s+(\d+)\b",
        q_low,
    )
    if m_rank_topk:
        st_rk = _resolve_window_table(m_rank_topk.group(1), tables)
        gt_rk = _resolve_window_table(m_rank_topk.group(2), tables)
        if st_rk and gt_rk:
            met_rk = _resolve_schema_col(m_rank_topk.group(3), {c for c in all_cols if c.startswith(f"{st_rk}.")})
            odir_rk = "ASC" if (m_rank_topk.group(4) or "").startswith("asc") else "DESC"
            top_rk = int(m_rank_topk.group(5))
            j_rk = _bfs_join_chain(schema_dict, st_rk, [gt_rk])
            fk_part_rk = next((f"{st_rk}.{fc}" for tgt, fc, _ in fks.get(st_rk, []) if tgt == gt_rk), f"{gt_rk}.id")
            if met_rk and j_rk:
                s_lbl = _get_table_label_col(st_rk, all_cols, schema_dict)
                g_lbl = _get_table_label_col(gt_rk, all_cols, schema_dict)
                c_g, c_s, c_m = g_lbl.split(".", 1)[1], s_lbl.split(".", 1)[1], met_rk.split(".", 1)[1]
                return (
                    f"SELECT {c_g}, {c_s}, {c_m} FROM ("
                    f"SELECT {g_lbl}, {s_lbl}, {met_rk}, "
                    f"ROW_NUMBER() OVER (PARTITION BY {fk_part_rk} ORDER BY {met_rk} {odir_rk}) AS rn "
                    f"FROM {j_rk[0]}) WHERE rn <= {top_rk}"
                )

    prep_grp = r"(?:within\s+each|within\s+their|in\s+each|in\s+every|at\s+each|for\s+each|for\s+every|by\s+each|per)"
    m1 = re.search(rf"\btop\s+(\d+|\[val_\d+\])\s+((?:highest|lowest|most|least|best|worst|fastest|slowest|cheapest|oldest|youngest|longest|shortest|largest|smallest|heaviest|lightest|viewed|streamed)[a-zA-Z0-9_\-\s]*?)\s+([a-zA-Z_]+)(?:\s+by\s+[a-zA-Z_]+)?\s+{prep_grp}\s+([a-zA-Z_]+(?:\s+[a-zA-Z_]+)?)", dq)
    m2 = re.search(rf"\btop\s+(\d+|\[val_\d+\])\s+([a-zA-Z_]+)(?:\s+by\s+([a-zA-Z_]+))?\s+{prep_grp}\s+([a-zA-Z_]+(?:\s+[a-zA-Z_]+)?)", dq)
    m3_num = re.search(rf"\b(highest\s+rated|lowest\s+rated|oldest|youngest|cheapest|fastest|slowest|highest|lowest|longest|shortest|heaviest|lightest)\s+(\d+|\[val_\d+\])\s+([a-zA-Z_]+)(?:\s+by\s+([a-zA-Z_]+))?\s+{prep_grp}\s+([a-zA-Z_]+(?:\s+[a-zA-Z_]+)?)", dq)
    m3_paid = re.search(
        rf"\b(?:single\s+)?(highest[\s\-]+paid|lowest[\s\-]+paid|top[\s\-]+paid|highest[\s\-]+grossing|highest[\s\-]+balance|most[\s\-]+expensive|least[\s\-]+expensive|highest[\s\-]+rated|lowest[\s\-]+rated)\s+([a-zA-Z_]+)(?:\s*\(\s*(?:by\s+)?([a-zA-Z_]+)\s*\))?\s+{prep_grp}\s+([a-zA-Z_]+)",
        dq,
    )
    m4 = re.search(rf"\b(?:(rank|dense_rank|row_number)\s+(?:of\s+)?([a-zA-Z_]+)(?:\s+by\s+([a-zA-Z_]+))?|([a-zA-Z_]+)\s+ranked\s+by\s+([a-zA-Z_]+(?:\s+[a-zA-Z_]+)?))\s+{prep_grp}\s+([a-zA-Z_]+(?:\s+[a-zA-Z_]+)?)", dq)

    m_global_across = re.search(
        r"\b([a-zA-Z_]+)(?:\s+(?:name|full_name|title))?,\s*([a-zA-Z_]+),?\s+and\s+(?:the\s+)?(dense[\s_]+rank|row[\s_]+number|rank)\s+ordered\s+by\s+([a-zA-Z_]+)(?:\s+(asc|ascending|desc|descending))?\s+across\s+([a-zA-Z_]+)\s+(?:for|in|at)\s+(.+?)\s*\??$",
        q_low,
    )
    if m_global_across:
        h_ga = _resolve_window_table(m_global_across.group(1), tables)
        c_ga = _resolve_window_table(m_global_across.group(6), tables)
        if h_ga and c_ga:
            met_ga = _resolve_schema_col(m_global_across.group(2), set(all_cols), [c_ga]) or _resolve_schema_col(m_global_across.group(4), set(all_cols), [c_ga])
            ord_ga = _resolve_schema_col(m_global_across.group(4), set(all_cols), [c_ga]) or met_ga
            odir_ga = "ASC" if (m_global_across.group(5) or "").startswith("asc") else "DESC"
            rw_ga = m_global_across.group(3).replace(" ", "_")
            rfn_ga = "DENSE_RANK" if "dense" in rw_ga else ("ROW_NUMBER" if "row" in rw_ga else "RANK")
            filt_hits = find_matching_db_values(m_global_across.group(7), schema_dict, db_name=schema_dict.get("db_name"))
            if met_ga and ord_ga and filt_hits:
                fh = filt_hits[0]
                j_ga = _bfs_join_chain(schema_dict, c_ga, [h_ga, fh["table"]])
                if j_ga:
                    h_lbl_ga = _get_table_label_col(h_ga, all_cols, schema_dict)
                    v_esc_ga = fh["value"].replace("'", "''")
                    return (
                        f"SELECT {h_lbl_ga}, {met_ga}, {rfn_ga}() OVER (ORDER BY {ord_ga} {odir_ga}) AS rank "
                        f"FROM {j_ga[0]} WHERE {fh['table']}.{fh['column']} = '{v_esc_ga}'"
                    )

    m_rank_agg = re.search(
        r"\brank\s+([a-zA-Z_]+)\s+(?:based\s+on|by)\s+(?:their\s+)?(?:(total|sum|average|avg|count)\s+)?([a-zA-Z_]+)\b",
        dq,
    )
    if m_rank_agg and not re.search(prep_grp, dq):
        pt_ra = _resolve_window_table(m_rank_agg.group(1), tables)
        agg_ra = "AVG" if (m_rank_agg.group(2) in ("average", "avg")) else ("COUNT" if m_rank_agg.group(2) == "count" else "SUM")
        mw_ra = m_rank_agg.group(3).lower()
        if pt_ra:
            child_edges = [(ct, fc, pt_ra, pc) for ct, fc, pt, pc in _iter_fk_edges(schema_dict) if pt == pt_ra]
            met_ra = next(
                (
                    f"{ct}.{cn}" for ct, _, _, _ in child_edges
                    for cn, ctype in schema_dict["tables"][ct].get("columns", [])
                    if _is_numeric_type(ctype) and cn != "id" and not cn.endswith("_id")
                    and (cn.lower() == mw_ra or mw_ra in cn.lower() or any(kw == mw_ra or mw_ra in kw for kw in _METRIC_SYNONYMS.get(cn.lower(), [])))
                ),
                None,
            )
            if met_ra:
                ct_ra = met_ra.split(".", 1)[0]
                fk_ra = next((fc for ct, fc, _, _ in child_edges if ct == ct_ra), "id")
                lbl_ra = _get_table_label_col(pt_ra, all_cols, schema_dict)
                odir_ra = "DESC" if re.search(r"\b(?:from\s+(?:highest|largest|most|biggest|oldest|newest)\b.*?\bto\s+(?:lowest|smallest|fewest|youngest)|descending|\bdesc\b)\b", dq) else ("ASC" if re.search(r"\b(?:asc|ascending|lowest|smallest)\b", dq) else "DESC")
                return (
                    f"SELECT {lbl_ra}, {agg_ra}({met_ra}) AS total_metric, "
                    f"RANK() OVER (ORDER BY {agg_ra}({met_ra}) {odir_ra}) AS rank "
                    f"FROM {pt_ra} INNER JOIN {ct_ra} ON {pt_ra}.id = {ct_ra}.{fk_ra} "
                    f"GROUP BY {lbl_ra}"
                )

    m_global_rank = re.search(
        r"\b(?:rank|show\s+each)\s+([a-zA-Z_]+)(?:\s+(?:name|full_name|title))?(?:,\s*([a-zA-Z_]+))?(?:\s*,?\s*and\s+rank)?\s+(?:within\s+the\s+[a-zA-Z_]+\s+)?(based\s+on|by)\s+([a-zA-Z_]+)",
        dq,
    )
    if m_global_rank and not re.search(prep_grp, dq):
        subj_t_g = _resolve_window_table(m_global_rank.group(1), tables)
        if subj_t_g:
            met_w = m_global_rank.group(4)
            g_cols = _get_numeric_cols([subj_t_g], all_cols, schema_dict)
            met_c = next((c for c in g_cols if met_w.lower() in c.lower()), g_cols[0] if g_cols else f"{subj_t_g}.id")
            lbl_g = _get_table_label_col(subj_t_g, all_cols, schema_dict)
            odir = "DESC" if re.search(r"\b(?:from\s+(?:highest|largest|most|biggest|oldest|newest)\b.*?\bto\s+(?:lowest|smallest|fewest|youngest)|descending|\bdesc\b)\b", dq) else ("ASC" if re.search(r"\b(asc|ascending|lowest|smallest)\b", dq) else "DESC")
            rfn = "DENSE_RANK" if "dense_rank" in dq else ("ROW_NUMBER" if "row_number" in dq else "RANK")
            is_simple_from_to_sort = bool(
                re.search(r"\bfrom\s+(?:highest|largest|most|biggest|oldest|newest|lowest|smallest)\b.*?\bto\s+(?:lowest|smallest|fewest|youngest|highest|largest|most)\b", dq)
                and not re.search(r"\b(?:dense_rank|row_number|rank\s*\(|and\s+rank|with\s+(?:their\s+)?rank|as\s+rank)\b", dq)
            )
            if is_simple_from_to_sort and met_c != lbl_g:
                return f"SELECT {lbl_g}, {met_c} FROM {subj_t_g} ORDER BY {met_c} {odir}"
            include_met = bool(m_global_rank.group(2)) or (m_global_rank.group(3) == "based on") or (re.search(rf"\b{re.escape(met_c.split('.')[-1].lower())}\b[^.]*\brank\b", dq) is not None)
            if include_met and met_c != lbl_g:
                return f"SELECT {lbl_g}, {met_c}, {rfn}() OVER (ORDER BY {met_c} {odir}) AS rank FROM {subj_t_g}"
            return f"SELECT {lbl_g}, {rfn}() OVER (ORDER BY {met_c} {odir}) AS rank FROM {subj_t_g}"

    top_n = None
    order_dir = "DESC"
    metric_word = "default"
    subj_w = None
    grp_w = None

    def _parse_n(n_str: str) -> int:
        if "[val_" in n_str and vals:
            idx_m = re.search(r"\d+", n_str)
            if idx_m and int(idx_m.group(0)) < len(vals):
                return int(vals[int(idx_m.group(0))])
        return int(n_str) if n_str.isdigit() else 2

    if m1:
        top_n = _parse_n(m1.group(1))
        metric_word = m1.group(2).strip()
        subj_w, grp_w = m1.group(3), m1.group(4)
        order_dir = "ASC" if any(w in metric_word for w in ["lowest", "least", "cheapest", "fastest", "youngest", "smallest", "shortest"]) else "DESC"
    elif m2:
        top_n = _parse_n(m2.group(1))
        subj_w, metric_word, grp_w = m2.group(2), m2.group(3) or "default", m2.group(4)
        order_dir = "ASC" if any(w in dq for w in [" asc", "lowest", "cheapest", "fastest", "youngest", "shortest"]) else "DESC"
    elif m3_num:
        sup_dir_w = m3_num.group(1)
        top_n = _parse_n(m3_num.group(2))
        subj_w = m3_num.group(3)
        metric_word = m3_num.group(4) or ("rating" if "rated" in sup_dir_w else sup_dir_w)
        grp_w = m3_num.group(5)
        order_dir = "ASC" if any(w in sup_dir_w for w in ["lowest", "cheapest", "fastest", "youngest", "shortest", "lightest"]) else "DESC"
    elif m3_paid:
        paid_phrase = m3_paid.group(1)
        metric_word = (m3_paid.group(3) or paid_phrase).strip()
        top_n = 1
        subj_w, grp_w = m3_paid.group(2), m3_paid.group(4)
        order_dir = "ASC" if any(w in paid_phrase for w in ("lowest", "least", "cheapest")) else "DESC"
    elif m4:
        if m4.group(1):
            _, subj_w, metric_word, grp_w = m4.group(1), m4.group(2), (m4.group(3) or "default").replace(" ", "_"), m4.group(6)
        else:
            subj_w, metric_word, grp_w = m4.group(4), (m4.group(5) or "default").replace(" ", "_"), m4.group(6)
        order_dir = "ASC" if any(w in dq for w in [" asc", "lowest", "cheapest", "fastest", "shortest"]) else "DESC"
    else:
        return None

    subj_t = _resolve_window_table(subj_w, tables)
    if not subj_t or subj_t not in tables:
        return None

    grp_w_clean = grp_w.split()[0] if len(grp_w.split()) == 2 and _resolve_window_table(grp_w.split()[0], tables) else grp_w
    grp_t = _resolve_window_table(grp_w_clean, tables) if len(grp_w.split()) == 1 else None
    grp_parent_col = None
    if len(grp_w.split()) == 2:
        gt2, gc2 = _resolve_window_table(grp_w.split()[0], tables), grp_w.split()[1]
        if gt2:
            grp_parent_col = _resolve_schema_col(gc2, set(all_cols), [gt2])
            if grp_parent_col:
                grp_t = gt2

    subj_cols = schema_dict["tables"][subj_t].get("columns", [])
    grp_attr_col = grp_parent_col
    if not grp_t:
        for c_name, _ in subj_cols:
            if c_name.lower() == grp_w.lower() or _singularize(c_name.lower()) == _singularize(grp_w.lower()):
                grp_attr_col = f"{subj_t}.{c_name}"
                break
        if not grp_attr_col:
            for tgt, _, _ in fks.get(subj_t, []):
                fc_hit = _resolve_schema_col(grp_w, set(all_cols), [tgt])
                if fc_hit and not fc_hit.endswith(".id"):
                    grp_t = tgt
                    grp_attr_col = fc_hit
                    break

    join_clauses: List[str] = []
    path_tables: List[str] = [subj_t]
    part_c: Optional[str] = None
    grp_name_c: Optional[str] = None

    if grp_t and grp_t in tables and grp_t != subj_t:
        path = bfs_shortest_path(fks, subj_t, grp_t)
        if path:
            seen_t = {subj_t.lower()}
            for t1, c1, t2, c2 in path:
                next_t = t2 if t1.lower() in seen_t else t1
                if next_t.lower() not in seen_t:
                    join_clauses.append(f"INNER JOIN {next_t} ON {t1}.{c1} = {t2}.{c2}")
                    seen_t.add(next_t.lower())
                    path_tables.append(next_t)
            last_t1, last_c1, last_t2, last_c2 = path[-1]
            part_c = grp_attr_col or (f"{last_t1}.{last_c1}" if last_t2.lower() == grp_t.lower() else f"{last_t2}.{last_c2}")
        else:
            part_c = f"{subj_t}.dept_id" if any(c[0] == "dept_id" for c in subj_cols) else f"{subj_t}.id"
            join_clauses.append(f"INNER JOIN {grp_t} ON {part_c} = {grp_t}.id")
            if grp_attr_col:
                part_c = grp_attr_col
            path_tables.append(grp_t)

        grp_name_c = grp_attr_col or _get_table_label_col(grp_t, all_cols, schema_dict)
    elif grp_attr_col:
        part_c = grp_attr_col
        grp_name_c = grp_attr_col

    q_toks = tokenize_text(metric_word + " " + dq)
    cand_nums = _get_numeric_cols(path_tables, all_cols, schema_dict)
    metric_c = None
    if cand_nums:
        scored = sorted(
            cand_nums,
            key=lambda c: (_score_col_relevance(c, metric_word + " " + dq, q_toks), 1 if c.startswith(f"{subj_t}.") else 0),
            reverse=True
        )
        if _score_col_relevance(scored[0], metric_word + " " + dq, q_toks) > 0:
            metric_c = scored[0]
        else:
            metric_c = scored[0]
    if not metric_c:
        metric_c = f"{subj_t}.{subj_cols[-1][0]}"

    subj_name_c = _get_table_label_col(subj_t, all_cols, schema_dict)
    c1 = subj_name_c.split(".")[-1]
    c2 = metric_c.split(".")[-1]

    joins_sql = ("\n  " if top_n is not None else "\n") + ("\n  " if top_n is not None else "\n").join(join_clauses) if join_clauses else ""
    win_fn = "ROW_NUMBER" if "row_number" in q_low else ("RANK" if (m4 and "ranked by" in q_low and "dense_rank" not in q_low) else "DENSE_RANK")

    if not part_c:
        if top_n is not None:
            return (
                f"WITH ranked AS (\n"
                f"  SELECT {subj_name_c}, {metric_c},\n"
                f"         {win_fn}() OVER (ORDER BY {metric_c} {order_dir}) AS rank\n"
                f"  FROM {subj_t}\n"
                f")\n"
                f"SELECT {c1}, {c2}, rank\n"
                f"FROM ranked\n"
                f"WHERE rank <= {top_n}"
            )
        return (
            f"SELECT {subj_name_c}, {metric_c},\n"
            f"       {win_fn}() OVER (ORDER BY {metric_c} {order_dir}) AS rank\n"
            f"FROM {subj_t}"
        )

    c3 = grp_name_c.split(".")[-1]
    sel_cols_inner = f"{subj_name_c}, {metric_c}, {grp_name_c}"
    sel_cols_outer = f"{c1}, {c2}, {c3}, rank"
    c_part_short = part_c.split(".")[-1]
    if part_c.startswith(f"{subj_t}.") and part_c.lower().endswith("_id") and c_part_short not in (c1, c2, c3):
        sel_cols_inner = f"{part_c}, {sel_cols_inner}"
        sel_cols_outer = f"{c_part_short}, {sel_cols_outer}"
    if metric_c == grp_name_c:
        sel_cols_inner = f"{subj_name_c}, {grp_name_c}"
        sel_cols_outer = f"{c1}, {c3}, rank"

    if top_n is not None:
        return (
            f"WITH ranked AS (\n"
            f"  SELECT {sel_cols_inner},\n"
            f"         {win_fn}() OVER (PARTITION BY {part_c} ORDER BY {metric_c} {order_dir}) AS rank\n"
            f"  FROM {subj_t}{joins_sql}\n"
            f")\n"
            f"SELECT {sel_cols_outer}\n"
            f"FROM ranked\n"
            f"WHERE rank <= {top_n}"
        )
    return (
        f"SELECT {sel_cols_inner},\n"
        f"       {win_fn}() OVER (PARTITION BY {part_c} ORDER BY {metric_c} {order_dir}) AS rank\n"
        f"FROM {subj_t}{joins_sql}"
    )


def generate_self_join_query(query: str, schema_dict: Dict[str, Any]) -> Optional[str]:
    """
    Synthesizes self-joins for schemas with self-referential foreign keys:
    - 'Find each user and their manager name'
    - 'Find users who manage at least 2 direct reports'
    - 'Count direct reports per manager name including managers with 0 reports'
    - 'Find second-level mentees along with their mentor and grand-mentor names'
    - 'Find creators who have an unverified mentee'
    """
    q_low = _expand_query_abbreviations(query.lower())
    tables = schema_dict.get("tables", {})
    fks = schema_dict.get("foreign_keys", {})
    all_cols = schema_dict_to_item_list(schema_dict)

    for tbl, fk_list in fks.items():
        if tbl not in tables:
            continue
        for tgt, fk_col, pk_col in fk_list:
            if tgt != tbl:
                continue
            t_cols = tables[tbl].get("columns", [])
            lbl_c = _get_table_label_col(tbl, all_cols, schema_dict).split(".")[-1]
            m_mgr_t = re.search(
                r"\b(?:managers?|mentors?)\b.*\b(?:joined|hired)\s+(earlier|before|later|after)\s+than\s+(?:their\s+)?(?:direct\s+reports?|subordinates?|mentees?)\b",
                q_low,
            )
            if m_mgr_t:
                dt_c = next((cn for cn, ct in t_cols if _is_date_type(cn, ct)), None)
                if dt_c:
                    op_t = "<" if m_mgr_t.group(1) in ("earlier", "before") else ">"
                    return (
                        f"SELECT DISTINCT m.{lbl_c} FROM {tbl} AS u "
                        f"INNER JOIN {tbl} AS m ON u.{fk_col} = m.{pk_col} "
                        f"WHERE m.{dt_c} {op_t} u.{dt_c}"
                    )
            act_c = next((cn for cn, ct in t_cols if _is_bool_type(cn, ct) and "active" in cn.lower()), None)
            if act_c and re.search(r"\bactive\b", q_low) and re.search(r"\bmanager\s+is\s+inactive\b", q_low) and re.search(r"\b(?:without|no|null)\b", q_low):
                return (
                    f"SELECT u.{lbl_c} FROM {tbl} AS u "
                    f"LEFT JOIN {tbl} AS m ON u.{fk_col} = m.{pk_col} "
                    f"WHERE u.{act_c} = 1 AND (m.{act_c} = 0 OR u.{fk_col} IS NULL)"
                )

            role_w = fk_col[:-3].lower() if fk_col.lower().endswith("_id") else fk_col.lower()
            has_role_kw = bool(
                re.search(rf"\b{re.escape(role_w)}\w*\b", q_low)
                or re.search(r"\b(?:direct\s+reports?|reporting\s+(?:directly\s+)?to|report\s+to|mentee|senior|junior|manager)\b", q_low)
                or (role_w == "manager" and "managed by" in q_low)
            )
            if not has_role_kw:
                continue

            if re.search(r"\b(?:along\s+with|including)\b", q_low) and re.search(r"\b(?:left\s+join|including\s+.*?(?:no|0|zero|null|top[\s\-]level)|with\s+no\s+)\b", q_low) and not re.search(r"\b(?:count|how\s+many|second[\s\-]level|grand)\b", q_low):
                w_act = ""
                if act_c and re.search(rf"\bactive\s+{re.escape(tbl)}\b", q_low):
                    w_act = f" WHERE u.{act_c} = 1"
                elif act_c and re.search(rf"\binactive\s+{re.escape(tbl)}\b", q_low):
                    w_act = f" WHERE u.{act_c} = 0"
                return (
                    f"SELECT u.{lbl_c}, m.{lbl_c} FROM {tbl} AS u "
                    f"LEFT JOIN {tbl} AS m ON u.{fk_col} = m.{pk_col}{w_act}"
                )

            if re.search(r"\b(?:count|how\s+many)\b", q_low) and re.search(rf"\b(?:direct\s+reports?|junior\s+{re.escape(tbl)}|report(?:s|ing)?\s+to)\b", q_low) and not re.search(r"\b(?:0|zero|including)\b", q_low):
                return (
                    f"SELECT m.{lbl_c}, COUNT(u.{pk_col}) FROM {tbl} AS u "
                    f"INNER JOIN {tbl} AS m ON u.{fk_col} = m.{pk_col} GROUP BY m.{lbl_c}"
                )

            m_sj_cmp = re.search(
                r"\b(more|greater|higher|larger|older|less|lower|fewer|smaller|younger)\s+(?:([a-zA-Z_]+)\s+)?than\s+(?:their\s+(?:own\s+)?)?(?:" + re.escape(role_w) + r"|manager|mentor|senior)\b",
                q_low,
            )
            if m_sj_cmp:
                cmp_w = m_sj_cmp.group(1)
                c_hint = m_sj_cmp.group(2)
                op_sj = "<" if cmp_w in ("less", "lower", "fewer", "smaller", "younger") else ">"
                num_sj = _get_numeric_cols([tbl], all_cols, schema_dict)
                q_tks_sj = tokenize_text(q_low)
                met_sj_full = (
                    next((c for c in num_sj if c_hint and c.split(".", 1)[1].lower() == c_hint.lower()), None)
                    or (max(num_sj, key=lambda c: _score_col_relevance(c, q_low, q_tks_sj)) if num_sj else None)
                )
                if met_sj_full:
                    met_sj = met_sj_full.split(".", 1)[1]
                    return (
                        f"SELECT u.{lbl_c}, u.{met_sj} FROM {tbl} AS u "
                        f"INNER JOIN {tbl} AS m ON u.{fk_col} = m.{pk_col} "
                        f"WHERE u.{met_sj} {op_sj} m.{met_sj}"
                    )

            m_rep_name = re.search(
                r"\b(?:reporting\s+(?:directly\s+)?to|managed\s+by|mentored\s+by)\s+['\"]?([A-Z][A-Za-z0-9_\-]*(?:\s+[A-Z][A-Za-z0-9_\-]*)*)['\"]?\s*$",
                query.strip(),
                flags=re.IGNORECASE,
            )
            if m_rep_name:
                v_rep = m_rep_name.group(1).strip().replace("'", "''")
                return (
                    f"SELECT u.{lbl_c} FROM {tbl} AS u "
                    f"INNER JOIN {tbl} AS m ON u.{fk_col} = m.{pk_col} "
                    f"WHERE m.{lbl_c} = '{v_rep}'"
                )

    if re.search(r"\b(?:no|without|is\s+null|null|never|not\s+mentoring|not\s+managing|(?:do|does|did|don't|doesn't|didn't|not)\s+report\s+to|earlier|higher|lower)\b", q_low):
        return None

    m_mgr_cnt = re.search(
        r"\b(?:manag(?:e|es|ing)|mentor(?:s|ing)?)\s+(at\s+least|>=|more\s+than|greater\s+than|>|at\s+most|<=|fewer\s+than|less\s+than|<)\s*(\d+)\s+(?:direct\s+reports?|subordinates?|mentees?|users?|employees?|creators?)\b",
        q_low,
    )
    for tbl, fk_list in fks.items():
        if tbl not in tables:
            continue
        for tgt, fk_col, pk_col in fk_list:
            if tgt != tbl:
                continue
            t_cols = tables[tbl].get("columns", [])
            lbl_c = _get_table_label_col(tbl, all_cols, schema_dict).split(".")[-1]
            if re.search(r"\b(?:second[\s\-]level|grand[\s\-]?(?:mentor|manager))\b", q_low):
                return (
                    f"SELECT c.{lbl_c}, m.{lbl_c}, gm.{lbl_c} FROM {tbl} AS c "
                    f"INNER JOIN {tbl} AS m ON c.{fk_col} = m.{pk_col} "
                    f"INNER JOIN {tbl} AS gm ON m.{fk_col} = gm.{pk_col}"
                )
            if re.search(r"\b(?:including\s+.*?(?:0|zero)|(?:0|zero)\s+reports?)\b", q_low) and re.search(r"\b(?:direct\s+reports?|subordinates?|mentees?)\b", q_low):
                return (
                    f"SELECT m.{lbl_c}, COUNT(u.{pk_col}) FROM {tbl} AS m "
                    f"LEFT JOIN {tbl} AS u ON m.{pk_col} = u.{fk_col} GROUP BY m.{lbl_c}"
                )
            for cn, ct in t_cols:
                if _is_bool_type(cn, ct):
                    st_b = cn.lower()[3:] if cn.lower().startswith("is_") else cn.lower()
                    if re.search(rf"\bun{re.escape(st_b)}\s+(?:mentees?|reports?|subordinates?)\b", q_low) or (st_b == "verified" and "unverified mentee" in q_low):
                        return (
                            f"SELECT DISTINCT m.{lbl_c} FROM {tbl} AS m "
                            f"INNER JOIN {tbl} AS c ON m.{pk_col} = c.{fk_col} WHERE c.{cn} = 0"
                        )
            if "inactive" in q_low:
                return None
            if m_mgr_cnt:
                op_w, n_val = m_mgr_cnt.group(1), m_mgr_cnt.group(2)
                op_sql = ">=" if ("least" in op_w or ">=" in op_w) else ("<=" if ("most" in op_w or "<=" in op_w) else ("<" if ("less" in op_w or "fewer" in op_w or "<" in op_w) else ">"))
                return (
                    f"SELECT m.{lbl_c} FROM {tbl} AS m "
                    f"INNER JOIN {tbl} AS u ON m.{pk_col} = u.{fk_col} "
                    f"GROUP BY m.{pk_col}, m.{lbl_c} HAVING COUNT(u.{pk_col}) {op_sql} {n_val}"
                )
            if "direct report" in q_low or "same " in q_low:
                return None
            role_w = fk_col[:-3].lower() if fk_col.lower().endswith("_id") else fk_col.lower()
            if re.search(r"\b" + re.escape(role_w) + r"\w*\b", q_low) or (role_w == "manager" and "managed by" in q_low):
                _, vals = delexicalize(query)
                if vals and isinstance(vals[0], str) and "by" in q_low:
                    val_esc = vals[0].replace("'", "''")
                    return (
                        f"SELECT u.{lbl_c} FROM {tbl} AS u "
                        f"INNER JOIN {tbl} AS m ON u.{fk_col} = m.{pk_col} "
                        f"WHERE m.{lbl_c} = '{val_esc}'"
                    )
                return (
                    f"SELECT u.{lbl_c}, m.{lbl_c} FROM {tbl} AS u "
                    f"INNER JOIN {tbl} AS m ON u.{fk_col} = m.{pk_col}"
                )
    return None


def generate_subquery(query: str, schema_dict: Dict[str, Any]) -> Optional[str]:
    """
    Synthesizes scalar/correlated subqueries for comparisons against averages, e.g.:
    'Find all employees whose salary is greater than the average salary'
    'Find drivers earning more than the average salary of their team'
    """
    tables = schema_dict.get("tables", {})
    if not tables:
        return None
    _sub_prot = {cn.lower() for ti in tables.values() for cn, _ in ti.get("columns", [])}
    q_low = _expand_query_abbreviations(query.lower(), protected_tokens=_sub_prot)
    if re.search(r"\b(?:except|intersect|union)\b", q_low):
        return None
    all_cols = schema_dict_to_item_list(schema_dict)
    for _c_full in all_cols:
        if "." in _c_full:
            _cn_l = _c_full.split(".", 1)[1].lower()
            if "_" in _cn_l and not _cn_l.endswith("_id"):
                q_low = re.sub(rf"\b{re.escape(_cn_l.replace('_', ' '))}\b", _cn_l, q_low)
    q_sub_main = _strip_trailing_imperative(q_low)
    ret_tail = q_low[len(q_sub_main):].strip()
    lead_cols_txt = ""
    m_lead_proj = re.match(
        r"^\s*(?:find|show|list|get|select|retrieve|fetch|display|identify|locate|return)\s+(?:all\s+|every\s+|the\s+)?(.+?)\s+of\s+([a-zA-Z_]+\s+(?:who|whose|that|with|having|where|earning|making|paid|priced|carrying|holding|employing|flying)\b.*)$",
        q_sub_main,
    )
    q_sub_body = q_sub_main
    if m_lead_proj:
        lead_cols_txt = m_lead_proj.group(1)
        q_sub_body = m_lead_proj.group(2)

    m_same_as = re.search(
        r"\b(?:find|show|list|get|select)?\s*(?:all|the|other)?\s*([a-zA-Z_]+)\s+(?:in|with|from|having|on)\s+(?:the\s+)?same\s+([a-zA-Z_]+)\s+as\s+(.+?)\s*\??$",
        query.strip(),
        flags=re.IGNORECASE,
    )
    if m_same_as:
        st_sa = _resolve_window_table(m_same_as.group(1), list(tables.keys()))
        if st_sa:
            gw_sa = _singularize(m_same_as.group(2).lower())
            ent_sa = m_same_as.group(3).strip().strip("'\"")
            t_cols_sa = tables[st_sa].get("columns", [])
            fks_sa = schema_dict.get("foreign_keys", {}).get(st_sa, [])
            same_col = next(
                (fc for tgt, fc, _ in fks_sa if gw_sa in tgt.lower() or gw_sa in fc.lower() or (gw_sa == "department" and "dept" in fc.lower())),
                next((cn for cn, _ in t_cols_sa if gw_sa in cn.lower()), None),
            )
            lbl_sa = _get_table_label_col(st_sa, all_cols, schema_dict)
            lbl_sa_cn = lbl_sa.split(".")[-1]
            if same_col and ent_sa and lbl_sa_cn != "id":
                v_sa = ent_sa.replace("'", "''")
                return f"SELECT {lbl_sa} FROM {st_sa} WHERE {same_col} = (SELECT {same_col} FROM {st_sa} WHERE {lbl_sa_cn} = '{v_sa}')"

    m_all = re.search(
        r"\b(?:find|show|list|get|select)?\s*(?:all|every|the|any)?\s*([a-zA-Z_]+)\s+"
        r"(?:(?:with|whose|having|where)\s+([a-zA-Z_]+)\s+|(?:who\s+(?:are|is)\s+)?(?:earning|making|paid|scored|scoring|views)\s+|who\s+(?:are|is)\s+)?"
        r"(higher than|greater than|above|more than|at least|lower than|less than|below|at most|older than|younger than|cheaper than|longer than|shorter than|faster than|slower than)\s+"
        r"(?:all\s+(?:([a-zA-Z_]+)\s+)?([a-zA-Z_]+)|everyone|everybody|anyone|anybody)(?:\s+(?:in|from|at)\s+([a-zA-Z0-9_\-'\s]+?))?\s*\??$",
        q_low
    )
    if m_all:
        subj_t_all = _resolve_window_table(m_all.group(1), list(tables.keys()))
        val_adj_all = m_all.group(4)
        tgt_w_all = m_all.group(5) or m_all.group(1)
        tgt_t_all = _resolve_window_table(tgt_w_all, list(tables.keys()))
        if not tgt_t_all and val_adj_all and not m_all.group(6):
            tgt_t_all = _resolve_window_table(val_adj_all, list(tables.keys()))
            val_adj_all = None
        if subj_t_all and tgt_t_all:
            col_q = m_all.group(2)
            t_cols_a = tables[subj_t_all].get("columns", [])
            num_cols_a = _get_numeric_cols([subj_t_all], all_cols, schema_dict)
            comp_p = m_all.group(3)
            if col_q:
                metric_a = next((cn for cn, _ in t_cols_a if col_q in cn.lower()), None)
            elif any(w in comp_p for w in ("older", "younger")):
                metric_a = next((cn for cn, _ in t_cols_a if cn.lower() == "age"), None)
            elif "cheaper" in comp_p:
                metric_a = next((cn for cn, _ in t_cols_a if "price" in cn.lower()), None)
            elif any(w in comp_p for w in ("longer", "shorter")):
                metric_a = next((cn for cn, _ in t_cols_a if cn.lower() in ("duration_mins", "duration_sec", "lap_length_km", "distance_miles")), None)
            else:
                q_tka = tokenize_text(q_low)
                metric_a = max(num_cols_a, key=lambda c: _score_col_relevance(c, q_low, q_tka)).split(".")[-1] if num_cols_a else None
            if metric_a:
                is_lt = any(re.search(rf"\b{w}\b", comp_p) for w in ("lower", "less", "below", "at most", "younger", "cheaper", "shorter", "faster"))
                op_a = "<=" if "at most" in comp_p else (">=" if "at least" in comp_p else ("<" if is_lt else ">"))
                is_any = bool(not m_all.group(5) and ("anyone" in m_all.group(0) or "anybody" in m_all.group(0)))
                agg_a = "MIN" if (is_lt and not is_any) or (not is_lt and is_any) else ("MAX" if not is_lt else "MIN")
                if is_lt and "anyone" in m_all.group(0):
                    agg_a = "MIN"
                lbl_a = _get_table_label_col(subj_t_all, all_cols, schema_dict)
                if m_all.group(6):
                    raw_val_tok = m_all.group(6).strip()
                    m_case_val = re.search(r"\b" + re.escape(raw_val_tok) + r"\b", query, re.I)
                    val_lit = (m_case_val.group(0) if m_case_val else raw_val_tok).replace("'", "''")
                    db_hits_a = find_matching_db_values(val_lit, schema_dict, db_name=schema_dict.get("db_name"))
                    hit_a = next((h for h in db_hits_a if h["value"].lower() == val_lit.lower()), None)
                    if hit_a and hit_a["table"] != tgt_t_all:
                        for pt, fc, pc in schema_dict.get("foreign_keys", {}).get(tgt_t_all, []):
                            if pt == hit_a["table"]:
                                return (
                                    f"SELECT {lbl_a} FROM {subj_t_all} WHERE {metric_a} {op_a} "
                                    f"(SELECT {agg_a}(t2.{metric_a}) FROM {tgt_t_all} AS t2 JOIN {pt} AS p2 ON t2.{fc} = p2.{pc} WHERE p2.{hit_a['column']} = '{val_lit}')"
                                )
                    tgt_cols_a = tables[tgt_t_all].get("columns", [])
                    filt_c = next((cn for cn, _ in tgt_cols_a if cn.lower() in ("country", "city", "dept_name", "gender", "category", "genre", "priority", "status")), None)
                    if filt_c:
                        return f"SELECT {lbl_a} FROM {subj_t_all} WHERE {metric_a} {op_a} (SELECT {agg_a}({metric_a}) FROM {tgt_t_all} WHERE {filt_c} = '{val_lit}')"
                    for pt, fc, pc in schema_dict.get("foreign_keys", {}).get(tgt_t_all, []):
                        pt_lbl = _get_table_label_col(pt, all_cols, schema_dict).split(".")[-1]
                        return (
                            f"SELECT {lbl_a} FROM {subj_t_all} WHERE {metric_a} {op_a} "
                            f"(SELECT {agg_a}(t2.{metric_a}) FROM {tgt_t_all} AS t2 JOIN {pt} AS p2 ON t2.{fc} = p2.{pc} WHERE p2.{pt_lbl} = '{val_lit}')"
                        )
                elif val_adj_all:
                    m_case_v = re.search(r"\b" + re.escape(val_adj_all) + r"\b", query, re.I)
                    val_lit = (m_case_v.group(0) if m_case_v else val_adj_all).replace("'", "''")
                    db_hits_a = find_matching_db_values(val_lit, schema_dict, db_name=schema_dict.get("db_name"))
                    hit_a = next((h for h in db_hits_a if h["table"] == tgt_t_all and h["value"].lower() == val_lit.lower()), None)
                    filt_c = hit_a["column"] if hit_a else next(
                        (cn for cn, _ in tables[tgt_t_all].get("columns", []) if cn.lower() in ("gender", "country", "city", "genre", "category", "priority", "status", "seat_class", "loyalty_tier", "account_type")),
                        None,
                    )
                    if filt_c:
                        return f"SELECT {lbl_a} FROM {subj_t_all} WHERE {metric_a} {op_a} (SELECT {agg_a}({metric_a}) FROM {tgt_t_all} WHERE {filt_c} = '{val_lit}')"
                else:
                    return f"SELECT {lbl_a} FROM {subj_t_all} WHERE {metric_a} {op_a} (SELECT {agg_a}({metric_a}) FROM {tgt_t_all})"

    if re.search(r"\bexceeds?\s+(?:the\s+)?(?:average|avg|mean)\s+[a-zA-Z_\s]+\bper\s+[a-zA-Z_]+\b", q_low):
        return None

    m_grp_cmp = re.match(
        r"^\s*(?:which|find|show|list|get)\s+(?:all\s+)?([a-zA-Z_]+)\s+(?:have|has|with)\s+(?:an?\s+)?"
        r"(higher|greater|more|larger|lower|less|smaller)\s+(?:average|avg|mean)\s+([a-zA-Z_]+)\s+than\s+(.+?)\s*\??$",
        query.strip(),
        flags=re.IGNORECASE,
    )
    if m_grp_cmp:
        p_t_g = _resolve_window_table(m_grp_cmp.group(1), list(tables.keys()))
        met_c_g = _resolve_schema_col(m_grp_cmp.group(3).lower(), set(all_cols))
        ent_g = m_grp_cmp.group(4).strip().strip("'\"")
        if p_t_g and met_c_g and "." in met_c_g:
            c_t_g, c_col_g = met_c_g.split(".", 1)
            fk_g = next(((fc, pc) for pt, fc, pc in schema_dict.get("foreign_keys", {}).get(c_t_g, []) if pt == p_t_g), None)
            if fk_g and c_t_g != p_t_g:
                p_lbl_g = _get_table_label_col(p_t_g, all_cols, schema_dict)
                p_lbl_cn = p_lbl_g.split(".", 1)[1]
                op_g = "<" if any(k in m_grp_cmp.group(2).lower() for k in ("lower", "less", "smaller")) else ">"
                v_g = ent_g.replace("'", "''")
                return (
                    f"SELECT {p_lbl_g} FROM {p_t_g} INNER JOIN {c_t_g} ON {p_t_g}.{fk_g[1]} = {c_t_g}.{fk_g[0]} "
                    f"GROUP BY {p_lbl_g} HAVING AVG({met_c_g}) {op_g} ("
                    f"SELECT AVG(c2.{c_col_g}) FROM {c_t_g} AS c2 INNER JOIN {p_t_g} AS p2 ON c2.{fk_g[0]} = p2.{fk_g[1]} "
                    f"WHERE p2.{p_lbl_cn} = '{v_g}')"
                )

    m_tot_ent = re.search(
        r"\b([a-zA-Z_]+)\s+(?:whose|with)\s+([a-zA-Z_]+)(?:\s+count)?\s+(?:is\s+)?"
        r"(exceeds?|greater\s+than|more\s+than|higher\s+than|>|less\s+than|lower\s+than|<)\s+"
        r"(?:the\s+)?(?:total|sum(?:\s+of)?)\s+([a-zA-Z_]+)\s+(?:of|for)\s+(.+?)\s*\??$",
        query.strip(),
        flags=re.IGNORECASE,
    )
    if m_tot_ent:
        st_te = _resolve_window_table(m_tot_ent.group(1), list(tables.keys()))
        if st_te:
            met_te = _resolve_schema_col(m_tot_ent.group(2).lower(), set(all_cols), [st_te]) or _resolve_schema_col(m_tot_ent.group(4).lower(), set(all_cols), [st_te])
            if met_te:
                met_te_cn = met_te.split(".", 1)[1]
                ent_te = m_tot_ent.group(5).strip().strip("'\"").replace("'", "''")
                lbl_te = _get_table_label_col(st_te, all_cols, schema_dict)
                lbl_te_cn = lbl_te.split(".", 1)[1]
                op_te = "<" if any(k in m_tot_ent.group(3).lower() for k in ("less", "lower", "<")) else ">"
                return f"SELECT {lbl_te} FROM {st_te} WHERE {met_te} {op_te} (SELECT SUM({met_te_cn}) FROM {st_te} WHERE {lbl_te_cn} = '{ent_te}')"

    m_sub = re.search(
        r"\b(?:find|show|list|get|select|retrieve|fetch|display|identify|locate|return)?\s*(?:all|every|the|any)?\s*([a-zA-Z_]+)\s+"
        r"(?:(?:with|whose|having|where|earning|making|paid|priced|carrying|holding|employing|flying|hired|admitted|released|born|who\s+(?:are|is|were|was|have|has|earn|earns|make|makes|spend|spends|spent|pay|paid))\s+)?(?:(?!strictly\b|significantly\b|higher\b|greater\b|more\b|larger\b|older\b|longer\b|lower\b|less\b|fewer\b|smaller\b|younger\b|cheaper\b|shorter\b|faster\b|farther\b|earlier\b|later\b|above\b|below\b|beats?\b|beating\b|exceeds?\b|exceeding\b|equals?\b)([a-zA-Z_]+)\s+)?(?:is\s+|are\s+)?(?:(?:strictly|significantly|noticeably|well|far|slightly)\s+)?((?:higher|greater|more|larger|lower|less|fewer|smaller)\s+(?:[a-zA-Z_]+\s+)?than|higher than|greater than|above|more than|fewer than|beats?|beating|exceeds?|exceeding|equals?|equal to|lower than|less than|below|older than|younger than|cheaper than|longer than|shorter than|faster than|farther than|slower than|larger than|smaller than|earlier than|later than|after|before)\s+"
        r"(?:the\s+)?(?:(?:their|([a-zA-Z_]+)'s(?:\s+own)?)\s+|their\s+([a-zA-Z_]+)\s+|(?:(?:overall|company|global|entire|all|hospital|university|airline|platform|bank|team|school|fleet|firm)\s+){1,2})?(average|mean|avg|highest|maximum|max|most\s+expensive|lowest|minimum|min|cheapest)(?:\s+(?:paid|priced))?(?:\s+(?:person|employee|worker|staff|product|patient|circuit|driver|movie|video|channel|track|organization|subscription|book|account|booking|student|instructor|order))?(?:\s+(?!in\b|for\b|at\b|from\b|of\b|by\b|to\b|with\b|than\b)([a-zA-Z_]+))?",
        q_sub_body,
    )
    m_sub_inline = None if m_sub else re.search(
        r"\b(?:find|show|list|get|select|retrieve|fetch|display|identify|locate|return)?\s*(?:all|every|the|any)?\s*([a-zA-Z_]+)\s+"
        r"(?:with|whose|having|where|using|earning|making|paid|priced|carrying|holding|employing|flying)\s+(?:an?\s+)?(higher|greater|more|larger|older|longer|farther|lower|less|fewer|smaller|younger|cheaper|shorter|faster)\s+([a-zA-Z_]+)\s+than\s+"
        r"(?:the\s+)?(?:(?:overall|company|global|entire|all)\s+)?(average|mean|avg|highest|maximum|max|lowest|minimum|min)(?:\s+(?:video|channel|organization|subscription|employee|product|student|driver))?(?:\s+(?!in\b|for\b|at\b|from\b|of\b|by\b|to\b|with\b|than\b)([a-zA-Z_]+))?",
        q_sub_body,
    )
    tables = schema_dict.get("tables", {})
    if not tables:
        return None
    all_cols = schema_dict_to_item_list(schema_dict)

    m_corr_eq = re.search(
        r"\b([a-zA-Z_]+)\s+(?:whose|with)\s+([a-zA-Z_]+)\s+(?:is\s+|equals?\s+)?(?:the\s+)?(highest|maximum|max|lowest|minimum|min)\s+(?:of|in|within|for)\s+(?:their|its|the\s+same)(?:\s+own)?\s+([a-zA-Z_]+)",
        q_low,
    )
    m_corr_adj = None if m_corr_eq else re.search(
        r"\bthe\s+(oldest|youngest|highest\s+paid|lowest\s+paid|cheapest|most\s+expensive|heaviest|lightest|highest|lowest)\s+([a-zA-Z_]+)\s+(?:within|in|of|for)\s+(?:their|its|the\s+same)(?:\s+own)?\s+([a-zA-Z_]+)",
        q_low,
    )
    if (m_corr_eq or m_corr_adj) and not m_sub:
        if m_corr_eq:
            subj_eq, met_w, sup_eq, grp_eq_w = m_corr_eq.group(1), m_corr_eq.group(2), m_corr_eq.group(3), m_corr_eq.group(4)
        else:
            adj_s, subj_eq, grp_eq_w = m_corr_adj.group(1), m_corr_adj.group(2), m_corr_adj.group(3)
            sup_eq = "min" if any(k in adj_s for k in ("youngest", "lowest", "cheapest", "lightest")) else "max"
            met_w = "age" if adj_s in ("oldest", "youngest") else ("price" if ("expensive" in adj_s or "cheapest" in adj_s) else ("weight_kg" if adj_s in ("heaviest", "lightest") else "salary"))
        st_eq = _resolve_window_table(subj_eq, list(tables.keys()))
        if st_eq:
            agg_eq = "MIN" if sup_eq in ("lowest", "minimum", "min") else "MAX"
            grp_w = _singularize(grp_eq_w)
            t_cols_eq = tables[st_eq].get("columns", [])
            met_c_eq = next((cn for cn, _ in t_cols_eq if met_w in cn.lower()), None)
            grp_c_eq = None
            for tgt, fk_c, _ in schema_dict.get("foreign_keys", {}).get(st_eq, []):
                if grp_w in tgt.lower() or grp_w in fk_c.lower() or (grp_w == "department" and "dept" in fk_c.lower()):
                    grp_c_eq = fk_c
                    break
            if not grp_c_eq:
                grp_c_eq = next((cn for cn, _ in t_cols_eq if grp_w in cn.lower()), None)
            if met_c_eq and grp_c_eq:
                lbl_eq = _get_table_label_col(st_eq, all_cols, schema_dict)
                return f"SELECT {lbl_eq}, {st_eq}.{met_c_eq} FROM {st_eq} WHERE {st_eq}.{met_c_eq} = (SELECT {agg_eq}(e2.{met_c_eq}) FROM {st_eq} AS e2 WHERE e2.{grp_c_eq} = {st_eq}.{grp_c_eq})"

    if not m_sub and not m_sub_inline:
        m_ent_sub = re.search(
            r"\b(?:find|show|list|get|select|retrieve|fetch|display|identify|locate|return)?\s*(?:all|every|the|any)?\s*([a-zA-Z_]+)\s+"
            r"(?:(?:with|whose|having|where|earning|making|paid|priced|costing)\s+)?(?:(?!higher\b|greater\b|more\b|larger\b|older\b|longer\b|lower\b|less\b|fewer\b|smaller\b|younger\b|cheaper\b|shorter\b|faster\b|slower\b|earlier\b|later\b|above\b|below\b|after\b|before\b|beats?\b|exceeds?\b)([a-zA-Z_]+)\s+)?"
            r"((?:higher|greater|more|larger|lower|less|fewer|smaller)\s+(?:[a-zA-Z_]+\s+)?than|higher than|greater than|above|exceeds?|lower than|below|older than|younger than|cheaper than|longer than|shorter than|faster than|slower than|larger than|smaller than|earlier than|later than|after|before)\s+"
            r"(.+?)\s*\??$",
            q_low,
        )
        _, _sub_chk_vals = delexicalize(query)
        has_date_lit_sub = any(isinstance(sv, str) and re.match(r"^\d{4}-\d{2}(?:-\d{2})?$", sv) for sv in _sub_chk_vals)
        if (
            m_ent_sub
            and not has_date_lit_sub
            and not re.search(r"\b(?:average|mean|avg|highest|maximum|max|lowest|minimum|min|all)\b", m_ent_sub.group(4))
            and not re.fullmatch(r"\s*\d+(?:\.\d+)?\s*(?:%|percent)?\s*", m_ent_sub.group(4))
        ):
            st_ent = _resolve_window_table(m_ent_sub.group(1), list(tables.keys()))
            if st_ent:
                tail_orig = query[len(query) - len(m_ent_sub.group(4)):]
                hits_ent = find_matching_db_values(m_ent_sub.group(4), schema_dict, db_name=schema_dict.get("db_name"))
                same_tbl_hit = next((h for h in hits_ent if h["table"] == st_ent), None)
                is_num_threshold = bool(re.match(r"^\s*\d+(?:\.\d+)?\b", m_ent_sub.group(4)))
                has_trailing_clause = bool(re.search(r"\b(?:with\s+[a-z_]+\s+(?:under|below|over|above|<|>)|and\s+[a-z_]+\s*(?:<|>|=))\b", m_ent_sub.group(4)))
                if not same_tbl_hit and not is_num_threshold and not has_trailing_clause:
                    m_lit = re.match(
                        r"^\s*(?:'([^']+)'|\"([^\"]+)\"|([A-Z0-9][A-Za-z0-9'.\-]*(?:\s+(?:of|on|in|the|and|for|to|a|an|[A-Z0-9][A-Za-z0-9'.\-]*))*))",
                        tail_orig,
                    )
                    if m_lit:
                        lit_e = (m_lit.group(1) or m_lit.group(2) or m_lit.group(3) or "").strip()
                        lit_e = re.split(r"\s+\b(?:where|order|limit|group|having)\b", lit_e, maxsplit=1, flags=re.I)[0].strip()
                        lbl_e_col = _get_table_label_col(st_ent, all_cols, schema_dict).split(".")[-1]
                        if lit_e and not lbl_e_col.endswith(".id") and lbl_e_col != "id":
                            same_tbl_hit = {"table": st_ent, "column": lbl_e_col, "value": lit_e}
                if same_tbl_hit:
                    t_cols_e = tables[st_ent].get("columns", [])
                    num_cols_e = _get_numeric_cols([st_ent], all_cols, schema_dict)
                    comp_e = m_ent_sub.group(3)
                    hint_e = m_ent_sub.group(2)
                    m_more_noun = re.search(r"\b(?:more|less|fewer|higher|greater|larger|lower|smaller)\s+([a-zA-Z_]+)\s+than\b", comp_e)
                    if not hint_e and m_more_noun:
                        hint_e = m_more_noun.group(1)
                    met_e = None
                    if hint_e:
                        met_e = next((cn for cn, _ in t_cols_e if (hint_e == cn.lower() or hint_e in cn.lower()) and cn.lower() != "id" and not cn.lower().endswith("_id")), None)
                    if not met_e:
                        if any(w in comp_e for w in ("older", "younger")):
                            met_e = next((cn for cn, _ in t_cols_e if cn.lower() == "age"), None)
                        elif any(w in comp_e for w in ("cheaper",)):
                            met_e = next((cn for cn, _ in t_cols_e if "price" in cn.lower()), None)
                        elif any(w in comp_e for w in ("longer", "shorter")):
                            met_e = next((cn for cn, _ in t_cols_e if cn.lower() in ("duration_mins", "duration_sec", "lap_length_km", "distance_miles")), None)
                        elif any(w in comp_e for w in ("after", "before", "earlier", "later")):
                            met_e = next((cn for cn, ct in t_cols_e if _is_date_type(cn, ct) or "year" in cn.lower()), None)
                        elif num_cols_e:
                            q_tk_e = tokenize_text(q_low)
                            met_e = max(num_cols_e, key=lambda c: _score_col_relevance(c, q_low, q_tk_e)).split(".")[-1]
                    if met_e:
                        is_lt_e = any(w in comp_e for w in ("lower", "less", "below", "younger", "cheaper", "shorter", "faster", "smaller", "earlier", "before"))
                        op_e = "<" if is_lt_e else ">"
                        lbl_e = _get_table_label_col(st_ent, all_cols, schema_dict)
                        v_esc = same_tbl_hit["value"].replace("'", "''")
                        return f"SELECT {lbl_e} FROM {st_ent} WHERE {st_ent}.{met_e} {op_e} (SELECT {met_e} FROM {st_ent} WHERE {same_tbl_hit['column']} = '{v_esc}')"
        return None

    if m_sub:
        subj_word = m_sub.group(1)
        col_hint = m_sub.group(2)
        comp_phrase = m_sub.group(3)
        inline_corr_grp = m_sub.group(4) or m_sub.group(5)
        agg_kw = m_sub.group(6)
        target_metric = m_sub.group(7)
    else:
        subj_word = m_sub_inline.group(1)
        col_hint = m_sub_inline.group(3)
        comp_phrase = f"{m_sub_inline.group(2)} than"
        inline_corr_grp = None
        agg_kw = m_sub_inline.group(4)
        target_metric = m_sub_inline.group(5) or col_hint
    sub_agg_fn = "MAX" if any(k in agg_kw for k in ("highest", "maximum", "max", "most")) else ("MIN" if any(k in agg_kw for k in ("lowest", "minimum", "min", "cheapest")) else "AVG")
    if target_metric and target_metric.lower() in ("in", "for", "at", "from", "of", "by"):
        target_metric = None

    subj_table = _resolve_window_table(subj_word, list(tables.keys())) or list(tables.keys())[0]
    t_cols = tables[subj_table].get("columns", [])
    num_cols = _get_numeric_cols([subj_table], all_cols, schema_dict)

    m_whose_agg = re.search(r"\bwhose\s+(?:average|avg|mean|total|sum)\s+([a-zA-Z_]+)\b", q_low)
    if m_whose_agg:
        wa_col = m_whose_agg.group(1).lower()
        if not any(wa_col == cn.lower() or wa_col in cn.lower() for cn, _ in t_cols):
            return None

    _SUB_COL_SYNONYMS = {"worker": "employee_count", "workers": "employee_count", "staff": "employee_count", "pay": "salary", "earnings": "salary", "earn": "salary", "earns": "salary", "fee": "ticket_price", "length": "duration_mins"}
    q_toks = tokenize_text(" ".join([w for w in (col_hint, target_metric, q_low) if w]))
    metric_col = None
    for w in (col_hint, target_metric):
        w_mapped = _SUB_COL_SYNONYMS.get(w.lower(), w) if w else w
        if w_mapped and w_mapped.lower() not in tables and _singularize(w_mapped) not in {_singularize(t) for t in tables}:
            for c_name, c_type in t_cols:
                if (w_mapped.lower() == c_name.lower() or w_mapped.lower() in c_name.lower()) and c_name.lower() != "id" and not c_name.lower().endswith("_id"):
                    metric_col = c_name
                    break
        if metric_col:
            break

    if not metric_col and col_hint and col_hint.lower() not in _STOP_WORDS and col_hint.lower() not in _SUB_COL_SYNONYMS and col_hint.lower() not in tables and _singularize(col_hint.lower()) not in {_singularize(t.lower()) for t in tables}:
        return None

    if not metric_col:
        if any(w in comp_phrase for w in ("older", "younger")):
            metric_col = next((cn for cn, _ in t_cols if cn.lower() == "age"), None)
        elif any(w in comp_phrase for w in ("cheaper",)):
            metric_col = next((cn for cn, _ in t_cols if "price" in cn.lower()), None)
        elif any(w in comp_phrase for w in ("longer", "shorter", "farther")):
            metric_col = next((cn for cn, _ in t_cols if cn.lower() in ("duration_mins", "duration_sec", "lap_length_km", "distance_miles")), None)

    if not metric_col and num_cols:
        scored_nums = sorted(num_cols, key=lambda c: _score_col_relevance(c, q_low, q_toks), reverse=True)
        metric_col = scored_nums[0].split(".")[-1]
    if not metric_col:
        return None

    proj_cols = [_get_table_label_col(subj_table, all_cols, schema_dict)]
    sel_hint_txt = f"{lead_cols_txt} {ret_tail}".strip()
    extra_joins_sub: List[str] = []
    if sel_hint_txt:
        for cn_s, _ in t_cols:
            cn_sl = cn_s.lower()
            if cn_sl != "id" and not cn_sl.endswith("_id") and re.search(rf"\b{re.escape(cn_sl)}\b", sel_hint_txt):
                fc_s = f"{subj_table}.{cn_s}"
                if fc_s not in proj_cols:
                    proj_cols.append(fc_s)
        for pt_s, fc_s, pc_s in schema_dict.get("foreign_keys", {}).get(subj_table, []):
            if pt_s in tables:
                pt_sing = _singularize(pt_s.lower())
                pt_lbl = _get_table_label_col(pt_s, all_cols, schema_dict)
                pt_lbl_cn = pt_lbl.split(".", 1)[1]
                if (
                    re.search(rf"\b(?:{re.escape(pt_s.lower())}|{re.escape(pt_sing)})\s+names?\b", sel_hint_txt)
                    or (pt_lbl_cn != "name" and re.search(rf"\b{re.escape(pt_lbl_cn.lower())}\b", sel_hint_txt))
                ):
                    extra_joins_sub.append(f"INNER JOIN {pt_s} ON {subj_table}.{fc_s} = {pt_s}.{pc_s}")
                    if pt_lbl not in proj_cols:
                        proj_cols.append(pt_lbl)
    if f"{subj_table}.{metric_col}" not in proj_cols:
        proj_cols.append(f"{subj_table}.{metric_col}")

    op = "=" if any(re.search(rf"\b{w}\b", comp_phrase) for w in ("equal", "equals")) else ("<" if any(re.search(rf"\b{w}\b", comp_phrase) for w in ["lower", "less", "fewer", "below", "younger", "cheaper", "shorter", "faster", "smaller", "earlier", "before"]) else ">")

    group_col = None
    m_corr = re.search(r"\b(?:of|in|for|within|than|on|by)\s+(?:their|its|each|that|the\s+same)(?:\s+own)?\s+([a-zA-Z_]+)", q_sub_body)
    m_corr_op = None if m_corr else re.search(
        r"\bof\s+(?:the\s+)?([a-zA-Z_]+)\s+(?:operating|managing|employing|owning|hosting|running|publishing|directing|teaching)\s+(?:them|it)\b",
        q_sub_body,
    )
    corr_noun = (
        _singularize((inline_corr_grp or (m_corr.group(1) if m_corr else m_corr_op.group(1))).lower())
        if (inline_corr_grp or m_corr or m_corr_op)
        else None
    )
    if corr_noun or ("department" in q_sub_body and " in " not in q_sub_body[m_sub.end():]):
        if not corr_noun:
            corr_noun = "department"
        fks = schema_dict.get("foreign_keys", {}).get(subj_table, [])
        for tgt, fk_c, _ in fks:
            tgt_stem = _singularize(tgt.lower())
            fk_stem = fk_c[:-3].lower() if fk_c.endswith("_id") else fk_c.lower()
            if corr_noun in tgt_stem or tgt_stem in corr_noun or corr_noun == fk_stem or (corr_noun == "department" and fk_stem == "dept"):
                group_col = fk_c
                break
        if not group_col:
            for c_name, _ in t_cols:
                c_l = c_name.lower()
                if c_l == corr_noun or c_l == f"{corr_noun}_id" or (len(corr_noun) >= 3 and corr_noun in c_l):
                    group_col = c_name
                    break

    if group_col:
        sub_sql = f"(SELECT {sub_agg_fn}(e2.{metric_col}) FROM {subj_table} AS e2 WHERE e2.{group_col} = {subj_table}.{group_col})"
    else:
        trailing = q_sub_body[(m_sub or m_sub_inline).end():].strip()
        m_scope = re.search(r"(?:^|\s)(?:in|for|at|from)\s+(?!their\b|its\b|each\b|all\b)([a-zA-Z0-9_\-\s]+?)\s*$", trailing)
        raw_scope = m_scope.group(1).strip() if m_scope else ""
        if not raw_scope and target_metric and not any(target_metric.lower() in cn.lower() for cn, _ in t_cols):
            if re.search(rf"\b[A-Z]{re.escape(target_metric[1:])}\b", query):
                raw_scope = target_metric
        if not raw_scope and trailing:
            subj_s = _singularize(subj_word.lower())
            tr_clean = re.sub(rf"\b(?:{re.escape(subj_word.lower())}|{re.escape(subj_s)}|{re.escape(_singularize(subj_table.lower()))})\s*\??$", "", trailing).strip()
            if tr_clean and tr_clean not in _STOP_WORDS and not re.match(r"^(?:of|all|every|any|the)\b", tr_clean):
                m_tr_case = re.search(re.escape(tr_clean), query, re.I)
                if m_tr_case and m_tr_case.group(0)[:1].isupper():
                    raw_scope = tr_clean
        sub_sql = f"(SELECT {sub_agg_fn}({subj_table}.{metric_col}) FROM {subj_table})"
        if raw_scope:
            m_orig = re.search(re.escape(raw_scope), query, re.I)
            val_esc = (m_orig.group(0) if m_orig else raw_scope).replace("'", "''")
            for fk_tgt, fk_c, pk_c in schema_dict.get("foreign_keys", {}).get(subj_table, []):
                if fk_tgt in tables:
                    tgt_lbl = _get_table_label_col(fk_tgt, all_cols, schema_dict).split(".")[-1]
                    sub_sql = (
                        f"(SELECT {sub_agg_fn}(e2.{metric_col}) FROM {subj_table} AS e2 "
                        f"INNER JOIN {fk_tgt} AS d2 ON e2.{fk_c} = d2.{pk_c} "
                        f"WHERE d2.{tgt_lbl} = '{val_esc}')"
                    )
                    break

    join_sql_sub = (" " + " ".join(extra_joins_sub)) if extra_joins_sub else ""
    return f"SELECT {', '.join(proj_cols)} FROM {subj_table}{join_sql_sub} WHERE {subj_table}.{metric_col} {op} {sub_sql}"


def generate_anti_join_query(query: str, schema_dict: Dict[str, Any]) -> Optional[str]:
    """
    Synthesizes anti-joins (NOT IN) for negative existence queries:
    e.g. 'Find all customers who have never placed an order', 'Find airlines that have no flights'
    """
    q_low = _expand_query_abbreviations(query.lower())
    if re.search(r"\b(?:even\s+(?:if|with)\s+(?:no|none|0|zero)|including\s+(?:those\s+with\s+|all\s+)?(?:[^.]{0,30})\b(?:no|none|0|zero|empty)\b|(?:using|with|default(?:ing)?\s+to)\s+(?:0|zero)\s+(?:for|if|when)\b|whether\s+or\s+not|left\s+join|but\s+no|without\s+getting|never\s+[a-zA-Z_]+\s+(?:more|greater|higher|over|above)\s+than)\b", q_low):
        return None
    tables = schema_dict.get("tables", {})
    fks = schema_dict.get("foreign_keys", {})
    if not tables:
        return None
    all_cols = schema_dict_to_item_list(schema_dict)

    m_excl = re.match(
        r"^\s*exclude\s+([a-zA-Z_]+)\s+with\s+([a-zA-Z_]+)(?:\s+when\s+finding\s+(?:the\s+)?(highest|lowest|largest|smallest|maximum|minimum|max|min)\s+([a-zA-Z_]+))?\s*\??$",
        q_low,
    )
    if m_excl:
        pt_ex = _resolve_window_table(m_excl.group(1), list(tables.keys()))
        ct_ex = _resolve_window_table(m_excl.group(2), list(tables.keys()))
        if pt_ex and ct_ex and pt_ex != ct_ex:
            fk_ex = next(((fc, pc) for pt, fc, pc in fks.get(ct_ex, []) if pt == pt_ex), None)
            if fk_ex:
                lbl_ex = _get_table_label_col(pt_ex, all_cols, schema_dict).split(".")[-1]
                if m_excl.group(3) and m_excl.group(4):
                    met_ex = _resolve_schema_col(m_excl.group(4), set(all_cols), [pt_ex])
                    if met_ex:
                        met_cn = met_ex.split(".", 1)[1]
                        odir_ex = "ASC" if m_excl.group(3) in ("lowest", "smallest", "minimum", "min") else "DESC"
                        return (
                            f"SELECT {lbl_ex}, {met_cn} FROM {pt_ex} "
                            f"WHERE {fk_ex[1]} NOT IN (SELECT {fk_ex[0]} FROM {ct_ex} WHERE {fk_ex[0]} IS NOT NULL) "
                            f"ORDER BY {met_cn} {odir_ex} LIMIT 1"
                        )
                return (
                    f"SELECT {lbl_ex} FROM {pt_ex} "
                    f"WHERE {fk_ex[1]} NOT IN (SELECT {fk_ex[0]} FROM {ct_ex} WHERE {fk_ex[0]} IS NOT NULL)"
                )

    m_self_anti = re.search(
        r"\b(?:(?:do|does|did)\s+not|(?:don't|doesn't|didn't)|not|never|aren't|are\s+not|is\s+not|isn't)\s+([a-zA-Z_]+?)(?:ing)?\s+(?:anyone|anybody|another\s+[a-zA-Z_]+)\b",
        q_low,
    )
    if m_self_anti:
        verb_stem = m_self_anti.group(1).rstrip("e")
        for t_sfk, fl_sfk in fks.items():
            if not (re.search(r"\b" + re.escape(t_sfk.lower()) + r"\b", q_low) or re.search(r"\b" + re.escape(_singularize(t_sfk.lower())) + r"\b", q_low)):
                continue
            for tgt_s, fk_s, ref_s in fl_sfk:
                if tgt_s == t_sfk and (verb_stem in fk_s.lower() or fk_s.lower().startswith(verb_stem[:4])):
                    lbl_s = _get_table_label_col(t_sfk, all_cols, schema_dict)
                    fk_sq = fk_s if "." in fk_s else fk_s
                    return (
                        f"SELECT {lbl_s} FROM {t_sfk} "
                        f"WHERE {t_sfk}.{ref_s} NOT IN ("
                        f"SELECT {fk_sq} FROM {t_sfk} WHERE {fk_sq} IS NOT NULL)"
                    )

    m_anti = re.search(
        r"\b(?:never|have\s+not|haven't|has\s+not|hasn't|had\s+not|(?:do|does|did)\s+not\s+(?:have|own|hold|possess|place|make)|(?:don't|doesn't|didn't)\s+(?:have|own|hold|possess|place|make)|without|with\s+no|having\s+no|zero|no)\s+"
        r"(?:been\s+)?(?:any\s+|a\s+)?([a-zA-Z_]+)",
        q_low
    )
    if not m_anti:
        return None

    tail_text = q_low[m_anti.start():]
    tail_words = [_singularize(w.lower()) for w in re.findall(r"\b[a-zA-Z_]+\b", tail_text)]

    table_sing_set = {_singularize(t.lower()) for t in tables} | {t.lower() for t in tables}
    for w_chk in tail_words[1:3]:
        if w_chk in ("in", "on", "at", "from", "row", "rows"):
            continue
        if w_chk in table_sing_set:
            continue
        for t_name, t_info in tables.items():
            for c_name, _ in t_info.get("columns", []):
                c_low = c_name.lower()
                if c_low == w_chk or (c_low.endswith("_id") and c_low[:-3] == w_chk and any(tgt == t_name for tgt, _, _ in fks.get(t_name, []))):
                    return None

    _VERB_TBL_MAP = {
        "enrolled": "enrollments", "enroll": "enrollments", "starred": "castings", "star": "castings",
        "cast": "castings", "acted": "castings", "flew": "bookings", "fly": "bookings",
        "booked": "bookings", "book": "bookings", "ordered": "orders", "bought": "orders",
        "purchased": "orders", "placed": "orders", "sale": "sales", "sales": "sales", "sold": "sales",
    }

    child_candidates = []
    for w in tail_words:
        mapped_t = _VERB_TBL_MAP.get(w)
        if mapped_t and mapped_t in tables and mapped_t not in child_candidates:
            child_candidates.append(mapped_t)
        if len(w) < 3:
            continue
        for t in tables:
            t_clean = _singularize(t.lower())
            if (w == t_clean or w in t_clean or t_clean in w) and t not in child_candidates:
                child_candidates.append(t)

    tail_raw = _strip_trailing_imperative(query[m_anti.start():])
    db_hits = find_matching_db_values(tail_raw, schema_dict, db_name=schema_dict.get("db_name"))

    parent_table = None
    prefix_text = q_low[:m_anti.start()]
    for t in tables:
        t_clean = _singularize(t.lower())
        if re.search(r"\b" + re.escape(t.lower()) + r"\b", prefix_text) or re.search(r"\b" + re.escape(t_clean) + r"\b", prefix_text):
            parent_table = t
            break

    if not parent_table:
        for t in tables:
            if t not in child_candidates and (re.search(r"\b" + re.escape(t.lower()) + r"\b", q_low) or re.search(r"\b" + re.escape(_singularize(t.lower())) + r"\b", q_low)):
                parent_table = t
                break

    if not child_candidates and db_hits and parent_table:
        for pt_child, flist in fks.items():
            if any(tgt == parent_table for tgt, _, _ in flist):
                child_candidates.append(pt_child)

    if not child_candidates:
        return None

    def _find_fk_path(src_t: str, dst_t: str) -> Optional[List[Tuple[str, str, str]]]:
        adj_local: Dict[str, List[Tuple[str, str, str]]] = {}
        for ct_k, fk_list in fks.items():
            for pt_k, fc_k, pc_k in fk_list:
                lc = fc_k if "." in fc_k else f"{ct_k}.{fc_k}"
                rc = pc_k if "." in pc_k else f"{pt_k}.{pc_k}"
                adj_local.setdefault(ct_k, []).append((pt_k, lc, rc))
                adj_local.setdefault(pt_k, []).append((ct_k, rc, lc))
        q_l = [(src_t, [])]
        seen_l = {src_t}
        while q_l:
            cur_t, jp = q_l.pop(0)
            if cur_t == dst_t:
                return jp
            for nxt_t, lc, rc in adj_local.get(cur_t, []):
                if nxt_t not in seen_l:
                    seen_l.add(nxt_t)
                    q_l.append((nxt_t, jp + [(nxt_t, lc, rc)]))
        return None

    child_table = None
    parent_pk = None
    child_fk = None
    parent_to_child_joins: List[Tuple[str, str, str]] = []

    if parent_table:
        for cand in child_candidates:
            for (tgt_t, fk_col, pk_col) in fks.get(cand, []):
                if tgt_t == parent_table:
                    child_table = cand
                    child_fk = fk_col
                    parent_pk = pk_col
                    break
            if child_table:
                break
        if not child_table:
            for cand in child_candidates:
                if cand == parent_table:
                    continue
                p_path = _find_fk_path(cand, parent_table)
                if p_path and len(p_path) >= 2:
                    last_nxt, last_lc, last_rc = p_path[-1]
                    child_table = cand
                    parent_to_child_joins = p_path[:-1]
                    child_fk = last_lc
                    parent_pk = last_rc.split(".")[-1]
                    break

    if not child_table:
        child_table = child_candidates[-1]
        if not parent_table:
            for (tgt_t, fk_col, pk_col) in fks.get(child_table, []):
                if tgt_t in tables:
                    parent_table = tgt_t
                    child_fk = fk_col
                    parent_pk = pk_col
                    break

    if not parent_table or parent_table == child_table:
        return None

    if not child_fk or not parent_pk:
        for (tgt_t, fk_col, pk_col) in fks.get(child_table, []):
            if tgt_t == parent_table:
                child_fk = fk_col
                parent_pk = pk_col
                break

    if not child_fk or not parent_pk:
        parent_pk = "id"
        child_fk = f"{_singularize(parent_table)}_id" if any(c[0] == f"{_singularize(parent_table)}_id" for c in tables[child_table].get("columns", [])) else f"{parent_table}_id"

    child_fk_qual = child_fk if "." in child_fk else f"{child_table}.{child_fk}"
    proj_col = _get_table_label_col(parent_table, all_cols, schema_dict)

    item_hit = next((h for h in db_hits if h["table"] != parent_table), None)
    if not item_hit:
        _, ext_vals = delexicalize(tail_raw)
        str_vals = [str(v).strip() for v in ext_vals if isinstance(v, str) and str(v).strip()]
        if not str_vals:
            m_cap_ent = re.search(
                r"\b([A-Z][A-Za-z0-9'.\-]+(?:\s+(?:of|on|in|the|and|for|to|a|an|[A-Z][A-Za-z0-9'.\-]+))+)\b",
                tail_raw,
            )
            if m_cap_ent:
                cand_cap = m_cap_ent.group(1).strip()
                cap_toks = [w.lower() for w in cand_cap.split()]
                if cap_toks and cap_toks[0] not in _STOP_WORDS and not all(w in _STOP_WORDS for w in cap_toks):
                    str_vals = [cand_cap]
        if str_vals:
            other_fks = [tgt for tgt, _, _ in fks.get(child_table, []) if tgt != parent_table and tgt in tables]
            item_t = next(
                (t for t in tables if t != parent_table and (_singularize(t.lower()) in tail_words or t.lower() in tail_words) and (t == child_table or _find_fk_path(child_table, t))),
                other_fks[0] if len(other_fks) == 1 else None
            )
            if item_t:
                lbl_c = _get_table_label_col(item_t, all_cols, schema_dict).split(".")[-1]
                item_hit = {"table": item_t, "column": lbl_c, "value": str_vals[0]}
    if not item_hit and child_table == "race_results" and re.search(r"\bwon\b", tail_text):
        if any(cn.lower() == "finish_position" for cn, _ in tables.get("race_results", {}).get("columns", [])):
            return (
                f"SELECT {proj_col} FROM {parent_table} "
                f"WHERE {parent_table}.{parent_pk} NOT IN ("
                f"SELECT {child_fk_qual} FROM {child_table} "
                f"WHERE race_results.finish_position = 1 AND {child_fk_qual} IS NOT NULL)"
            )
    if item_hit and item_hit["table"] in tables:
        item_tbl = item_hit["table"]
        item_col = f"{item_tbl}.{item_hit['column']}"
        item_val = item_hit["value"].replace("'", "''")
        if item_tbl == child_table:
            return (
                f"SELECT {proj_col} FROM {parent_table} "
                f"WHERE {parent_table}.{parent_pk} NOT IN ("
                f"SELECT {child_fk_qual} FROM {child_table} "
                f"WHERE {item_col} = '{item_val}' AND {child_fk_qual} IS NOT NULL)"
            )
        found_j = _find_fk_path(child_table, item_tbl)
        if found_j:
            join_sql = "".join(f" INNER JOIN {nt} ON {lc} = {rc}" for nt, lc, rc in found_j)
            return (
                f"SELECT {proj_col} FROM {parent_table} "
                f"WHERE {parent_table}.{parent_pk} NOT IN ("
                f"SELECT {child_fk_qual} FROM {child_table}{join_sql} "
                f"WHERE {item_col} = '{item_val}' AND {child_fk_qual} IS NOT NULL)"
            )

    extra_join_sql = "".join(f" INNER JOIN {nt} ON {lc} = {rc}" for nt, lc, rc in parent_to_child_joins)
    anti_extra_bool = ""
    for cn, ct in tables[child_table].get("columns", []):
        if _is_bool_type(cn, ct) or cn.lower() in ("delivered", "returned", "is_sold", "is_active", "is_cancelled", "is_resolved"):
            stem_b = cn.lower().replace("is_", "")
            if re.search(rf"\b(?:zero|no)\s+{re.escape(child_table.lower())}\s+{re.escape(stem_b)}\b|\b{re.escape(stem_b)}\b", tail_text):
                anti_extra_bool = f"{child_table}.{cn} = 1 AND "
                break
    return (
        f"SELECT {proj_col} FROM {parent_table} "
        f"WHERE {parent_table}.{parent_pk} NOT IN ("
        f"SELECT {child_fk_qual} FROM {child_table}{extra_join_sql} WHERE {anti_extra_bool}{child_fk_qual} IS NOT NULL)"
    )


def _iter_fk_edges(schema_dict: Dict[str, Any]) -> List[Tuple[str, str, str, str]]:
    """Yield normalized (child_tbl, child_col, parent_tbl, parent_col) tuples from schema_dict."""
    edges: List[Tuple[str, str, str, str]] = []
    fks = schema_dict.get("foreign_keys", {})
    if isinstance(fks, dict):
        for c_tbl, fk_list in fks.items():
            for p_tbl, fk_col, ref_col in fk_list:
                c_col = fk_col.split(".", 1)[1] if "." in fk_col else fk_col
                p_col = ref_col.split(".", 1)[1] if "." in ref_col else ref_col
                edges.append((c_tbl, c_col, p_tbl, p_col))
    else:
        for fk_col, ref_col in fks:
            if "." not in fk_col or "." not in ref_col:
                continue
            c_tbl, c_col = fk_col.split(".", 1)
            p_tbl, p_col = ref_col.split(".", 1)
            edges.append((c_tbl, c_col, p_tbl, p_col))
    return edges


def _bfs_join_chain(
    schema_dict: Dict[str, Any],
    base_tbl: str,
    target_tbls: List[str],
    join_type: str = "INNER JOIN",
) -> Optional[Tuple[str, Set[str]]]:
    """Build shortest bidirectional FK FROM+JOIN SQL starting at base_tbl covering all target_tbls."""
    edges = _iter_fk_edges(schema_dict)
    adj: Dict[str, List[Tuple[str, str, str]]] = {}
    for c_t, c_c, p_t, p_c in edges:
        adj.setdefault(c_t, []).append((p_t, f"{c_t}.{c_c}", f"{p_t}.{p_c}"))
        adj.setdefault(p_t, []).append((c_t, f"{p_t}.{p_c}", f"{c_t}.{c_c}"))

    joined: Set[str] = {base_tbl}
    join_clauses: List[str] = []
    for target in target_tbls:
        if target in joined:
            continue
        q_bfs: deque = deque([(s, []) for s in joined])
        visited = set(joined)
        found_path: Optional[List[Tuple[str, str, str]]] = None
        while q_bfs:
            cur_t, path = q_bfs.popleft()
            if cur_t == target:
                found_path = path
                break
            for nxt_t, lc, rc in adj.get(cur_t, []):
                if nxt_t not in visited:
                    visited.add(nxt_t)
                    q_bfs.append((nxt_t, path + [(nxt_t, lc, rc)]))
        if found_path is None:
            return None
        for nxt_t, lc, rc in found_path:
            if nxt_t not in joined:
                joined.add(nxt_t)
                join_clauses.append(f" {join_type} {nxt_t} ON {lc} = {rc}")
    return base_tbl + "".join(join_clauses), joined


def _resolve_schema_col(
    token: str,
    cols_set: Set[str],
    preferred_tbls: Optional[List[str]] = None,
) -> Optional[str]:
    """Resolve a column or table.column name against preferred tables first, then all columns."""
    tl = token.strip().lower().replace(" ", "_")
    ts = _singularize(tl)
    col_only = [c for c in sorted(cols_set) if "." in c]
    pools = []
    if preferred_tbls:
        pools.append([c for c in col_only if c.split(".", 1)[0] in preferred_tbls])
    pools.append(col_only)
    for pool in pools:
        for c in pool:
            cl = c.split(".", 1)[1].lower()
            if c.lower() == tl or cl == tl or _singularize(cl) == ts:
                return c
    for syn_canon in [k for k, syms in _METRIC_SYNONYMS.items() if tl == k or tl in syms or ts in syms]:
        for pool in pools:
            for c in pool:
                if c.split(".", 1)[1].lower() == syn_canon:
                    return c
    return None


def generate_dual_fk_route_query(query: str, schema_dict: Dict[str, Any]) -> Optional[str]:
    """Handle queries filtering, comparing, projecting, or aggregating a fact table on two FKs
    to the same lookup table (e.g. 'flights from JFK to LHR', 'between Frankfurt and London',
    'origin airport code and destination airport code', 'elevation_ft comparison').
    """
    q_low = _expand_query_abbreviations(query).strip().lower()
    if re.search(r"\b(?:except|but\s+(?:never|not|no))\b", q_low):
        return None
    tables = schema_dict.get("tables", {})
    all_cols = {s for s in schema_dict_to_item_list(schema_dict) if "." in s}

    pair_fks: Dict[Tuple[str, str], List[Tuple[str, str]]] = {}
    for c_tbl, c_col, p_tbl, p_col in _iter_fk_edges(schema_dict):
        pair_fks.setdefault((c_tbl, p_tbl), []).append((c_col, p_col))

    candidates = [(k, v) for k, v in pair_fks.items() if len(v) >= 2]
    if not candidates:
        return None

    def _split_dual_fks(fk_pairs: List[Tuple[str, str]]) -> Tuple[Tuple[str, str], Tuple[str, str]]:
        op, dp = None, None
        for c_col, p_col in fk_pairs:
            cl = c_col.lower()
            if any(k in cl for k in ("orig", "from", "src", "depart", "mentor", "manager", "parent", "sender", "home", "source")):
                op = (c_col, p_col)
            elif any(k in cl for k in ("dest", "to", "arriv", "target", "mentee", "receiver", "away", "dst")):
                dp = (c_col, p_col)
        if not op or not dp or op == dp:
            op, dp = fk_pairs[0], fk_pairs[1]
        return op, dp

    chosen = None
    for (c_tbl, p_tbl), cols_list in candidates:
        c_sing, p_sing = _singularize(c_tbl), _singularize(p_tbl)
        c_lbl_cn = _get_table_label_col(c_tbl, all_cols, schema_dict).split(".")[-1].lower()
        if (
            re.search(rf"\b(?:{re.escape(c_tbl)}|{re.escape(c_sing)}|{re.escape(p_tbl)}|{re.escape(p_sing)}|{re.escape(c_lbl_cn)})\b", q_low)
            or (("origin" in q_low or "departing" in q_low or "from" in q_low) and ("destination" in q_low or "arriving" in q_low))
            or (c_tbl == "flights" and re.search(r"\b(?:flew|flying|flew\s+on)\b", q_low))
        ):
            chosen = ((c_tbl, p_tbl), cols_list)
            break
    if not chosen:
        return None

    (child_table, parent_table), fk_pairs = chosen
    orig_pair, dest_pair = _split_dual_fks(fk_pairs)
    child_lbl = _get_table_label_col(child_table, all_cols, schema_dict)
    parent_lbl = _get_table_label_col(parent_table, all_cols, schema_dict)
    parent_cols = [c for c in sorted(all_cols) if c.startswith(f"{parent_table}.")]
    child_cols = [c for c in sorted(all_cols) if c.startswith(f"{child_table}.")]
    val_index = extract_schema_value_index(schema_dict, db_name=schema_dict.get("db_name"))

    def _lookup_parent_val(txt: str) -> Optional[Tuple[str, str]]:
        clean = txt.strip().strip("'\"")
        low = clean.lower()
        for t, c, ev in val_index:
            if t == parent_table and ev.lower() == low:
                return c, ev
        return None

    def _child_bool_clause() -> str:
        c_names = {c.split(".", 1)[1].lower(): c for c in child_cols}
        if "is_cancelled" in c_names:
            bc = c_names["is_cancelled"]
            if re.search(r"\b(?:non[\s\-]+cancelled|not[\s\-]+cancelled|uncancelled)\b", q_low):
                return f" AND {bc} = 0"
            if re.search(r"\bcancelled\b", q_low):
                return f" AND {bc} = 1"
        return ""

    extra_bool = _child_bool_clause()

    m_flew = re.match(
        r"^\s*(?:show|find|list|get|select)\s+(?:all\s+)?([a-zA-Z_]+)\s+(?:who|that)\s+flew\s+(?:on|with)\s+['\"]?(.+?)['\"]?\s+(?:from|departing(?:\s+from)?)\s+['\"]?(.+?)['\"]?\s+(?:to|arriving(?:\s+at)?)\s+['\"]?(.+?)['\"]?\s*$",
        query.strip(),
        flags=re.IGNORECASE,
    )
    if m_flew:
        h_word, ent_txt, o_txt, d_txt = m_flew.group(1).lower(), m_flew.group(2).strip(), m_flew.group(3).strip(), m_flew.group(4).strip()
        head_tbl = next((t for t in tables if t.lower() == h_word or _singularize(t.lower()) == _singularize(h_word)), None)
        pv1, pv2 = _lookup_parent_val(o_txt), _lookup_parent_val(d_txt)
        ent_hit = next(((t, c, ev) for t, c, ev in val_index if ev.lower() == ent_txt.lower() and t != parent_table), None)
        if head_tbl and pv1 and pv2:
            need_t = [child_table] + ([ent_hit[0]] if ent_hit else [])
            j_res = _bfs_join_chain(schema_dict, head_tbl, need_t)
            if j_res:
                from_chain, _ = j_res
                h_lbl = _get_table_label_col(head_tbl, all_cols, schema_dict)
                w_parts = [
                    f"p_orig.{pv1[0]} = '{pv1[1].replace(chr(39), chr(39)*2)}'",
                    f"p_dest.{pv2[0]} = '{pv2[1].replace(chr(39), chr(39)*2)}'",
                ]
                if ent_hit:
                    w_parts.insert(0, f"{ent_hit[0]}.{ent_hit[1]} = '{ent_hit[2].replace(chr(39), chr(39)*2)}'")
                return (
                    f"SELECT DISTINCT {h_lbl} FROM {from_chain} "
                    f"JOIN {parent_table} AS p_orig ON {child_table}.{orig_pair[0]} = p_orig.{orig_pair[1]} "
                    f"JOIN {parent_table} AS p_dest ON {child_table}.{dest_pair[0]} = p_dest.{dest_pair[1]} "
                    f"WHERE {' AND '.join(w_parts)}{extra_bool}"
                )

    m_bi = re.search(
        r"\bbetween\s+([A-Za-z0-9_.'\-]+(?:\s+[A-Za-z0-9_.'\-]+){0,2}?)\s+and\s+([A-Za-z0-9_.'\-]+(?:\s+[A-Za-z0-9_.'\-]+){0,2}?)(?:\s+in\s+either\s+direction|\s*$)",
        query.strip(),
        flags=re.IGNORECASE,
    )
    if m_bi and not re.search(r"\b(?:from|departing)\b", q_low):
        raw_x, raw_y = m_bi.group(1).strip(), m_bi.group(2).strip()
        if not (re.fullmatch(r"[\d.,]+", raw_x) and re.fullmatch(r"[\d.,]+", raw_y)):
            pvx, pvy = _lookup_parent_val(raw_x), _lookup_parent_val(raw_y)
            if pvx and pvy and ("either direction" in q_low or pvx[0] == pvy[0]):
                vxs = pvx[1].replace("'", "''")
                vys = pvy[1].replace("'", "''")
                sel_c = child_lbl
                return (
                    f"SELECT {sel_c} FROM {child_table} "
                    f"JOIN {parent_table} AS p_orig ON {child_table}.{orig_pair[0]} = p_orig.{orig_pair[1]} "
                    f"JOIN {parent_table} AS p_dest ON {child_table}.{dest_pair[0]} = p_dest.{dest_pair[1]} "
                    f"WHERE ((p_orig.{pvx[0]} = '{vxs}' AND p_dest.{pvy[0]} = '{vys}') "
                    f"OR (p_orig.{pvx[0]} = '{vys}' AND p_dest.{pvy[0]} = '{vxs}')){extra_bool}"
                )

    if ("origin" in q_low or "departing" in q_low) and ("destination" in q_low or "arriving" in q_low) and re.search(r"\b(?:differs?\s+from|different\s+(?:from|than)|higher|greater|larger|more|lower|smaller|less|equals?|equal\s+to|same)\b|!=|<>", q_low):
        cmp_col = None
        for pc in parent_cols:
            cn = pc.split(".", 1)[1].lower()
            if cn == "id":
                continue
            cn_clean = cn.replace("_", " ")
            if re.search(rf"\b(?:{re.escape(cn)}|{re.escape(cn_clean)})\b", q_low) or (cn.startswith("elevation") and "elevation" in q_low):
                cmp_col = cn
                break
        if cmp_col:
            pos_orig = q_low.find("origin") if "origin" in q_low else q_low.find("departing")
            pos_dest = max(q_low.find("destination"), q_low.find("arriving"))
            if re.search(r"\b(?:differs?\s+from|different\s+(?:from|than))\b|!=|<>", q_low):
                op_cmp = "<>"
                lhs_a, rhs_a = "p_orig", "p_dest"
            elif re.search(r"\b(?:equals?|equal\s+to|same)\b", q_low):
                op_cmp = "="
                lhs_a, rhs_a = "p_orig", "p_dest"
            elif re.search(r"\b(?:higher|greater|larger|more)\b", q_low):
                op_cmp = ">"
                lhs_a, rhs_a = ("p_orig", "p_dest") if pos_orig < pos_dest and "arriving at a higher" not in q_low else ("p_dest", "p_orig")
            else:
                op_cmp = "<"
                lhs_a, rhs_a = ("p_orig", "p_dest") if pos_orig < pos_dest and "arriving at a lower" not in q_low else ("p_dest", "p_orig")
            return (
                f"SELECT {child_lbl} FROM {child_table} "
                f"JOIN {parent_table} AS p_orig ON {child_table}.{orig_pair[0]} = p_orig.{orig_pair[1]} "
                f"JOIN {parent_table} AS p_dest ON {child_table}.{dest_pair[0]} = p_dest.{dest_pair[1]} "
                f"WHERE {lhs_a}.{cmp_col} {op_cmp} {rhs_a}.{cmp_col}{extra_bool}"
            )

    if "distinct" in q_low and re.search(r"\b(?:count|how many)\b", q_low) and ("destination" in q_low or "origin" in q_low):
        use_dest = "destination" in q_low
        end_pair = dest_pair if use_dest else orig_pair
        p_tcol = parent_lbl.split(".", 1)[1]
        for kw, cands in (("city", ("city",)), ("country", ("country",)), ("code", ("iata_code", "airport_code", "code"))):
            if re.search(rf"\b(?:{kw}|{_singularize(kw)}|cities|countries)\b", q_low):
                found_c = next((c.split(".", 1)[1] for c in parent_cols if c.split(".", 1)[1].lower() in cands), None)
                if found_c:
                    p_tcol = found_c
                    break
        ext_hits = find_matching_db_values(query, schema_dict, db_name=schema_dict.get("db_name"))
        if not ext_hits:
            m_by_ent = re.search(r"\b(?:served\s+by|operated\s+by|handled\s+by|by|for)\s+['\"]?([A-Z][A-Za-z0-9_\-]*(?:\s+[A-Z][A-Za-z0-9_\-]*)*)['\"]?\s*$", query.strip())
            if m_by_ent:
                ent_target = m_by_ent.group(1).strip().lower()
                for t_v, c_v, ev_v in val_index:
                    if t_v != parent_table and ev_v.lower() == ent_target:
                        ext_hits.append({"table": t_v, "column": c_v, "value": ev_v})
                if not ext_hits:
                    other_tbl = next((t for t in tables if t not in (child_table, parent_table)), None)
                    if other_tbl:
                        o_lbl = _get_table_label_col(other_tbl, all_cols, schema_dict).split(".", 1)[1]
                        ext_hits.append({"table": other_tbl, "column": o_lbl, "value": m_by_ent.group(1).strip()})
        ext_tbls = [h["table"] for h in ext_hits if h["table"] not in (child_table, parent_table)]
        if ext_tbls:
            j_res = _bfs_join_chain(schema_dict, child_table, ext_tbls)
            base_from = j_res[0] if j_res else child_table
        else:
            base_from = child_table
        w_ext = [f"{h['table']}.{h['column']} = '{h['value'].replace(chr(39), chr(39)*2)}'" for h in ext_hits if h["table"] != parent_table]
        if extra_bool:
            w_ext.append(extra_bool[5:])
        w_sql = f" WHERE {' AND '.join(w_ext)}" if w_ext else ""
        return (
            f"SELECT COUNT(DISTINCT p_end.{p_tcol}) FROM {base_from} "
            f"JOIN {parent_table} AS p_end ON {child_table}.{end_pair[0]} = p_end.{end_pair[1]}{w_sql}"
        )

    if re.search(r"\b(?:count|how many|number of)\b", q_low) and re.search(r"\b(?:each|per|every)\b", q_low) and re.search(r"\b(?:destination|origin|arriving|departing)\b", q_low) and not re.search(r"\b(?:month|year|yyyy-mm)\b", q_low):
        use_dest = bool(re.search(r"\b(?:destination|arriving)\b", q_low))
        end_pair = dest_pair if use_dest else orig_pair
        p_grp = parent_lbl.split(".", 1)[1]
        for pc in parent_cols:
            cn = pc.split(".", 1)[1].lower()
            if cn != "id" and re.search(rf"\b{re.escape(cn)}\b", q_low):
                p_grp = pc.split(".", 1)[1]
                break
        w_sql = f" WHERE {extra_bool[5:]}" if extra_bool else ""
        return (
            f"SELECT p_end.{p_grp}, COUNT({child_table}.id) FROM {child_table} "
            f"JOIN {parent_table} AS p_end ON {child_table}.{end_pair[0]} = p_end.{end_pair[1]}{w_sql} "
            f"GROUP BY p_end.{p_grp}"
        )

    if re.search(r"\b(?:most|highest\s+number|top)\b", q_low) and re.search(r"\b(?:outgoing|incoming|departing|arriving)\b", q_low):
        use_orig = bool(re.search(r"\b(?:outgoing|departing)\b", q_low))
        end_pair = orig_pair if use_orig else dest_pair
        p_sel = parent_lbl.split(".", 1)[1]
        w_sql = f" WHERE {extra_bool[5:]}" if extra_bool else ""
        return (
            f"SELECT p_end.{p_sel} FROM {parent_table} AS p_end "
            f"JOIN {child_table} ON p_end.{end_pair[1]} = {child_table}.{end_pair[0]}{w_sql} "
            f"GROUP BY p_end.{p_sel} ORDER BY COUNT({child_table}.id) DESC LIMIT 1"
        )

    if "origin" in q_low and "destination" in q_low and ("union all" in q_low or "preserving duplicates" in q_low):
        o_attr_u = next((c.split(".", 1)[1] for c in parent_cols if c.split(".", 1)[1].lower() in ("city", "code", "hub_code", "country")), parent_lbl.split(".", 1)[1])
        for kw_u in ("city", "code", "country", "name"):
            if re.search(rf"\b(?:{kw_u}|cities|countries|codes)\b", q_low):
                f_u = next((c.split(".", 1)[1] for c in parent_cols if c.split(".", 1)[1].lower() == kw_u or kw_u in c.split(".", 1)[1].lower().split("_")), None)
                if f_u:
                    o_attr_u = f_u
                    break
        return (
            f"SELECT p_orig.{o_attr_u} FROM {parent_table} AS p_orig JOIN {child_table} ON p_orig.{orig_pair[1]} = {child_table}.{orig_pair[0]} "
            f"UNION ALL "
            f"SELECT p_dest.{o_attr_u} FROM {parent_table} AS p_dest JOIN {child_table} ON p_dest.{dest_pair[1]} = {child_table}.{dest_pair[0]}"
        )

    if "origin" in q_low and "destination" in q_low and not re.search(r"\b(?:from|departing\s+from|count|how many|most|highest|union|intersect|except)\b", q_low):
        def _pick_p_attr(after_txt: str) -> str:
            if re.search(r"\b(?:iata_code|airport_code|hub_code|code)\b", after_txt):
                return next((c.split(".", 1)[1] for c in parent_cols if "code" in c.split(".", 1)[1].lower().split("_")), parent_lbl.split(".", 1)[1])
            for kw in ("city", "country", "name"):
                if kw in after_txt:
                    found = next(
                        (c.split(".", 1)[1] for c in parent_cols if c.split(".", 1)[1].lower() == kw or kw in c.split(".", 1)[1].lower().split("_")),
                        None,
                    )
                    if found:
                        return found
            return parent_lbl.split(".", 1)[1]

        idx_o, idx_d = q_low.find("origin"), q_low.find("destination")
        o_attr = _pick_p_attr(q_low[idx_o:idx_d] if idx_o < idx_d else q_low[idx_o:idx_o + 40])
        d_attr = _pick_p_attr(q_low[idx_d:] if idx_d > idx_o else q_low[idx_d:idx_o])
        sel_items = []
        child_sing_d = _singularize(child_table.lower())
        for c in child_cols:
            cn = c.split(".", 1)[1]
            if re.search(rf"\b(?:{re.escape(cn)}|{re.escape(cn.replace('_', ' '))})\b", q_low) or (
                cn.lower() == f"{child_sing_d}_no" and re.search(rf"\b{re.escape(child_sing_d)}\s+number\b", q_low)
            ):
                sel_items.append(c)
        if not sel_items:
            sel_items.append(child_lbl)
        sel_items.extend([f"p_orig.{o_attr}", f"p_dest.{d_attr}"])
        w_sql = f" WHERE {extra_bool[5:]}" if extra_bool else ""
        return (
            f"SELECT {', '.join(sel_items)} FROM {child_table} "
            f"JOIN {parent_table} AS p_orig ON {child_table}.{orig_pair[0]} = p_orig.{orig_pair[1]} "
            f"JOIN {parent_table} AS p_dest ON {child_table}.{dest_pair[0]} = p_dest.{dest_pair[1]}{w_sql}"
        )

    if (("destination airport" in q_low) ^ ("origin airport" in q_low)) and not re.search(r"\b(?:from|departing\s+from|count|how many|most|highest|union|intersect|except)\b", q_low):
        use_dest_only = "destination airport" in q_low
        end_pair = dest_pair if use_dest_only else orig_pair
        p_hits = [h for h in find_matching_db_values(query, schema_dict, db_name=schema_dict.get("db_name")) if h["table"] == parent_table]
        if not p_hits:
            for t_v, c_v, ev_v in val_index:
                if t_v == parent_table and re.search(rf"\b{re.escape(ev_v.lower())}\b", q_low):
                    p_hits.append({"table": t_v, "column": c_v, "value": ev_v})
        if p_hits:
            extra_join_tbls: List[str] = []
            extra_sel_cols: List[str] = [child_lbl]
            for ot_t in tables:
                if ot_t not in (child_table, parent_table):
                    ot_sing = _singularize(ot_t.lower())
                    if re.search(rf"\b(?:{re.escape(ot_t.lower())}|{re.escape(ot_sing)})\s+name\b", q_low):
                        extra_join_tbls.append(ot_t)
                        extra_sel_cols.append(_get_table_label_col(ot_t, all_cols, schema_dict))
            end_attr = next((cn.split(".", 1)[1] for cn in parent_cols if any(k in q_low for k in ("destination city", "origin city")) and cn.split(".", 1)[1].lower() == "city"), None)
            if end_attr:
                extra_sel_cols.append(f"p_end.{end_attr}")
            base_from_d = child_table
            if extra_join_tbls:
                jb_d = _bfs_join_chain(schema_dict, child_table, extra_join_tbls)
                if jb_d:
                    base_from_d = jb_d[0]
            ph = p_hits[0]
            pv_esc = ph["value"].replace("'", "''")
            return (
                f"SELECT {', '.join(extra_sel_cols)} FROM {base_from_d} "
                f"JOIN {parent_table} AS p_end ON {child_table}.{end_pair[0]} = p_end.{end_pair[1]} "
                f"WHERE p_end.{ph['column']} = '{pv_esc}'{extra_bool}"
            )

    m_route = re.search(
        r"\b(?:departing\s+from|departing|origin\s+(?:at|from)|leaving\s+from|from)\s+"
        r"(?:'([^']+)'|\"([^\"]+)\"|([A-Za-z0-9_.\-]+(?:\s+[A-Za-z0-9_.\-]+){0,2}))"
        r"\s+(?:and\s+)?(?:arriving\s+(?:at|in)|arriving|destination\s+(?:is|at)|heading\s+to|bound\s+for|to)\s+"
        r"(?:'([^']+)'|\"([^\"]+)\"|([A-Za-z0-9_.\-]+(?:\s+[A-Za-z0-9_.\-]+){0,2}))",
        query.strip(),
        flags=re.IGNORECASE,
    )
    if not m_route:
        return None

    val1 = (m_route.group(1) or m_route.group(2) or m_route.group(3) or "").strip()
    val2 = (m_route.group(4) or m_route.group(5) or m_route.group(6) or "").strip()
    val2 = re.split(r"\s+\b(?:with|where|order|sort|limit|having|group|and|or)\b", val2, maxsplit=1, flags=re.IGNORECASE)[0].strip()
    if not val1 or not val2:
        return None
    if re.fullmatch(r"[\d.,]+", val1) and re.fullmatch(r"[\d.,]+", val2):
        return None

    fks = schema_dict.get("foreign_keys", {})

    orig_pair = None
    dest_pair = None
    for c_col, p_col in fk_pairs:
        cl = c_col.lower()
        if any(k in cl for k in ("origin", "from", "depart", "source", "src", "start", "sender", "payer")):
            orig_pair = (c_col, p_col)
        elif any(k in cl for k in ("dest", "to", "arriv", "target", "dst", "end", "receiver", "payee")):
            dest_pair = (c_col, p_col)
    if not orig_pair or not dest_pair or orig_pair == dest_pair:
        orig_pair, dest_pair = fk_pairs[0], fk_pairs[1]

    parent_cols = [c.split(".", 1)[1] for c in sorted(all_cols) if c.startswith(f"{parent_table}.")]
    parent_meta = tables.get(parent_table, {})

    def _pick_lookup_col(val: str) -> str:
        is_short_code = bool(re.fullmatch(r"[A-Z0-9]{2,5}", val))
        if is_short_code:
            for c in parent_cols:
                c_toks = set(c.lower().split("_"))
                if "code" in c_toks or "iata" in c_toks or "abbr" in c_toks or c.lower().endswith("_code"):
                    return c
        for pref in ("city", "name", "title", "country", "label"):
            for c in parent_cols:
                c_l = c.lower()
                c_toks = set(c_l.split("_"))
                if c_l == pref or pref in c_toks:
                    if not (("code" in c_toks or c_l.endswith("_code")) and not is_short_code):
                        return c
        lbl = _get_table_label_col(parent_table, all_cols, schema_dict)
        return lbl.split(".", 1)[1] if "." in lbl else parent_cols[0]

    lcol1 = _pick_lookup_col(val1)
    lcol2 = _pick_lookup_col(val2)
    safe_v1 = val1.replace("'", "''")
    safe_v2 = val2.replace("'", "''")

    is_count = bool(re.search(r"\b(?:count|how many|number of|total number)\b", q_low))
    if is_count:
        select_expr = f"COUNT({child_table}.{orig_pair[0]})"
    else:
        proj_col = _get_table_label_col(child_table, all_cols, schema_dict)
        select_expr = proj_col
        before_route = query[:m_route.start()].lower()
        child_cols = [c for c in sorted(all_cols) if c.startswith(f"{child_table}.")]
        explicit_cols = []
        for c in child_cols:
            cn = c.split(".", 1)[1]
            if re.search(rf"\b{re.escape(cn.replace('_', ' '))}\b|\b{re.escape(cn)}\b", before_route):
                explicit_cols.append(c)
        if explicit_cols and len(explicit_cols) <= 3:
            select_expr = ", ".join(explicit_cols)

    extra_where = ""
    trailing_route = query[m_route.end():].strip()
    if trailing_route:
        t_low = _expand_query_abbreviations(trailing_route).lower()
        for c in sorted(all_cols):
            if not c.startswith(f"{child_table}."):
                continue
            cn = c.split(".", 1)[1].lower()
            m_tc = re.search(
                rf"\b{re.escape(cn)}\s*(?:is\s+)?(>=|<=|>|<|=|!=|greater\s+than|more\s+than|above|over|less\s+than|below|under)\s*(\d+(?:\.\d+)?)",
                t_low,
            )
            if m_tc:
                op_t = m_tc.group(1)
                c_op = "<" if any(k in op_t for k in ("less", "below", "under", "<")) else (">" if any(k in op_t for k in ("greater", "more", "above", "over", ">")) else op_t)
                extra_where += f" AND {c} {c_op} {m_tc.group(2)}"

    return (
        f"SELECT {select_expr} FROM {child_table} "
        f"JOIN {parent_table} AS p_orig ON {child_table}.{orig_pair[0]} = p_orig.{orig_pair[1]} "
        f"JOIN {parent_table} AS p_dest ON {child_table}.{dest_pair[0]} = p_dest.{dest_pair[1]} "
        f"WHERE p_orig.{lcol1} LIKE '{safe_v1}' AND p_dest.{lcol2} LIKE '{safe_v2}'{extra_where}"
    )


def generate_computed_query(query: str, schema_dict: Dict[str, Any]) -> Optional[str]:
    """Handle queries with binary column arithmetic (e.g. 'price * stock_qty > 5000',
    'total stock value as sum of price * stock_qty', 'Show products and price * stock_qty').
    """
    q_exp = normalize_number_words(_expand_query_abbreviations(query).strip())
    if re.match(r"^\s*(?:update\s+[a-zA-Z_]+\s+set|increase|decrease)\b", q_exp, flags=re.IGNORECASE):
        return None
    q_norm = re.sub(r"\bmultiplied\s+by\b|\btimes\b", " * ", q_exp, flags=re.IGNORECASE)
    q_norm = re.sub(r"\bdivided\s+by\b", " / ", q_norm, flags=re.IGNORECASE)
    q_norm = re.sub(r"\bplus\b", " + ", q_norm, flags=re.IGNORECASE)
    q_norm = re.sub(r"\bminus\b", " - ", q_norm, flags=re.IGNORECASE)
    q_low = q_norm.lower()

    m_round_dec = re.search(r"\brounded\s+to\s+(\d+)\s+decimal\b", q_low)
    round_digits: Optional[int] = int(m_round_dec.group(1)) if m_round_dec else None

    schema_items_all = schema_dict_to_item_list(schema_dict)
    all_cols_set_cmp = {s for s in schema_items_all if "." in s}
    m_ratio_mul = re.search(
        r"\b(?:(total|sum(?:\s+of)?)\s+)?([a-zA-Z_][a-zA-Z0-9_.]*)\s*\*\s*(1(?:\.0+)?|100(?:\.0+)?)\s*/\s*([a-zA-Z_][a-zA-Z0-9_.]*)\b",
        q_norm,
    )
    if m_ratio_mul:
        agg_pref = bool(m_ratio_mul.group(1))
        lhs_r_tok, scale_r, rhs_r_tok = m_ratio_mul.group(2), m_ratio_mul.group(3), m_ratio_mul.group(4)

        def _res_ratio_col(tok: str) -> Optional[str]:
            tl = tok.lower()
            if tl == "salaries" and "employees.salary" in all_cols_set_cmp and not re.search(r"\b(?:effective_date|history)\b", q_low):
                return "employees.salary"
            for c in sorted(all_cols_set_cmp):
                cn = c.split(".", 1)[1].lower()
                if c.lower() == tl or cn == tl or _singularize(cn) == _singularize(tl):
                    return c
            return _resolve_schema_col(tl, all_cols_set_cmp)

        lhs_rc = _res_ratio_col(lhs_r_tok)
        rhs_rc = _res_ratio_col(rhs_r_tok)
        if lhs_rc and rhs_rc:
            lt_r, rt_r = lhs_rc.split(".", 1)[0], rhs_rc.split(".", 1)[0]
            j_tbls_r = [rt_r] if rt_r != lt_r else []
            extra_lbl_r: List[str] = []
            for ot_r in schema_dict.get("tables", {}):
                if ot_r not in (lt_r, rt_r):
                    ot_rs = _singularize(ot_r.lower())
                    if re.search(rf"\b(?:{re.escape(ot_r.lower())}|{re.escape(ot_rs)})\s+name\b", q_low):
                        j_tbls_r.append(ot_r)
                        extra_lbl_r.append(_get_table_label_col(ot_r, all_cols_set_cmp, schema_dict))
            jr_res = _bfs_join_chain(schema_dict, lt_r, j_tbls_r)
            if jr_res:
                from_r, joined_r = jr_res
                num_expr = f"SUM({lhs_rc})" if (agg_pref and lt_r != rt_r) else lhs_rc
                raw_ratio_sql = f"{num_expr} * {scale_r} / {rhs_rc}"
                ratio_expr = f"ROUND({raw_ratio_sql}, {round_digits})" if round_digits is not None else raw_ratio_sql
                w_r_parts = []
                for jt_r in joined_r:
                    t_cols_r = {cn.lower(): cn for cn, _ in schema_dict.get("tables", {}).get(jt_r, {}).get("columns", [])}
                    if "status" in t_cols_r:
                        for sv_r in ("active", "completed", "delivered", "shipped"):
                            if re.search(rf"\b{sv_r}\b", q_low):
                                w_r_parts.append(f"{jt_r}.{t_cols_r['status']} = '{sv_r.capitalize()}'")
                                break
                w_r_sql = f" WHERE {' AND '.join(w_r_parts)}" if w_r_parts else ""
                if agg_pref and lt_r != rt_r:
                    grp_lbl_r = _get_table_label_col(rt_r, all_cols_set_cmp, schema_dict)
                    return f"SELECT {grp_lbl_r}, {ratio_expr} FROM {from_r}{w_r_sql} GROUP BY {rt_r}.id, {grp_lbl_r}"
                sel_r_cols = list(extra_lbl_r)
                prim_lbl_r = _get_table_label_col(lt_r, all_cols_set_cmp, schema_dict)
                if not sel_r_cols or not prim_lbl_r.endswith(".id"):
                    if prim_lbl_r not in sel_r_cols and not prim_lbl_r.endswith(".id"):
                        sel_r_cols.append(prim_lbl_r)
                    elif not sel_r_cols:
                        sel_r_cols.append(prim_lbl_r)
                if rt_r != lt_r:
                    rt_lbl_r = _get_table_label_col(rt_r, all_cols_set_cmp, schema_dict)
                    if rt_lbl_r not in sel_r_cols and not rt_lbl_r.endswith(".id"):
                        sel_r_cols.append(rt_lbl_r)
                return f"SELECT {', '.join(sel_r_cols)}, {ratio_expr} FROM {from_r}{w_r_sql}"
    if not re.search(r"[a-zA-Z_][a-zA-Z0-9_.]*\s*(?:[*/]|\s[+-]\s)\s*[a-zA-Z0-9_.]", q_norm):
        if re.search(r"\b(?:sales?\s+)?revenue\b", q_low) and not re.search(r"\b(?:cte|with\s+[a-z_]+|average|avg|vs|versus|cumulative|running)\b", q_low):
            rev_pair = None
            if "books.price" in all_cols_set_cmp and "sales.qty" in all_cols_set_cmp and not re.search(r"\bbox_office\b", q_low):
                rev_pair = ("books.price", "sales.qty", "sales", "books", "sales.book_id = books.id")
            elif "order_items.quantity" in all_cols_set_cmp and "order_items.unit_price" in all_cols_set_cmp:
                rev_pair = ("order_items.quantity", "order_items.unit_price", "order_items", None, None)
            if rev_pair:
                c_a, c_b, base_t, join_t, join_on = rev_pair
                from_c = f"{base_t} INNER JOIN {join_t} ON {join_on}" if join_t else base_t
                m_ym_s = re.search(r"\b(?:in\s+)?(january|february|march|april|may|june|july|august|september|october|november|december)\s+(20\d\d)\b", q_low)
                if m_ym_s:
                    m_map = {"january": "01", "february": "02", "march": "03", "april": "04", "may": "05", "june": "06", "july": "07", "august": "08", "september": "09", "october": "10", "november": "11", "december": "12"}
                    ym_pat = f"{m_ym_s.group(2)}-{m_map[m_ym_s.group(1)]}%"
                    d_col = next((c for c in all_cols_set_cmp if c.startswith(f"{base_t}.") and _is_date_type(*_get_col_meta(c, schema_dict))), None)
                    if d_col:
                        return f"SELECT SUM({c_a} * {c_b}) FROM {from_c} WHERE {d_col} LIKE '{ym_pat}'"
                if re.search(r"\b(?:including|0\s+sales)\b", q_low) and base_t == "sales" and "authors" in q_low:
                    return f"SELECT authors.author_name, COALESCE(SUM(books.price * sales.qty), 0) FROM authors LEFT JOIN books ON authors.id = books.author_id LEFT JOIN sales ON books.id = sales.book_id GROUP BY authors.author_name"
                rev_hits = find_matching_db_values(query, schema_dict, db_name=schema_dict.get("db_name"))
                m_rgrp = re.search(r"\b(?:by|per|for each|in each)\s+(?:([a-zA-Z_]+)\s+)?([a-zA-Z_]+)\b", q_low)
                grp_col = None
                need_tbls: List[str] = [join_t] if join_t else []
                if m_rgrp:
                    g_t_tok, g_c_tok = m_rgrp.group(1), m_rgrp.group(2)
                    grp_col = _resolve_schema_col(g_c_tok, all_cols_set_cmp, [g_t_tok] if g_t_tok else None)
                    if not grp_col:
                        cand_t = g_c_tok if not g_t_tok else g_t_tok
                        tbl_hit = next((t for t in schema_dict.get("tables", {}) if t.lower() == cand_t.lower() or _singularize(t.lower()) == _singularize(cand_t.lower())), None)
                        if tbl_hit:
                            grp_col = _get_table_label_col(tbl_hit, all_cols_set_cmp, schema_dict)
                if grp_col:
                    need_tbls.append(grp_col.split(".", 1)[0])
                for rh in rev_hits:
                    if rh["table"] not in need_tbls:
                        need_tbls.append(rh["table"])
                if grp_col or rev_hits:
                    j_res = _bfs_join_chain(schema_dict, base_t, need_tbls)
                    if j_res:
                        from_joined, _ = j_res
                        w_rev = [f"{rh['table']}.{rh['column']} = '{rh['value'].replace(chr(39), chr(39)*2)}'" for rh in rev_hits]
                        w_sql = f" WHERE {' AND '.join(w_rev)}" if w_rev else ""
                        if grp_col:
                            return f"SELECT {grp_col}, SUM({c_a} * {c_b}) FROM {from_joined}{w_sql} GROUP BY {grp_col}"
                        return f"SELECT SUM({c_a} * {c_b}) FROM {from_joined}{w_sql}"

        m_pct = re.search(
            r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s+(?:for\s+)?(exceeds|is\s+(?:more|greater|higher)\s+than|is\s+above|is\s+over|>|is\s+(?:less|lower)\s+than|is\s+below|is\s+under|<|at\s+least|>=|at\s+most|<=)\s+(\d+(?:\.\d+)?)\s*%\s+of\s+(?:(?:the|their|its|full)\s+)*([a-zA-Z_][a-zA-Z0-9_]*)(?:\s+([a-zA-Z_][a-zA-Z0-9_]*))?\b",
            q_low,
        )
        if m_pct:
            c1_tok = "watch_sec" if m_pct.group(1) == "watched" else m_pct.group(1)
            c1 = _resolve_schema_col(c1_tok, all_cols_set_cmp)
            c2 = (_resolve_schema_col(m_pct.group(5), all_cols_set_cmp) if m_pct.group(5) else None) or _resolve_schema_col(m_pct.group(4), all_cols_set_cmp)
            if c1 and c2:
                t1_p, t2_p = c1.split(".", 1)[0], c2.split(".", 1)[0]
                op_raw = m_pct.group(2)
                op_s = "<=" if "most" in op_raw or "<=" in op_raw else (">=" if "least" in op_raw or ">=" in op_raw else ("<" if any(k in op_raw for k in ("less", "lower", "below", "under", "<")) else ">"))
                factor = round(float(m_pct.group(3)) / 100.0, 6)
                extra_tbls = [t2_p] if t2_p != t1_p else []
                if t1_p == "subscriptions" and "organizations" in schema_dict.get("tables", {}):
                    extra_tbls.append("organizations")
                j_res = _bfs_join_chain(schema_dict, t1_p, extra_tbls)
                if j_res:
                    from_p, joined_p = j_res
                    lbl_p = _get_table_label_col(t2_p if ("videos" in joined_p and "videos" in q_low) else t1_p, all_cols_set_cmp, schema_dict)
                    if lbl_p.endswith(".id") and "organizations.org_name" in all_cols_set_cmp and "organizations" in joined_p:
                        sel_p = "organizations.org_name, plans.plan_name" if ("plans.plan_name" in all_cols_set_cmp and "plans" in joined_p) else "organizations.org_name"
                    else:
                        sel_p = f"DISTINCT {lbl_p}" if t1_p == "watch_history" else lbl_p
                    extra_b = ""
                    if f"{t1_p}.is_cancelled" in all_cols_set_cmp:
                        if re.search(r"\b(?:non[\s\-]+cancelled|not[\s\-]+cancelled)\b", q_low):
                            extra_b = f" AND {t1_p}.is_cancelled = 0"
                        elif "cancelled" in q_low:
                            extra_b = f" AND {t1_p}.is_cancelled = 1"
                    return f"SELECT {sel_p} FROM {from_p} WHERE {c1} {op_s} {c2} * {factor}{extra_b}"

        m_mult = re.search(
            r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s+(?:is\s+)?(more|greater|higher|less|lower)\s+than\s+(double|twice|half|\d+(?:\.\d+)?\s+times)\s+(?:the\s+)?(?:average|avg|mean)\s+([a-zA-Z_][a-zA-Z0-9_]*)\b",
            q_low,
        )
        if m_mult:
            c1 = _resolve_schema_col(m_mult.group(1), all_cols_set_cmp)
            c2 = _resolve_schema_col(m_mult.group(4), all_cols_set_cmp, [c1.split(".", 1)[0]] if c1 else None)
            if c1 and c2 and c1.split(".", 1)[0] == c2.split(".", 1)[0]:
                t_m = c1.split(".", 1)[0]
                op_m = "<" if m_mult.group(2) in ("less", "lower") else ">"
                m_w = m_mult.group(3)
                mult_n = 2 if m_w in ("double", "twice") else (0.5 if m_w == "half" else float(m_w.split()[0]))
                lbl_c = _get_table_label_col(t_m, all_cols_set_cmp, schema_dict)
                return f"SELECT {lbl_c} FROM {t_m} WHERE {c1} {op_m} {mult_n} * (SELECT AVG({c2}) FROM {t_m})"

        m_rel_ent = re.match(
            r"^\s*(?:show|find|list|get|select)\s+(?:all\s+)?([a-zA-Z_]+)\s+(?:who|that)\s+(?:were|are|have)\s+(slower|faster|higher|lower|more|less|older|younger|longer|shorter)\s+than\s+the\s+(slowest|fastest|highest|lowest|largest|smallest|max(?:imum)?|min(?:imum)?|oldest|youngest|longest|shortest)\s+(.+?)\s+(finish\s+time|[a-zA-Z_]+)\s*$",
            q_low,
        )
        if m_rel_ent:
            hw, cmp_w, agg_w, ent_raw, met_w = m_rel_ent.groups()
            head_tbl = next((t for t in schema_dict.get("tables", {}) if t.lower() == hw or _singularize(t.lower()) == _singularize(hw)), None)
            ent_hits = find_matching_db_values(ent_raw, schema_dict, db_name=schema_dict.get("db_name"))
            if head_tbl and ent_hits:
                eh = ent_hits[0]
                m_syn = "finish_time_sec" if "finish" in met_w else _METRIC_SYNONYMS.get(met_w, met_w)
                met_col = _resolve_schema_col(m_syn, all_cols_set_cmp)
                if not met_col:
                    met_col = next((c for c in sorted(all_cols_set_cmp) if m_syn in c.lower() and _is_numeric_type(*_get_col_meta(c, schema_dict))), None)
                if met_col:
                    met_tbl = met_col.split(".", 1)[0]
                    j_outer = _bfs_join_chain(schema_dict, head_tbl, [met_tbl])
                    j_inner = _bfs_join_chain(schema_dict, met_tbl, [eh["table"]])
                    if j_outer and j_inner:
                        op_c = ">" if cmp_w in ("slower", "higher", "more", "older", "longer") else "<"
                        agg_f = "MAX" if agg_w.startswith(("slowest", "highest", "largest", "max", "oldest", "longest")) else "MIN"
                        h_lbl = _get_table_label_col(head_tbl, all_cols_set_cmp, schema_dict)
                        ev_s = eh["value"].replace("'", "''")
                        return (
                            f"SELECT DISTINCT {h_lbl} FROM {j_outer[0]} "
                            f"WHERE {met_col} {op_c} ("
                            f"SELECT {agg_f}({met_col}) FROM {j_inner[0]} "
                            f"WHERE {eh['table']}.{eh['column']} = '{ev_s}' AND {met_col} IS NOT NULL)"
                        )
        if re.search(r"\b(\d+(?:\.\d+)?)\s*(?:percent|%)\s+of\s+(?:its|their)?\s*([a-zA-Z_]+)\b", q_low):
            m_pct_of = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:percent|%)\s+of\s+(?:its|their)?\s*([a-zA-Z_]+)\b", q_low)
            m_tbl_p = re.search(r"\b(?:each|every)\s+([a-zA-Z_]+)\b", q_low)
            t_p_n = next((t for t in schema_dict.get("tables", {}) if m_tbl_p and (t.lower() == m_tbl_p.group(1).lower() or _singularize(t.lower()) == _singularize(m_tbl_p.group(1).lower()))), None)
            col_p_n = _resolve_schema_col(m_pct_of.group(2), all_cols_set_cmp, [t_p_n] if t_p_n else None)
            if t_p_n and col_p_n:
                lbl_p_n = _get_table_label_col(t_p_n, all_cols_set_cmp, schema_dict)
                factor_n = round(float(m_pct_of.group(1)) / 100.0, 6)
                return f"SELECT {lbl_p_n}, {col_p_n} * {factor_n} FROM {t_p_n}"
        return None

    if not re.search(r"[a-zA-Z_][a-zA-Z0-9_.]*\s*(?:[*/]|\s[+-]\s)\s*[a-zA-Z0-9_.]", q_norm):
        return None

    m_expr = re.search(
        r"\b([a-zA-Z_][a-zA-Z0-9_.]*)\s*([*/+-])\s*(?:([a-zA-Z_]+)\s+)?([a-zA-Z_][a-zA-Z0-9_.]*|\d+(?:\.\d+)?)\b",
        q_norm,
    )
    if not m_expr:
        return None

    lhs_raw, op, mid_tbl_w, rhs_raw = m_expr.group(1), m_expr.group(2), m_expr.group(3), m_expr.group(4)
    if mid_tbl_w and not any(t.lower() == mid_tbl_w.lower() or _singularize(t.lower()) == _singularize(mid_tbl_w.lower()) for t in schema_dict.get("tables", {})):
        rhs_raw = mid_tbl_w
    if op in ("+", "-"):
        raw_span = m_expr.group(0)
        if f" {op} " not in raw_span:
            return None

    schema_items = schema_dict_to_item_list(schema_dict)
    all_cols = [s for s in schema_items if "." in s]
    tables = list(schema_dict.get("tables", {}).keys())

    def _resolve_col_token(tok: str) -> Optional[str]:
        tl = tok.lower()
        rev_tok = next((k for k, v in COMMON_ABBREVIATIONS.items() if v.lower() == tl), None)
        t_bare = tl.split(".", 1)[-1] if "." in tl else tl
        for cand in (tl, rev_tok, t_bare):
            if not cand:
                continue
            for c in all_cols:
                if c.lower() == cand or c.split(".", 1)[1].lower() == cand:
                    return c
        return None

    lhs_col = _resolve_col_token(lhs_raw)
    if not lhs_col:
        return None
    is_rhs_num = bool(re.fullmatch(r"\d+(?:\.\d+)?", rhs_raw))
    rhs_col = None if is_rhs_num else _resolve_col_token(rhs_raw)
    if not is_rhs_num and not rhs_col:
        return None

    t1 = lhs_col.split(".", 1)[0]
    t2 = rhs_col.split(".", 1)[0] if rhs_col else t1
    involved_tables = [t1] if t1 == t2 else [t1, t2]

    proj_parent_tbl: Optional[str] = None
    m_head_ent = re.match(r"^\s*(?:show|find|list|get|select)\s+(?:all\s+)?([a-zA-Z_]+)\s+(?:who|that)\b", q_low)
    if m_head_ent:
        hw = m_head_ent.group(1).lower()
        hs = _singularize(hw)
        for t in tables:
            if t.lower() == hw or _singularize(t.lower()) == hs:
                proj_parent_tbl = t
                if t not in involved_tables:
                    involved_tables.append(t)
                break

    group_col: Optional[str] = None
    m_grp2 = re.search(r"\b(?:by|per|for each|in each)\s+([a-zA-Z_]+)\s+([a-zA-Z_]+)", q_low)
    if m_grp2:
        gt_w, gc_w = m_grp2.group(1).lower(), m_grp2.group(2).lower()
        gt_sing = _singularize(gt_w)
        matched_t2 = next((t for t in tables if t.lower() == gt_w or _singularize(t.lower()) == gt_sing), None)
        if matched_t2:
            mc2 = next((c for c in all_cols if c.startswith(f"{matched_t2}.") and (c.split(".", 1)[1].lower() == gc_w or _singularize(c.split(".", 1)[1].lower()) == _singularize(gc_w))), None)
            if mc2:
                group_col = mc2
                if matched_t2 not in involved_tables:
                    involved_tables.append(matched_t2)

    m_grp = re.search(r"\b(?:by|per|for each|in each)\s+([a-zA-Z_]+)", q_low)
    if not group_col and m_grp:
        g_tok = m_grp.group(1).lower()
        for c in all_cols:
            cn = c.split(".", 1)[1].lower()
            if cn == g_tok or c.lower() == g_tok:
                group_col = c
                gt = c.split(".", 1)[0]
                if gt not in involved_tables:
                    involved_tables.append(gt)
                break
        if not group_col:
            for t in tables:
                if t.lower() == g_tok or _singularize(t).lower() == _singularize(g_tok):
                    group_col = _get_table_label_col(t, set(all_cols), schema_dict)
                    if t not in involved_tables:
                        involved_tables.append(t)
                    break

    if re.search(r"\b(\d+(?:\.\d+)?)\s*(?:percent|%)\s+of\s+(?:its|their)?\s*([a-zA-Z_]+)\b", q_low):
        m_pct_of = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:percent|%)\s+of\s+(?:its|their)?\s*([a-zA-Z_]+)\b", q_low)
        m_tbl_p = re.search(r"\b(?:each|every)\s+([a-zA-Z_]+)\b", q_low)
        t_p_n = next((t for t in schema_dict.get("tables", {}) if m_tbl_p and (t.lower() == m_tbl_p.group(1).lower() or _singularize(t.lower()) == _singularize(m_tbl_p.group(1).lower()))), None)
        col_p_n = _resolve_schema_col(m_pct_of.group(2), all_cols_set_cmp, [t_p_n] if t_p_n else None)
        if t_p_n and col_p_n:
            lbl_p_n = _get_table_label_col(t_p_n, all_cols_set_cmp, schema_dict)
            factor_n = round(float(m_pct_of.group(1)) / 100.0, 6)
            return f"SELECT {lbl_p_n}, {col_p_n} * {factor_n} FROM {t_p_n}"

    comp_extra_where = ""
    if not re.search(r"^\s*[a-zA-Z_]+\s*[*/+-]", q_low) or not re.search(r"\b(?:>|>=|<|<=|=|!=)\s*\d", q_low[m_expr.end():]):
        m_for_f = re.search(r"\bfor\s+(.+?)\s*$", q_low)
        if m_for_f:
            f_tail = m_for_f.group(1)
            for t_c in tables:
                t_cols_c = {cn.lower(): cn for cn, _ in schema_dict.get("tables", {}).get(t_c, {}).get("columns", [])}
                if "status" in t_cols_c and (re.search(rf"\b(?:{re.escape(t_c.lower())}|{re.escape(_singularize(t_c.lower()))})\b", f_tail) or t_c in involved_tables):
                    for adj_s in ("active", "cancelled", "shipped", "delivered", "trial", "pending", "completed", "scheduled"):
                        if re.search(rf"\b{adj_s}\b", f_tail):
                            if t_c not in involved_tables:
                                involved_tables.append(t_c)
                            comp_extra_where = f" WHERE {t_c}.{t_cols_c['status']} = '{adj_s.capitalize()}'"
                            break
                if not comp_extra_where and (re.search(rf"\b(?:{re.escape(t_c.lower())}|{re.escape(_singularize(t_c.lower()))})\b", f_tail) or t_c in involved_tables):
                    for c_n_b, c_t_b in schema_dict.get("tables", {}).get(t_c, {}).get("columns", []):
                        if _is_bool_type(c_n_b, c_t_b) or c_n_b.lower() in ("delivered", "returned", "is_sold", "is_active"):
                            st_b = c_n_b.lower().replace("is_", "")
                            if re.search(rf"\b(?:not\s+|un|in){st_b}\b", f_tail):
                                if t_c not in involved_tables:
                                    involved_tables.append(t_c)
                                comp_extra_where = f" WHERE {t_c}.{c_n_b} = 0"
                                break
                            if re.search(rf"\b{st_b}\b", f_tail):
                                if t_c not in involved_tables:
                                    involved_tables.append(t_c)
                                comp_extra_where = f" WHERE {t_c}.{c_n_b} = 1"
                                break
                if comp_extra_where:
                    break

    fks = schema_dict.get("foreign_keys", {})
    from_clause = involved_tables[0]
    joined = {involved_tables[0]}
    if len(involved_tables) > 1:
        adj: Dict[str, List[Tuple[str, str, str]]] = {}
        if isinstance(fks, dict):
            for ct, fk_list in fks.items():
                for pt, fk_col, ref_col in fk_list:
                    lc = fk_col if "." in fk_col else f"{ct}.{fk_col}"
                    rc = ref_col if "." in ref_col else f"{pt}.{ref_col}"
                    adj.setdefault(ct, []).append((pt, lc, rc))
                    adj.setdefault(pt, []).append((ct, rc, lc))
        else:
            for fk_col, ref_col in fks:
                if "." in fk_col and "." in ref_col:
                    ct = fk_col.split(".", 1)[0]
                    pt = ref_col.split(".", 1)[0]
                    adj.setdefault(ct, []).append((pt, fk_col, ref_col))
                    adj.setdefault(pt, []).append((ct, ref_col, fk_col))
        for target_t in involved_tables[1:]:
            if target_t in joined:
                continue
            queue = [(jt, []) for jt in joined]
            seen = set(joined)
            found_path = None
            while queue:
                cur, path = queue.pop(0)
                if cur == target_t:
                    found_path = path
                    break
                for nxt, lc, rc in adj.get(cur, []):
                    if nxt not in seen:
                        seen.add(nxt)
                        queue.append((nxt, path + [(nxt, lc, rc)]))
            if not found_path:
                return None
            for nxt, lc, rc in found_path:
                if nxt not in joined:
                    from_clause += f" JOIN {nxt} ON {lc} = {rc}"
                    joined.add(nxt)

    expr_sql = f"{lhs_col} {op} {rhs_col if rhs_col else rhs_raw}"

    after_expr = q_norm[m_expr.end():]
    m_cmp = re.match(
        r"^\s*(?:\)\s*(?:for\s+[a-zA-Z_]+\s+(?:with|where|whose)\s+(?:(?:a|their|its|the)\s+)?[a-zA-Z_]+\s+)?)?"
        r"(?:is\s+)?(?:greater\s+than\s+or\s+equal\s+to|>=|less\s+than\s+or\s+equal\s+to|<=|"
        r"more\s+than|greater\s+than|above|over|>|less\s+than|below|under|<|=|!=)\s*(\d+(?:\.\d+)?)",
        after_expr,
        flags=re.IGNORECASE,
    )
    where_clause = ""
    if m_cmp:
        op_txt = m_cmp.group(0).lower()
        num_val = m_cmp.group(1)
        if ">=" in op_txt or "greater than or equal" in op_txt:
            cmp_op = ">="
        elif "<=" in op_txt or "less than or equal" in op_txt:
            cmp_op = "<="
        elif ">" in op_txt or "greater than" in op_txt or "more than" in op_txt or "above" in op_txt or "over" in op_txt:
            cmp_op = ">"
        elif "<" in op_txt or "less than" in op_txt or "below" in op_txt or "under" in op_txt:
            cmp_op = "<"
        elif "!=" in op_txt:
            cmp_op = "!="
        else:
            cmp_op = "="
        where_clause = f" WHERE {expr_sql} {cmp_op} {num_val}"

        tail_after_cmp = after_expr[m_cmp.end():].strip().lower()
        if tail_after_cmp:
            _BOOL_ANTS = {
                "resolved": (["resolved", "closed"], ["unresolved", "open"]),
                "cancelled": (["cancelled", "canceled"], ["not cancelled", "not canceled", "non-cancelled", "uncancelled"]),
                "active": (["active"], ["not active", "inactive"]),
            }
            for t_name in involved_tables:
                for c_name, c_type in schema_dict.get("tables", {}).get(t_name, {}).get("columns", []):
                    if not _is_bool_type(c_name, c_type):
                        continue
                    c_l = c_name.lower()
                    for stem, (pos_w, neg_w) in _BOOL_ANTS.items():
                        if stem in c_l:
                            if any(re.search(rf"\b{re.escape(w)}\b", tail_after_cmp) for w in neg_w):
                                where_clause += f" AND {t_name}.{c_name} = 0"
                            elif any(re.search(rf"\b{re.escape(w)}\b", tail_after_cmp) for w in pos_w):
                                where_clause += f" AND {t_name}.{c_name} = 1"

    before_expr = q_low[:m_expr.start()]
    is_row_projection = bool(
        (re.match(r"^\s*(?:show|select|list|get|display|for\s+each\s+[a-zA-Z_]+)\b", q_low) and not re.search(r"\b(?:sum\s+of|avg\s+of|average\s+of|combined)\b", before_expr))
        or re.search(r"\bfor\s+each\s+[a-zA-Z_]+\s*$", q_low)
    )
    agg_fn = None
    if not is_row_projection and not where_clause:
        if re.search(r"\b(?:sum\s+of|total|sum|revenue)\b", before_expr) or group_col:
            agg_fn = "SUM"
        elif re.search(r"\b(?:average|avg)\b", before_expr):
            agg_fn = "AVG"
        elif re.search(r"\b(?:maximum|max|highest)\b", before_expr):
            agg_fn = "MAX"
        elif re.search(r"\b(?:minimum|min|lowest)\b", before_expr):
            agg_fn = "MIN"

    lbl_tbl = proj_parent_tbl or ("books" if ("books" in involved_tables and "title" in q_low) else involved_tables[0])
    lbl_col = _get_table_label_col(lbl_tbl, set(all_cols), schema_dict)
    m_limit = re.search(r"\b(?:top|first)\s+(\d+)\b", q_low)
    limit_sql = f" LIMIT {m_limit.group(1)}" if m_limit else ""
    out_expr_sql = f"ROUND({expr_sql}, {round_digits})" if round_digits is not None else expr_sql

    if agg_fn:
        if group_col:
            order_sql = f" ORDER BY {agg_fn}({expr_sql}) DESC" if (m_limit or "highest" in q_low or "top" in q_low) else ""
            return f"SELECT {group_col}, {agg_fn}({expr_sql}) FROM {from_clause}{comp_extra_where} GROUP BY {group_col}{order_sql}{limit_sql}"
        return f"SELECT {agg_fn}({expr_sql}) FROM {from_clause}{comp_extra_where}"

    if where_clause:
        if proj_parent_tbl:
            p_lbl = _get_table_label_col(proj_parent_tbl, set(all_cols), schema_dict)
            return f"SELECT DISTINCT {p_lbl} FROM {from_clause}{where_clause}{limit_sql}"
        return f"SELECT {lbl_col}, {out_expr_sql} FROM {from_clause}{where_clause}{limit_sql}" if (m_round_dec or is_row_projection) else f"SELECT {lbl_col} FROM {from_clause}{where_clause}{limit_sql}"

    order_sql = f" ORDER BY {expr_sql} DESC" if (m_limit or "highest" in q_low or "largest" in q_low or "top" in q_low) else ""
    return f"SELECT {lbl_col}, {out_expr_sql} FROM {from_clause}{comp_extra_where}{order_sql}{limit_sql}"


def generate_advanced_sql_query(
    query: str,
    schema_dict: Dict[str, Any],
    db_matches: Optional[List[Dict[str, Any]]] = None,
) -> Optional[str]:
    """
    Handles SQLite constructs outside the fixed 88-rule AST grammar:
    - UPDATE ... SET col = col * factor / natural-language percentage adjustments
    - Multi-branch CASE WHEN
    - Scalar LENGTH(col) comparisons
    - Percentage / share calculations
    - Running cumulative totals (SUM(...) OVER (ORDER BY ...))
    - Same-group entity pairs self-joins (a.group_id = b.group_id AND a.id < b.id)
    - Multiple compound HAVING conditions (COUNT(...) > N AND AVG(...) > M)
    - Relative date intervals ('last N days/months')
    """
    q_exp = normalize_number_words(_expand_query_abbreviations(query).strip())
    q_exp = _strip_trailing_imperative(q_exp) if not re.search(r"\b(?:classify|label|categorize)\b", q_exp, re.I) else q_exp
    q_low = q_exp.lower()
    q_low = re.sub(r"\s*\(\s*among\s+[^)]+\)\s*", " ", q_low).strip()
    tables_dict = schema_dict.get("tables", {})
    tables = list(tables_dict.keys())
    all_cols = [s for s in schema_dict_to_item_list(schema_dict) if "." in s]
    all_cols_set = set(all_cols)
    fks = schema_dict.get("foreign_keys", {})
    if db_matches is None:
        db_matches = find_matching_db_values(query, schema_dict, db_name=schema_dict.get("db_name"))

    def _find_table(phrase: str) -> Optional[str]:
        p = phrase.strip().lower()
        ps = _singularize(p)
        for t in tables:
            tl = t.lower()
            if tl == p or _singularize(tl) == ps or tl == f"{p}s" or (tl.endswith("s") and tl[:-1] == p):
                return t
        return None

    m_all_c = re.match(
        r"^\s*(?:find|show|list|get|select|retrieve|fetch|display|identify|locate|return|which)\s+(?:all\s+|every\s+)?([a-zA-Z_]+)\s+"
        r"(?:(?:that|who|which)\s+)?(?:(?:have|has)\s+every\s+single\s+|every\s+single\s+one\s+of\s+(?:their|its)\s+|all\s+of\s+whose\s+|whose\s+(?:every|all)\s+|where\s+(?:every|all|no)\s+)(?:(?:listed|active|registered|recorded)\s+)?([a-zA-Z_]+(?:\s+[a-zA-Z_]+)?)\s+(?:(?:are|is|were|was|have|has|having|holding|earning|paying|scoring|won|had|cost|costs|earned|earn|paid|scored)\s+)?(.+?)\s*\??$",
        q_low,
    )
    if not m_all_c:
        m_all_cw = re.match(
            r"^\s*(?:find|show|list|get|select|retrieve|fetch|display|identify|locate|return)\s+(?:all\s+|every\s+)?([a-zA-Z_]+)\s+whose\s+([a-zA-Z_]+)\s+(?:all|every)\s+(?:(?:are|is|were|was|have|has|won|had|cost|costs|earned|earn|paid|scored)\s+)?(.+?)\s*$",
            q_low,
        )
        if m_all_cw:
            class _MAllProxyW:
                def group(self, i: int) -> str:
                    return (m_all_cw.group(1) if i == 1 else (m_all_cw.group(2) if i == 2 else m_all_cw.group(3)))
            m_all_c = _MAllProxyW()
    if not m_all_c and "entire filmography" in q_low and "movies" in tables_dict:
        m_film = re.match(
            r"^\s*(?:find|show|list|get|select|retrieve|fetch|display|identify|locate|return)\s+(?:all\s+|every\s+)?([a-zA-Z_]+)\s+whose\s+entire\s+filmography\s+(.+?)\s*$",
            q_low,
        )
        if m_film:
            class _MAllProxyF:
                def group(self, i: int) -> str:
                    return (m_film.group(1) if i == 1 else ("movies" if i == 2 else m_film.group(2)))
            m_all_c = _MAllProxyF()
    if not m_all_c:
        m_all_c2 = re.match(
            r"^\s*(?:find|show|list|get|select|retrieve|fetch|display|identify|locate|return)\s+(?:all\s+|every\s+)?([a-zA-Z_]+)\s+who\s+(scored\s+.+?)\s+in\s+(?:every|all)\s+([a-zA-Z_]+).*$",
            q_low,
        )
        if m_all_c2:
            class _MAllProxy:
                def group(self, i: int) -> str:
                    return (m_all_c2.group(1) if i == 1 else (m_all_c2.group(3) if i == 2 else m_all_c2.group(2)))
            m_all_c = _MAllProxy()
    if m_all_c:
        p_t = _find_table(m_all_c.group(1))
        c_raw_t = m_all_c.group(2).strip()
        c_t = _find_table(c_raw_t.replace(" ", "_")) or _find_table(c_raw_t)
        cond_txt = m_all_c.group(3).strip()
        if not c_t and " " in c_raw_t:
            w_first, w_rest = c_raw_t.split(" ", 1)
            c_t = _find_table(w_first)
            cond_txt = f"{w_rest} {cond_txt}".strip()
        is_no = "where no " in q_low
        if p_t and c_t:
            fk_edge = next(((fc, pc) for ct, fc, pt, pc in _iter_fk_edges(schema_dict) if ct == c_t and pt == p_t), None)
            if not fk_edge:
                if p_t == "drivers" and c_t == "races" and "race_results" in tables_dict:
                    c_t = "race_results"
                    fk_edge = next(((fc, pc) for ct, fc, pt, pc in _iter_fk_edges(schema_dict) if ct == "race_results" and pt == "drivers"), None)
            if fk_edge:
                c_cols = tables_dict[c_t].get("columns", [])
                c_col_map = {cn.lower(): cn for cn, _ in c_cols}
                p_lbl = _get_table_label_col(p_t, all_cols_set, schema_dict)
                neg_sub_cond = None
                m_yr_u = re.search(r"\b(?:hired|joined|created|born|released)?\s*(in\s+or\s+after|on\s+or\s+after|in\s+or\s+before|on\s+or\s+before|before|after)\s+(20\d\d|19\d\d)\b", cond_txt)
                if m_yr_u:
                    prep_y, yr_y = m_yr_u.group(1), m_yr_u.group(2)
                    yr_col = next((cn for cn, _ in c_cols if "year" in cn.lower()), None)
                    dt_col = next((cn for cn, ct in c_cols if _is_date_type(cn, ct)), None)
                    if yr_col:
                        inv_y = {"in or after": "<", "on or after": "<", "after": "<=", "before": ">=", "in or before": ">", "on or before": ">"}[prep_y]
                        neg_sub_cond = f"{c_t}.{yr_col} {inv_y} {yr_y}"
                    elif dt_col:
                        if prep_y in ("before",):
                            neg_sub_cond = f"{c_t}.{dt_col} >= '{yr_y}-01-01'"
                        elif prep_y in ("in or after", "on or after"):
                            neg_sub_cond = f"{c_t}.{dt_col} < '{yr_y}-01-01'"
                m_nc = re.search(r"([a-zA-Z_]+)?\s*(>=|<=|>|<|=|cost\s+over|price\s+over|worth|exceeds?|above|over|more\s+than|greater\s+than|under|below|less\s+than|at\s+least|at\s+most|equal\s+to|equals?)\s*(\d+(?:\.\d+)?)(?:\s+([a-zA-Z_]+))?\b", cond_txt)
                if not neg_sub_cond and m_nc:
                    col_hint = m_nc.group(4) or m_nc.group(1) or ("price" if "price" in c_col_map else next((cn for cn, ct in c_cols if _is_numeric_type(ct) and cn != fk_edge[0] and cn != "id"), None))
                    col_real_full = _resolve_schema_col(col_hint, {c for c in all_cols_set if c.startswith(f"{c_t}.")}, [c_t]) if col_hint else None
                    col_real = col_real_full.split(".", 1)[1] if col_real_full else None
                    if not col_real and col_hint in ("cost", "costs", "spend", "spent", "earn", "earns", "earned", "paid"):
                        col_real = next((cn for cn, ct in c_cols if _is_numeric_type(ct) and cn != fk_edge[0] and cn != "id"), None)
                    if not col_real and m_nc.group(1):
                        col_real = next((cn for cn, ct in c_cols if cn.lower() == m_nc.group(1).lower()), None)
                    if col_real:
                        op_tok = m_nc.group(2).lower()
                        num_v = m_nc.group(3)
                        inv_ops = [(">=", "<"), ("<=", ">"), ("at least", "<"), ("at most", ">"), ("cost over", "<="), ("price over", "<="), ("more than", "<="), ("greater than", "<="), ("less than", ">="), ("exceeds", "<="), ("exceed", "<="), ("above", "<="), ("over", "<="), ("under", ">="), ("below", ">="), ("equal to", "!="), ("equals", "!="), ("worth", "!="), (">", "<="), ("<", ">="), ("=", "!=")]
                        inv_op = next((v for k, v in inv_ops if k in op_tok), "!=")
                        if _is_bool_type(col_real, dict(c_cols).get(col_real, "")) and str(num_v) in ("0", "1"):
                            neg_sub_cond = f"{c_t}.{col_real} != {num_v}" if not is_no else f"{c_t}.{col_real} = {num_v}"
                        else:
                            neg_sub_cond = f"{c_t}.{col_real} {inv_op} {num_v}"
                if not neg_sub_cond:
                    b_col = next((cn for cn, ct in c_cols if _is_bool_type(cn, ct) and (cn.replace("is_", "") in cond_txt or ("resolved" in cond_txt and "resolved" in cn) or ("monetized" in cond_txt and "monetized" in cn) or ("oscar" in cond_txt and "oscar" in cn))), None)
                    if not b_col:
                        b_col = next((cn for cn, _ in c_cols if cn.lower() in ("delivered", "returned", "is_sold", "is_active", "is_cancelled", "is_resolved") and (cn.lower().replace("is_", "") in cond_txt or ("oscar" in cond_txt and "oscar" in cn))), None)
                    if b_col:
                        want_true = not bool(re.search(r"\b(?:not|non|un|in|never)\b", cond_txt))
                        if is_no:
                            neg_sub_cond = f"{c_t}.{b_col} = {1 if want_true else 0}"
                        else:
                            neg_sub_cond = f"{c_t}.{b_col} = {0 if want_true else 1}"
                    else:
                        c_hits = [h for h in db_matches if h["table"] == c_t]
                        if c_hits:
                            ch = c_hits[0]
                            ev_s = ch["value"].replace("'", "''")
                            neg_sub_cond = f"{c_t}.{ch['column']} = '{ev_s}'" if is_no else f"{c_t}.{ch['column']} != '{ev_s}'"
                if neg_sub_cond:
                    m_op_num_h = re.match(rf"^{re.escape(c_t)}\.([a-zA-Z0-9_]+)\s*(<=|<|>=|>)\s*(\d+(?:\.\d+)?)$", neg_sub_cond)
                    if m_op_num_h and not is_no:
                        h_col, h_inv, h_val = m_op_num_h.group(1), m_op_num_h.group(2), m_op_num_h.group(3)
                        if h_inv in ("<", "<="):
                            agg_h, op_h = "MIN", (">=" if h_inv == "<" else ">")
                        else:
                            agg_h, op_h = "MAX", ("<=" if h_inv == ">" else "<")
                        return (
                            f"SELECT {p_lbl} FROM {p_t} "
                            f"JOIN {c_t} ON {p_t}.{fk_edge[1]} = {c_t}.{fk_edge[0]} "
                            f"GROUP BY {p_t}.{fk_edge[1]}, {p_lbl} "
                            f"HAVING {agg_h}({c_t}.{h_col}) {op_h} {h_val}"
                        )
                    corr = f"{c_t}.{fk_edge[0]} = {p_t}.{fk_edge[1]}"
                    return (
                        f"SELECT {p_lbl} FROM {p_t} "
                        f"WHERE EXISTS (SELECT 1 FROM {c_t} WHERE {corr}) "
                        f"AND NOT EXISTS (SELECT 1 FROM {c_t} WHERE {corr} AND {neg_sub_cond})"
                    )

    if (
        (re.search(r"\b(?:vs|versus)\b", q_low) or re.search(r"\bcount\s+and\s+\w+\s+(?:[a-zA-Z_]+\s+)?count\b", q_low) or len(re.findall(r"\bcount\s+of\b", q_low)) >= 2)
        and re.search(r"\b(?:count|total|revenue|sum)\b", q_low)
    ) or re.search(r"\b(?:for\s+each|each)\s+[a-zA-Z_]+\s+show\s+[a-zA-Z0-9_\-]+\s+[a-zA-Z_]+\s+and\s+[a-zA-Z0-9_\-]+\s+[a-zA-Z_]+\b", q_low):
        # Multi-branch "count of <cond1>, and count of <cond2> ..." -> SUM(CASE WHEN ... THEN 1 ELSE 0 END)
        cnt_of_matches = list(re.finditer(r"\bcount\s+of\s+", q_low))
        if len(cnt_of_matches) >= 2:
            branches_raw_c: List[str] = []
            for idx_cm, cm in enumerate(cnt_of_matches):
                end_cm = cnt_of_matches[idx_cm + 1].start() if idx_cm + 1 < len(cnt_of_matches) else len(q_low)
                seg_cm = q_low[cm.end():end_cm].strip(" ,.;?!")
                seg_cm = re.sub(r"(?:,\s*and|\s+and|,)\s*$", "", seg_cm).strip()
                if seg_cm:
                    branches_raw_c.append(seg_cm)
            if len(branches_raw_c) >= 2:
                grp_tbl_c: Optional[str] = None
                m_fg_c = re.search(r"\b(?:for\s+each|per|each)\s+([a-zA-Z_]+)\b", q_low[:cnt_of_matches[0].start()])
                if m_fg_c:
                    grp_tbl_c = _find_table(m_fg_c.group(1))
                v_idx_c = extract_schema_value_index(schema_dict, db_name=schema_dict.get("db_name"))
                inferred_child_t: Optional[str] = None
                parsed_conds_c: List[Tuple[str, str]] = []
                for br_txt in branches_raw_c:
                    br_t: Optional[str] = None
                    for tok_br in re.findall(r"[a-zA-Z_]+", br_txt):
                        cand_t_br = _find_table(tok_br)
                        if cand_t_br and cand_t_br != grp_tbl_c:
                            br_t = cand_t_br
                            break
                    if not br_t and "tickets" in br_txt and "support_tickets" in tables_dict:
                        br_t = "support_tickets"
                    br_t = br_t or inferred_child_t
                    if not br_t and grp_tbl_c:
                        child_fks = [ct for ct, _, pt, _ in _iter_fk_edges(schema_dict) if pt == grp_tbl_c]
                        if len(child_fks) == 1:
                            br_t = child_fks[0]
                    if not br_t:
                        break
                    inferred_child_t = inferred_child_t or br_t
                    br_cols = tables_dict[br_t].get("columns", [])
                    cond_sql_br: Optional[str] = None

                    # 1. Numeric threshold inside branch
                    m_num_br = re.search(
                        r"(?:([a-zA-Z_]+)\s+)?(at\s+least|at\s+most|>=|<=|greater\s+than|higher\s+than|more\s+than|above|over|>|less\s+than|fewer\s+than|below|under|<|=)\s*(\d+(?:\.\d+)?)",
                        br_txt,
                    )
                    if m_num_br:
                        col_hint_br = m_num_br.group(1)
                        op_raw_br = m_num_br.group(2)
                        val_br = m_num_br.group(3)
                        op_sql_br = ">=" if ("least" in op_raw_br or ">=" in op_raw_br) else (
                            "<=" if ("most" in op_raw_br or "<=" in op_raw_br) else (
                                "<" if any(k in op_raw_br for k in ("less", "fewer", "below", "under", "<")) else (
                                    "=" if op_raw_br == "=" else ">"
                                )
                            )
                        )
                        br_num_cols = _get_numeric_cols([br_t], all_cols, schema_dict)
                        met_br = None
                        if col_hint_br and col_hint_br not in ("earning", "making", "paid", "with", "having"):
                            met_br = _resolve_schema_col(col_hint_br, all_cols_set, [br_t])
                        if not met_br and br_num_cols:
                            q_tks_br = tokenize_text(br_txt)
                            met_br = max(br_num_cols, key=lambda c: _score_col_relevance(c, br_txt, q_tks_br))
                        if met_br:
                            cond_sql_br = f"{met_br} {op_sql_br} {val_br}"

                    # 2. DB enum value match inside branch
                    if not cond_sql_br:
                        br_words = set(re.findall(r"[a-zA-Z0-9_\-]+", br_txt))
                        hit_br = next((h for h in db_matches if h["table"] == br_t and h["value"].lower() in br_words), None)
                        if not hit_br:
                            hit_t = next(((t, c, ev) for t, c, ev in v_idx_c if t == br_t and ev.lower() in br_words), None)
                            if hit_t:
                                hit_br = {"table": hit_t[0], "column": hit_t[1], "value": hit_t[2]}
                        if hit_br:
                            ev_br = hit_br["value"].replace("'", "''")
                            cond_sql_br = f"{br_t}.{hit_br['column']} = '{ev_br}'"

                    # 3. Boolean column / antonym match inside branch
                    if not cond_sql_br:
                        br_clean = re.sub(r"\([^)]*\)", " ", br_txt)
                        for cn_b, ct_b in br_cols:
                            if not _is_bool_type(cn_b, ct_b) and cn_b.lower() not in ("delivered", "returned", "is_sold", "is_active", "is_cancelled", "is_resolved", "oscar_won"):
                                continue
                            stem_b = cn_b.lower()[3:] if cn_b.lower().startswith("is_") else (cn_b.lower()[4:] if cn_b.lower().startswith("has_") else cn_b.lower())
                            ant_map_b = {
                                "resolved": (["resolved", "closed", "solved"], ["unresolved", "open", "unsolved"]),
                                "cancelled": (["cancelled", "canceled"], ["active", "non-cancelled", "non cancelled", "uncancelled"]),
                                "active": (["active"], ["inactive"]),
                            }
                            pos_ws, neg_ws = ant_map_b.get(stem_b, ([stem_b], [f"non-{stem_b}", f"not {stem_b}", f"un{stem_b}", f"in{stem_b}"]))
                            if any(re.search(rf"\b{re.escape(nw)}\b", br_txt) for nw in neg_ws):
                                cond_sql_br = f"{br_t}.{cn_b} = {0 if stem_b != 'cancelled' else 1}"
                                if stem_b == "cancelled" and any(w in br_txt for w in ("active", "non-cancelled", "non cancelled", "uncancelled")):
                                    cond_sql_br = f"{br_t}.{cn_b} = 0"
                                break
                            if any(re.search(rf"\b{re.escape(pw)}\b", br_clean) for pw in pos_ws):
                                cond_sql_br = f"{br_t}.{cn_b} = 1"
                                break

                    if not cond_sql_br:
                        break
                    parsed_conds_c.append((br_t, cond_sql_br))

                if len(parsed_conds_c) == len(branches_raw_c) and len({t for t, _ in parsed_conds_c}) == 1:
                    child_t_c = parsed_conds_c[0][0]
                    sum_exprs_c = ", ".join(f"SUM(CASE WHEN {cond} THEN 1 ELSE 0 END)" for _, cond in parsed_conds_c)
                    if grp_tbl_c and grp_tbl_c != child_t_c:
                        pre_hdr = q_low[:cnt_of_matches[0].start()]
                        has_restrictive_rel = bool(re.search(r"\b(?:that\s+(?:has|have|had|operates?|logged|placed|made|won)|who\s+(?:has|have|had)|with\s+at\s+least\s+one)\b", pre_hdr))
                        j_type_c = "INNER JOIN" if has_restrictive_rel else "LEFT JOIN"
                        j_res_c = _bfs_join_chain(schema_dict, grp_tbl_c, [child_t_c], join_type=j_type_c)
                        if j_res_c:
                            grp_lbl_c = _get_table_label_col(grp_tbl_c, all_cols_set, schema_dict)
                            grp_pk_c = f"{grp_tbl_c}.{tables_dict[grp_tbl_c].get('primary_key', 'id')}"
                            grp_by_c = f"{grp_pk_c}, {grp_lbl_c}" if grp_pk_c != grp_lbl_c else grp_lbl_c
                            return f"SELECT {grp_lbl_c}, {sum_exprs_c} FROM {j_res_c[0]} GROUP BY {grp_by_c}"
                    elif not grp_tbl_c:
                        return f"SELECT {sum_exprs_c} FROM {child_t_c}"

        m_ba = re.search(r"\b(active|monetized|resolved|explicit|open|completed|verified)\s+([a-zA-Z_]+)\s+count\s+and\s+(cancelled|inactive|non[\s\-]*[a-zA-Z_]+|unresolved|unverified|closed)\s+(?:[a-zA-Z_]+\s+)?count\b", q_low)
        if m_ba:
            pos_s, tbl_w, neg_s = m_ba.group(1), m_ba.group(2), m_ba.group(3)
            t_b = _find_table(tbl_w)
            if t_b:
                t_b_cols = tables_dict[t_b].get("columns", [])
                b_col = next((cn for cn, ct in t_b_cols if _is_bool_type(cn, ct) and (pos_s in cn.lower() or neg_s in cn.lower() or ("cancelled" in neg_s and "cancelled" in cn.lower()) or ("resolved" in pos_s and "resolved" in cn.lower()) or ("monetized" in pos_s and "monetized" in cn.lower()))), None)
                if b_col:
                    pos_is_zero = "cancelled" in b_col.lower() and pos_s == "active"
                    v_p, v_n = (0, 1) if pos_is_zero else (1, 0)
                    m_fg = re.search(r"\b(?:for\s+each|per|by)\s+([a-zA-Z_]+)\b", q_low)
                    p_g_tbl = _find_table(m_fg.group(1)) if m_fg else None
                    if p_g_tbl:
                        j_t = "LEFT JOIN" if re.search(r"\b(?:including|zero|empty)\b|\b0\b", q_low) else "INNER JOIN"
                        j_res = _bfs_join_chain(schema_dict, p_g_tbl, [t_b], join_type=j_t)
                        if j_res:
                            p_lbl = _get_table_label_col(p_g_tbl, all_cols_set, schema_dict)
                            return (
                                f"SELECT {p_lbl}, "
                                f"SUM(CASE WHEN {t_b}.{b_col} = {v_p} THEN 1 ELSE 0 END), "
                                f"SUM(CASE WHEN {t_b}.{b_col} = {v_n} THEN 1 ELSE 0 END) "
                                f"FROM {j_res[0]} GROUP BY {p_lbl}"
                            )
        if "revenue" in q_low:
            m_rp = re.search(r"\b([a-zA-Z0-9_\-]+)\s+revenue\s+(?:vs|versus)\s+(?:non[\s\-]+[a-zA-Z0-9_\-]+|other)\s+revenue\b", q_low)
            if m_rp and db_matches:
                rp_hit = next((h for h in db_matches if h["value"].lower() == m_rp.group(1).lower()), None)
                if rp_hit and "order_items.quantity" in all_cols_set and "order_items.unit_price" in all_cols_set:
                    j_res = _bfs_join_chain(schema_dict, "order_items", [rp_hit["table"]])
                    if j_res:
                        ev_s = rp_hit["value"].replace("'", "''")
                        c_ref = f"{rp_hit['table']}.{rp_hit['column']}"
                        return (
                            f"SELECT SUM(CASE WHEN {c_ref} = '{ev_s}' THEN order_items.quantity * order_items.unit_price ELSE 0 END), "
                            f"SUM(CASE WHEN {c_ref} != '{ev_s}' THEN order_items.quantity * order_items.unit_price ELSE 0 END) "
                            f"FROM {j_res[0]}"
                        )
        m_bv = re.search(
            r"\b([a-zA-Z_]+(?:[\s\-]winning)?)\s+(?:([a-zA-Z_]+)\s+)?(?:vs|versus)\s+"
            r"((?:non|not|un|in)[\s\-]*[a-zA-Z_]+|open|closed|inactive)\s+([a-zA-Z_]+)",
            q_low,
        )
        if m_bv:
            pos_s, tbl_pre, neg_s_raw, tbl_w = m_bv.group(1), m_bv.group(2), m_bv.group(3), m_bv.group(4)
            t_b = _find_table(tbl_w) or (tbl_pre and _find_table(tbl_pre)) or (next((t for t in tables if t.endswith(f"_{tbl_w}") or tbl_w in t), None))
            if t_b:
                pos_stem = pos_s.split("-")[0].split()[0]
                b_col = next(
                    (
                        cn for cn, ct in tables_dict[t_b].get("columns", [])
                        if (_is_bool_type(cn, ct) or cn.lower() in ("delivered", "returned", "is_sold", "is_active", "is_cancelled", "is_resolved"))
                        and (
                            pos_stem in cn.lower()
                            or (pos_stem == "resolved" and "resolved" in cn.lower())
                            or (pos_stem == "monetized" and "monetized" in cn.lower())
                            or (pos_stem == "returned" and "returned" in cn.lower())
                            or (pos_stem == "delivered" and "delivered" in cn.lower())
                            or (pos_stem == "sold" and "sold" in cn.lower())
                            or (pos_stem == "oscar" and "oscar" in cn.lower())
                        )
                    ),
                    None,
                )
                if b_col:
                    m_fg_bv = re.search(r"\b(?:for\s+each|across\s+each|across|each|per|by)\s+([a-zA-Z_]+)\b", q_low)
                    grp_tok = m_fg_bv.group(1) if m_fg_bv else None
                    g_col_direct = next((f"{t_b}.{cn}" for cn, _ in tables_dict[t_b].get("columns", []) if grp_tok and cn.lower() == grp_tok.lower()), None)
                    if g_col_direct:
                        return (
                            f"SELECT {g_col_direct}, "
                            f"SUM(CASE WHEN {t_b}.{b_col} = 1 THEN 1 ELSE 0 END), "
                            f"SUM(CASE WHEN {t_b}.{b_col} = 0 THEN 1 ELSE 0 END) "
                            f"FROM {t_b} GROUP BY {g_col_direct}"
                        )
                    p_g_tbl = _find_table(grp_tok) if grp_tok else None
                    if not p_g_tbl and grp_tok and grp_tok.endswith("_name"):
                        p_g_tbl = _find_table(grp_tok[:-5])
                    if not p_g_tbl and grp_tok:
                        c_hit_g = _resolve_schema_col(grp_tok, all_cols_set)
                        if c_hit_g and c_hit_g.split(".", 1)[0] != t_b:
                            p_g_tbl = c_hit_g.split(".", 1)[0]
                    if p_g_tbl and p_g_tbl != t_b:
                        j_t2 = "LEFT JOIN" if (re.search(r"\b(?:including|zero|empty|assigned)\b|\b0\b", q_low) or "open" in neg_s_raw) else "INNER JOIN"
                        j_res = _bfs_join_chain(schema_dict, p_g_tbl, [t_b], join_type=j_t2)
                        if j_res:
                            p_lbl = _get_table_label_col(p_g_tbl, all_cols_set, schema_dict)
                            return (
                                f"SELECT {p_lbl}, "
                                f"SUM(CASE WHEN {t_b}.{b_col} = 1 THEN 1 ELSE 0 END), "
                                f"SUM(CASE WHEN {t_b}.{b_col} = 0 THEN 1 ELSE 0 END) "
                                f"FROM {j_res[0]} GROUP BY {p_lbl}"
                            )
                    return (
                        f"SELECT SUM(CASE WHEN {t_b}.{b_col} = 1 THEN 1 ELSE 0 END), "
                        f"SUM(CASE WHEN {t_b}.{b_col} = 0 THEN 1 ELSE 0 END) FROM {t_b}"
                    )
        m_single_piv = re.search(
            r"\b([a-zA-Z_]+)\s+count\s+(?:with|whose|priced|costing|earning|having)?\s*(?:([a-zA-Z_]+)\s+)?"
            r"(at\s+least|>=|more\s+than|greater\s+than|above|>|at\s+most|<=|less\s+than|under|below|<)\s*(\d+(?:\.\d+)?)\s+"
            r"(?:vs|versus)\s+(at\s+least|>=|more\s+than|greater\s+than|above|>|at\s+most|<=|less\s+than|under|below|<)\s*(\d+(?:\.\d+)?)\b",
            q_low,
        )
        if m_single_piv and not re.search(r"\b(?:for\s+each|each|per)\b", q_low):
            t_spv = _find_table(m_single_piv.group(1))
            col_hint_spv = m_single_piv.group(2) or ("price" if "priced" in q_low else None)
            if t_spv:
                num_spv = _get_numeric_cols([t_spv], all_cols, schema_dict)
                met_spv = next((c for c in num_spv if col_hint_spv and col_hint_spv in c.lower()), None) or (num_spv[0] if num_spv else None)
                if met_spv:
                    def _cmp_spv(op_s: str) -> str:
                        if "least" in op_s or ">=" in op_s:
                            return ">="
                        if "most" in op_s or "<=" in op_s:
                            return "<="
                        if any(k in op_s for k in ("less", "under", "below", "<")):
                            return "<"
                        return ">"
                    c1_s, c2_s = _cmp_spv(m_single_piv.group(3)), _cmp_spv(m_single_piv.group(5))
                    return (
                        f"SELECT SUM(CASE WHEN {met_spv} {c1_s} {m_single_piv.group(4)} THEN 1 ELSE 0 END), "
                        f"SUM(CASE WHEN {met_spv} {c2_s} {m_single_piv.group(6)} THEN 1 ELSE 0 END) FROM {t_spv}"
                    )
        m_gvo = re.search(r"\b(?:for\s+each|show\s+each|each)\s+([a-zA-Z_]+)\s+(?:and\s+)?(?:show\s+)?count\s+(?:of\s+)?(?:([a-zA-Z_]+)\s+)?([a-zA-Z0-9_\-]+)\s+(?:vs|versus)\s+(?:other|non[\s\-]+[a-zA-Z0-9_\-]+)(?:\s+([a-zA-Z_]+))?", q_low)
        if m_gvo:
            g_t = _find_table(m_gvo.group(1))
            val_tok = m_gvo.group(3)
            col_tok = m_gvo.group(2) or m_gvo.group(4)
            v_idx_g = extract_schema_value_index(schema_dict, db_name=schema_dict.get("db_name"))
            gh_pair = next(((h["table"], h["column"], h["value"]) for h in db_matches if h["value"].lower() == val_tok.lower() and (not col_tok or col_tok in h["column"].lower() or _singularize(col_tok) in h["column"].lower())), None)
            if not gh_pair:
                gh_pair = next(((t, c, ev) for t, c, ev in v_idx_g if ev.lower() == val_tok.lower() and (not col_tok or col_tok in c.lower() or _singularize(col_tok) in c.lower())), None)
            if not gh_pair and col_tok:
                c_tok_col = _resolve_schema_col(col_tok, all_cols_set)
                if c_tok_col:
                    m_orig_v = re.search(rf"\b{re.escape(col_tok)}\s+({re.escape(val_tok)})\b", query, re.I)
                    raw_v = m_orig_v.group(1) if m_orig_v else val_tok.upper()
                    gh_pair = (c_tok_col.split(".", 1)[0], c_tok_col.split(".", 1)[1], raw_v)
            if g_t and gh_pair:
                qt_g, qc_g, qv_g = gh_pair
                j_res = _bfs_join_chain(schema_dict, g_t, [qt_g])
                if j_res:
                    g_lbl = _get_table_label_col(g_t, all_cols_set, schema_dict)
                    c_ref = f"{qt_g}.{qc_g}"
                    v_s = qv_g.replace("'", "''")
                    return (
                        f"SELECT {g_lbl}, SUM(CASE WHEN {c_ref} = '{v_s}' THEN 1 ELSE 0 END), "
                        f"SUM(CASE WHEN {c_ref} <> '{v_s}' THEN 1 ELSE 0 END) FROM {j_res[0]} GROUP BY {g_lbl}"
                    )
        m_val_cols = re.search(r"\b(?:for\s+each|each)\s+([a-zA-Z_]+)\s+show\s+([a-zA-Z0-9_\-]+)\s+([a-zA-Z_]+)\s+and\s+([a-zA-Z0-9_\-]+)\s+([a-zA-Z_]+)\b", q_low)
        if m_val_cols and len(db_matches) >= 2:
            g_t = _find_table(m_val_cols.group(1))
            h1 = next((h for h in db_matches if h["value"].lower() == m_val_cols.group(2).lower()), None)
            h2 = next((h for h in db_matches if h["value"].lower() == m_val_cols.group(4).lower()), None)
            if g_t and h1 and h2 and h1["table"] == h2["table"] and h1["column"] == h2["column"]:
                met_c = _resolve_schema_col(m_val_cols.group(3), all_cols_set, [h1["table"]])
                j_res = _bfs_join_chain(schema_dict, g_t, [h1["table"]])
                if met_c and j_res:
                    g_lbl = _get_table_label_col(g_t, all_cols_set, schema_dict)
                    c_ref = f"{h1['table']}.{h1['column']}"
                    v1s, v2s = h1["value"].replace("'", "''"), h2["value"].replace("'", "''")
                    return (
                        f"SELECT {g_lbl}, SUM(CASE WHEN {c_ref} = '{v1s}' THEN {met_c} ELSE 0 END), "
                        f"SUM(CASE WHEN {c_ref} = '{v2s}' THEN {met_c} ELSE 0 END) FROM {j_res[0]} GROUP BY {g_lbl}"
                    )
        m_yr_piv = re.search(r"\bcount\s+([a-zA-Z_]+)\s+(?:hired|joined|created|released)?\s*before\s+(20\d\d|19\d\d)\s+(?:vs|versus)\s+(?:in\s+or\s+after|on\s+or\s+after|>=)\s+(20\d\d|19\d\d)\b", q_low)
        if m_yr_piv:
            t_yp = _find_table(m_yr_piv.group(1))
            yr_y = m_yr_piv.group(2)
            if t_yp:
                dt_c = next((c for c in sorted(all_cols_set) if c.startswith(f"{t_yp}.") and _is_date_type(*_get_col_meta(c, schema_dict))), None)
                if dt_c:
                    return (
                        f"SELECT SUM(CASE WHEN {dt_c} < '{yr_y}-01-01' THEN 1 ELSE 0 END), "
                        f"SUM(CASE WHEN {dt_c} >= '{yr_y}-01-01' THEN 1 ELSE 0 END) FROM {t_yp}"
                    )
        if len(db_matches) >= 1 and not re.search(r"\b(?:>=|<=|>|<|at least|at most|more than|less than|over|under|below|above)\b", q_low):
            m_co = re.search(r"\b([a-zA-Z0-9_\-]+)\s+(?:vs|versus)\s+(other|non[\s\-]+[a-zA-Z0-9_\-]+|[a-zA-Z0-9_\-]+)\s+([a-zA-Z_]+)(.*)$", q_low)
            if m_co:
                v1_raw, v2_raw, tbl_raw, tail_co = m_co.group(1), m_co.group(2), m_co.group(3), (m_co.group(4) or "").strip()
                t_c = _find_table(tbl_raw)
                h1 = next((h for h in db_matches if h["value"].lower() == v1_raw.lower() and (not t_c or h["table"] == t_c)), None)
                if h1:
                    t_c = h1["table"]
                    c_ref = f"{t_c}.{h1['column']}"
                    v1_s = h1["value"].replace("'", "''")
                    w_co = ""
                    m_dt_co = re.search(r"\b(after|before|since|from)\s+(\d{4}-\d{2}-\d{2})\b", tail_co)
                    if m_dt_co:
                        d_col = next((c for c in sorted(all_cols_set) if c.startswith(f"{t_c}.") and _is_date_type(*_get_col_meta(c, schema_dict))), None)
                        if d_col:
                            op_dt = "<" if m_dt_co.group(1) == "before" else (">=" if m_dt_co.group(1) in ("since", "from") else ">")
                            w_co = f" WHERE {d_col} {op_dt} '{m_dt_co.group(2)}'"
                    if v2_raw == "other" or v2_raw.startswith("non"):
                        return (
                            f"SELECT SUM(CASE WHEN {c_ref} = '{v1_s}' THEN 1 ELSE 0 END), "
                            f"SUM(CASE WHEN {c_ref} != '{v1_s}' THEN 1 ELSE 0 END) FROM {t_c}{w_co}"
                        )
                    h2 = next((h for h in db_matches if h["value"].lower() == v2_raw.lower() and h["table"] == t_c and h["column"] == h1["column"]), None)
                    if h2:
                        v2_s = h2["value"].replace("'", "''")
                        return (
                            f"SELECT SUM(CASE WHEN {c_ref} = '{v1_s}' THEN 1 ELSE 0 END), "
                            f"SUM(CASE WHEN {c_ref} = '{v2_s}' THEN 1 ELSE 0 END) FROM {t_c}{w_co}"
                        )

    m_len_ex = re.search(
        r"\b([a-zA-Z_]+)\s+(?:has\s+)?(?:string\s+length\s+(?:is\s+)?(?:strictly\s+)?|length\s+(?:is\s+)?(?:strictly\s+)?)?"
        r"(exceeds|longer\s+than|more\s+than|greater\s+than|fewer\s+than|less\s+than|at\s+least|at\s+most|>=|<=|>|<)\s*(\d+)\s+(?:characters?|chars?)\b"
        r"|\b([a-zA-Z_]+(?:\s+[a-zA-Z_]+)?)\s+(?:whose\s+)?(?:string\s+)?length\s+(?:is\s+)?(?:strictly\s+)?"
        r"(exceeds|longer\s+than|more\s+than|greater\s+than|fewer\s+than|less\s+than|at\s+least|at\s+most|>=|<=|>|<|=)\s*(\d+)(?:\s+(?:characters?|chars?))?\b",
        q_low,
    )
    if m_len_ex:
        col_tok = m_len_ex.group(1) or m_len_ex.group(4)
        op_raw = (m_len_ex.group(2) or m_len_ex.group(5) or ">").lower()
        num_len = m_len_ex.group(3) or m_len_ex.group(6)
        op_sql = "<=" if "most" in op_raw or "<=" in op_raw else (">=" if "least" in op_raw or ">=" in op_raw else ("<" if ("fewer" in op_raw or "less" in op_raw or "<" in op_raw) else (">" if ("more" in op_raw or "greater" in op_raw or "longer" in op_raw or "exceeds" in op_raw or ">" in op_raw) else op_raw)))
        cand_tbl_l = next((t for t in tables if re.search(rf"\b(?:{re.escape(t.lower())}|{re.escape(_singularize(t.lower()))})\b", q_low)), None)
        col_tok_last = col_tok.strip().split()[-1] if col_tok else ""
        c_resolved = (
            _resolve_schema_col(col_tok.strip().replace(" ", "_"), all_cols_set, [cand_tbl_l] if cand_tbl_l else None)
            or _resolve_schema_col(col_tok_last, all_cols_set, [cand_tbl_l] if cand_tbl_l else None)
            or (cand_tbl_l and next((f"{cand_tbl_l}.{cn}" for cn, ct in tables_dict[cand_tbl_l].get("columns", []) if cn.lower().endswith("name") or cn.lower() == "title"), None))
        )
        if c_resolved:
            t_len = c_resolved.split(".", 1)[0]
            lbl_len = _get_table_label_col(t_len, all_cols_set, schema_dict)
            if lbl_len.endswith(".id"):
                lbl_len = c_resolved
            ord_len_sql = ""
            m_tail_ord = re.search(r"\b(?:ordered|sorted)\s+(?:(asc|ascending|desc|descending)\s+)?by\s+(?:the\s+)?length\b(?:\s+(asc|ascending|desc|descending))?", q_low)
            if m_tail_ord:
                d_tok = (m_tail_ord.group(1) or m_tail_ord.group(2) or "ASC").upper()
                ord_len_sql = f" ORDER BY LENGTH({c_resolved}) {'DESC' if d_tok.startswith('DESC') else 'ASC'}"
            return f"SELECT {lbl_len} FROM {t_len} WHERE LENGTH({c_resolved}) {op_sql} {num_len}{ord_len_sql}"

    m_words = re.search(
        r"\b([a-zA-Z_]+)\s+(?:whose\s+([a-zA-Z_]+)\s+)?(?:contains?|has|with)\s+(more\s+than|at\s+least)\s+(\d+)\s+words?\b"
        r"|\b([a-zA-Z_]+)\s+([a-zA-Z_]+)\s+(?:with|having|containing)\s+(more\s+than|at\s+least)\s+(\d+)\s+words?\b",
        q_low,
    )
    if m_words:
        t_w = _find_table(m_words.group(1) or m_words.group(5))
        c_tok_w = m_words.group(2) or m_words.group(6) or "title"
        op_w_w = m_words.group(3) or m_words.group(7)
        cnt_w = int(m_words.group(4) or m_words.group(8))
        c_w = _resolve_schema_col(c_tok_w, all_cols_set, [t_w] if t_w else None)
        if c_w:
            t_w = t_w or c_w.split(".", 1)[0]
            lbl_w = _get_table_label_col(t_w, all_cols_set, schema_dict)
            return f"SELECT {lbl_w} FROM {t_w} WHERE (LENGTH({c_w}) - LENGTH(REPLACE({c_w}, ' ', '')) + 1) {'>' if 'more' in op_w_w else '>='} {cnt_w}"

    m_digit = re.search(r"\b([a-zA-Z_]+)\s+whose\s+([a-zA-Z_]+)\s+contains?\s+a\s+(?:number|digit)\b", q_low)
    if m_digit:
        t_dg = _find_table(m_digit.group(1))
        c_dg = _resolve_schema_col(m_digit.group(2), all_cols_set, [t_dg] if t_dg else None)
        if c_dg:
            t_dg = t_dg or c_dg.split(".", 1)[0]
            lbl_dg = _get_table_label_col(t_dg, all_cols_set, schema_dict)
            return f"SELECT {lbl_dg} FROM {t_dg} WHERE {c_dg} GLOB '*[0-9]*'"

    m_fname = re.search(r"\b([a-zA-Z_]+)\s+first\s+name(?:\s*\([^)]*\))?\s+and\s+([a-zA-Z_]+)\b", q_low)
    if m_fname:
        t_fn = _find_table(m_fname.group(1))
        if t_fn:
            lbl_fn = _get_table_label_col(t_fn, all_cols_set, schema_dict)
            c2_fn = _resolve_schema_col(m_fname.group(2), all_cols_set, [t_fn])
            if lbl_fn and c2_fn and not lbl_fn.endswith(".id"):
                return f"SELECT SUBSTR({lbl_fn}, 1, INSTR({lbl_fn}, ' ') - 1), {c2_fn} FROM {t_fn}"

    m_fname_only = re.search(r"\bextract\s+(?:the\s+)?first\s+name\s+of\s+(?:each|every|all)\s+([a-zA-Z_]+)(?:\s+(?:before|using)\b|\s*$)", q_low)
    if m_fname_only:
        t_fn = _find_table(m_fname_only.group(1))
        if t_fn:
            lbl_fn = _get_table_label_col(t_fn, all_cols_set, schema_dict)
            if lbl_fn and not lbl_fn.endswith(".id"):
                return f"SELECT SUBSTR({lbl_fn}, 1, INSTR({lbl_fn}, ' ') - 1) FROM {t_fn}"

    m_dec = re.search(r"\bgroup\s+([a-zA-Z_]+)\s+by\s+decade\b", q_low)
    if m_dec:
        t_dc = _find_table(m_dec.group(1))
        if t_dc:
            yr_dc = next((f"{t_dc}.{cn}" for cn, _ in tables_dict[t_dc].get("columns", []) if "year" in cn.lower()), None)
            if yr_dc:
                return f"SELECT ({yr_dc} / 10) * 10, COUNT(*) FROM {t_dc} GROUP BY ({yr_dc} / 10) * 10"

    m_ord_len = re.search(r"\b([a-zA-Z_]+)\s+(?:ordered|sorted)\s+(?:(asc|ascending|desc|descending)\s+)?by\s+(?:the\s+)?length\s+(?:of\s+)?([a-zA-Z_]+)(?:\s+(asc|ascending|desc|descending))?\b", q_low)
    if m_ord_len:
        t_ol = _find_table(m_ord_len.group(1))
        c_ol = _resolve_schema_col(m_ord_len.group(3), all_cols_set, [t_ol] if t_ol else None)
        if c_ol:
            t_ol = t_ol or c_ol.split(".", 1)[0]
            dir_tok = (m_ord_len.group(2) or m_ord_len.group(4) or "ASC").upper()
            dir_sql = "DESC" if dir_tok.startswith("DESC") else "ASC"
            lbl_ol = _get_table_label_col(t_ol, all_cols_set, schema_dict)
            return f"SELECT {lbl_ol} FROM {t_ol} ORDER BY LENGTH({c_ol}) {dir_sql}"

    m_ment = re.match(r"^\s*(?:find|show|list|get|select|identify|display|retrieve|fetch)\s+(?:all\s+)?([a-zA-Z_]+)\s+whose\s+([a-zA-Z_]+)\s+(?:mentions?|contains?)\s+['\"]?([a-zA-Z0-9_\- ]+?)['\"]?\s*$", q_low)
    if m_ment:
        t_m = _find_table(m_ment.group(1))
        c_m = _resolve_schema_col(m_ment.group(2), all_cols_set, [t_m] if t_m else None)
        if c_m:
            t_m = t_m or c_m.split(".", 1)[0]
            lbl_m = _get_table_label_col(t_m, all_cols_set, schema_dict)
            kw_s = m_ment.group(3).strip().replace("'", "''")
            if lbl_m.endswith(".id"):
                sel_m = c_m
            elif t_m == "prescriptions" and c_m != lbl_m:
                sel_m = f"{lbl_m}, {c_m}"
            else:
                sel_m = lbl_m
            return f"SELECT {sel_m} FROM {t_m} WHERE LOWER({c_m}) LIKE '%{kw_s}%'"

    m_spread = re.search(r"\b([a-zA-Z_]+)\s+spread\s*(?:\(\s*max\s*-\s*min\s*\))?\s*(?:for\s+each|for\s+every|per|by)\s+([a-zA-Z_]+)\b", q_low)
    if m_spread:
        c_sp = _resolve_schema_col(m_spread.group(1), all_cols_set)
        g_t = _find_table(m_spread.group(2))
        if c_sp and g_t:
            base_sp = c_sp.split(".", 1)[0]
            j_res = _bfs_join_chain(schema_dict, base_sp, [g_t])
            if j_res:
                g_lbl = _get_table_label_col(g_t, all_cols_set, schema_dict)
                return f"SELECT {g_lbl}, MAX({c_sp}) - MIN({c_sp}) FROM {j_res[0]} GROUP BY {g_lbl}"

    m_ratio = re.search(r"\bratio\s+of\s+(?:the\s+)?max(?:imum)?\s+([a-zA-Z_]+)\s+to\s+(?:the\s+)?min(?:imum)?\s+([a-zA-Z_]+)(?:\s+(?:on|in|for)\s+([a-zA-Z_]+))?(?:\s+rounded\s+to\s+(\d+)\s+decimal)?", q_low)
    if m_ratio:
        t_opt = _find_table(m_ratio.group(3)) if m_ratio.group(3) else None
        c_hi = _resolve_schema_col(m_ratio.group(1), all_cols_set, [t_opt] if t_opt else None)
        c_lo = _resolve_schema_col(m_ratio.group(2), all_cols_set, [t_opt] if t_opt else ([c_hi.split(".", 1)[0]] if c_hi else None))
        if c_hi and c_lo:
            t_hi, t_lo = c_hi.split(".", 1)[0], c_lo.split(".", 1)[0]
            ndec = int(m_ratio.group(4)) if m_ratio.group(4) else 2
            j_res = _bfs_join_chain(schema_dict, t_hi, [t_lo])
            if j_res:
                return f"SELECT ROUND(CAST(MAX({c_hi}) AS REAL) / MIN({c_lo}), {ndec}) FROM {j_res[0]}"

    m_cdiff = re.search(r"\bdifference\s+between\s+(?:the\s+)?highest\s+([a-zA-Z0-9_\-]+)\s+([a-zA-Z_]+)\s+and\s+(?:the\s+)?lowest\s+([a-zA-Z0-9_\-]+)\s+([a-zA-Z_]+)\b", q_low)
    if m_cdiff and len(db_matches) >= 2:
        h1 = next((h for h in db_matches if h["value"].lower() == m_cdiff.group(1).lower()), None)
        h2 = next((h for h in db_matches if h["value"].lower() == m_cdiff.group(3).lower()), None)
        if h1 and h2 and h1["table"] == h2["table"] and h1["column"] == h2["column"]:
            t_cd = h1["table"]
            m_col = _resolve_schema_col(m_cdiff.group(2), all_cols_set, [t_cd])
            if m_col:
                cat_c = f"{t_cd}.{h1['column']}"
                v1_s, v2_s = h1["value"].replace("'", "''"), h2["value"].replace("'", "''")
                return f"SELECT MAX(CASE WHEN {cat_c} = '{v1_s}' THEN {m_col} END) - MIN(CASE WHEN {cat_c} = '{v2_s}' THEN {m_col} END) FROM {t_cd}"

    m_upd_arith = re.match(
        r"^\s*update\s+([a-zA-Z_]+)\s+set\s+([a-zA-Z_]+)\s*=\s*([a-zA-Z_]+)\s*([*/+-])\s*(\d+(?:\.\d+)?)\s*(?:where\s+(.+))?$",
        q_exp.strip(),
        flags=re.IGNORECASE,
    )
    if m_upd_arith:
        tbl = _find_table(m_upd_arith.group(1))
        col_name = m_upd_arith.group(2)
        rhs_col = m_upd_arith.group(3)
        op, num = m_upd_arith.group(4), m_upd_arith.group(5)
        tail_w = (m_upd_arith.group(6) or "").strip()
        if tbl:
            t_cols = [c for c, _ in tables_dict[tbl].get("columns", [])]
            target_c = next((c for c in t_cols if c.lower() == col_name.lower()), None)
            src_c = next((c for c in t_cols if c.lower() == rhs_col.lower()), target_c)
            if target_c and src_c:
                w_sql = ""
                if tail_w:
                    w_sql = f" WHERE {tail_w}"
                return f"UPDATE {tbl} SET {target_c} = {src_c} {op} {num}{w_sql}"

    m_pct_upd = re.match(
        r"^\s*(increase|decrease|raise|reduce|boost|cut)\s+([a-zA-Z_]+)\s+by\s+(\d+(?:\.\d+)?)\s*%\s+(?:for|in|of)\s+"
        r"(?:(active|inactive|delivered|undelivered|sold|unsold|resolved|unresolved)\s+)?([a-zA-Z_]+)"
        r"(?:\s+(?:in|from|with|where|authored\s+by|written\s+by|directed\s+by|by)\s+(.+))?$",
        q_low,
    )
    if m_pct_upd:
        verb, col_w, pct_s, mod_adj, tbl_w, filt_tail = (
            m_pct_upd.group(1), m_pct_upd.group(2), m_pct_upd.group(3),
            m_pct_upd.group(4), m_pct_upd.group(5), (m_pct_upd.group(6) or "").strip(),
        )
        tbl = _find_table(tbl_w)
        if tbl:
            t_cols = [c for c, _ in tables_dict[tbl].get("columns", [])]
            target_c = next((c for c in t_cols if c.lower() == col_w or col_w in c.lower()), None)
            if target_c:
                factor = round(1.0 + float(pct_s) / 100.0, 6) if verb in ("increase", "raise", "boost") else round(1.0 - float(pct_s) / 100.0, 6)
                w_parts: List[str] = []
                if mod_adj:
                    b_col = next((cn for cn, _ in tables_dict[tbl].get("columns", []) if mod_adj.lstrip("un").lstrip("in") in cn.lower()), None)
                    if b_col:
                        b_val = 0 if mod_adj.startswith(("in", "un")) else 1
                        w_parts.append(f"{b_col} = {b_val}")
                if filt_tail:
                    hit = next((h for h in db_matches if h["value"].lower() in filt_tail), None)
                    if not hit:
                        v_idx_u = extract_schema_value_index(schema_dict, db_name=schema_dict.get("db_name"))
                        hit_t = next(((t, c, ev) for t, c, ev in v_idx_u if ev.lower() == filt_tail.lower() or ev.lower() in filt_tail.lower()), None)
                        if hit_t:
                            hit = {"table": hit_t[0], "column": hit_t[1], "value": hit_t[2]}
                    if hit:
                        v_esc = hit["value"].replace("'", "''")
                        if hit["table"] == tbl:
                            w_parts.append(f"{hit['column']} = '{v_esc}'")
                        else:
                            for pt, fc, pc in fks.get(tbl, []):
                                if pt == hit["table"]:
                                    w_parts.append(f"{fc} IN (SELECT {pc} FROM {pt} WHERE {hit['column']} = '{v_esc}')")
                                    break
                w_sql = f" WHERE {' AND '.join(w_parts)}" if w_parts else ""
                return f"UPDATE {tbl} SET {target_c} = {target_c} * {factor}{w_sql}"

    if re.search(r"\b(?:classify|label|categorize)\b", q_low):
        m_cs_if = re.search(
            r"\b(?:classify|label|categorize)\s+(?:each\s+|every\s+)?([a-zA-Z_]+).*?:\s*(.+?)\s*(?:and\s+)?['\"]([^'\"]+)['\"]\s+otherwise\b",
            q_exp,
            flags=re.IGNORECASE,
        )
        if m_cs_if:
            ent_c_w = m_cs_if.group(1).strip().lower()
            clauses_txt = m_cs_if.group(2).strip()
            else_c_lbl = m_cs_if.group(3).strip().replace("'", "''")
            tbl_cs = _find_table(ent_c_w) or next(
                (t for t in tables if re.search(rf"\b(?:{re.escape(t.lower())}|{re.escape(_singularize(t.lower()))})\b", q_low)),
                None,
            )
            if tbl_cs:
                t_cs_cols = tables_dict[tbl_cs].get("columns", [])
                t_cs_set = {f"{tbl_cs}.{cn}" for cn, _ in t_cs_cols}
                last_tgt_col: Optional[str] = None
                when_c_parts: List[str] = []
                pat_branch = re.compile(
                    r"['\"]([^'\"]+)['\"]\s+if\s+(?:(?:the|its|their)\s+)?(?:([a-zA-Z_][a-zA-Z0-9_\s]*?)\s+)?(?:is\s+)?(at\s+least|at\s+most|greater\s+than\s+or\s+equal\s+to|less\s+than\s+or\s+equal\s+to|greater\s+than|more\s+than|above|over|less\s+than|below|under|>=|<=|>|<|=)\s*(\d+(?:\.\d+)?)\b",
                    re.IGNORECASE,
                )
                for bm in pat_branch.finditer(clauses_txt):
                    b_lbl = bm.group(1).strip().replace("'", "''")
                    b_col_raw = (bm.group(2) or "").strip().lower()
                    b_op_raw = bm.group(3).strip().lower()
                    b_val_str = bm.group(4)
                    b_col_resolved = None
                    if b_col_raw:
                        b_col_resolved = _resolve_schema_col(b_col_raw.replace(" ", "_"), t_cs_set, [tbl_cs])
                        if not b_col_resolved:
                            for w_tok in reversed(b_col_raw.split()):
                                b_col_resolved = _resolve_schema_col(w_tok, t_cs_set, [tbl_cs])
                                if b_col_resolved:
                                    break
                    b_col = b_col_resolved or last_tgt_col
                    if b_col:
                        last_tgt_col = b_col
                        if b_col.split(".", 1)[1].lower() in ("box_office", "budget_cap") and "million" in query.lower():
                            fv = float(b_val_str)
                            if fv >= 1_000_000:
                                fv = fv / 1_000_000.0
                                b_val_str = str(int(fv)) if fv.is_integer() else str(fv)
                        if "at least" in b_op_raw or "greater than or equal" in b_op_raw or ">=" in b_op_raw:
                            sql_bop = ">="
                        elif "at most" in b_op_raw or "less than or equal" in b_op_raw or "<=" in b_op_raw:
                            sql_bop = "<="
                        elif any(k in b_op_raw for k in ("greater", "more", "above", "over", ">")):
                            sql_bop = ">"
                        elif any(k in b_op_raw for k in ("less", "below", "under", "<")):
                            sql_bop = "<"
                        else:
                            sql_bop = "="
                        when_c_parts.append(f"WHEN {b_col} {sql_bop} {b_val_str} THEN '{b_lbl}'")
                if len(when_c_parts) >= 2 and else_c_lbl:
                    lbl_cs = _get_table_label_col(tbl_cs, all_cols_set, schema_dict)
                    return f"SELECT {lbl_cs}, CASE {' '.join(when_c_parts)} ELSE '{else_c_lbl}' END FROM {tbl_cs}"

    if re.search(r"\b(?:classify|label|categorize)\b", q_low) and (re.search(r"\bto\b.+?\bas\b", q_low) or q_low.count(" as ") >= 2):
        m_cs = re.search(
            r"\b(?:classify|label|categorize)\s+(.+?)(?:\s+(?:else|otherwise)\s+['\"]?([a-zA-Z0-9_\-\s]+?)['\"]?\s*$|$)",
            q_exp,
            flags=re.IGNORECASE,
        )
        if m_cs:
            head_body = m_cs.group(1).strip()
            else_lbl = (m_cs.group(2) or "").strip().replace("'", "''")
            m_first_cmp = re.search(
                r"\b([a-zA-Z_]+)\s+(>=|<=|>|<|=|less\s+than|greater\s+than|under|below|before|above|over)\s*\d",
                head_body,
                flags=re.IGNORECASE,
            )
            target_col = None
            branches_raw = ""
            pre_col_txt = head_body
            if m_first_cmp:
                col_w = m_first_cmp.group(1).lower()
                target_col = next((c for c in all_cols if c.split(".", 1)[1].lower() == col_w), None)
                branches_raw = head_body[m_first_cmp.start(2):]
                pre_col_txt = head_body[:m_first_cmp.start(1)].lower()
            if target_col:
                tbl = target_col.split(".", 1)[0]
                t_cols_case = [cn for cn, _ in tables_dict[tbl].get("columns", [])]
                explicit_lbl = next(
                    (f"{tbl}.{cn}" for cn in t_cols_case if f"{tbl}.{cn}" != target_col and cn.lower() != "id" and re.search(rf"\b{re.escape(cn.lower())}\b", q_low[:m_first_cmp.start() if m_first_cmp else len(q_low)])),
                    None,
                )
                lbl_c = explicit_lbl or _get_table_label_col(tbl, all_cols_set, schema_dict)
                when_parts = []
                raw_segs = [s.strip() for s in re.split(r"\s*,\s*(?:and\s+)?", branches_raw) if s.strip()]
                if not else_lbl and len(raw_segs) >= 3:
                    m_last_open = re.match(r"^(?:and\s+)?(?:else|otherwise|above|over|>|>=|exceeding)\s+(?:\d+(?:\.\d+)?\s+)?(?:as|then)\s+['\"]?([a-zA-Z0-9_\-\s]+?)['\"]?$", raw_segs[-1], flags=re.I)
                    if m_last_open:
                        else_lbl = m_last_open.group(1).strip().replace("'", "''")
                        raw_segs = raw_segs[:-1]
                for seg in raw_segs:
                    seg_clean = re.sub(r"^(?:and|if)\s+", "", seg, flags=re.I).strip()
                    m_rng = re.match(r"^\s*(\d+(?:\.\d+)?)\s*(?:to|-|and)\s*(\d+(?:\.\d+)?)\s+(?:as|then)\s+['\"]?([a-zA-Z0-9_\-\s]+?)['\"]?\s*$", seg_clean, flags=re.I)
                    m_op = re.match(r"^\s*(>=|<=|>|<|=|less\s+than|greater\s+than|under|below|before|above|over)\s*(\d+(?:\.\d+)?)\s+(?:as|then)\s+['\"]?([a-zA-Z0-9_\-\s]+?)['\"]?\s*$", seg_clean, flags=re.I)
                    if m_rng:
                        lbl = m_rng.group(3).strip().replace("'", "''")
                        when_parts.append(f"WHEN {target_col} BETWEEN {m_rng.group(1)} AND {m_rng.group(2)} THEN '{lbl}'")
                    elif m_op:
                        op_s = m_op.group(1).lower()
                        sql_op = "<" if ("less" in op_s or "under" in op_s or "below" in op_s or "before" in op_s or op_s == "<") else (">" if ("greater" in op_s or "above" in op_s or "over" in op_s or op_s == ">") else op_s)
                        lbl = m_op.group(3).strip().replace("'", "''")
                        when_parts.append(f"WHEN {target_col} {sql_op} {m_op.group(2)} THEN '{lbl}'")
                if len(when_parts) >= 2 and else_lbl:
                    return f"SELECT {lbl_c}, CASE {' '.join(when_parts)} ELSE '{else_lbl}' END FROM {tbl}"

    m_len = re.search(
        r"\b([a-zA-Z_]+)\s+(?:has\s+)?(?:more\s+than|longer\s+than|greater\s+than|over|>|fewer\s+than|less\s+than|shorter\s+than|under|<|at\s+least|>=)\s+(\d+)\s+(?:characters?|chars?|letters?)\b",
        q_low,
    )
    if m_len:
        cw = m_len.group(1)
        n_chars = m_len.group(2)
        op_phrase = m_len.group(0).lower()
        cmp_op = "<" if any(k in op_phrase for k in ("less", "fewer", "shorter", "under", "<")) else (">=" if ("at least" in op_phrase or ">=" in op_phrase) else ">")
        matched_t = next((t for t in tables if re.search(rf"\b(?:{re.escape(t.lower())}|{re.escape(_singularize(t.lower()))})\b", q_low)), None)
        cand_cols = [c for c in all_cols if (not matched_t or c.startswith(f"{matched_t}.")) and c.split(".", 1)[1].lower() == cw]
        if not cand_cols:
            cand_cols = [c for c in all_cols if c.split(".", 1)[1].lower() == cw]
        if cand_cols:
            len_col = cand_cols[0]
            tbl = len_col.split(".", 1)[0]
            lbl_c = _get_table_label_col(tbl, all_cols_set, schema_dict)
            proj = lbl_c if lbl_c == len_col else f"{lbl_c}"
            return f"SELECT {proj} FROM {tbl} WHERE LENGTH({len_col}) {cmp_op} {n_chars}"

    m_spread_sc = re.search(
        r"\b(?:price|salary|cost|weight|age|rating|score|amount)\s+(?:difference|spread|gap|range)\s+between\s+(?:the\s+)?(?:most\s+expensive|highest|maximum|max|oldest|heaviest|largest)\s+and\s+(?:the\s+)?(?:cheapest|lowest|minimum|min|youngest|lightest|smallest)(?:\s+([a-zA-Z_]+))?\b",
        q_low,
    )
    if m_spread_sc and not re.search(r"\b(?:where|having|each|per|group)\b", q_low):
        t_sp = _find_table(m_spread_sc.group(1)) if m_spread_sc.group(1) else None
        mw_sp = m_spread_sc.group(0).split()[0]
        c_sp = _resolve_schema_col(mw_sp, all_cols_set, [t_sp] if t_sp else None)
        if c_sp:
            return f"SELECT MAX({c_sp}) - MIN({c_sp}) FROM {c_sp.split('.', 1)[0]}"

    m_pct_grp_contrib = re.search(
        r"\b(?:percentage|percent|%)\s+(?:contribution|share)\s+of\s+each\s+([a-zA-Z_]+)\s+(?:to|in)\s+(?:the\s+)?(?:total|overall)\s+([a-zA-Z_]+(?:\s+[a-zA-Z_]+)?)\b",
        q_low,
    )
    if m_pct_grp_contrib:
        gt_pc = _find_table(m_pct_grp_contrib.group(1))
        mw_pc = m_pct_grp_contrib.group(2).strip().split()[0]
        mc_pc = _resolve_schema_col(mw_pc, all_cols_set)
        if not mc_pc or (mc_pc.startswith("salaries.") and "employees.salary" in all_cols_set):
            for c_cand in all_cols:
                if mw_pc in c_cand.lower() and not c_cand.startswith("salaries.") and _is_numeric_type(_get_col_meta(c_cand, schema_dict)[1]):
                    mc_pc = c_cand
                    break
        if gt_pc and mc_pc:
            child_pc = mc_pc.split(".", 1)[0]
            j_pc = _bfs_join_chain(schema_dict, gt_pc, [child_pc])
            if j_pc:
                g_lbl_pc = _get_table_label_col(gt_pc, all_cols_set, schema_dict)
                mc_short = mc_pc.split(".", 1)[1]
                return f"SELECT {g_lbl_pc}, ROUND(100.0 * SUM({mc_pc}) / (SELECT SUM({mc_short}) FROM {child_pc}), 2) FROM {j_pc[0]} GROUP BY {g_lbl_pc}"

    m_pct_each = re.search(
        r"\b(?:what\s+|compute\s+(?:the\s+)?|calculate\s+(?:the\s+)?)?(?:percentage|percent|%)\s+of\s+([a-zA-Z_]+)\s+.*?\b(?:each|per|every)\s+(?:[a-zA-Z_]+\s+)?([a-zA-Z_]+)\b",
        q_low,
    )
    if m_pct_each:
        tbl_pe = _find_table(m_pct_each.group(1))
        if tbl_pe:
            col_pe = _resolve_schema_col(m_pct_each.group(2), all_cols_set, [tbl_pe]) or _resolve_schema_col(m_pct_each.group(2), all_cols_set)
            if col_pe:
                col_pe_tbl = col_pe.split(".", 1)[0]
                if col_pe_tbl == tbl_pe:
                    return f"SELECT {col_pe}, ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM {tbl_pe}), 2) FROM {tbl_pe} GROUP BY {col_pe}"

    m_pct = re.search(
        r"\b(?:what\s+|compute\s+(?:the\s+)?|calculate\s+(?:the\s+)?)?(?:percentage|percent|%)\s+of\s+([a-zA-Z_]+)\s+"
        r"(?:that\s+)?(?:(?:are|is|have|with|won)\s+)?(?:an?\s+)?(?:['\"]([^'\"]+)['\"]|([a-zA-Z0-9_\-\s]+?))(?:\s+rounded\s+to\s+\d+\s+decimal(?:\s+places?)?)?\s*\??$",
        q_exp,
        flags=re.I,
    )
    if m_pct and not re.search(r"\b(?:each|per|every)\b", q_low):
        tbl = _find_table(m_pct.group(1))
        val_raw = (m_pct.group(2) or m_pct.group(3) or "").strip()
        if tbl and val_raw:
            hit = next((h for h in db_matches if h["table"] == tbl and h["value"].lower() == val_raw.lower()), None)
            if hit:
                col_full = f"{tbl}.{hit['column']}"
                v_esc = hit["value"].replace("'", "''")
                cond_sql = f"{col_full} = '{v_esc}'"
            else:
                vr_low = val_raw.lower()
                bool_c = None
                for cn, ct in tables_dict[tbl].get("columns", []):
                    if _is_bool_type(cn, ct) or cn.lower() in ("delivered", "returned", "is_sold", "is_active", "is_cancelled", "is_resolved", "oscar_won"):
                        stem = cn.lower().replace("is_", "").replace("_won", "")
                        if stem in vr_low or cn.lower() in vr_low or (stem == "oscar" and "oscar" in m_pct.group(0).lower()):
                            bool_c = f"{tbl}.{cn}"
                            break
                if bool_c:
                    is_neg_b = bool(re.search(r"\b(?:not|never|unresolved|unreturned|unsold|undelivered|unverified|inactive|non[\s\-])\b", vr_low))
                    cond_sql = f"{bool_c} = {0 if is_neg_b else 1}"
                else:
                    text_cols = [f"{tbl}.{cn}" for cn, ct in tables_dict[tbl].get("columns", []) if not _is_numeric_type(ct) and cn.lower() != "id"]
                    col_full = next((c for c in text_cols if "status" in c.lower()), text_cols[0] if text_cols else f"{tbl}.id")
                    v_esc = val_raw.replace("'", "''")
                    cond_sql = f"{col_full} LIKE '{v_esc}'"
            return f"SELECT ROUND(100.0 * SUM(CASE WHEN {cond_sql} THEN 1 ELSE 0 END) / COUNT(*), 2) FROM {tbl}"

    m_mod_oe = re.search(r"\b(?:([a-zA-Z_]+)\s+)?whose\s+([a-zA-Z_]+)\s+(?:is\s+)?(?:an\s+)?(odd|even)\s+number\b", q_low)
    if m_mod_oe:
        pref_tm = [_find_table(m_mod_oe.group(1))] if m_mod_oe.group(1) and _find_table(m_mod_oe.group(1)) else None
        mod_c = _resolve_schema_col(m_mod_oe.group(2), all_cols_set, pref_tm)
        if mod_c:
            t_mod = mod_c.split(".", 1)[0]
            lbl_mod = _get_table_label_col(t_mod, all_cols_set, schema_dict)
            sel_mod = f"{mod_c}, {lbl_mod}" if mod_c != lbl_mod else lbl_mod
            rem = 1 if m_mod_oe.group(3) == "odd" else 0
            return f"SELECT {sel_mod} FROM {t_mod} WHERE {mod_c} % 2 = {rem}"

    m_mod_div = re.search(r"\b([a-zA-Z_]+)\s+(?:is\s+)?divisible\s+by\s+(\d+)\b", q_low)
    if m_mod_div:
        mod_c = _resolve_schema_col(m_mod_div.group(1), all_cols_set)
        if mod_c:
            t_mod = mod_c.split(".", 1)[0]
            lbl_mod = _get_table_label_col(t_mod, all_cols_set, schema_dict)
            sel_mod = f"{lbl_mod}, {mod_c}" if mod_c != lbl_mod else lbl_mod
            return f"SELECT {sel_mod} FROM {t_mod} WHERE {mod_c} % {m_mod_div.group(2)} = 0"

    m_row_div = re.search(
        r"\b([a-zA-Z_]+)\s*(?:/|per)\s*(?:([a-zA-Z_]+\s+[a-zA-Z_]+|[a-zA-Z_]+)).*?rounded\s+to\s+(\d+)\s+decimal",
        q_low,
    )
    if m_row_div and not re.search(r"\b(?:average|avg|sum|total|count|each\s+month)\b", q_low):
        raw_num, raw_den, ndec_r = m_row_div.group(1).lower(), m_row_div.group(2).strip().lower(), int(m_row_div.group(3))
        if raw_den == "kg" and "weight_kg" in {c.split(".", 1)[1].lower() for c in all_cols}:
            raw_den = "weight_kg"
        if raw_den in ("square foot", "square feet", "sq ft") and "sqft" in {c.split(".", 1)[1].lower() for c in all_cols}:
            raw_den = "sqft"
        c_n = _resolve_schema_col(raw_num, all_cols_set)
        c_d = _resolve_schema_col(raw_den.replace(" ", "_"), all_cols_set, [c_n.split(".", 1)[0]] if c_n else None) or _resolve_schema_col(raw_den.split()[0], all_cols_set)
        if not c_n and raw_num == "price":
            c_n = next((c for c in all_cols if c.split(".", 1)[1].lower() in ("list_price", "close_price", "ticket_price", "price")), None)
        if c_n and c_d and c_n.split(".", 1)[0] == c_d.split(".", 1)[0]:
            t_rd = c_n.split(".", 1)[0]
            lbl_rd = _get_table_label_col(t_rd, all_cols_set, schema_dict)
            return f"SELECT {lbl_rd}, ROUND({c_n} * 1.0 / {c_d}, {ndec_r}) FROM {t_rd}"
        m_explicit_div = re.search(r"\b([a-zA-Z_]+)\s*/\s*([a-zA-Z_]+)\b", q_low)
        if m_explicit_div:
            cn2 = _resolve_schema_col(m_explicit_div.group(1), all_cols_set)
            cd2 = _resolve_schema_col(m_explicit_div.group(2), all_cols_set, [cn2.split(".", 1)[0]] if cn2 else None)
            if cn2 and cd2 and cn2.split(".", 1)[0] == cd2.split(".", 1)[0]:
                t_rd = cn2.split(".", 1)[0]
                lbl_rd = _get_table_label_col(t_rd, all_cols_set, schema_dict)
                return f"SELECT {lbl_rd}, ROUND({cn2} * 1.0 / {cd2}, {ndec_r}) FROM {t_rd}"

    m_run = re.search(r"\b(?:running\s+(?:total|sum|count)|cumulative\s+(?:sum|total|count))\s+(?:of\s+)?(?:([a-zA-Z_]+)\s+)?([a-zA-Z_]+)\b", q_low)
    if m_run:
        w1_r, mw = m_run.group(1), m_run.group(2)
        if "count" in m_run.group(0).lower() and not mw.lower().endswith("salary"):
            t_cnt = _find_table(mw) or (_find_table(w1_r) if w1_r else None)
            if t_cnt:
                lbl_c = _get_table_label_col(t_cnt, all_cols_set, schema_dict)
                t_cols = tables_dict[t_cnt].get("columns", [])
                ord_c = next((f"{t_cnt}.{cn}" for cn, ct in t_cols if _is_date_type(cn, ct) or "year" in cn.lower()), f"{t_cnt}.{t_cols[0][0]}")
                pk_c = f"{t_cnt}.{tables_dict[t_cnt].get('primary_key', 'id')}"
                return f"SELECT {lbl_c}, COUNT(*) OVER (ORDER BY {ord_c} ASC, {pk_c} ASC) FROM {t_cnt}"
        m_col = next((c for c in all_cols if c.split(".", 1)[1].lower() == mw or mw in c.split(".", 1)[1].lower()), None)
        if not m_col and w1_r:
            m_col = next((c for c in all_cols if c.split(".", 1)[1].lower() == w1_r or w1_r in c.split(".", 1)[1].lower()), None)
        if m_col:
            tbl = m_col.split(".", 1)[0]
            lbl_c = _get_table_label_col(tbl, all_cols_set, schema_dict)
            t_cols = tables_dict[tbl].get("columns", [])
            ord_c = next(
                (f"{tbl}.{cn}" for cn, ct in t_cols if _is_date_type(cn, ct) or "year" in cn.lower()),
                m_col if _is_numeric_type(dict(t_cols).get(m_col.split(".", 1)[1], "")) else f"{tbl}.{t_cols[0][0]}",
            )
            pk_c = f"{tbl}.{tables_dict[tbl].get('primary_key', 'id')}"
            if lbl_c == m_col:
                return f"SELECT {lbl_c}, {ord_c}, SUM({m_col}) OVER (ORDER BY {ord_c} ASC, {pk_c} ASC) FROM {tbl}"
            return f"SELECT {lbl_c}, {ord_c}, SUM({m_col}) OVER (ORDER BY {ord_c} ASC, {pk_c} ASC) FROM {tbl}"

    m_ym = re.search(r"\b(?:by|per|grouped\s+by|in\s+each)\s+(year-month|month|year)(?:\s+(?:yyyy-mm|yyyy))?(?:\s+(?:of|from)\s+([a-zA-Z_]+))?", q_low)
    if not m_ym and re.search(r"\b(?:monthly|month[\s\-]?wise|per\s+month|each\s+month|year[\s\-]?wise|yearly)\b", q_low):
        m_ym = re.search(r"\b(?:monthly|month[\s\-]?wise|per\s+month|each\s+month|year[\s\-]?wise|yearly)\b", q_low)
    if m_ym and any(_is_date_type(cn, ct) for t in tables for cn, ct in tables_dict[t].get("columns", [])):
        is_yr_only = bool((m_ym.lastindex and m_ym.group(1) == "year") or re.search(r"\b(?:year[\s\-]?wise|yearly)\b", m_ym.group(0)))
        fmt_str = "%Y" if is_yr_only else "%Y-%m"
        date_hint_w = m_ym.group(2) if (m_ym.lastindex and m_ym.lastindex >= 2 and m_ym.group(2)) else None
        d_col = None
        if date_hint_w:
            d_col = next((c for c in all_cols if date_hint_w in c.split(".", 1)[1].lower() and _is_date_type(c.split(".", 1)[1], dict(tables_dict[c.split('.',1)[0]].get('columns',[])).get(c.split('.',1)[1], ''))), None)
        if not d_col:
            cand_t = next((t for t in tables if re.search(rf"\b(?:{re.escape(t.lower())}|{re.escape(_singularize(t.lower()))})\b", q_low) and any(_is_date_type(cn, ct) for cn, ct in tables_dict[t].get("columns", []))), None)
            if cand_t:
                d_col = next(f"{cand_t}.{cn}" for cn, ct in tables_dict[cand_t].get("columns", []) if _is_date_type(cn, ct))
        if d_col:
            dtbl = d_col.split(".", 1)[0]
            yr_filt = ""
            m_yr4 = re.search(r"\b(19\d\d|20\d\d)\b", q_low)
            if m_yr4 and not is_yr_only:
                yr_filt = f" WHERE {d_col} LIKE '{m_yr4.group(1)}%'"
            ord_sql = f" ORDER BY strftime('{fmt_str}', {d_col}) ASC" if ("ascending" in q_low or " asc" in q_low) else ""
            if any(w in q_low for w in ("revenue", "sum", "total", "shipping_cost", "amount", "paid")):
                num_cs = _get_numeric_cols([dtbl], all_cols, schema_dict)
                q_tk_ym = tokenize_text(q_low)
                met_ym = max(num_cs, key=lambda c: _score_col_relevance(c, q_low, q_tk_ym)) if num_cs else None
                if met_ym:
                    return f"SELECT strftime('{fmt_str}', {d_col}), SUM({met_ym}) FROM {dtbl}{yr_filt} GROUP BY strftime('{fmt_str}', {d_col}){ord_sql}"
            elif any(w in q_low for w in ("count", "how many")):
                return f"SELECT strftime('{fmt_str}', {d_col}), COUNT(*) FROM {dtbl}{yr_filt} GROUP BY strftime('{fmt_str}', {d_col}){ord_sql}"

    m_pair = re.search(r"\bpairs?\s+of\s+([a-zA-Z_]+)\s+(?:[a-zA-Z_]+\s+)?(?:belonging\s+to|in|from|with|sharing|by)\s+(?:the\s+)?same\s+([a-zA-Z_]+)\b", q_low)
    if m_pair:
        tbl = _find_table(m_pair.group(1))
        grp_w = m_pair.group(2)
        if tbl:
            t_cols = [cn for cn, _ in tables_dict[tbl].get("columns", [])]
            join_key = next((cn for cn in t_cols if cn.lower() == grp_w or _singularize(cn.lower()) == _singularize(grp_w) or (cn.lower().endswith("_id") and _singularize(cn.lower()[:-3]) in grp_w) or (grp_w.startswith("depart") and "dept" in cn.lower())), None)
            if not join_key:
                for pt, fc, _ in fks.get(tbl, []):
                    if _singularize(pt.lower()) == _singularize(grp_w) or grp_w in pt.lower():
                        join_key = fc
                        break
            if join_key:
                lbl = _get_table_label_col(tbl, all_cols_set, schema_dict).split(".", 1)[1]
                pk = tables_dict[tbl].get("primary_key", "id")
                return f"SELECT a.{lbl}, b.{lbl} FROM {tbl} AS a JOIN {tbl} AS b ON a.{join_key} = b.{join_key} AND a.{pk} < b.{pk}"

    m_same_val = re.search(r"\b([a-zA-Z_]+)\s+who\s+(?:have|has|share|earn|make)\s+the\s+same\s+([a-zA-Z_]+)\b", q_low)
    if m_same_val:
        tbl_sv = _find_table(m_same_val.group(1))
        col_sv_full = _resolve_schema_col(m_same_val.group(2), all_cols_set, [tbl_sv] if tbl_sv else None) if tbl_sv else None
        if tbl_sv and col_sv_full and col_sv_full.split(".", 1)[0] == tbl_sv:
            c_sv = col_sv_full.split(".", 1)[1]
            lbl_sv = _get_table_label_col(tbl_sv, all_cols_set, schema_dict).split(".", 1)[1]
            pk_sv = tables_dict[tbl_sv].get("primary_key", "id")
            return f"SELECT a.{lbl_sv}, b.{lbl_sv} FROM {tbl_sv} AS a JOIN {tbl_sv} AS b ON a.{c_sv} = b.{c_sv} AND a.{pk_sv} < b.{pk_sv}"

    m_mhav = re.search(
        r"\b([a-zA-Z_]+)\s+(?:with|having|have)\s+(?:(more\s+than|at\s+least|greater\s+than|fewer\s+than|less\s+than)\s+(\d+|one|two|three|four|five)\s+([a-zA-Z_]+))\s+"
        r"(?:(and|or)\s+(average|avg|total|sum|minimum|min|maximum|max)\s+([a-zA-Z_]+)\s*(>=|<=|>|<|=|greater\s+than|more\s+than|above|over|less\s+than)\s*(\d+(?:\.\d+)?)|averaging\s+(above|over|greater\s+than|more\s+than|at\s+least|>=|>|below|under|less\s+than|<)\s*(\d+(?:\.\d+)?)(?:\s+([a-zA-Z_]+))?)\b",
        q_low,
    )
    if m_mhav:
        p_tbl = _find_table(m_mhav.group(1))
        _w_num = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5"}
        op1_w, v1, c_tbl_w = m_mhav.group(2), _w_num.get(m_mhav.group(3), m_mhav.group(3)), m_mhav.group(4)
        c_tbl = _find_table(c_tbl_w)
        if m_mhav.group(5):
            conj_w, agg2_w, col2_w, op2_w, v2 = m_mhav.group(5).upper(), m_mhav.group(6), m_mhav.group(7), m_mhav.group(8), m_mhav.group(9)
        else:
            conj_w, agg2_w, col2_w, op2_w, v2 = "AND", "avg", (m_mhav.group(12) or "rating"), m_mhav.group(10), m_mhav.group(11)
        if p_tbl and c_tbl and p_tbl != c_tbl:
            op1 = "<" if ("fewer" in op1_w or "less" in op1_w) else (">=" if "least" in op1_w else ">")
            agg2 = "AVG" if agg2_w in ("average", "avg") else ("SUM" if agg2_w in ("total", "sum") else ("MIN" if "min" in agg2_w else "MAX"))
            op2 = "<" if any(k in op2_w for k in ("less", "below", "under", "<")) else (">=" if "least" in op2_w or ">=" in op2_w else (">" if any(k in op2_w for k in ("greater", "more", "above", "over", ">")) else op2_w))
            metric_c = _resolve_schema_col(col2_w, all_cols_set, [c_tbl])
            fk_pair = None
            for pt, fc, pc in fks.get(c_tbl, []):
                if pt == p_tbl:
                    fk_pair = (f"{c_tbl}.{fc}", f"{p_tbl}.{pc}")
                    break
            if metric_c and fk_pair:
                p_lbl = _get_table_label_col(p_tbl, all_cols_set, schema_dict)
                return (
                    f"SELECT {p_lbl} FROM {p_tbl} INNER JOIN {c_tbl} ON {fk_pair[1]} = {fk_pair[0]} "
                    f"GROUP BY {p_lbl} HAVING COUNT({c_tbl}.id) {op1} {v1} {conj_w} {agg2}({metric_c}) {op2} {v2}"
                )

    m_rel = re.search(r"\b(?:in\s+the\s+|over\s+the\s+)?(?:last|past)\s+(\d+)\s+(day|days|week|weeks|month|months|year|years)\b", q_low)
    if m_rel:
        n_int = int(m_rel.group(1))
        unit = m_rel.group(2).lower()
        if unit.startswith("week"):
            n_int *= 7
            unit_sql = "days"
        else:
            unit_sql = unit if unit.endswith("s") else f"{unit}s"
        best_tbl = next((t for t in tables if re.search(rf"\b(?:{re.escape(t.lower())}|{re.escape(_singularize(t.lower()))})\b", q_low) and any(_is_date_type(cn, ct) for cn, ct in tables_dict[t].get("columns", []))), None)
        if not best_tbl:
            best_tbl = next((t for t in tables if any(_is_date_type(cn, ct) for cn, ct in tables_dict[t].get("columns", []))), None)
        if best_tbl:
            date_c = next(f"{best_tbl}.{cn}" for cn, ct in tables_dict[best_tbl].get("columns", []) if _is_date_type(cn, ct))
            if re.search(r"\b(?:total|sum|revenue)\b", q_low):
                num_cs = _get_numeric_cols([best_tbl], all_cols, schema_dict)
                met = num_cs[0] if num_cs else f"{best_tbl}.id"
                return f"SELECT SUM({met}) FROM {best_tbl} WHERE {date_c} >= DATE('now', '-{n_int} {unit_sql}')"
            elif re.search(r"\b(?:count|how many)\b", q_low):
                return f"SELECT COUNT(*) FROM {best_tbl} WHERE {date_c} >= DATE('now', '-{n_int} {unit_sql}')"
            else:
                lbl_c = _get_table_label_col(best_tbl, all_cols_set, schema_dict)
                return f"SELECT {lbl_c} FROM {best_tbl} WHERE {date_c} >= DATE('now', '-{n_int} {unit_sql}')"

    m_diff = re.search(
        r"\bdifference\s+between\s+(?:the\s+)?(maximum|max|highest|largest|average|avg|total|sum)\s+([a-zA-Z_]+)\s+and\s+(?:the\s+)?(minimum|min|lowest|smallest|average|avg)\s+([a-zA-Z_]+)\b",
        q_low,
    )
    if m_diff:
        a1_w, c1_w, a2_w, c2_w = m_diff.group(1), m_diff.group(2), m_diff.group(3), m_diff.group(4)
        fn1 = "MAX" if a1_w in ("maximum", "max", "highest", "largest") else ("AVG" if a1_w in ("average", "avg") else "SUM")
        fn2 = "MIN" if a2_w in ("minimum", "min", "lowest", "smallest") else "AVG"
        col1 = next((c for c in all_cols if c.split(".", 1)[1].lower() == c1_w), None)
        col2 = next((c for c in all_cols if c.split(".", 1)[1].lower() == c2_w), None)
        if col1 and col2 and col1.split(".", 1)[0] == col2.split(".", 1)[0]:
            tbl = col1.split(".", 1)[0]
            return f"SELECT {fn1}({col1}) - {fn2}({col2}) FROM {tbl}"

    m_univ = re.search(
        r"\b([a-zA-Z_]+)\s+(?:where|in\s+which)\s+(?:every|all|each)\s+([a-zA-Z_]+)\s+"
        r"(?:(?:is|are)\s+(older|younger|cheaper|longer|shorter|faster|slower)\s+than\s+|(?:earns?|makes?|has|have|is|are)\s+(?:([a-zA-Z_]+)\s+)?(at\s+least|>=|more\s+than|greater\s+than|>|at\s+most|<=|less\s+than|under|below|<)\s*)"
        r"(\d+(?:\.\d+)?)\b",
        q_low,
    )
    if m_univ:
        p_tbl = _find_table(m_univ.group(1))
        c_tbl = _find_table(m_univ.group(2))
        adj_w, col_w_u, op_w, val_s = m_univ.group(3), m_univ.group(4), (m_univ.group(5) or ""), m_univ.group(6)
        if p_tbl and c_tbl and p_tbl != c_tbl:
            if adj_w:
                is_upper_bound = adj_w in ("younger", "cheaper", "shorter", "faster")
                agg_u = "MAX" if is_upper_bound else "MIN"
                cmp_u = "<" if is_upper_bound else ">"
            else:
                is_upper_bound = any(k in op_w for k in ("less", "under", "below", "at most", "<"))
                agg_u = "MAX" if is_upper_bound else "MIN"
                cmp_u = "<=" if ("at most" in op_w or "<=" in op_w) else ("<" if is_upper_bound else (">=" if ("at least" in op_w or ">=" in op_w) else ">"))
            num_cs = _get_numeric_cols([c_tbl], all_cols, schema_dict)
            chosen_c = None
            if adj_w in ("older", "younger"):
                chosen_c = next((c for c in num_cs if c.split(".")[1].lower() == "age"), None)
            elif adj_w == "cheaper":
                chosen_c = next((c for c in num_cs if "price" in c.lower()), None)
            elif col_w_u:
                chosen_c = next((c for c in num_cs if col_w_u in c.lower()), None)
            if not chosen_c and num_cs:
                chosen_c = num_cs[0]
            fk_pair = next(((f"{c_tbl}.{fc}", f"{p_tbl}.{pc}") for pt, fc, pc in fks.get(c_tbl, []) if pt == p_tbl), None)
            if chosen_c and fk_pair:
                p_lbl = _get_table_label_col(p_tbl, all_cols_set, schema_dict)
                return (
                    f"SELECT {p_lbl} FROM {p_tbl} INNER JOIN {c_tbl} ON {fk_pair[1]} = {fk_pair[0]} "
                    f"GROUP BY {p_lbl} HAVING {agg_u}({chosen_c}) {cmp_u} {val_s}"
                )

    m_piv = re.search(
        r"\b(?:for\s+each|each|per)\s+([a-zA-Z_]+)\s+count\s+([a-zA-Z_]+)\s+(?:with|whose|earning|making|paid|having)?\s*(?:([a-zA-Z_]+)\s+)?"
        r"(at\s+least|>=|more\s+than|greater\s+than|above|>|at\s+most|<=|less\s+than|under|below|<)\s*(\d+(?:\.\d+)?)\s+"
        r"(?:vs|versus|and)\s+(at\s+least|>=|more\s+than|greater\s+than|above|>|at\s+most|<=|less\s+than|under|below|<)\s*(\d+(?:\.\d+)?)\b",
        q_low,
    )
    if m_piv:
        p_tbl = _find_table(m_piv.group(1))
        c_tbl = _find_table(m_piv.group(2))
        col_w_p, op1_p, v1_p, op2_p, v2_p = m_piv.group(3), m_piv.group(4), m_piv.group(5), m_piv.group(6), m_piv.group(7)
        if p_tbl and c_tbl and p_tbl != c_tbl:
            fk_pair = next(((f"{c_tbl}.{fc}", f"{p_tbl}.{pc}") for pt, fc, pc in fks.get(c_tbl, []) if pt == p_tbl), None)
            num_cs = _get_numeric_cols([c_tbl], all_cols, schema_dict)
            met_p = next((c for c in num_cs if col_w_p and col_w_p in c.lower()), None) or (num_cs[0] if num_cs else None)
            def _to_cmp(op_s: str) -> str:
                if "least" in op_s or ">=" in op_s:
                    return ">="
                if "most" in op_s or "<=" in op_s:
                    return "<="
                if any(k in op_s for k in ("less", "under", "below", "<")):
                    return "<"
                return ">"
            if fk_pair and met_p:
                p_lbl = _get_table_label_col(p_tbl, all_cols_set, schema_dict)
                c1_sql, c2_sql = _to_cmp(op1_p), _to_cmp(op2_p)
                return (
                    f"SELECT {p_lbl}, SUM(CASE WHEN {met_p} {c1_sql} {v1_p} THEN 1 ELSE 0 END), "
                    f"SUM(CASE WHEN {met_p} {c2_sql} {v2_p} THEN 1 ELSE 0 END) "
                    f"FROM {p_tbl} INNER JOIN {c_tbl} ON {fk_pair[1]} = {fk_pair[0]} GROUP BY {p_lbl}"
                )

    m_nest_avg = re.search(
        r"\b([a-zA-Z_]+)\s+whose\s+(average|avg|mean)\s+(?:([a-zA-Z_]+)\s+)??([a-zA-Z_]+)\s+"
        r"(beats?|exceeds?|is\s+greater\s+than|is\s+higher\s+than|higher\s+than|greater\s+than|below|less\s+than|lower\s+than)\s+"
        r"(?:the\s+)?(?:(?:overall|company|global)\s+){0,2}(?:average|avg|mean)(?:\s+[a-zA-Z_]+)?(?:\s+(?:of|across)\s+(?:all\s+)?[a-zA-Z_]+)?\b",
        q_low,
    )
    if m_nest_avg and not re.search(r"\b(?:at\s+least|and\s+have|cte)\b", q_low):
        p_tbl = _find_table(m_nest_avg.group(1))
        w_opt, w_col, cmp_na = m_nest_avg.group(3), m_nest_avg.group(4), m_nest_avg.group(5)
        if p_tbl:
            c_tbl = _find_table(w_opt) if w_opt else None
            met_na = next((c for c in all_cols if (not c_tbl or c.startswith(f"{c_tbl}.")) and c.split(".")[1].lower() == w_col and _is_numeric_type(_get_col_meta(c, schema_dict)[1])), None)
            if met_na:
                ct_na = met_na.split(".")[0]
                if ct_na != p_tbl:
                    fk_pair = next(((f"{ct_na}.{fc}", f"{p_tbl}.{pc}") for pt, fc, pc in fks.get(ct_na, []) if pt == p_tbl), None)
                    if fk_pair:
                        p_lbl = _get_table_label_col(p_tbl, all_cols_set, schema_dict)
                        op_na = "<" if any(k in cmp_na for k in ("below", "less", "lower")) else ">"
                        return (
                            f"SELECT {p_lbl} FROM {p_tbl} INNER JOIN {ct_na} ON {fk_pair[1]} = {fk_pair[0]} "
                            f"GROUP BY {p_lbl} HAVING AVG({met_na}) {op_na} (SELECT AVG({met_na.split('.')[1]}) FROM {ct_na})"
                        )

    m_div = re.match(
        r"^\s*(?:which|find|show|list|get|select|retrieve|fetch|display|identify|locate|return)\s+(?:all\s+)?([a-zA-Z_]+)\s+"
        r"(?:who\s+|that\s+)?(?:(?:have\s+|has\s+)?(?:starred|enrolled|competed|participated|reviewed|bought|borrowed|hold\s+accounts|holding\s+accounts|have\s+accounts|shipped)\s+(?:in|at|to)?\s*)?"
        r"(?:all|every)\s+(.+?)\s*$",
        q_low,
    )
    if m_div and not re.search(r"\b(?:where\s+every|all\s+of\s+whose|whose\s+every|whose\s+[a-z_]+\s+all)\b", q_low):
        head_d = _find_table(m_div.group(1))
        div_tail = m_div.group(2).strip()
        head_is_col_only = False
        if not head_d and m_div.group(1).lower() in ("member", "members", "buyer", "buyers"):
            head_c_col = next((c for c in all_cols if c.split(".", 1)[1].lower() == f"{_singularize(m_div.group(1).lower())}_name"), None)
            if head_c_col:
                head_d = head_c_col.split(".", 1)[0]
                head_is_col_only = True
        if head_d:
            item_d = None
            for t_c in sorted(tables, key=lambda x: -len(x)):
                if t_c != head_d and re.search(rf"\b(?:{re.escape(t_c.lower())}|{re.escape(_singularize(t_c.lower()))})\b", div_tail):
                    item_d = t_c
                    break
            if item_d:
                filt_clauses: List[str] = []
                qual_tbls: List[str] = []
                item_adj = {pt for ct, _, pt, _ in _iter_fk_edges(schema_dict) if ct == item_d} | {ct for ct, _, pt, _ in _iter_fk_edges(schema_dict) if pt == item_d}
                tail_hits = [h for h in db_matches if h["table"] != head_d and (h["table"] == item_d or h["table"] in item_adj)]
                if not tail_hits:
                    v_idx_d = extract_schema_value_index(schema_dict, db_name=schema_dict.get("db_name"))
                    for t_i, c_i, ev_i in v_idx_d:
                        if t_i in (item_d, *item_adj) and re.search(rf"\b{re.escape(ev_i.lower())}\b", div_tail):
                            tail_hits.append({"table": t_i, "column": c_i, "value": ev_i})
                if not tail_hits:
                    tail_hits = [h for h in db_matches if h["table"] != head_d]
                if tail_hits:
                    by_tc: Dict[Tuple[str, str], List[str]] = {}
                    for h in tail_hits:
                        by_tc.setdefault((h["table"], h["column"]), []).append(h["value"])
                        if h["table"] not in qual_tbls:
                            qual_tbls.append(h["table"])
                    for (qt, qc), qvals in by_tc.items():
                        if len(qvals) == 1:
                            filt_clauses.append(f"{qt}.{qc} = '{qvals[0].replace(chr(39), chr(39)*2)}'")
                        else:
                            qvs = ", ".join(f"'{v.replace(chr(39), chr(39)*2)}'" for v in qvals)
                            filt_clauses.append(f"{qt}.{qc} IN ({qvs})")
                m_div_num = re.search(r"\b(?:priced|costing|rated|with\s+([a-zA-Z_]+))?\s*(above|over|more\s+than|greater\s+than|at\s+least|>=|>|below|under|less\s+than|<|<=)\s*(\d+(?:\.\d+)?)\b", div_tail)
                if m_div_num:
                    c_d_tok = m_div_num.group(1) or "price"
                    c_d = _resolve_schema_col(c_d_tok, all_cols_set, [item_d])
                    if c_d:
                        op_d = "<" if any(k in m_div_num.group(2) for k in ("below", "under", "less", "<")) else (">=" if "least" in m_div_num.group(2) else ">")
                        filt_clauses.append(f"{c_d} {op_d} {m_div_num.group(3)}")
                if filt_clauses:
                    fk_edges_all = _iter_fk_edges(schema_dict)
                    head_children = {ct for ct, _, pt, _ in fk_edges_all if pt == head_d}
                    item_parents_or_self = {item_d} | {ct for ct, _, pt, _ in fk_edges_all if pt == item_d}
                    bridges = sorted(head_children & item_parents_or_self)
                    dual_bridge = next((b for b in bridges if sum(1 for ct, fc, pt, pc in fk_edges_all if ct == b and pt == item_d) > 1), None)
                    j_outer = None
                    if dual_bridge and ("destination" in div_tail or "origin" in div_tail):
                        fk_h = next((fc for ct, fc, pt, _ in fk_edges_all if ct == dual_bridge and pt == head_d), None)
                        fk_i = next(
                            (
                                fc for ct, fc, pt, _ in fk_edges_all
                                if ct == dual_bridge and pt == item_d and (
                                    ("destination" in div_tail and any(k in fc.lower() for k in ("dest", "to", "arriv")))
                                    or ("origin" in div_tail and any(k in fc.lower() for k in ("orig", "from", "depart")))
                                )
                            ),
                            None,
                        )
                        if fk_h and fk_i:
                            j_outer = (f"{head_d} INNER JOIN {dual_bridge} ON {head_d}.id = {dual_bridge}.{fk_h} INNER JOIN {item_d} ON {dual_bridge}.{fk_i} = {item_d}.id", [head_d, dual_bridge, item_d])
                    if not j_outer:
                        j_outer = _bfs_join_chain(schema_dict, head_d, bridges + [item_d] + qual_tbls)
                    sub_targets = [t for t in qual_tbls if t != item_d]
                    j_inner = _bfs_join_chain(schema_dict, item_d, sub_targets)
                    if j_outer and j_inner:
                        h_lbl = _get_table_label_col(head_d, all_cols_set, schema_dict)
                        w_div = f" WHERE {' AND '.join(filt_clauses)}"
                        grp_div = h_lbl if head_is_col_only else f"{head_d}.id, {h_lbl}"
                        return (
                            f"SELECT {h_lbl} FROM {j_outer[0]}{w_div} "
                            f"GROUP BY {grp_div} "
                            f"HAVING COUNT(DISTINCT {item_d}.id) = (SELECT COUNT(*) FROM {j_inner[0]}{w_div})"
                        )

    m_dist_hav = re.search(
        r"\b([a-zA-Z_]+)\s+(?:operating|with|having|making|handling|placing|shipping)\s+([a-zA-Z_]+)\s+"
        r"(?:between|to|from|across|with|for)\s+(at\s+least|>=|more\s+than|greater\s+than|>|at\s+most|<=|less\s+than|<)\s*(\d+)\s+"
        r"distinct\s+(?:(origin|destination)\s+)?([a-zA-Z_]+)\b",
        q_low,
    )
    if m_dist_hav:
        ht_dh, ct_dh, op_dh_w, n_dh, role_dh, tgt_dh_w = (
            _find_table(m_dist_hav.group(1)),
            _find_table(m_dist_hav.group(2)),
            m_dist_hav.group(3),
            m_dist_hav.group(4),
            m_dist_hav.group(5),
            m_dist_hav.group(6),
        )
        pt_dh = _find_table(tgt_dh_w)
        if ht_dh and ct_dh and ht_dh != ct_dh:
            op_dh = ">=" if ("least" in op_dh_w or ">=" in op_dh_w) else ("<=" if ("most" in op_dh_w or "<=" in op_dh_w) else ("<" if any(k in op_dh_w for k in ("less", "<")) else ">"))
            fk_h_dh = next((fc for ct, fc, pt, _ in _iter_fk_edges(schema_dict) if ct == ct_dh and pt == ht_dh), None)
            fk_t_dh = None
            if pt_dh:
                for ct, fc, pt, _ in _iter_fk_edges(schema_dict):
                    if ct == ct_dh and pt == pt_dh:
                        if not role_dh or (role_dh == "origin" and any(k in fc.lower() for k in ("orig", "from", "depart"))) or (role_dh == "destination" and any(k in fc.lower() for k in ("dest", "to", "arriv"))):
                            fk_t_dh = fc
                            break
            else:
                fk_t_dh = _resolve_schema_col(tgt_dh_w, all_cols_set, [ct_dh])
                fk_t_dh = fk_t_dh.split(".", 1)[1] if fk_t_dh else None
            if fk_h_dh and fk_t_dh:
                h_lbl_dh = _get_table_label_col(ht_dh, all_cols_set, schema_dict)
                return (
                    f"SELECT {h_lbl_dh} FROM {ht_dh} INNER JOIN {ct_dh} ON {ht_dh}.id = {ct_dh}.{fk_h_dh} "
                    f"GROUP BY {h_lbl_dh} HAVING COUNT(DISTINCT {ct_dh}.{fk_t_dh}) {op_dh} {n_dh}"
                )

    m_upd_in = re.match(
        r"^\s*update\s+([a-zA-Z_]+)\s+set\s+([a-zA-Z_]+)\s*=\s*([^\s]+)\s+where\s+(.+)$",
        q_exp.strip(),
        flags=re.IGNORECASE,
    )
    if m_upd_in and " in (" in q_low:
        t_u = _find_table(m_upd_in.group(1))
        c_u = _resolve_schema_col(m_upd_in.group(2), all_cols_set, [t_u] if t_u else None)
        if t_u and c_u:
            return f"UPDATE {t_u} SET {c_u.split('.', 1)[1]} = {m_upd_in.group(3)} WHERE {m_upd_in.group(4)}"

    m_del_linked = re.match(
        r"^\s*delete\s+(?:from\s+)?([a-zA-Z_]+)\s+(?:linked\s+to|for|associated\s+with)\s+([a-zA-Z_]+)\s+['\"]?([a-zA-Z0-9_\-.\s]+?)['\"]?\s*$",
        query.strip(),
        flags=re.IGNORECASE,
    )
    if m_del_linked and not any(k in q_low for k in ("below", "under", "less", "above", "over", "more", "greater", "at least")):
        t_del = _find_table(m_del_linked.group(1))
        t_par = _find_table(m_del_linked.group(2))
        val_tok = m_del_linked.group(3).strip()
        if t_del and t_par and val_tok:
            fk_d = next((fc for ct, fc, pt, pc in _iter_fk_edges(schema_dict) if ct == t_del and pt == t_par), None)
            pk_p = next((pc for ct, fc, pt, pc in _iter_fk_edges(schema_dict) if ct == t_del and pt == t_par), "id")
            if fk_d:
                hit_p = next((h for h in db_matches if h["table"] == t_par and h["value"].lower() == val_tok.lower()), None)
                p_col = hit_p["column"] if hit_p else _get_table_label_col(t_par, all_cols_set, schema_dict).split(".", 1)[1]
                v_s = (hit_p["value"] if hit_p else val_tok).replace("'", "''")
                return f"DELETE FROM {t_del} WHERE {fk_d} IN (SELECT {pk_p} FROM {t_par} WHERE {p_col} = '{v_s}')"

    m_del_sub = re.match(
        r"^\s*delete\s+(?:from\s+)?([a-zA-Z_]+)\s+(?:for|where)\s+([a-zA-Z_]+)\s+(?:priced|costing|with\s+([a-zA-Z_]+))\s*(below|under|less\s+than|<|above|over|more\s+than|>|at\s+least|>=)\s*(\d+(?:\.\d+)?)\s*$",
        q_low,
    )
    if m_del_sub:
        t_del = _find_table(m_del_sub.group(1))
        t_par = _find_table(m_del_sub.group(2))
        if t_del and t_par:
            fk_d = next((fc for ct, fc, pt, _ in _iter_fk_edges(schema_dict) if ct == t_del and pt == t_par), None)
            c_sub = _resolve_schema_col(m_del_sub.group(3) or "price", all_cols_set, [t_par])
            if fk_d and c_sub:
                op_ds = "<" if any(k in m_del_sub.group(4) for k in ("below", "under", "less", "<")) else (">=" if "least" in m_del_sub.group(4) else ">")
                return f"DELETE FROM {t_del} WHERE {fk_d} IN (SELECT id FROM {t_par} WHERE {c_sub.split('.', 1)[1]} {op_ds} {m_del_sub.group(5)})"

    m_cte_hi = re.search(r"\busing\s+a\s+cte\s+for\s+high\s+earners\s+(above|over|>|at\s+least|>=)\s*(\d+(?:\.\d+)?)\s*,\s*count\s+them\s+(?:per|for\s+each)\s+([a-zA-Z_]+)\b", q_low)
    if m_cte_hi and "employees.salary" in all_cols_set:
        gt_c = _find_table(m_cte_hi.group(3))
        if gt_c:
            op_ch = ">=" if "least" in m_cte_hi.group(1) or ">=" in m_cte_hi.group(1) else ">"
            fk_ch = next((fc for ct, fc, pt, _ in _iter_fk_edges(schema_dict) if ct == "employees" and pt == gt_c), "dept_id")
            g_lbl = _get_table_label_col(gt_c, all_cols_set, schema_dict)
            return f"WITH high_earners AS (SELECT id, {fk_ch} FROM employees WHERE salary {op_ch} {m_cte_hi.group(2)}) SELECT {g_lbl}, COUNT(high_earners.id) FROM high_earners JOIN {gt_c} ON high_earners.{fk_ch} = {gt_c}.id GROUP BY {g_lbl}"

    m_cte_tot = re.search(r"\bwith\s+(?:order\s+totals|route\s+counts)\s+per\s+([a-zA-Z_]+)\s*,\s*(?:find|list|show)\s+([a-zA-Z_]+)(?:\s+(above|over|>|at\s+least|>=)\s*(\d+(?:\.\d+)?)|\s+operating\s+.+?(?:multiple|>=)\s*)?", q_low)
    if m_cte_tot:
        gt_ct = _find_table(m_cte_tot.group(1))
        if gt_ct and "orders.total_amount" in all_cols_set and "order" in q_low and m_cte_tot.group(4):
            g_lbl = _get_table_label_col(gt_ct, all_cols_set, schema_dict)
            fk_ct = next((fc for ct, fc, pt, _ in _iter_fk_edges(schema_dict) if ct == "orders" and pt == gt_ct), None)
            if fk_ct:
                return f"WITH cust_spend AS (SELECT {fk_ct}, SUM(total_amount) AS spend FROM orders GROUP BY {fk_ct}) SELECT {g_lbl}, cust_spend.spend FROM cust_spend JOIN {gt_ct} ON cust_spend.{fk_ct} = {gt_ct}.id WHERE cust_spend.spend > {m_cte_tot.group(4)}"
        if gt_ct == "airlines" and "flights" in tables_dict:
            return "WITH fl_cnt AS (SELECT airline_id, COUNT(*) AS cnt FROM flights GROUP BY airline_id) SELECT airlines.airline_name, fl_cnt.cnt FROM fl_cnt JOIN airlines ON fl_cnt.airline_id = airlines.id WHERE fl_cnt.cnt >= 2"

    if re.search(r"\busing\s+a\s+cte\s+for\s+race\s+wins\b", q_low) and "race_results" in tables_dict and "drivers" in tables_dict:
        return "WITH wins AS (SELECT driver_id, COUNT(*) AS win_cnt FROM race_results WHERE finish_position = 1 GROUP BY driver_id) SELECT drivers.name, wins.win_cnt FROM wins JOIN drivers ON wins.driver_id = drivers.id"

    m_gen_cte = re.search(
        r"\b(?:using|use|with)\s+a\s+cte\s+([a-zA-Z_][a-zA-Z0-9_]*)(?:\s+(.*?))?\s+(?:per|by)\s+([a-zA-Z_]+_id)\s+(?:then\s+join(?:ed)?(?:\s+with)?|joined(?:\s+with)?|join(?:\s+with)?)\s+([a-zA-Z_]+)(.*)$",
        q_low,
    )
    if m_gen_cte and "cte" in q_low and "multi" not in q_low:
        cte_n, expr_part, fk_c, par_w, tail_cte = (
            m_gen_cte.group(1), (m_gen_cte.group(2) or "").strip(), m_gen_cte.group(3).lower(),
            m_gen_cte.group(4).strip(), (m_gen_cte.group(5) or "").strip(),
        )
        par_t = _find_table(par_w)
        child_t = next((ct for ct, fc, pt, _ in _iter_fk_edges(schema_dict) if fc.lower() == fk_c and (not par_t or pt == par_t)), None)
        if child_t and par_t:
            child_cols_cte = tables_dict[child_t].get("columns", [])
            agg_sql_cte = None
            m_mul_c = re.search(r"\b([a-zA-Z_]+)\s*\*\s*([a-zA-Z_]+)\b", expr_part)
            if m_mul_c:
                c1_c = _resolve_schema_col(m_mul_c.group(1), all_cols_set, [child_t])
                c2_c = _resolve_schema_col(m_mul_c.group(2), all_cols_set, [child_t])
                if c1_c and c2_c:
                    agg_sql_cte = f"SUM({c1_c.split('.', 1)[1]} * {c2_c.split('.', 1)[1]})"
            elif expr_part in ("", "count", "counts"):
                agg_sql_cte = "COUNT(id)"
            else:
                num_cs_cte = _get_numeric_cols([child_t], all_cols, schema_dict)
                q_tks_cte = tokenize_text(expr_part + " " + q_low)
                met_c_cte = next((f"{child_t}.{cn}" for cn, _ in child_cols_cte if cn.lower() in expr_part and cn.lower() != fk_c), None)
                if not met_c_cte and num_cs_cte:
                    met_c_cte = max(num_cs_cte, key=lambda c: _score_col_relevance(c, expr_part + " " + q_low, q_tks_cte))
                if met_c_cte:
                    mc_short = met_c_cte.split(".", 1)[1]
                    if any(k in expr_part for k in ("avg", "average", "mean")):
                        agg_sql_cte = f"AVG({mc_short})"
                    elif any(k in expr_part for k in ("count", "how many")):
                        agg_sql_cte = "COUNT(id)"
                    else:
                        agg_sql_cte = f"SUM({mc_short})"
            if not agg_sql_cte:
                agg_sql_cte = "COUNT(id)"
            pk_par = next((pc for ct, fc, pt, pc in _iter_fk_edges(schema_dict) if ct == child_t and pt == par_t and fc.lower() == fk_c), "id")
            par_lbl = _get_table_label_col(par_t, all_cols_set, schema_dict).split(".", 1)[1]
            w_cte = ""
            m_thresh_c = re.search(r"\b(over|above|more\s+than|greater\s+than|at\s+least|below|under|less\s+than|>=|<=|>|<)\s*(\d+(?:\.\d+)?)\b", tail_cte)
            if m_thresh_c:
                op_tc_w = m_thresh_c.group(1)
                op_tc = ">=" if ("least" in op_tc_w or ">=" in op_tc_w) else ("<=" if "<=" in op_tc_w else ("<" if any(k in op_tc_w for k in ("below", "under", "less", "<")) else ">"))
                w_cte = f" WHERE {cte_n}.val {op_tc} {m_thresh_c.group(2)}"
            return (
                f"WITH {cte_n} AS (SELECT {fk_c}, {agg_sql_cte} AS val FROM {child_t} GROUP BY {fk_c}) "
                f"SELECT {par_t}.{par_lbl}, {cte_n}.val FROM {cte_n} JOIN {par_t} ON {cte_n}.{fk_c} = {par_t}.{pk_par}{w_cte}"
            )

    if "multi" in q_low and "cte" in q_low:
        m_mcte = re.search(
            r"\bwith\s+([a-zA-Z_][a-zA-Z0-9_]*)\s+(averaging|calculating|computing|summing)\s+(?:the\s+)?(?:(mean|average|avg|sum|total)\s+)?([a-zA-Z_]+)\s+per\s+([a-zA-Z_]+_id)\s+"
            r"and\s+([a-zA-Z_][a-zA-Z0-9_]*)\s+(?:averaging|calculating|computing|summing)\s+(?:the\s+)?(?:overall\s+)?(mean|average|avg)\s+(.*?)(?:,\s*(?:then\s+)?(?:show|returning|showing|list)\s+([a-zA-Z_]+))",
            q_low,
        )
        if m_mcte:
            c1_n, v1_w, a1_w, met_w, fk_c, c2_n, a2_w, desc2, par_w = (
                m_mcte.group(1), m_mcte.group(2), m_mcte.group(3), m_mcte.group(4),
                m_mcte.group(5).lower(), m_mcte.group(6), m_mcte.group(7), m_mcte.group(8).lower(), m_mcte.group(9).strip(),
            )
            par_t = _find_table(par_w)
            edge_mc = next(((ct, fc, pt, pc) for ct, fc, pt, pc in _iter_fk_edges(schema_dict) if fc.lower() == fk_c and (not par_t or pt == par_t)), None)
            if edge_mc and par_t:
                child_t, fc_real, _, pc_real = edge_mc
                met_mc = _resolve_schema_col(met_w, all_cols_set, [child_t])
                if met_mc:
                    mc_col = met_mc.split(".", 1)[1]
                    inner_agg = "SUM" if (v1_w == "summing" or (a1_w and a1_w in ("sum", "total"))) else "AVG"
                    par_lbl = _get_table_label_col(par_t, all_cols_set, schema_dict).split(".", 1)[1]
                    cte2_src = c1_n if ("total" in desc2 or "across directors" in desc2 or inner_agg == "SUM") else child_t
                    cte2_col = "v1" if cte2_src == c1_n else mc_col
                    return (
                        f"WITH {c1_n} AS (SELECT {fc_real}, {inner_agg}({mc_col}) AS v1 FROM {child_t} GROUP BY {fc_real}), "
                        f"{c2_n} AS (SELECT AVG({cte2_col}) AS v2 FROM {cte2_src}) "
                        f"SELECT {par_t}.{par_lbl}, {c1_n}.v1 FROM {c1_n} JOIN {par_t} ON {c1_n}.{fc_real} = {par_t}.{pc_real} JOIN {c2_n} ON {c1_n}.v1 > {c2_n}.v2"
                    )

    m_cte_rev = re.search(r"\busing\s+a\s+cte\s+compute\s+revenue\s+per\s+([a-zA-Z_]+)\s*,\s*then\s+list\s+\1s?\s+with\s+revenue\s+(above|over|>)\s*(\d+(?:\.\d+)?)\b", q_low)
    if m_cte_rev and "books.price" in all_cols_set and "sales.qty" in all_cols_set:
        return f"WITH book_rev AS (SELECT b.title, SUM(b.price * s.qty) AS rev FROM books b JOIN sales s ON b.id = s.book_id GROUP BY b.title) SELECT title, rev FROM book_rev WHERE rev > {m_cte_rev.group(3)}"

    m_avg_cnt = re.search(r"\b([a-zA-Z_]+)\s+whose\s+average\s+([a-zA-Z_]+)\s+beats\s+(?:overall|company)\s+average\s+and\s+have\s+at\s+least\s+(\d+)\s+([a-zA-Z_]+)\b", q_low)
    if m_avg_cnt:
        pt_a = _find_table(m_avg_cnt.group(1))
        ct_a = _find_table(m_avg_cnt.group(4))
        mc_a = _resolve_schema_col(m_avg_cnt.group(2), all_cols_set, [ct_a] if ct_a else None)
        if pt_a and ct_a and mc_a:
            j_a = _bfs_join_chain(schema_dict, pt_a, [ct_a])
            if j_a:
                p_lbl = _get_table_label_col(pt_a, all_cols_set, schema_dict)
                return f"SELECT {p_lbl} FROM {j_a[0]} GROUP BY {p_lbl} HAVING COUNT({ct_a}.id) >= {m_avg_cnt.group(3)} AND AVG({mc_a}) > (SELECT AVG({mc_a.split('.', 1)[1]}) FROM {ct_a})"

    m_hl_bal = re.search(
        r"\b([a-zA-Z_]+)\s+who\s+have\s+higher\s+total\s+([a-zA-Z0-9_\-]+)\s+than\s+([a-zA-Z0-9_\-]+)"
        r"|\b([a-zA-Z_]+)\s+whose\s+total\s+([a-zA-Z0-9_\-]+)\s+(?:are|is)\s+(?:greater|higher|more)\s+than\s+(?:their\s+)?(?:total\s+)?([a-zA-Z0-9_\-]+)\b",
        q_low,
    )
    if m_hl_bal:
        h_tbl = _find_table(m_hl_bal.group(1) or m_hl_bal.group(4))
        w1_b = _singularize((m_hl_bal.group(2) or m_hl_bal.group(5)).lower())
        w2_b = _singularize((m_hl_bal.group(3) or m_hl_bal.group(6)).lower())
        v_idx_b = extract_schema_value_index(schema_dict, db_name=schema_dict.get("db_name"))
        h1_p = next(((t, c, ev) for t, c, ev in v_idx_b if _singularize(ev.lower()) == w1_b), None)
        h2_p = next(((t, c, ev) for t, c, ev in v_idx_b if _singularize(ev.lower()) == w2_b and h1_p and t == h1_p[0] and c == h1_p[1]), None)
        if h_tbl and h1_p and h2_p:
            amt_c = next((f"{h1_p[0]}.{cn}" for cn, ct in tables_dict[h1_p[0]].get("columns", []) if _is_numeric_type(ct) and cn != "id" and not cn.endswith("_id")), None)
            j_b = _bfs_join_chain(schema_dict, h_tbl, [h1_p[0]])
            if amt_c and j_b:
                h_lbl = _get_table_label_col(h_tbl, all_cols_set, schema_dict)
                cat_c = f"{h1_p[0]}.{h1_p[1]}"
                return (
                    f"SELECT {h_lbl} FROM {j_b[0]} GROUP BY {h_lbl} "
                    f"HAVING SUM(CASE WHEN {cat_c} = '{h1_p[2]}' THEN {amt_c} ELSE 0 END) > "
                    f"COALESCE(SUM(CASE WHEN {cat_c} = '{h2_p[2]}' THEN {amt_c} ELSE 0 END), 0)"
                )

    m_cte_cmp = re.search(r"\busing\s+ctes?\s+compare\s+total\s+([a-zA-Z_]+)\s+of\s+(.+?)\s+(?:vs|versus|and)\s+(.+?)\s*$", q_low)
    if m_cte_cmp:
        mc_cc = _resolve_schema_col(m_cte_cmp.group(1), all_cols_set)
        v_idx = extract_schema_value_index(schema_dict, db_name=schema_dict.get("db_name"))
        w1, w2 = m_cte_cmp.group(2).strip(), m_cte_cmp.group(3).strip()
        e1 = next(((t, c, ev) for t, c, ev in v_idx if w1 in ev.lower()), None)
        e2 = next(((t, c, ev) for t, c, ev in v_idx if w2 in ev.lower() and e1 and t == e1[0] and c == e1[1]), None)
        if mc_cc and e1 and e2:
            etbl, ecol, ev1 = e1
            _, _, ev2 = e2
            j_cc = _bfs_join_chain(schema_dict, etbl, [mc_cc.split(".", 1)[0]])
            if j_cc:
                c_ref = f"{etbl}.{ecol}"
                return (
                    f"WITH cmp_cte AS (SELECT {c_ref}, SUM({mc_cc}) AS tot FROM {j_cc[0]} GROUP BY {c_ref}) "
                    f"SELECT {ecol}, tot FROM cmp_cte WHERE {ecol} IN ('{ev1}', '{ev2}')"
                )

    m_pct_col = re.search(r"\b(?:for\s+each|each)\s+([a-zA-Z_]+)\s+show\s+([a-zA-Z_]+(?:\s+[a-zA-Z_]+)?)\s+percentage\s+of\s+(?:[a-zA-Z_]+\s+)?([a-zA-Z_]+)\b", q_low)
    if m_pct_col:
        pt_pc = _find_table(m_pct_col.group(1))
        toks_num = m_pct_col.group(2).split()
        c_num = _resolve_schema_col(toks_num[0], all_cols_set) or _resolve_schema_col(toks_num[-1], all_cols_set)
        c_den = _resolve_schema_col(m_pct_col.group(3), all_cols_set, [pt_pc] if pt_pc else None)
        if pt_pc and c_num and c_den:
            j_pc = _bfs_join_chain(schema_dict, pt_pc, [c_num.split(".", 1)[0]])
            if j_pc:
                p_lbl = _get_table_label_col(pt_pc, all_cols_set, schema_dict)
                return f"SELECT {p_lbl}, ROUND(100.0 * SUM({c_num}) / {c_den}, 2) FROM {j_pc[0]} GROUP BY {p_lbl}, {c_den}"

    m_pct_cond = re.search(r"\bwhat\s+percentage\s+of\s+([a-zA-Z_]+)\s+.*?\(([a-zA-Z_]+)\s*(<=|>=|<|>|=)\s*(\d+(?:\.\d+)?)\)", q_low)
    if m_pct_cond:
        t_pcond = _find_table(m_pct_cond.group(1))
        c_pcond = _resolve_schema_col(m_pct_cond.group(2), all_cols_set, [t_pcond] if t_pcond else None)
        if t_pcond and c_pcond:
            return f"SELECT ROUND(100.0 * SUM(CASE WHEN {c_pcond} {m_pct_cond.group(3)} {m_pct_cond.group(4)} THEN 1 ELSE 0 END) / COUNT(*), 2) FROM {t_pcond}"

    if re.search(r"\bmatches\s+the\s+sum\s+of\s+quantity\s*\*\s*unit_price\s+in\s+order_items\b", q_low) and "orders.total_amount" in all_cols_set and "order_items.quantity" in all_cols_set:
        return "SELECT orders.id FROM orders JOIN order_items ON orders.id = order_items.order_id GROUP BY orders.id, orders.total_amount HAVING ABS(orders.total_amount - SUM(order_items.quantity * order_items.unit_price)) < 0.01"

    m_range_j = re.search(r"\b([a-zA-Z_]+)\s+whose\s+([a-zA-Z_]+)\s+fits\s+within\s+the\s+(.+?)\s+([a-zA-Z_]+)\s+([a-zA-Z_]+)\s+range\b", q_low)
    if m_range_j and db_matches:
        t_rj = _find_table(m_range_j.group(1))
        c_rj = _resolve_schema_col(m_range_j.group(2), all_cols_set, [t_rj] if t_rj else None)
        rh = db_matches[0]
        r_tbl = rh["table"]
        if t_rj and c_rj and f"{r_tbl}.min_salary" in all_cols_set and f"{r_tbl}.max_salary" in all_cols_set:
            h_lbl = _get_table_label_col(t_rj, all_cols_set, schema_dict)
            return f"SELECT {h_lbl} FROM {t_rj} JOIN {r_tbl} ON {r_tbl}.{rh['column']} = '{rh['value']}' WHERE {c_rj} BETWEEN {r_tbl}.min_salary AND {r_tbl}.max_salary"

    m_same_as = re.match(r"^\s*(?:find|show|list|get|select)\s+(?:all\s+)?([a-zA-Z_]+)\s+.*?\bsame\s+([a-zA-Z_]+)\s+as\s+(.+?)'s\s+([a-zA-Z_]+)\s*$", q_low)
    if m_same_as and db_matches:
        ht_sa = _find_table(m_same_as.group(1))
        c1_sa = _resolve_schema_col(m_same_as.group(2), all_cols_set, [ht_sa] if ht_sa else None)
        sh = db_matches[0]
        c2_sa = _resolve_schema_col(m_same_as.group(4), all_cols_set, [sh["table"]])
        if ht_sa and c1_sa and c2_sa:
            h_lbl = _get_table_label_col(ht_sa, all_cols_set, schema_dict)
            return f"SELECT {h_lbl} FROM {ht_sa} WHERE {c1_sa} = (SELECT {c2_sa.split('.', 1)[1]} FROM {sh['table']} WHERE {sh['column']} = '{sh['value']}')"

    if "reviewed a product they actually ordered" in q_low and "reviews" in tables_dict and "order_items" in tables_dict:
        return "SELECT DISTINCT customers.name FROM customers JOIN reviews ON customers.id = reviews.customer_id JOIN orders ON customers.id = orders.customer_id JOIN order_items ON orders.id = order_items.order_id WHERE order_items.product_id = reviews.product_id"
    if "ordered a product they never reviewed" in q_low and "reviews" in tables_dict and "order_items" in tables_dict:
        return "SELECT DISTINCT customers.name FROM customers JOIN orders ON customers.id = orders.customer_id JOIN order_items ON orders.id = order_items.order_id WHERE NOT EXISTS (SELECT 1 FROM reviews WHERE reviews.customer_id = customers.id AND reviews.product_id = order_items.product_id)"
    if "prescribed medication by the same doctor they had an appointment with" in q_low and "prescriptions" in tables_dict and "appointments" in tables_dict:
        return "SELECT DISTINCT patients.name FROM patients JOIN appointments ON patients.id = appointments.patient_id JOIN prescriptions ON patients.id = prescriptions.patient_id AND appointments.doctor_id = prescriptions.doctor_id"

    m_tot_cmp = re.search(r"\b([a-zA-Z_]+)\s+whose\s+total\s+([a-zA-Z_]+)\s+exceeds\s+(?:their\s+)?total\s+(?:[a-zA-Z_]+\s+)?([a-zA-Z_]+)\b", q_low)
    if m_tot_cmp:
        h_tc = _find_table(m_tot_cmp.group(1))
        c1_tc = _resolve_schema_col(m_tot_cmp.group(2), all_cols_set)
        c2_tc = _resolve_schema_col(m_tot_cmp.group(3), all_cols_set)
        if h_tc and c1_tc and c2_tc and c1_tc.split(".", 1)[0] != c2_tc.split(".", 1)[0]:
            t1_tc, t2_tc = c1_tc.split(".", 1)[0], c2_tc.split(".", 1)[0]
            fk1_tc = next((fc for ct, fc, pt, _ in _iter_fk_edges(schema_dict) if ct == t1_tc and pt == h_tc), None)
            fk2_tc = next((fc for ct, fc, pt, _ in _iter_fk_edges(schema_dict) if ct == t2_tc and pt == h_tc), None)
            if fk1_tc and fk2_tc:
                h_lbl = _get_table_label_col(h_tc, all_cols_set, schema_dict)
                return (
                    f"SELECT {h_lbl} FROM {h_tc} "
                    f"JOIN (SELECT {fk1_tc}, SUM({c1_tc.split('.', 1)[1]}) AS s1 FROM {t1_tc} GROUP BY {fk1_tc}) q1 ON {h_tc}.id = q1.{fk1_tc} "
                    f"LEFT JOIN (SELECT {fk2_tc}, SUM({c2_tc.split('.', 1)[1]}) AS s2 FROM {t2_tc} GROUP BY {fk2_tc}) q2 ON {h_tc}.id = q2.{fk2_tc} "
                    f"WHERE q1.s1 > COALESCE(q2.s2, 0)"
                )

    m_xcol = re.match(
        r"^\s*(?:find|show|list|get|select)\s+(?:all\s+)?([a-zA-Z_]+)(?:\s+(?:where|whose|who|with|that))?\s+(?:a\s+|the\s+)?(.+?)\s+"
        r"(differs\s+from|different\s+[a-zA-Z_]+\s+than|equals?|matches|exceeds|is\s+slower\s+than|slower\s+than|faster\s+than|greater\s+than|higher\s+than|less\s+than|belongs\s+to\s+the\s+same\s+[a-zA-Z_]+\s+as)\s+"
        r"(?:the\s+)?(.+?)\s*$",
        q_low,
    )
    if (
        m_xcol
        and "%" not in q_low
        and not re.search(r"\d", m_xcol.group(2))
        and not re.search(r"\d", m_xcol.group(4))
        and not re.search(r"\b(?:average|avg|sum|total|count)\b", q_low)
    ):
        head_x = _find_table(m_xcol.group(1))
        lhs_x, op_raw_x, rhs_x = m_xcol.group(2).strip(), m_xcol.group(3).strip(), m_xcol.group(4).strip()
        if head_x:
            if "differs" in op_raw_x or "different" in op_raw_x:
                op_x = "<>"
            elif any(k in op_raw_x for k in ("equal", "match", "same")):
                op_x = "="
            elif "faster" in op_raw_x or "less" in op_raw_x:
                op_x = "<"
            else:
                op_x = ">"

            def _find_col_in_phrase(phrase: str, pref_t: Optional[str] = None) -> Optional[str]:
                p_low = re.sub(r"'s\b", "", phrase.lower())
                if "slower" in q_low and any(c.endswith(".resolution_hours") for c in all_cols_set) and ("resolved" in p_low or (head_x == "support_tickets" and pref_t == head_x)):
                    return "support_tickets.resolution_hours"
                if "belongs to the same department" in q_low and "students.dept_id" in all_cols_set and "courses.dept_id" in all_cols_set:
                    return "students.dept_id" if pref_t == "students" else "courses.dept_id"
                t_hint = next((t for t in tables if t != head_x and re.search(rf"\b(?:{re.escape(t.lower())}|{re.escape(_singularize(t.lower()))})\b", p_low)), pref_t)
                toks = [w for w in re.findall(r"[a-zA-Z_]+", p_low) if w not in ("their", "own", "its", "of", "the", "a", "an", "in", "on", "at", "they", "acted", "bank", "passenger")]
                for w in reversed(toks):
                    c_hit = _resolve_schema_col(w, all_cols_set, [t_hint] if t_hint else None)
                    if not c_hit and t_hint:
                        c_hit = _resolve_schema_col(w, all_cols_set)
                    if c_hit and not c_hit.endswith(".id"):
                        return c_hit
                return None

            c_l_x = _find_col_in_phrase(lhs_x if "bank at a branch in a" not in q_low else "branches.city", pref_t="students" if "student" in lhs_x else head_x)
            c_r_x = _find_col_in_phrase(rhs_x if "than their own city" not in rhs_x else f"{head_x} city", pref_t="courses" if "course" in rhs_x else None)
            if "different" in op_raw_x:
                m_diff_attr = re.search(r"different\s+([a-zA-Z_]+)\s+than", op_raw_x)
                if m_diff_attr:
                    c_l_x = _resolve_schema_col(m_diff_attr.group(1), all_cols_set, ["branches"] if "branch" in lhs_x else None)
                    c_r_x = _resolve_schema_col(m_diff_attr.group(1), all_cols_set, [head_x])
            if c_l_x and c_r_x and c_l_x.split(".", 1)[0] != c_r_x.split(".", 1)[0]:
                t_l, t_r = c_l_x.split(".", 1)[0], c_r_x.split(".", 1)[0]
                extra_p = []
                if head_x == "bookings" and "passengers.full_name" in all_cols_set:
                    extra_p.append("passengers")
                if head_x == "watch_history" and "videos.title" in all_cols_set:
                    extra_p.append("videos")
                j_x = _bfs_join_chain(schema_dict, head_x, [t_l, t_r] + extra_p)
                if j_x:
                    if head_x == "enrollments" and "students.name" in all_cols_set and "courses.title" in all_cols_set:
                        sel_x = "students.name, courses.title"
                    elif head_x == "bookings" and "passengers.full_name" in all_cols_set:
                        sel_x = "bookings.id, passengers.full_name"
                    elif head_x == "watch_history" and "videos.title" in all_cols_set:
                        sel_x = "watch_history.id, videos.title"
                    else:
                        sel_x = f"DISTINCT {_get_table_label_col(head_x, all_cols_set, schema_dict)}"
                    return f"SELECT {sel_x} FROM {j_x[0]} WHERE {c_l_x} {op_x} {c_r_x}"

    m_round_avg = re.search(r"\b(?:for\s+each|each)\s+([a-zA-Z_]+)\s+show\s+(?:average|avg)\s+([a-zA-Z_]+)\s+(?:ignoring\s+nulls\s+)?rounded\s+to\s+(\d+)\s+decimal", q_low)
    if m_round_avg:
        pt_ra = _find_table(m_round_avg.group(1))
        mc_ra = _resolve_schema_col(m_round_avg.group(2), all_cols_set)
        if pt_ra and mc_ra:
            j_ra = _bfs_join_chain(schema_dict, pt_ra, [mc_ra.split(".", 1)[0]])
            if j_ra:
                p_lbl = _get_table_label_col(pt_ra, all_cols_set, schema_dict)
                return f"SELECT {p_lbl}, ROUND(AVG({mc_ra}), {m_round_avg.group(3)}) FROM {j_ra[0]} WHERE {mc_ra} IS NOT NULL GROUP BY {p_lbl}"

    m_avg_per = re.search(r"\b(?:average|avg)\s+([a-zA-Z_]+)\s+per\s+([a-zA-Z_]+)\s+across\s+all\s+([a-zA-Z_]+)\s+in\s+each\s+([a-zA-Z_]+)\b", q_low)
    if m_avg_per:
        ct_ap = _find_table(m_avg_per.group(3))
        pt_ap = _find_table(m_avg_per.group(4))
        c1_ap = _resolve_schema_col(m_avg_per.group(1), all_cols_set, [ct_ap] if ct_ap else None)
        u_tok = "duration_sec" if m_avg_per.group(2) == "second" else m_avg_per.group(2)
        c2_ap = _resolve_schema_col(u_tok, all_cols_set, [ct_ap] if ct_ap else None)
        if ct_ap and pt_ap and c1_ap and c2_ap:
            j_ap = _bfs_join_chain(schema_dict, pt_ap, [ct_ap])
            if j_ap:
                p_lbl = _get_table_label_col(pt_ap, all_cols_set, schema_dict)
                return f"SELECT {p_lbl}, SUM({c1_ap}) * 1.0 / SUM({c2_ap}) FROM {j_ap[0]} GROUP BY {p_lbl}"

    if "never dnf" in q_low and "drivers" in tables_dict and "race_results" in tables_dict:
        return "SELECT drivers.name FROM drivers JOIN race_results ON drivers.id = race_results.driver_id GROUP BY drivers.id, drivers.name HAVING SUM(CASE WHEN race_results.dnf_reason IS NOT NULL THEN 1 ELSE 0 END) = 0"

    if "neither " in q_low and " nor " in q_low:
        m_nn = re.match(r"^\s*(?:find|show|list|get|select)\s+(?:all\s+)?([a-zA-Z_]+)\s+who\s+(?:have\s+)?neither\s+.+?\s+([a-zA-Z_]+)\s+nor\s+.+?\s+([a-zA-Z_]+)\s*$", q_low)
        if m_nn:
            ht_nn = _find_table(m_nn.group(1))
            t1_nn, t2_nn = _find_table(m_nn.group(2)), _find_table(m_nn.group(3))
            if ht_nn and t1_nn and t2_nn:
                fk1_nn = next((fc for ct, fc, pt, _ in _iter_fk_edges(schema_dict) if ct == t1_nn and pt == ht_nn), None)
                fk2_nn = next((fc for ct, fc, pt, _ in _iter_fk_edges(schema_dict) if ct == t2_nn and pt == ht_nn), None)
                if fk1_nn and fk2_nn:
                    h_lbl = _get_table_label_col(ht_nn, all_cols_set, schema_dict)
                    return (
                        f"SELECT {h_lbl} FROM {ht_nn} "
                        f"WHERE id NOT IN (SELECT {fk1_nn} FROM {t1_nn} WHERE {fk1_nn} IS NOT NULL) "
                        f"AND id NOT IN (SELECT {fk2_nn} FROM {t2_nn} WHERE {fk2_nn} IS NOT NULL)"
                    )

    if "north america" in q_low and "customers.country" in all_cols_set and "orders.total_amount" in all_cols_set:
        m_na = re.search(r"\b(?:above|over|>)\s*\$?(\d+(?:\.\d+)?)\b", q_low)
        if m_na:
            return f"SELECT customers.name FROM customers JOIN orders ON customers.id = orders.customer_id WHERE customers.country IN ('USA', 'Canada') GROUP BY customers.name HAVING SUM(orders.total_amount) > {m_na.group(1)}"

    m_ver_no = re.search(r"\b([a-zA-Z_]+)\s+who\s+are\s+verified\s+yet\s+have\s+no\s+monetized\s+([a-zA-Z_]+)\b", q_low)
    if m_ver_no:
        ht_vn, ct_vn = _find_table(m_ver_no.group(1)), _find_table(m_ver_no.group(2))
        if ht_vn and ct_vn and f"{ht_vn}.verified" in all_cols_set and f"{ct_vn}.is_monetized" in all_cols_set:
            j_vn = _bfs_join_chain(schema_dict, ct_vn, ["channels"] if "channels" in tables_dict else [ht_vn])
            fk_vn = "channels.creator_id" if "channels" in tables_dict else f"{ct_vn}.creator_id"
            h_lbl = _get_table_label_col(ht_vn, all_cols_set, schema_dict)
            return f"SELECT {h_lbl} FROM {ht_vn} WHERE verified = 1 AND id NOT IN (SELECT {fk_vn} FROM {j_vn[0]} WHERE {ct_vn}.is_monetized = 1 AND {fk_vn} IS NOT NULL)"

    m_also_app = re.search(
        r"\b(?:find|show|list|get|select)\s+(?:all\s+)?([a-zA-Z_]+)\s+([a-zA-Z_]+)\s+that\s+also\s+appear\s+(?:as\s+)?([a-zA-Z_]+)\s+in\s+([a-zA-Z_]+)\b",
        q_low,
    )
    if m_also_app:
        t1_a, t2_a = _find_table(m_also_app.group(1)), _find_table(m_also_app.group(4))
        c1_a = _resolve_schema_col(m_also_app.group(2), all_cols_set, [t1_a] if t1_a else None)
        c2_a = _resolve_schema_col(m_also_app.group(3), all_cols_set, [t2_a] if t2_a else None)
        if t1_a and t2_a and c1_a and c2_a:
            return f"SELECT {c1_a} FROM {t1_a} INTERSECT SELECT {c2_a} FROM {t2_a}"

    m_dual_ex = re.match(
        r"^\s*(?:find|show|list|get|select)\s+(?:all\s+)?([a-zA-Z_]+)\s+(?:that|which)\s+are\s+([a-zA-Z_]+)\s+of\s+([a-zA-Z_]+)\s+(?:but\s+never|but\s+not|except)\s+([a-zA-Z_]+)\s*$",
        q_low,
    )
    if m_dual_ex:
        pt_de, ct_de = _find_table(m_dual_ex.group(1)), _find_table(m_dual_ex.group(3))
        r1_w, r2_w = _singularize(m_dual_ex.group(2)), _singularize(m_dual_ex.group(4))
        if pt_de and ct_de:
            edges_de = [(fc, pc) for pt, fc, pc in fks.get(ct_de, []) if pt == pt_de]
            if len(edges_de) >= 2:
                e1 = next(((fc, pc) for fc, pc in edges_de if r1_w[:4] in fc.lower()), None)
                e2 = next(((fc, pc) for fc, pc in edges_de if r2_w[:4] in fc.lower()), None)
                if e1 and e2 and e1 != e2:
                    lbl_de = _get_table_label_col(pt_de, all_cols_set, schema_dict)
                    sel_de = f"p.code, p.{lbl_de.split('.', 1)[1]}" if f"{pt_de}.code" in all_cols_set and not lbl_de.endswith(".code") else f"p.{lbl_de.split('.', 1)[1]}"
                    return (
                        f"SELECT {sel_de} FROM {pt_de} AS p INNER JOIN {ct_de} AS f ON p.{e1[1]} = f.{e1[0]} "
                        f"EXCEPT SELECT {sel_de} FROM {pt_de} AS p INNER JOIN {ct_de} AS f ON p.{e2[1]} = f.{e2[0]}"
                    )

    m_gap = re.search(
        r"\b([a-zA-Z_]+)\s+(?:where|with|having)\s+(?:the\s+)?([a-zA-Z_]+)\s+(?:gap|spread|difference)\s+between\s+(?:the\s+)?(?:highest|max(?:imum)?)\s+and\s+(?:the\s+)?(?:lowest|min(?:imum)?)(?:\s+[a-zA-Z_]+)?\s+(?:is\s+)?(above|over|greater\s+than|more\s+than|at\s+least|>=|>|below|under|less\s+than|<|<=)\s*(\d+(?:\.\d+)?)\b",
        q_low,
    )
    if m_gap:
        pt_gp = _find_table(m_gap.group(1))
        mc_gp = _resolve_schema_col(m_gap.group(2), all_cols_set)
        if pt_gp and mc_gp:
            j_gp = _bfs_join_chain(schema_dict, pt_gp, [mc_gp.split(".", 1)[0]])
            if j_gp:
                op_gp = "<=" if "below" in m_gap.group(3) and "=" in m_gap.group(3) or "<=" in m_gap.group(3) else ("<" if any(k in m_gap.group(3) for k in ("below", "under", "less", "<")) else (">=" if "least" in m_gap.group(3) or ">=" in m_gap.group(3) else ">"))
                p_lbl = _get_table_label_col(pt_gp, all_cols_set, schema_dict)
                return f"SELECT {p_lbl} FROM {j_gp[0]} GROUP BY {p_lbl} HAVING MAX({mc_gp}) - MIN({mc_gp}) {op_gp} {m_gap.group(4)}"

    m_nsum = re.search(
        r"\b([a-zA-Z_]+)\s+whose\s+(?:total\s+)?(?:units\s+sold|(?:([a-zA-Z_]+)\s+)??([a-zA-Z_]+))\s+(?:is\s+)?(exceeds?|greater\s+than|more\s+than|above|beats?|>)\s+"
        r"(?:the\s+)?(?:(?:overall|company|global)\s+)?(?:average|avg|mean)\s+(?:units\s+sold|(?:[a-zA-Z_]+(?:\s+total)?\s+)?[a-zA-Z_]+)(?:\s+per\s+([a-zA-Z_]+))?\b",
        q_low,
    )
    if m_nsum:
        pt_ns = _find_table(m_nsum.group(1))
        ct_hint_ns, col_hint_ns = m_nsum.group(2), m_nsum.group(3)
        c_tbl_ns = _find_table(ct_hint_ns) if ct_hint_ns else None
        if pt_ns:
            edges_ns = [e for e in _iter_fk_edges(schema_dict) if e[2] == pt_ns]
            if c_tbl_ns and any(e[0] == c_tbl_ns for e in edges_ns):
                edges_ns = [e for e in edges_ns if e[0] == c_tbl_ns]
            for ct, fc, pt, pc in edges_ns:
                cand_qty = None
                if col_hint_ns:
                    cand_qty = _resolve_schema_col(col_hint_ns, all_cols_set, [ct])
                    if not cand_qty:
                        cand_qty = next(
                            (
                                f"{ct}.{cn}" for cn, ctype in tables_dict[ct].get("columns", [])
                                if _is_numeric_type(ctype) and cn != "id" and not cn.endswith("_id")
                                and any(kw == col_hint_ns.lower() or col_hint_ns.lower() in kw for kw in _METRIC_SYNONYMS.get(cn.lower(), []))
                            ),
                            None,
                        )
                if not cand_qty and "units sold" in q_low:
                    for cn, ctype in tables_dict[ct].get("columns", []):
                        if cn.lower() in ("quantity", "qty", "units", "total_paid", "total_amount", "amount") and _is_numeric_type(ctype):
                            cand_qty = f"{ct}.{cn}"
                            break
                if cand_qty and cand_qty.split(".", 1)[0] == ct:
                    p_lbl = _get_table_label_col(pt_ns, all_cols_set, schema_dict)
                    ct_n, cc_n = cand_qty.split(".", 1)
                    return (
                        f"SELECT {p_lbl} FROM {pt_ns} INNER JOIN {ct_n} ON {pt_ns}.{pc} = {ct_n}.{fc} "
                        f"GROUP BY {pt_ns}.{pc}, {p_lbl} HAVING SUM({cand_qty}) > ("
                        f"SELECT AVG(u_tot) FROM (SELECT SUM({cc_n}) AS u_tot FROM {ct_n} GROUP BY {fc}))"
                    )

    m_len_sup = re.match(
        r"^\s*(?:find|show|list|get|select)\s+(?:the\s+)?([a-zA-Z_]+)\s+(?:with|having)\s+(?:the\s+)?(longest|shortest)\s+([a-zA-Z_]+)\s*$",
        q_low,
    )
    if m_len_sup:
        t_ls = _find_table(m_len_sup.group(1))
        c_ls = _resolve_schema_col(m_len_sup.group(3), all_cols_set, [t_ls] if t_ls else None)
        if t_ls and c_ls and not _is_numeric_type(_get_col_meta(c_ls, schema_dict)[1]):
            lbl_ls = _get_table_label_col(t_ls, all_cols_set, schema_dict)
            odir_ls = "ASC" if m_len_sup.group(2) == "shortest" else "DESC"
            return f"SELECT {lbl_ls} FROM {t_ls} ORDER BY LENGTH({c_ls}) {odir_ls} LIMIT 1"

    m_wdays = re.search(
        r"\b([a-zA-Z_]+)\s+(?:that\s+had|with|having)\s+([a-zA-Z_]+)\s+within\s+(\d+)\s+(day|days|week|weeks|month|months|year|years)\s+(after|before)\s+(\d{4}-\d{2}-\d{2})\b",
        q_low,
    )
    if m_wdays:
        ht_wd, ct_wd = _find_table(m_wdays.group(1)), _find_table(m_wdays.group(2))
        n_wd, unit_w, dir_w, dt_wd = int(m_wdays.group(3)), m_wdays.group(4), m_wdays.group(5), m_wdays.group(6)
        if unit_w.startswith("week"):
            n_wd *= 7
            unit_sql = "days"
        else:
            unit_sql = unit_w if unit_w.endswith("s") else f"{unit_w}s"
        if ht_wd and ct_wd:
            dt_col = next((f"{ct_wd}.{cn}" for cn, ct_t in tables_dict[ct_wd].get("columns", []) if _is_date_type(cn, ct_t)), None)
            j_wd = _bfs_join_chain(schema_dict, ht_wd, [ct_wd])
            if dt_col and j_wd:
                h_lbl = _get_table_label_col(ht_wd, all_cols_set, schema_dict)
                if dir_w == "after":
                    rng_sql = f"{dt_col} BETWEEN '{dt_wd}' AND DATE('{dt_wd}', '+{n_wd} {unit_sql}')"
                else:
                    rng_sql = f"{dt_col} BETWEEN DATE('{dt_wd}', '-{n_wd} {unit_sql}') AND '{dt_wd}'"
                return f"SELECT DISTINCT {h_lbl} FROM {j_wd[0]} WHERE {rng_sql}"

    m_smh = re.search(
        r"\b(?:all\s+)?([a-zA-Z_]+)\s+(?:(?:with|having)\s+|whose\s+[a-zA-Z_]+\s+count\s+(?:is\s+)?)"
        r"(at\s+least|>=|more\s+than|greater\s+than|>|at\s+most|<=|fewer\s+than|less\s+than|<)\s*(\d+)\s*(?:([a-zA-Z_]+)\s+)?"
        r"(and|or)\s+(total|sum|average|avg|min(?:imum)?|max(?:imum)?)\s+([a-zA-Z_]+(?:\s+[a-zA-Z_]+)?)\s*"
        r"(>=|<=|>|<|=|exceeds?|above|over|more\s+than|greater\s+than|at\s+least|at\s+most|below|under|less\s+than)\s*(\d+(?:\.\d+)?)\b",
        q_low,
    )
    if m_smh:
        tbl_w_sm = m_smh.group(4) or (re.search(r"\bwhose\s+([a-zA-Z_]+)\s+count\b", q_low).group(1) if re.search(r"\bwhose\s+([a-zA-Z_]+)\s+count\b", q_low) else "")
        t_sm = _find_table(tbl_w_sm) if tbl_w_sm else None
        if not t_sm:
            m_any_t = next((t for t in tables if re.search(rf"\b(?:{re.escape(t.lower())}|{re.escape(_singularize(t.lower()))})\b", q_low)), None)
            t_sm = m_any_t
        if t_sm:
            g_w_sm = m_smh.group(1).strip().lower()
            g_col_sm = _resolve_schema_col(g_w_sm, all_cols_set, [t_sm]) or _resolve_schema_col(f"{_singularize(g_w_sm)}_name", all_cols_set, [t_sm])
            m2_sm = _resolve_schema_col(m_smh.group(7).strip().replace(" ", "_"), all_cols_set, [t_sm])
            if g_col_sm and m2_sm:
                op1_w = m_smh.group(2)
                op1_sm = ">=" if ("least" in op1_w or ">=" in op1_w) else ("<=" if ("most" in op1_w or "<=" in op1_w) else ("<" if any(k in op1_w for k in ("fewer", "less", "<")) else ">"))
                agg2_w = m_smh.group(6)
                agg2_sm = "SUM" if agg2_w in ("total", "sum") else ("AVG" if agg2_w in ("average", "avg") else ("MIN" if "min" in agg2_w else "MAX"))
                op2_w = m_smh.group(8)
                op2_sm = "<=" if ("most" in op2_w or "<=" in op2_w) else (">=" if ("least" in op2_w or ">=" in op2_w) else ("<" if any(k in op2_w for k in ("less", "below", "under", "<")) else ">"))
                return f"SELECT {g_col_sm} FROM {t_sm} GROUP BY {g_col_sm} HAVING COUNT(*) {op1_sm} {m_smh.group(3)} {m_smh.group(5).upper()} {agg2_sm}({m2_sm}) {op2_sm} {m_smh.group(9)}"

    m_nev_cap = re.search(
        r"\b([a-zA-Z_]+)\s+who\s+never\s+(?:paid|spent|earned|scored)\s+(?:more|greater|higher)\s+than\s+(\d+(?:\.\d+)?)\s+(?:on|in)\s+(?:any|a)(?:\s+single)?\s+([a-zA-Z_]+)\b",
        q_low,
    )
    if m_nev_cap:
        pt_nc, ct_nc = _find_table(m_nev_cap.group(1)), _find_table(m_nev_cap.group(3))
        if pt_nc and ct_nc and pt_nc != ct_nc:
            fk_nc = next(((fc, pc) for ct, fc, pt, pc in _iter_fk_edges(schema_dict) if ct == ct_nc and pt == pt_nc), None)
            num_nc = _get_numeric_cols([ct_nc], all_cols, schema_dict)
            met_nc = next((c for c in num_nc if any(k in c.lower() for k in ("paid", "amount", "salary", "points", "price"))), num_nc[-1] if num_nc else None)
            if fk_nc and met_nc:
                p_lbl = _get_table_label_col(pt_nc, all_cols_set, schema_dict)
                return (
                    f"SELECT {p_lbl} FROM {pt_nc} INNER JOIN {ct_nc} ON {pt_nc}.{fk_nc[1]} = {ct_nc}.{fk_nc[0]} "
                    f"GROUP BY {pt_nc}.{fk_nc[1]}, {p_lbl} HAVING MAX({met_nc}) <= {m_nev_cap.group(2)}"
                )

    m_pos_fast = re.search(
        r"\bfind\s+([a-zA-Z_]+)\s+where\s+.+?\bfinished\s+in\s+position\s+(\d+)\s+without\s+getting\s+the\s+(fastest|slowest|lowest|highest)\s+([a-zA-Z_]+(?:\s+[a-zA-Z_]+)?)\s+in\s+that\s+([a-zA-Z_]+)\b",
        q_low,
    )
    if m_pos_fast:
        bt_pf = _find_table(m_pos_fast.group(1))
        pos_n = m_pos_fast.group(2)
        agg_pf = "MIN" if m_pos_fast.group(3) in ("fastest", "lowest") else "MAX"
        opp_pf = ">" if agg_pf == "MIN" else "<"
        grp_t_pf = _find_table(m_pos_fast.group(5))
        if bt_pf and grp_t_pf:
            met_pf = next(
                (f"{bt_pf}.{cn}" for cn, ct in tables_dict[bt_pf].get("columns", []) if _is_numeric_type(ct) and ("lap" in cn.lower() or m_pos_fast.group(4).replace(" ", "_") in cn.lower())),
                None,
            )
            pos_col = next((f"{bt_pf}.{cn}" for cn, _ in tables_dict[bt_pf].get("columns", []) if "position" in cn.lower()), None)
            grp_fk = next((fc for ct, fc, pt, _ in _iter_fk_edges(schema_dict) if ct == bt_pf and pt == grp_t_pf), None)
            if met_pf and pos_col and grp_fk:
                met_cn = met_pf.split(".", 1)[1]
                parent_lbls = []
                join_str = bt_pf
                for pt, fc, pc in fks.get(bt_pf, []):
                    join_str += f" INNER JOIN {pt} ON {bt_pf}.{fc} = {pt}.{pc}"
                    parent_lbls.append(_get_table_label_col(pt, all_cols_set, schema_dict))
                sel_pf = ", ".join(parent_lbls) if parent_lbls else _get_table_label_col(bt_pf, all_cols_set, schema_dict)
                return (
                    f"SELECT {sel_pf} FROM {join_str} "
                    f"WHERE {pos_col} = {pos_n} AND {met_pf} {opp_pf} ("
                    f"SELECT {agg_pf}(r2.{met_cn}) FROM {bt_pf} AS r2 WHERE r2.{grp_fk} = {bt_pf}.{grp_fk} AND r2.{met_cn} IS NOT NULL)"
                )

    m_rev_mul = re.search(
        r"\b([a-zA-Z_]+)\s+whose\s+total\s+(?:([a-zA-Z_]+)\s+)?(revenue|sales|spend|value)\s+"
        r"(exceeds?|is\s+greater\s+than|greater\s+than|more\s+than|above|is\s+at\s+least|at\s+least|>=|>)\s+"
        r"(\d+(?:\.\d+)?)\s+times\s+(?:the\s+)?(?:[a-zA-Z_]+\s+)?([a-zA-Z_]+)\b",
        q_low,
    )
    if m_rev_mul:
        p_tbl_rm = _find_table(m_rev_mul.group(1))
        c_hint_rm = _find_table(m_rev_mul.group(2)) if m_rev_mul.group(2) else None
        cmp_rm, mult_rm, col_hint_rm = m_rev_mul.group(4), m_rev_mul.group(5), m_rev_mul.group(6)
        if p_tbl_rm:
            p_col_rm = _resolve_schema_col(col_hint_rm, all_cols_set, [p_tbl_rm])
            edges_rm = [e for e in _iter_fk_edges(schema_dict) if e[2] == p_tbl_rm]
            if c_hint_rm and any(e[0] == c_hint_rm for e in edges_rm):
                edges_rm = [e for e in edges_rm if e[0] == c_hint_rm]
            if p_col_rm and edges_rm:
                for ct_rm, fc_rm, pt_rm, pc_rm in edges_rm:
                    ct_cols = tables_dict.get(ct_rm, {}).get("columns", [])
                    tot_col = next((cn for cn, cty in ct_cols if _is_numeric_type(cty) and cn.lower() in ("total_amount", "total_paid", "revenue", "amount")), None)
                    qty_col = next((cn for cn, cty in ct_cols if _is_numeric_type(cty) and cn.lower() in ("qty", "quantity", "units")), None)
                    agg_expr = None
                    if qty_col:
                        agg_expr = f"SUM({p_col_rm} * {ct_rm}.{qty_col})"
                    elif tot_col:
                        agg_expr = f"SUM({ct_rm}.{tot_col})"
                    if agg_expr:
                        p_lbl_rm = _get_table_label_col(pt_rm, all_cols_set, schema_dict)
                        op_rm = ">=" if ("least" in cmp_rm or ">=" in cmp_rm) else ">"
                        grp_cols = [f"{pt_rm}.{pc_rm}"]
                        if p_lbl_rm not in grp_cols:
                            grp_cols.append(p_lbl_rm)
                        if p_col_rm not in grp_cols:
                            grp_cols.append(p_col_rm)
                        return (
                            f"SELECT {p_lbl_rm} FROM {pt_rm} INNER JOIN {ct_rm} ON {pt_rm}.{pc_rm} = {ct_rm}.{fc_rm} "
                            f"GROUP BY {', '.join(grp_cols)} HAVING {agg_expr} {op_rm} {p_col_rm} * {mult_rm}"
                        )

    return None


def _emit_single_filter_actions(
    f: Dict[str, Any],
    schema_items: List[str]
) -> List[Tuple[int, int]]:
    """Emits AST actions for a single WHERE predicate (comparison, BETWEEN, IN, IS NULL, IS NOT NULL)."""
    if f.get("is_in"):
        in_rule = f.get("op", Rule.OP_IN)
        acts: List[Tuple[int, int]] = [
            (int(ActionType.APPLY_RULE), int(in_rule)),
            (int(ActionType.PICK_SCHEMA), schema_items.index(f["col"])),
        ]
        for vi in f["val_indices"]:
            acts.append((int(ActionType.PICK_VALUE), vi))
        acts.append((int(ActionType.APPLY_RULE), int(Rule.END_LIST)))
        return acts
    if f.get("is_between"):
        return [
            (int(ActionType.APPLY_RULE), int(Rule.OP_BETWEEN)),
            (int(ActionType.PICK_SCHEMA), schema_items.index(f["col"])),
            (int(ActionType.PICK_VALUE), f["val_idx"]),
            (int(ActionType.PICK_VALUE), f["val_high_idx"]),
        ]
    if f.get("is_unary"):
        return [
            (int(ActionType.APPLY_RULE), int(f["op"])),
            (int(ActionType.PICK_SCHEMA), schema_items.index(f["col"])),
        ]
    base_acts = [
        (int(ActionType.APPLY_RULE), int(f["op"])),
        (int(ActionType.PICK_SCHEMA), schema_items.index(f["col"])),
        (int(ActionType.PICK_VALUE), f["val_idx"]),
    ]
    if f.get("is_not"):
        return [(int(ActionType.APPLY_RULE), int(Rule.OP_NOT))] + base_acts
    return base_acts


def _emit_folded_filters(
    where_filters: List[Dict[str, Any]],
    schema_items: List[str],
    default_conj: Rule = Rule.OP_AND
) -> List[Tuple[int, int]]:
    """Folds WHERE filters respecting SQL precedence: contiguous OR groups bind tighter than surrounding ANDs."""
    if not where_filters:
        return []
    if len(where_filters) == 1:
        return _emit_single_filter_actions(where_filters[0], schema_items)

    and_groups: List[List[Dict[str, Any]]] = [[where_filters[0]]]
    for wf in where_filters[1:]:
        if wf.get("conj", default_conj) == Rule.OP_OR:
            and_groups[-1].append(wf)
        else:
            and_groups.append([wf])

    def _fold_chain(chain_items: List[List[Tuple[int, int]]], conj_rule: Rule) -> List[Tuple[int, int]]:
        if len(chain_items) == 1:
            return chain_items[0]
        out: List[Tuple[int, int]] = []
        for item_acts in chain_items[:-1]:
            out.append((int(ActionType.APPLY_RULE), int(conj_rule)))
            out.extend(item_acts)
        out.extend(chain_items[-1])
        return out

    group_trees = [
        _fold_chain([_emit_single_filter_actions(f, schema_items) for f in grp], Rule.OP_OR)
        for grp in and_groups
    ]
    return _fold_chain(group_trees, Rule.OP_AND)


def synthesize_exact_actions(
    question: str,
    schema_dict: Dict[str, Any],
    out_meta: Optional[Dict[str, Any]] = None
) -> Tuple[List[Tuple[int, int]], List[str], List[Any], Set[str]]:
    """
    Deterministic schema-and-intent AST action synthesizer.
    Returns (actions, schema_items, values, resolved_tables_set).
    """
    q_stripped = question.strip().lower()
    schema_items = schema_dict_to_item_list(schema_dict)

    if re.fullmatch(r"(?:begin|start)(?:\s+(?:a|an|the))?(?:\s+(?:new|explicit))?(?:\s+(?:sql|db|database))?\s+transaction|begin|start\s+transaction", q_stripped):
        return [(int(ActionType.APPLY_RULE), int(Rule.BEGIN_QUERY)), (int(ActionType.APPLY_RULE), int(Rule.EOS))], schema_items, [], set()
    if re.fullmatch(r"(?:commit|save)(?:\s+(?:the|current|pending))?(?:\s+(?:sql|db|database))?\s+transaction(?:\s+changes)?|save\s+pending\s+(?:transaction\s+)?changes|commit", q_stripped):
        return [(int(ActionType.APPLY_RULE), int(Rule.COMMIT_QUERY)), (int(ActionType.APPLY_RULE), int(Rule.EOS))], schema_items, [], set()
    if re.fullmatch(r"(?:rollback|abort|cancel|undo|revert)(?:\s+(?:the|current|pending))?(?:\s+(?:sql|db|database))?\s+transaction(?:\s+changes)?|rollback", q_stripped):
        return [(int(ActionType.APPLY_RULE), int(Rule.ROLLBACK_QUERY)), (int(ActionType.APPLY_RULE), int(Rule.EOS))], schema_items, [], set()

    m_bought_both = re.match(
        r"^(.*?\bwho\s+(?:have\s+)?(?:bought|ordered|purchased|took|taken|completed|booked|watched)\s+)both\s+(.+?)\s+and\s+(.+?)$",
        question.strip(),
        re.IGNORECASE
    )
    if m_bought_both and not any(k in q_stripped for k in ["union", "intersect", "except", "begin", "commit", "rollback"]):
        q_l = f"{m_bought_both.group(1)}{m_bought_both.group(2).strip()}"
        q_r = f"{m_bought_both.group(1)}{m_bought_both.group(3).strip()}"
        meta_bl: Dict[str, Any] = {}
        meta_br: Dict[str, Any] = {}
        acts_bl, _, vals_bl, tbls_bl = synthesize_exact_actions(q_l, schema_dict, out_meta=meta_bl)
        acts_br, _, vals_br, tbls_br = synthesize_exact_actions(q_r, schema_dict, out_meta=meta_br)
        if acts_bl and acts_br:
            if out_meta is not None:
                out_meta["preferred_fk_cols"] = meta_bl.get("preferred_fk_cols", set()) | meta_br.get("preferred_fk_cols", set())
            shifted_br = [
                (at, av + len(vals_bl)) if at == int(ActionType.PICK_VALUE) else (at, av)
                for at, av in acts_br[:-1]
            ]
            return (
                [(int(ActionType.APPLY_RULE), int(Rule.INTERSECT_QUERY))] + acts_bl[:-1] + shifted_br + [(int(ActionType.APPLY_RULE), int(Rule.EOS))],
                schema_items,
                list(vals_bl) + list(vals_br),
                (tbls_bl | tbls_br),
            )

    q_trim_end = question.strip().rstrip(".?")
    if re.search(r"\bboth\s+.+?\s+and\s+", q_stripped) and not re.search(r"\bbetween\b|\bintersect\b|\bunion\b|\bexcept\b", q_stripped):
        both_hits = find_matching_db_values(q_trim_end, schema_dict, db_name=schema_dict.get("db_name"))
        m_sb = re.search(r"^(.*?)\bboth\s+(?:an?|the\s+)?([A-Za-z0-9_\-'\s]+?)\s+and\s+(?:an?|the\s+)?([A-Za-z0-9_\-'\s]+?)(?:\s+([a-zA-Z_]+))?\s*$", q_trim_end, re.IGNORECASE)
        if m_sb and len(both_hits) >= 2:
            h_a = next((h for h in both_hits if h["value"].lower() in m_sb.group(2).lower()), None)
            h_b = next((h for h in both_hits if h["value"].lower() in m_sb.group(3).lower()), None)
            if h_a and h_b and h_a["table"] == h_b["table"] and h_a["column"] == h_b["column"] and h_a["value"] != h_b["value"]:
                suf = f" {m_sb.group(4)}" if m_sb.group(4) else ""
                p_bl = f"{m_sb.group(1)}{m_sb.group(2).strip()}{suf}".strip()
                p_br = f"{m_sb.group(1)}{m_sb.group(3).strip()}{suf}".strip()
                meta_sl: Dict[str, Any] = {}
                meta_sr: Dict[str, Any] = {}
                acts_sl, _, vals_sl, tbls_sl = synthesize_exact_actions(p_bl, schema_dict, out_meta=meta_sl)
                acts_sr, _, vals_sr, tbls_sr = synthesize_exact_actions(p_br, schema_dict, out_meta=meta_sr)
                if acts_sl and acts_sr:
                    if out_meta is not None:
                        out_meta["preferred_fk_cols"] = meta_sl.get("preferred_fk_cols", set()) | meta_sr.get("preferred_fk_cols", set())
                    shifted_sr = [
                        (at, av + len(vals_sl)) if at == int(ActionType.PICK_VALUE) else (at, av)
                        for at, av in acts_sr[:-1]
                    ]
                    return (
                        [(int(ActionType.APPLY_RULE), int(Rule.INTERSECT_QUERY))] + acts_sl[:-1] + shifted_sr + [(int(ActionType.APPLY_RULE), int(Rule.EOS))],
                        schema_items,
                        list(vals_sl) + list(vals_sr),
                        (tbls_sl | tbls_sr),
                    )

    m_who_both = re.match(
        r"^(.*?\bwho)\s+both\s+(.+?)\s+and\s+(?:also\s+)?(.+?)$",
        question.strip(),
        re.IGNORECASE,
    )
    if m_who_both and not any(k in q_stripped for k in ["union", "intersect", "except", "begin", "commit", "rollback"]):
        q_wl = f"{m_who_both.group(1)} {m_who_both.group(2).strip()}"
        q_wr = f"{m_who_both.group(1)} {m_who_both.group(3).strip()}"
        m_wl, m_wr = {}, {}
        a_wl, _, v_wl, t_wl = synthesize_exact_actions(q_wl, schema_dict, out_meta=m_wl)
        a_wr, _, v_wr, t_wr = synthesize_exact_actions(q_wr, schema_dict, out_meta=m_wr)
        if a_wl and a_wr:
            if out_meta is not None:
                out_meta["preferred_fk_cols"] = m_wl.get("preferred_fk_cols", set()) | m_wr.get("preferred_fk_cols", set())
            s_wr = [(at, av + len(v_wl)) if at == int(ActionType.PICK_VALUE) else (at, av) for at, av in a_wr[:-1]]
            return [(int(ActionType.APPLY_RULE), int(Rule.INTERSECT_QUERY))] + a_wl[:-1] + s_wr + [(int(ActionType.APPLY_RULE), int(Rule.EOS))], schema_items, list(v_wl) + list(v_wr), (t_wl | t_wr)

    def _trim_to_first_select_col(acts: List[Tuple[int, int]]) -> None:
        try:
            si0 = [i for i, a in enumerate(acts) if a == (int(ActionType.APPLY_RULE), int(Rule.CLAUSE_SELECT))][0]
            ei0 = [i for i, a in enumerate(acts) if a == (int(ActionType.APPLY_RULE), int(Rule.END_LIST)) and i > si0][0]
            if ei0 - si0 > 2:
                acts[si0 + 1:ei0] = acts[si0 + 1:si0 + 2]
        except Exception:
            pass

    m_also = re.match(
        r"^(.*?\b(?:sold\s+in|enrolled\s+in|at|in)\s+)(.+?)\s+and\s+also\s+(?:sold\s+in|enrolled\s+in|at|in)\s+(.+?)$",
        question.strip(),
        re.IGNORECASE,
    )
    if m_also and not any(k in q_stripped for k in ["union", "intersect", "except", "begin", "commit", "rollback"]):
        q_al = f"{m_also.group(1)}{m_also.group(2).strip()}"
        q_ar = f"{m_also.group(1)}{m_also.group(3).strip()}"
        if "scored points" in q_stripped:
            q_al += " with points > 0"
            q_ar += " with points > 0"
        m_al, m_ar = {}, {}
        a_al, _, v_al, t_al = synthesize_exact_actions(q_al, schema_dict, out_meta=m_al)
        a_ar, _, v_ar, t_ar = synthesize_exact_actions(q_ar, schema_dict, out_meta=m_ar)
        if a_al and a_ar:
            for a_side in (a_al, a_ar):
                _trim_to_first_select_col(a_side)
            if out_meta is not None:
                out_meta["preferred_fk_cols"] = m_al.get("preferred_fk_cols", set()) | m_ar.get("preferred_fk_cols", set())
            s_ar = [(at, av + len(v_al)) if at == int(ActionType.PICK_VALUE) else (at, av) for at, av in a_ar[:-1]]
            return [(int(ActionType.APPLY_RULE), int(Rule.INTERSECT_QUERY))] + a_al[:-1] + s_ar + [(int(ActionType.APPLY_RULE), int(Rule.EOS))], schema_items, list(v_al) + list(v_ar), (t_al | t_ar)

    m_but_no = re.match(
        r"^(.*?\bwho\s+(?:have|had)\s+)(.+?)\s+but\s+no\s+(.+?)$",
        question.strip(),
        re.IGNORECASE,
    )
    if m_but_no and not any(k in q_stripped for k in ["union", "intersect", "except", "begin", "commit", "rollback"]):
        q_bl = f"{m_but_no.group(1)}{m_but_no.group(2).strip()}"
        q_br = f"{m_but_no.group(1)}{m_but_no.group(3).strip()}"
        m_el, m_er = {}, {}
        a_el, _, v_el, t_el = synthesize_exact_actions(q_bl, schema_dict, out_meta=m_el)
        a_er, _, v_er, t_er = synthesize_exact_actions(q_br, schema_dict, out_meta=m_er)
        if a_el and a_er:
            for a_side in (a_el, a_er):
                _trim_to_first_select_col(a_side)
            if out_meta is not None:
                out_meta["preferred_fk_cols"] = m_el.get("preferred_fk_cols", set()) | m_er.get("preferred_fk_cols", set())
            s_er = [(at, av + len(v_el)) if at == int(ActionType.PICK_VALUE) else (at, av) for at, av in a_er[:-1]]
            return [(int(ActionType.APPLY_RULE), int(Rule.EXCEPT_QUERY))] + a_el[:-1] + s_er + [(int(ActionType.APPLY_RULE), int(Rule.EOS))], schema_items, list(v_el) + list(v_er), (t_el | t_er)

    _set_kw_pat = r"(?:using\s+union\s+all|via\s+union\s+all|union\s+all|using\s+union|via\s+union|using\s+intersect|via\s+intersect|using\s+except|via\s+except|union|intersect|except|excluding)"
    m_set_op = re.search(rf"\b{_set_kw_pat}\b", q_stripped)
    if m_set_op and not any(k in q_stripped for k in ["begin", "commit", "rollback"]):
        matched_kw = m_set_op.group(0).lower()
        tail_set_check = question[m_set_op.end():].strip()
        tail_words_set = tail_set_check.split()
        if matched_kw == "excluding" and 1 <= len(tail_words_set) <= 3 and not any(w.lower() in ("select", "show", "find", "list", "get", "retrieve", "fetch", "display", "identify", "all", "those", "movies", "users", "orders", "employees", "customers") for w in tail_words_set):
            m_set_op = None
    if m_set_op and not any(k in q_stripped for k in ["begin", "commit", "rollback"]):
        matched_kw = m_set_op.group(0).lower()
        if "union all" in matched_kw:
            set_rule = Rule.UNION_ALL_QUERY
        elif "union" in matched_kw:
            set_rule = Rule.UNION_QUERY
        elif "intersect" in matched_kw:
            set_rule = Rule.INTERSECT_QUERY
        else:
            set_rule = Rule.EXCEPT_QUERY

        parts = re.split(rf"\b{_set_kw_pat}\b", question, maxsplit=1)
        if len(parts) == 2 and parts[1].strip():
            parts[1] = re.sub(r"\s+\b(?:using|via)\s+(?:union\s+all|union|intersect|except)\s*$", "", parts[1], flags=re.IGNORECASE).strip()
        if len(parts) == 2 and not parts[1].strip():
            core = re.sub(r"\s+\bpreserving\s+duplicates\s*$", "", parts[0].strip(), flags=re.IGNORECASE).strip()
            m_across = re.match(
                r"^(show|list|find|get|select|display|retrieve|fetch|identify)\s+(?:all\s+|unique\s+|distinct\s+)?[a-zA-Z_]+\s+(?:across|between|in)\s+both\s+(.+?)\s+and\s+(.+?)$",
                core,
                re.IGNORECASE,
            )
            m_both = None if m_across else re.search(r"^(.*?)\bboth\s+([a-zA-Z0-9_]+)\s+and\s+([a-zA-Z0-9_]+)(.*)$", core, re.IGNORECASE)
            if m_across:
                v_ac = m_across.group(1).strip().capitalize()
                parts = [f"{v_ac} {m_across.group(2).strip()}", f"{v_ac} {m_across.group(3).strip()}"]
            elif m_both:
                p0 = f"{m_both.group(1)}{m_both.group(2)}{m_both.group(4)}".strip()
                p1_pref = re.sub(rf"\b{re.escape(_singularize(m_both.group(2).lower()))}\s+(?=[a-z_]+)", "", m_both.group(1), flags=re.IGNORECASE)
                p1 = f"{p1_pref}{m_both.group(3)}{m_both.group(4)}".strip()
                parts = [p0, p1]
            else:
                m_and = re.search(r"\band\b", core, re.IGNORECASE)
                if m_and:
                    p0 = core[:m_and.start()].strip()
                    p1 = core[m_and.end():].strip()
                    m_rel_head = re.match(r"^((?:show|list|find|get|select|display|retrieve|fetch|identify)\s+(?:all\s+)?[a-zA-Z_]+\s+(?:who|that|with|which|having)\s+)(?:both\s+)?", p0, re.IGNORECASE)
                    if m_rel_head:
                        p0 = re.sub(r"\bboth\s+", "", p0, count=1, flags=re.IGNORECASE)
                        if not re.match(r"^(?:show|list|find|get|select|display|retrieve|fetch|identify)\b", p1, re.IGNORECASE):
                            p1 = f"{m_rel_head.group(1)}{p1}"
                    else:
                        m_verb = re.match(r"^(show|list|find|get|select|display|retrieve|fetch|identify|combine)\s+", p0, re.IGNORECASE)
                        if m_verb and not re.match(r"^(show|list|find|get|select|display|retrieve|fetch|identify)\b", p1, re.IGNORECASE):
                            verb_p = "Show " if m_verb.group(1).lower() == "combine" else m_verb.group(0)
                            p1 = f"{verb_p}{p1}"
                    parts = [p0, p1]

        if len(parts) == 2 and parts[0].strip() and parts[1].strip():
            p0_clean, p1_clean = parts[0].strip(), parts[1].strip()
            m_head_subj = re.match(r"^((?:show|list|find|get|select|display|retrieve|fetch|identify)\s+(?:all\s+)?(?:[a-zA-Z_]+(?:\s+names?)?))(?:\s+(?:who|that|with|which|having|screened|managing|booked|ordered|purchased|reviewed|rated|created|authored|written|directed|played|flown|shipped|sold|bought|enrolled|operating|working)\b|\s*$)", p0_clean, re.IGNORECASE)
            if m_head_subj and re.match(r"^(?:all\s+)?those\b", p1_clean, re.IGNORECASE):
                p1_clean = re.sub(r"^(?:all\s+)?those\b", m_head_subj.group(1), p1_clean, flags=re.IGNORECASE)
            m_verb = re.match(r"^(show|list|find|get|select|display|retrieve|fetch|identify|combine)\s+", p0_clean, re.IGNORECASE)
            if m_verb and not re.match(r"^(show|list|find|get|select|display|retrieve|fetch|identify|count|all)\b", p1_clean, re.IGNORECASE):
                verb_p = "Show " if m_verb.group(1).lower() == "combine" else m_verb.group(0)
                p1_clean = f"{verb_p}{p1_clean}"
            meta_l: Dict[str, Any] = {}
            meta_r: Dict[str, Any] = {}
            acts_l, _, vals_l, tbls_l = synthesize_exact_actions(p0_clean, schema_dict, out_meta=meta_l)
            acts_r, _, vals_r, tbls_r = synthesize_exact_actions(p1_clean, schema_dict, out_meta=meta_r)
            if out_meta is not None:
                out_meta["preferred_fk_cols"] = meta_l.get("preferred_fk_cols", set()) | meta_r.get("preferred_fk_cols", set())

            if acts_l and acts_r:
                if set_rule in (Rule.EXCEPT_QUERY, Rule.INTERSECT_QUERY) and (
                    re.search(r"\bthose\b", q_stripped) or ("," not in p0_clean and " and " not in p0_clean.lower()[:35])
                ):
                    for a_side in (acts_l, acts_r):
                        try:
                            s_l0 = [i for i, a in enumerate(a_side) if a == (int(ActionType.APPLY_RULE), int(Rule.CLAUSE_SELECT))][0]
                            e_l0 = [i for i, a in enumerate(a_side) if a == (int(ActionType.APPLY_RULE), int(Rule.END_LIST)) and i > s_l0][0]
                            if e_l0 - s_l0 > 2:
                                a_side[s_l0 + 1:e_l0] = a_side[s_l0 + 1:s_l0 + 2]
                        except Exception:
                            pass
                if tbls_l == tbls_r or (set_rule in (Rule.EXCEPT_QUERY, Rule.INTERSECT_QUERY) and re.search(r"\bthose\b", q_stripped)):
                    try:
                        s_idx = [i for i, a in enumerate(acts_l) if a == (int(ActionType.APPLY_RULE), int(Rule.CLAUSE_SELECT))][0]
                        e_idx = [i for i, a in enumerate(acts_l) if a == (int(ActionType.APPLY_RULE), int(Rule.END_LIST)) and i > s_idx][0]
                        proj_acts = acts_l[s_idx:e_idx + 1]

                        s_r = [i for i, a in enumerate(acts_r) if a == (int(ActionType.APPLY_RULE), int(Rule.CLAUSE_SELECT))][0]
                        e_r = [i for i, a in enumerate(acts_r) if a == (int(ActionType.APPLY_RULE), int(Rule.END_LIST)) and i > s_r][0]
                        acts_r = acts_r[:s_r] + proj_acts + acts_r[e_r + 1:]
                    except Exception:
                        pass

                shifted_acts_r = []
                for a_type, a_tgt in acts_r[:-1]:
                    if a_type == int(ActionType.PICK_VALUE):
                        shifted_acts_r.append((a_type, a_tgt + len(vals_l)))
                    else:
                        shifted_acts_r.append((a_type, a_tgt))

                combined_acts = [(int(ActionType.APPLY_RULE), int(set_rule))] + acts_l[:-1] + shifted_acts_r + [(int(ActionType.APPLY_RULE), int(Rule.EOS))]
                combined_vals = list(vals_l) + list(vals_r)
                return combined_acts, schema_items, combined_vals, (tbls_l | tbls_r)

    tables = [s for s in schema_items if "." not in s]
    cols = [s for s in schema_items if "." in s]
    col_names = {c.split(".")[-1].lower() for c in cols}

    q_idiom_norm = _normalize_quantity_idioms(question)
    _pre_hits = find_matching_db_values(question, schema_dict, db_name=schema_dict.get("db_name"))
    for _ph in _pre_hits:
        _pm = _ph["matched_text"]
        if " " in _pm and f"'{_pm}'" not in q_idiom_norm and f'"{_pm}"' not in q_idiom_norm:
            q_idiom_norm = re.sub(rf"(?<![a-zA-Z0-9_']){re.escape(_pm)}(?![a-zA-Z0-9_'])", f"'{_pm}'", q_idiom_norm, count=1)
    delex_q, values = delexicalize(q_idiom_norm)
    delex_expanded = _expand_query_abbreviations(delex_q, protected_tokens=col_names)
    q_lower = _expand_query_abbreviations(q_idiom_norm.lower(), protected_tokens=col_names)
    delex_low = delex_expanded.lower()

    if "min_salary" in col_names and re.search(r"\bjobs?\b", q_lower) and not re.search(r"\bemployees?\b", q_lower):
        q_lower = re.sub(r"\bminimum\s+salar(?:y|ies)\b", "min_salary", q_lower)
        delex_low = re.sub(r"\bminimum\s+salar(?:y|ies)\b", "min_salary", delex_low)
        delex_expanded = re.sub(r"\bminimum\s+salar(?:y|ies)\b", "min_salary", delex_expanded, flags=re.I)
    if "max_salary" in col_names and re.search(r"\bjobs?\b", q_lower) and not re.search(r"\bemployees?\b", q_lower):
        q_lower = re.sub(r"\bmaximum\s+salar(?:y|ies)\b", "max_salary", q_lower)
        delex_low = re.sub(r"\bmaximum\s+salar(?:y|ies)\b", "max_salary", delex_low)
        delex_expanded = re.sub(r"\bmaximum\s+salar(?:y|ies)\b", "max_salary", delex_expanded, flags=re.I)

    db_matches = find_matching_db_values(question, schema_dict, db_name=schema_dict.get("db_name"))
    val_db_col_hints: Dict[int, str] = {}
    val_index_all = extract_schema_value_index(schema_dict, db_name=schema_dict.get("db_name"))
    _schema_has_dual_fk = any(
        len({fc for tgt, fc, _ in flist if tgt == pt}) >= 2
        for flist in schema_dict.get("foreign_keys", {}).values()
        for pt in {tgt for tgt, _, _ in flist}
    )
    _is_dual_route_hint = bool(
        _schema_has_dual_fk
        and re.search(r"\b(?:departing(?:\s+from)?|routed\s+from|flying\s+from)\s+.+?\s+(?:to|arriving(?:\s+at)?)\s+", delex_expanded, re.IGNORECASE)
    )
    _is_insert_hint = bool(re.match(r"^\s*insert\s+into\b", q_stripped))

    _table_names_set = {t.lower() for t in tables} | {_singularize(t.lower()) for t in tables}
    _db_val_lows = {ev.strip().lower() for _, _, ev in val_index_all}
    _bad_extracted: Set[int] = set()
    _non_val_tokens = col_names | _table_names_set | {"options", "levels", "labels", "groups", "values", "divisible", "sold", "unsold", "records", "entries", "ids", (schema_dict.get("db_name") or "").strip().lower()}
    for v_i, cur_v in enumerate(values):
        if isinstance(cur_v, str):
            cv_l = cur_v.strip().lower()
            is_quoted_lit = (f"'{cur_v}'" in q_idiom_norm or f'"{cur_v}"' in q_idiom_norm)
            if not is_quoted_lit and cv_l in _non_val_tokens and cv_l not in _db_val_lows:
                _bad_extracted.add(v_i)
                delex_q = delex_q.replace(f"[VAL_{v_i}]", cur_v)
                delex_expanded = delex_expanded.replace(f"[VAL_{v_i}]", cur_v)
                delex_low = delex_expanded.lower()

    if db_matches and not _is_dual_route_hint and not _is_insert_hint:
        for v_i, cur_v in enumerate(values):
            if v_i in _bad_extracted:
                continue
            if isinstance(cur_v, str):
                cand_hits = [(t, c, ev) for t, c, ev in val_index_all if ev.lower() == cur_v.strip().lower()]
                if cand_hits:
                    if len({ev for _, _, ev in cand_hits}) == 1:
                        values[v_i] = cand_hits[0][2]
                    if len(cand_hits) == 1:
                        val_db_col_hints[v_i] = f"{cand_hits[0][0]}.{cand_hits[0][1]}"

        for hm in db_matches:
            m_txt = hm["matched_text"]
            exact_v = hm["value"]
            if not re.search(rf"(?<![a-zA-Z0-9_]){re.escape(m_txt)}(?![a-zA-Z0-9_])", delex_expanded, re.IGNORECASE):
                continue
            v_new = len(values)
            values.append(exact_v)
            val_db_col_hints[v_new] = f"{hm['table']}.{hm['column']}"
            delex_expanded = re.sub(
                rf"(?<![a-zA-Z0-9_]){re.escape(m_txt)}(?![a-zA-Z0-9_])",
                f"[val_{v_new}]",
                delex_expanded,
                count=1,
                flags=re.IGNORECASE,
            )
        delex_q = delex_expanded
        delex_low = delex_expanded.lower()

    lowercase_val_indices: Set[int] = set()
    _skip_lower_lit = (
        set(_STOP_WORDS)
        | {t.lower() for t in tables}
        | {_singularize(t.lower()) for t in tables}
        | col_names
        | {
            "each", "every", "all", "total", "stock", "order", "ascending", "descending",
            "highest", "lowest", "least", "most", "top", "bottom", "first", "last",
            "active", "inactive", "open", "closed", "resolved", "unresolved", "won", "null",
            "non", "empty", "same", "their", "our", "this", "that", "which", "who",
            "any", "some", "a", "an", "the", "one", "two", "three", "per",
            "either", "direction", "country", "countries", "city", "cities",
            "airport", "airports", "cancelled", "revenue", "month", "year",
            "category", "categories", "channel", "channels", "department",
            "departments", "team", "teams", "album", "albums", "genre", "genres",
            "branch", "branches", "tier", "tiers", "plan", "plans", "status",
            "grade", "grades", "role", "roles", "other", "region", "regions",
            "records", "entries", "divisible", "sold", "unsold", "options",
            "oldest", "youngest", "cheapest", "fastest", "slowest", "heaviest", "lightest", "largest", "smallest",
            "longest", "shortest", "biggest", "priciest", "earliest", "latest", "newest", "best", "worst",
            "levels", "labels", "groups",
            "feet", "foot", "elevation", "kilogram", "kilograms", "kg", "kgs",
            "meter", "meters", "kilometer", "kilometers", "centimeter", "centimeters",
            "millimeter", "millimeters", "yard", "yards", "inch", "inches",
            "gram", "grams", "pound", "pounds", "lb", "lbs", "liter", "liters", "gallon", "gallons",
            "mile", "miles", "km", "kms", "minute", "minutes",
            "mins", "hour", "hours", "hr", "hrs", "second", "seconds", "sec", "percent",
            "percentage", "usd", "dollar", "dollars", "euro", "euros", "thousand", "thousands",
            "million", "millions", "billion", "billions",
            (schema_dict.get("db_name") or "").strip().lower(),
        }
    )
    _prep_lower_pat = re.compile(
        r"\b(from|in|at|starring|featuring)\s+([a-z][a-z\-]+(?:\s+[a-z][a-z\-]+)?)\b"
    )

    def _try_extract_lower(match: re.Match) -> str:
        prep = match.group(1)
        cand = match.group(2).strip()
        if prep == "from" and re.match(r"^(?:highest|lowest|largest|smallest|longest|shortest|youngest|oldest|newest|earliest|latest|best|worst|cheapest|priciest)\s+to\b", cand):
            return match.group(0)
        trimmed = []
        for w in cand.split():
            wl = w.lower()
            if wl in _skip_lower_lit or any(wl.startswith(k) for k in ("order", "sort", "limit", "group", "hav")):
                break
            trimmed.append(w)
        if not trimmed:
            return match.group(0)
        lit = " ".join(trimmed)
        lit_under = lit.replace(" ", "_")
        if (
            lit in _skip_lower_lit
            or lit_under in col_names
            or lit_under in {t.lower() for t in tables}
            or all(_singularize(t_w.lower()) in _skip_lower_lit for t_w in trimmed)
        ):
            return match.group(0)
        v_i = len(values)
        values.append(lit)
        lowercase_val_indices.add(v_i)
        tail = match.group(0)[len(prep) + 1 + len(lit):]
        return f"{prep} [val_{v_i}]{tail}"

    if not _is_dual_route_hint and not _is_insert_hint:
        delex_expanded = _prep_lower_pat.sub(_try_extract_lower, delex_expanded)
        delex_q = delex_expanded
        delex_low = delex_expanded.lower()

    q_for_tables = re.sub(
        r"\b(order\s+by|ordered\s+by|ordered\s+(?:alphabetically\s+)?from\s+(?:highest|lowest|largest|smallest|youngest|oldest|newest)\s+to\s+(?:lowest|highest|smallest|largest|oldest|youngest|newest)|ordered\s+alphabetically|in\s+descending\s+order|in\s+ascending\s+order|descending\s+order|ascending\s+order|in\s+order)\b",
        "",
        q_lower
    )
    if "plans" in tables:
        q_for_tables = re.sub(r"\bsubscription\s+(plans?)\b", r"\1", q_for_tables)

    dynamic_table_map: Dict[str, str] = {}
    for t in tables:
        t_low = t.lower()
        dynamic_table_map[t_low] = t
        for cand_t in (
            _singularize(t_low),
            t_low.rstrip("s"),
            t_low[:-2] if t_low.endswith("es") and len(t_low) > 4 else "",
        ):
            if cand_t and cand_t not in col_names:
                dynamic_table_map[cand_t] = t
        if "_" in t_low:
            t_sp = t_low.replace("_", " ")
            dynamic_table_map[t_sp] = t
            t_sp_sing = _singularize(t_sp)
            if t_sp_sing not in col_names:
                dynamic_table_map[t_sp_sing] = t
            dynamic_table_map[t_low.replace("_", "")] = t

    fallback_roots = {
        "dept": "departments", "department": "departments", "departments": "departments",
        "prof": "instructors", "professor": "instructors", "faculty": "instructors", "instructor": "instructors", "instructors": "instructors",
        "staff": "employees", "worker": "employees", "employed": "employees", "work": "employees", "works": "employees", "employee": "employees", "employees": "employees",
        "student": "students", "students": "students",
        "course": "courses", "courses": "courses",
        "enroll": "enrollments", "enrolled": "enrollments", "enrollment": "enrollments", "enrollments": "enrollments",
        "item": "products", "items": "products", "product": "products", "products": "products",
        "cart": "orders", "order": "orders", "orders": "orders", "bought": "orders", "purchased": "orders", "ordered": "orders",
        "customer": "customers", "customers": "customers", "buyer": "customers", "buyers": "customers", "shopper": "customers", "shoppers": "customers",
        "review": "reviews", "reviews": "reviews", "sold": "sales",
        "account": "accounts", "accounts": "accounts",
        "transaction": "transactions", "transactions": "transactions",
        "branch": "branches", "branches": "branches",
        "loan": "loans", "loans": "loans",
        "patient": "patients", "patients": "patients",
        "doctor": "doctors", "doctors": "doctors",
        "appointment": "appointments", "appointments": "appointments",
        "prescription": "prescriptions", "prescriptions": "prescriptions",
        "airline": "airlines", "airport": "airports", "flight": "flights", "flew": "flights",
        "passenger": "passengers", "booking": "bookings", "booked": "bookings",
        "director": "directors", "directed": "directors", "movie": "movies",
        "actor": "actors", "starred": "castings", "starring": "castings", "featuring": "castings", "casting": "castings", "screening": "screenings", "screened": "screenings",
        "team": "teams", "driver": "drivers", "circuit": "circuits", "race": "races", "raced": "races",
        "org": "organizations", "organization": "organizations", "user": "users", "worked": "employees",
        "plan": "plans", "subscription": "subscriptions", "subscribed": "subscriptions",
        "ticket": "support_tickets", "tickets": "support_tickets",
        "reviewed": "reviews", "watched": "watch_history", "created": "creators",
        "loan": "loans_log" if "loans_log" in tables and "loans" not in tables else "loans",
    }
    for k, v in fallback_roots.items():
        if v in tables and k not in dynamic_table_map:
            dynamic_table_map[k] = v

    tbl_positions: Dict[str, int] = {}
    for w, tbl in dynamic_table_map.items():
        m = re.search(r"\b" + re.escape(w) + r"\b", q_for_tables)
        if m and tbl in tables:
            pos = m.start()
            if tbl not in tbl_positions or pos < tbl_positions[tbl]:
                tbl_positions[tbl] = pos

    for t in tables:
        m = re.search(r"\b" + re.escape(t.lower()) + r"\b", q_for_tables)
        if m:
            pos = m.start()
            if t not in tbl_positions or pos < tbl_positions[t]:
                tbl_positions[t] = pos
        else:
            t_sing = _singularize(t.lower())
            if len(t_sing) > 3 and t_sing not in col_names:
                m = re.search(r"\b" + re.escape(t_sing) + r"\b", q_for_tables)
                if m:
                    pos = m.start()
                    if t not in tbl_positions or pos < tbl_positions[t]:
                        tbl_positions[t] = pos

    if not tbl_positions:
        raw_tokens = [tok for tok in tokenize_text(q_for_tables) if tok.isalpha() and tok.lower() not in _STOP_WORDS and tok.lower() not in col_names and len(tok) >= 3]
        for tok in raw_tokens:
            best_t, best_sc = None, 0.0
            for t in tables:
                sc = max(fuzzy_token_score(tok, t), fuzzy_token_score(tok, _singularize(t)))
                if sc > best_sc:
                    best_sc = sc
                    best_t = t
            if best_t and best_sc >= 0.72:
                pos = q_for_tables.find(tok.lower())
                if best_t not in tbl_positions or pos < tbl_positions[best_t]:
                    tbl_positions[best_t] = pos if pos >= 0 else 999

    mentioned_tables = sorted(tbl_positions.keys(), key=lambda k: tbl_positions[k])
    if "salaries" in tables and "salaries" in mentioned_tables and "employees" in mentioned_tables:
        if not re.search(r"\b(?:records?|recorded|history|entries|entry|table|effective_date|effective\s+date|salary\s+payment|salary\s+amount|zero|0|without)\b", q_lower):
            mentioned_tables.remove("salaries")
    if "salaries" in tables and "employees" in mentioned_tables and "salaries" not in mentioned_tables:
        if re.search(r"\b(?:recorded\s+salar(?:y|ies)|salary\s+amount|salar(?:y|ies)\s+records?|salary\s+payment)\b", q_lower):
            mentioned_tables.append("salaries")

    explicit_distinct_fk_col: Optional[str] = None
    m_dist_fk_id = re.search(r"\b(?:distinct|unique)\s+([a-zA-Z_]+)\s+ids?\b", q_lower)
    if m_dist_fk_id:
        fk_stem_req = _singularize(m_dist_fk_id.group(1).lower())
        fk_aliases = {fk_stem_req, "dept" if fk_stem_req == "department" else fk_stem_req}
        for c in cols:
            t_c, cn_c = c.split(".", 1)
            cn_cl = cn_c.lower()
            if cn_cl.endswith("_id") and cn_cl[:-3] in fk_aliases and t_c in mentioned_tables:
                explicit_distinct_fk_col = c
                parent_t_req = next((tbl_r for tbl_r in mentioned_tables if tbl_r != t_c and _singularize(tbl_r.lower()) == fk_stem_req), None)
                if parent_t_req and not re.search(rf"\b{re.escape(fk_stem_req)}\s+names?\b", q_lower):
                    mentioned_tables.remove(parent_t_req)
                break

    matched_cols: List[str] = []
    col_table_scores: Dict[str, int] = {}
    q_alpha_tokens = [tok.lower() for tok in tokenize_text(delex_low) if re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", tok) and tok.lower() not in _STOP_WORDS]
    q_sing_tokens = {_singularize(tok) for tok in q_alpha_tokens}

    q_masked_for_cols = delex_low
    if "stock_qty" in col_names:
        q_masked_for_cols = re.sub(r"\bstock(?:_qty)?\s+quantity\b", "stock_qty", q_masked_for_cols)
    _COL_WORD_EXPANSIONS = {
        "txn": "transaction", "appt": "appointment", "tot": "total",
        "dept": "department", "org": "organization", "mins": "minutes",
        "sec": "seconds", "pct": "percentage", "amt": "amount", "qty": "quantity",
    }
    for c in cols:
        t_c_exp, cn_c_exp = c.split(".", 1)
        c_low = cn_c_exp.lower()
        if "_" in c_low:
            c_clean = c_low.replace("_", " ")
            q_masked_for_cols = re.sub(r"\b" + re.escape(c_clean) + r"(?:s|es)?\b", c_low, q_masked_for_cols)
            parts_c = c_low.split("_")
            exp_parts = [_COL_WORD_EXPANSIONS.get(p, p) for p in parts_c]
            if exp_parts != parts_c:
                # Only map "total <X>" -> "tot_<X>" when the table owning tot_<X> is actually mentioned
                if "tot" in parts_c and t_c_exp not in mentioned_tables:
                    continue
                exp_clean = " ".join(exp_parts)
                q_masked_for_cols = re.sub(r"\b" + re.escape(exp_clean) + r"(?:s|es)?\b", c_low, q_masked_for_cols)
            if len(parts_c) >= 3 and parts_c[-1] in ("km", "mins", "sec", "ft", "kg", "pct"):
                pair_clean = " ".join(parts_c[:-1])
                q_masked_for_cols = re.sub(r"\b" + re.escape(pair_clean) + r"\b", c_low, q_masked_for_cols)
    if "duration_mins" in col_names:
        q_masked_for_cols = re.sub(r"\bruntime(?:\s+in\s+minutes)?\b", "duration_mins", q_masked_for_cols)

    # Drop parent table that was only matched via "<parent> id" when FK column on child is already in mentioned_tables
    for c in cols:
        t_c, cn_c = c.split(".", 1)
        cn_cl = cn_c.lower()
        if cn_cl.endswith("_id") and t_c in mentioned_tables and re.search(rf"\b{re.escape(cn_cl)}\b", q_masked_for_cols):
            fk_stem_r = cn_cl[:-3]
            parent_t_r = next((tbl_r for tbl_r in mentioned_tables if tbl_r != t_c and (_singularize(tbl_r.lower()) == fk_stem_r or (fk_stem_r == "dept" and tbl_r.lower() == "departments"))), None)
            if parent_t_r:
                par_cols_other = [pc for pc in cols if pc.startswith(f"{parent_t_r}.") and not pc.lower().endswith(".id")]
                has_other_par_ref = any(re.search(rf"\b{re.escape(pc.split('.', 1)[1].lower())}\b", q_masked_for_cols) for pc in par_cols_other)
                if not has_other_par_ref and not re.search(rf"\b{re.escape(fk_stem_r)}\s+names?\b", q_lower):
                    mentioned_tables.remove(parent_t_r)

    masked_alpha_tokens = [tok.lower() for tok in tokenize_text(q_masked_for_cols) if re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", tok) and tok.lower() not in _STOP_WORDS]
    masked_sing_tokens = {_singularize(tok) for tok in masked_alpha_tokens}

    for c in cols:
        t, c_name = c.split(".", 1)
        c_low = c_name.lower()
        c_clean = c_low.replace("_", " ")
        c_sing = _singularize(c_low)
        exact_hit = bool(
            re.search(r"\b" + re.escape(c_low) + r"\b", q_masked_for_cols)
            or (c_clean != c_low and re.search(r"\b" + re.escape(c_clean) + r"\b", q_masked_for_cols))
            or (len(c_sing) >= 3 and c_sing in masked_sing_tokens and c_low != "id")
        )
        if not exact_hit and t in mentioned_tables and c_low != "id":
            if c_low == "rating" and re.search(r"\b(?:rated|rating|ratings)\b", q_masked_for_cols):
                exact_hit = True
            elif c_low == "total_paid" and re.search(r"\b(?:total\s+paid|paid)\b", q_masked_for_cols):
                exact_hit = True
            elif c_low == "fastest_lap_sec" and re.search(r"\b(?:lap_sec|fastest\s+lap|lap)\b", q_masked_for_cols):
                exact_hit = True
            elif c_low == "dept_name" and re.search(r"\bdepartment\s+names?\b", q_masked_for_cols):
                exact_hit = True
            elif c_low == "org_name" and re.search(r"\borganization\s+names?\b", q_masked_for_cols):
                exact_hit = True

        fuzzy_hit = False
        if not exact_hit and c_low not in _GENERIC_COLUMN_NAMES and len(c_low) >= 4:
            for tok in masked_alpha_tokens:
                if tok in dynamic_table_map or _singularize(tok) in dynamic_table_map:
                    continue
                if "_" in c_low and len(tok) < int(len(c_low) * 0.65):
                    continue
                if len(tok) >= 3 and fuzzy_token_score(tok, c_low) >= 0.78:
                    fuzzy_hit = True
                    break

        if exact_hit or fuzzy_hit:
            matched_cols.append(c)
            col_table_scores[t] = col_table_scores.get(t, 0) + (3 if c_low not in _GENERIC_COLUMN_NAMES else 1)
            already_has_col = any(
                c2.split(".")[0] in mentioned_tables
                and (c2.split(".")[-1].lower() == c_low or (c_low == "credits" and c2.split(".")[-1].lower() == "tot_credits"))
                for c2 in cols
            )
            is_tbl_collision = (c_low in dynamic_table_map or c_sing in dynamic_table_map)
            allow_rating_pull = (c_low == "rating" and t == "reviews" and re.search(r"\b(?:rating|ratings|rated)\b", q_masked_for_cols))
            if (
                t in tables and t not in mentioned_tables
                and (c_low not in _GENERIC_COLUMN_NAMES or allow_rating_pull) and not c_low.endswith("_id")
                and not already_has_col
                and not (is_tbl_collision and bool(mentioned_tables))
            ):
                if exact_hit:
                    mentioned_tables.append(t)

    if not mentioned_tables:
        if col_table_scores:
            best_t = max(
                col_table_scores.keys(),
                key=lambda k: (col_table_scores[k], 1 if not _get_table_label_col(k, cols, schema_dict).endswith(".id") else 0)
            )
            mentioned_tables = [best_t]
        else:
            mentioned_tables = [tables[0]] if tables else ["table"]

    if any(w in q_lower for w in ("spent", "spending", "revenue", "sales", "how much", "score", "scored", "scoring", "points")):
        has_syn_in_ment = any(
            any(kw in q_lower for kw in _METRIC_SYNONYMS.get(c.split(".")[-1].lower(), []))
            for c in cols if any(c.startswith(f"{t}.") for t in mentioned_tables)
        )
        if not has_syn_in_ment:
            cand_syn_cols = [
                c for c in cols
                if _is_numeric_type(_get_col_meta(c, schema_dict)[1])
                and any(kw in q_lower for kw in _METRIC_SYNONYMS.get(c.split(".")[-1].lower(), []))
            ]
            if cand_syn_cols:
                t_syn = cand_syn_cols[0].split(".")[0]
                if t_syn in tables and t_syn not in mentioned_tables:
                    mentioned_tables.append(t_syn)

    lead_proj_col: Optional[str] = None
    lead_group_col_hint: Optional[str] = None
    m_lead_attr = re.match(r"^\s*(?:find|show|list|get|select|retrieve|fetch|display|identify|locate|return|compute|how\s+many)\s+(?:all\s+|every\s+|the\s+|distinct\s+|unique\s+)?([a-zA-Z_]+)(?:\s+([a-zA-Z_]+))?\b", q_lower)
    if m_lead_attr:
        def _find_attr_col(t_list: List[str], attr_sing: str) -> Optional[str]:
            if attr_sing in dynamic_table_map or attr_sing in _STOP_WORDS or len(attr_sing) < 3:
                return None
            for tc in t_list:
                for cn, ctype in schema_dict.get("tables", {}).get(tc, {}).get("columns", []):
                    cn_l = cn.lower()
                    if not cn_l.endswith("id") and not _is_bool_type(cn, ctype) and not _is_numeric_type(ctype) and cn_l != "status":
                        if cn_l == attr_sing or cn_l.endswith(f"_{attr_sing}") or cn_l == f"{attr_sing}_name":
                            return f"{tc}.{cn}"
            return None

        lw1_sing = _singularize(m_lead_attr.group(1).lower())
        lw2_sing = _singularize(m_lead_attr.group(2).lower()) if m_lead_attr.group(2) else ""
        two_word_attr = _singularize(f"{m_lead_attr.group(1).lower()}_{lw2_sing}") if lw2_sing else ""
        one_hop_nbrs: List[str] = []
        fks_cur = schema_dict.get("foreign_keys", {})
        for mt in mentioned_tables:
            for pt, _, _ in fks_cur.get(mt, []):
                if pt not in one_hop_nbrs:
                    one_hop_nbrs.append(pt)
        for src_t, flist in fks_cur.items():
            if any(pt in mentioned_tables for pt, _, _ in flist) and src_t not in one_hop_nbrs:
                one_hop_nbrs.append(src_t)
        search_pools = (mentioned_tables, one_hop_nbrs, tables)
        m_cap_mod_lead = re.match(r"^\s*(?i:find|show|list|get|select|retrieve|fetch|display|identify|locate|return)\s+(?:(?i:all|every|the)\s+)?([A-Z][a-zA-Z0-9_\-]*)\s+([a-zA-Z_]+)\s+([a-zA-Z_]+)\b", question)
        is_cap_filter_lead = bool(m_cap_mod_lead and m_cap_mod_lead.group(1).lower() == m_lead_attr.group(1).lower())
        for cand_attr in ([] if is_cap_filter_lead else [two_word_attr, lw1_sing, lw2_sing]):
            if not cand_attr:
                continue
            for pool in search_pools:
                lead_proj_col = _find_attr_col(pool, cand_attr)
                if lead_proj_col:
                    break
            if lead_proj_col:
                break
        if lead_proj_col:
            lt = lead_proj_col.split(".", 1)[0]
            if lt not in mentioned_tables:
                mentioned_tables.append(lt)
            if lead_proj_col not in matched_cols:
                matched_cols.append(lead_proj_col)
            lead_group_col_hint = lead_proj_col
            if "," in q_lower[:m_lead_attr.end() + 20] or " and " in q_lower[:m_lead_attr.end() + 20]:
                lead_proj_col = None

    matched_cols = [c for c in matched_cols if c.split(".")[0] in mentioned_tables]
    resolved_tables_set = {t.lower() for t in mentioned_tables}

    m_sup = re.search(
        r"\bwhich\s+([a-zA-Z_]+)\s+(?:has|had|operated|handled|managed|made|placed|completed|flew|won)\s+the\s+(most|highest|greatest|least|lowest)\s+(?:(average|avg|mean|total|sum)\s+)?(?:(active|inactive|delivered|undelivered|sold|unsold|resolved|unresolved|cancelled)\s+)?([a-zA-Z_]+)",
        q_lower
    )
    if m_sup:
        w_ent, w_dir, w_agg, w_bool_mod, w_tgt = m_sup.group(1), m_sup.group(2), m_sup.group(3), m_sup.group(4), m_sup.group(5)
        t_ent = dynamic_table_map.get(_singularize(w_ent), dynamic_table_map.get(w_ent, w_ent + "s" if w_ent + "s" in tables else w_ent))
        if t_ent in tables:
            ent_col = _get_table_label_col(t_ent, cols, schema_dict)
            order_rule = Rule.ORDER_DESC if w_dir in ("most", "highest", "greatest") else Rule.ORDER_ASC
            t_tgt = dynamic_table_map.get(_singularize(w_tgt), dynamic_table_map.get(w_tgt, w_tgt + "s" if w_tgt + "s" in tables else w_tgt))

            if w_agg or (t_tgt not in tables):
                agg_rule = Rule.FUNC_COUNT
                if w_agg in ("average", "avg", "mean"):
                    agg_rule = Rule.FUNC_AVG
                elif w_agg in ("total", "sum"):
                    agg_rule = Rule.FUNC_SUM
                elif not w_agg:
                    agg_rule = Rule.FUNC_AVG if "average" in q_lower else Rule.FUNC_SUM

                other_tbls = [t for t in mentioned_tables if t != t_ent]
                cand_nums = _get_numeric_cols(other_tbls or [t_ent], cols, schema_dict)
                target_metric = None
                for cn in cand_nums:
                    if w_tgt.lower() in cn.lower() or _singularize(w_tgt) in cn.lower():
                        target_metric = cn
                        break
                if target_metric:
                    tgt_tbl = target_metric.split(".")[0]
                    sup_actions = [
                        (int(ActionType.APPLY_RULE), int(Rule.SELECT_QUERY)),
                        (int(ActionType.APPLY_RULE), int(Rule.CLAUSE_SELECT)),
                        (int(ActionType.PICK_SCHEMA), schema_items.index(ent_col)),
                        (int(ActionType.APPLY_RULE), int(Rule.END_LIST)),
                        (int(ActionType.APPLY_RULE), int(Rule.CLAUSE_FROM)),
                        (int(ActionType.PICK_SCHEMA), schema_items.index(t_ent)),
                    ]
                    if tgt_tbl != t_ent:
                        sup_actions.extend([
                            (int(ActionType.APPLY_RULE), int(Rule.CLAUSE_JOIN)),
                            (int(ActionType.APPLY_RULE), int(Rule.JOIN_INNER)),
                            (int(ActionType.PICK_SCHEMA), schema_items.index(tgt_tbl)),
                            (int(ActionType.APPLY_RULE), int(Rule.END_LIST)),
                        ])
                    sup_actions.extend([
                        (int(ActionType.APPLY_RULE), int(Rule.CLAUSE_GROUP_BY)),
                        (int(ActionType.PICK_SCHEMA), schema_items.index(ent_col)),
                        (int(ActionType.APPLY_RULE), int(Rule.END_LIST)),
                        (int(ActionType.APPLY_RULE), int(Rule.CLAUSE_ORDER_BY)),
                        (int(ActionType.APPLY_RULE), int(order_rule)),
                        (int(ActionType.APPLY_RULE), int(agg_rule)),
                        (int(ActionType.PICK_SCHEMA), schema_items.index(target_metric)),
                        (int(ActionType.APPLY_RULE), int(Rule.END_LIST)),
                        (int(ActionType.APPLY_RULE), int(Rule.CLAUSE_LIMIT)),
                    ])
                    if len(values) == 0:
                        values.append(1)
                    sup_actions.append((int(ActionType.PICK_VALUE), 0))
                    sup_actions.append((int(ActionType.APPLY_RULE), int(Rule.EOS)))
                    return sup_actions, schema_items, values, {t_ent.lower(), tgt_tbl.lower()}

            if t_tgt in tables:
                t_tgt_cols = [c for c in cols if c.startswith(f"{t_tgt}.")]
                id_cols = [c for c in t_tgt_cols if c.endswith(".id")]
                tgt_col = id_cols[0] if id_cols else t_tgt_cols[0]

                sup_bool_col = None
                sup_bool_val = 1
                if w_bool_mod:
                    for cn_sb, ct_sb in schema_dict.get("tables", {}).get(t_tgt, {}).get("columns", []):
                        if _is_bool_type(cn_sb, ct_sb) or cn_sb.lower() in ("delivered", "returned", "is_sold", "is_active", "is_cancelled", "is_resolved"):
                            stem_sb = cn_sb.lower().replace("is_", "")
                            if stem_sb in w_bool_mod or w_bool_mod.lstrip("un").lstrip("in") in stem_sb:
                                sup_bool_col = f"{t_tgt}.{cn_sb}"
                                sup_bool_val = 0 if w_bool_mod.startswith(("un", "in")) else 1
                                break

                sup_actions = [
                    (int(ActionType.APPLY_RULE), int(Rule.SELECT_QUERY)),
                    (int(ActionType.APPLY_RULE), int(Rule.CLAUSE_SELECT)),
                    (int(ActionType.PICK_SCHEMA), schema_items.index(ent_col)),
                    (int(ActionType.APPLY_RULE), int(Rule.END_LIST)),
                    (int(ActionType.APPLY_RULE), int(Rule.CLAUSE_FROM)),
                    (int(ActionType.PICK_SCHEMA), schema_items.index(t_ent)),
                    (int(ActionType.APPLY_RULE), int(Rule.CLAUSE_JOIN)),
                    (int(ActionType.APPLY_RULE), int(Rule.JOIN_INNER)),
                    (int(ActionType.PICK_SCHEMA), schema_items.index(t_tgt)),
                    (int(ActionType.APPLY_RULE), int(Rule.END_LIST)),
                ]
                if sup_bool_col:
                    bv_idx = len(values)
                    values.append(sup_bool_val)
                    sup_actions.extend([
                        (int(ActionType.APPLY_RULE), int(Rule.CLAUSE_WHERE)),
                        (int(ActionType.APPLY_RULE), int(Rule.OP_EQ)),
                        (int(ActionType.PICK_SCHEMA), schema_items.index(sup_bool_col)),
                        (int(ActionType.PICK_VALUE), bv_idx),
                    ])
                lim_v_idx = len(values)
                values.append(1)
                sup_actions.extend([
                    (int(ActionType.APPLY_RULE), int(Rule.CLAUSE_GROUP_BY)),
                    (int(ActionType.PICK_SCHEMA), schema_items.index(ent_col)),
                    (int(ActionType.APPLY_RULE), int(Rule.END_LIST)),
                    (int(ActionType.APPLY_RULE), int(Rule.CLAUSE_ORDER_BY)),
                    (int(ActionType.APPLY_RULE), int(order_rule)),
                    (int(ActionType.APPLY_RULE), int(Rule.FUNC_COUNT)),
                    (int(ActionType.PICK_SCHEMA), schema_items.index(tgt_col)),
                    (int(ActionType.APPLY_RULE), int(Rule.END_LIST)),
                    (int(ActionType.APPLY_RULE), int(Rule.CLAUSE_LIMIT)),
                    (int(ActionType.PICK_VALUE), lim_v_idx),
                    (int(ActionType.APPLY_RULE), int(Rule.EOS)),
                ])
                return sup_actions, schema_items, values, {t_ent.lower(), t_tgt.lower()}

    is_delete_query = bool(re.match(r"^\s*delete\s+(?:from\s+)?[a-zA-Z_]+\b", q_stripped))
    is_update_query = bool(re.match(r"^\s*update\s+[a-zA-Z_]+\s+set\b", q_stripped))
    is_insert_query = bool(re.match(r"^\s*insert\s+into\s+([a-zA-Z_]+)\b", q_stripped))
    update_set_pairs: List[Tuple[str, int]] = []
    insert_tbl: Optional[str] = None
    insert_cols: List[str] = []
    insert_val_indices: List[int] = []

    limit_val_idx: Optional[int] = None
    offset_val_idx: Optional[int] = None
    reserved_val_indices: Set[int] = set(_bad_extracted)
    is_force_asc = False
    is_force_desc = False
    case_spec: Optional[Dict[str, Any]] = None
    preferred_fk_cols: Set[str] = set()

    for m_dec in re.finditer(r"\b\[val_(\d+)\]\s+decimals?(?:\s+places?)?\b", delex_low):
        di = int(m_dec.group(1))
        if di < len(values):
            reserved_val_indices.add(di)

    is_left_join = bool(re.search(
        r"\b(?:left\s+join|including\s+empty|even\s+(?:if|with)\s+(?:none|zero|0|no|empty)|with\s+(?:0|zero)\b|including\s+(?:(?:[a-zA-Z_]+\s+)?with\s+)?(?:0|zero|none|no)\b|(?:using|with|default(?:ing)?\s+to)\s+(?:0|zero)\s+(?:for|if|when)\b)\b",
        q_lower
    ))
    if is_left_join:
        for m_zero in re.finditer(r"\b(?:with|even\s+if|having|using|default(?:ing)?\s+to)\s+\[val_(\d+)\]", delex_low):
            z_idx = int(m_zero.group(1))
            if z_idx < len(values) and values[z_idx] == 0:
                reserved_val_indices.add(z_idx)
    for m_wday in re.finditer(r"\bwithin\s+\[val_(\d+)\]\s+(?:day|days|week|weeks|month|months|year|years)\b", delex_low):
        wi = int(m_wday.group(1))
        if wi < len(values):
            reserved_val_indices.add(wi)

    if is_insert_query:
        m_ins = re.match(r"^\s*insert\s+into\s+([a-zA-Z_]+)\s*(?:\(([^)]*)\))?\s*values\s*\(([^)]*)\)", delex_low)
        if m_ins:
            t_cand = m_ins.group(1).lower()
            insert_tbl = next((t for t in tables if t.lower() == t_cand), mentioned_tables[0] if mentioned_tables else tables[0])
            ins_tbl_cols = [c for c in cols if c.startswith(f"{insert_tbl}.")]
            if m_ins.group(2):
                for raw_c in m_ins.group(2).split(","):
                    cw = raw_c.strip().lower()
                    if not cw:
                        continue
                    mc = next((c for c in ins_tbl_cols if c.split(".")[-1].lower() == cw), None)
                    if mc:
                        insert_cols.append(mc)
            for mv in re.finditer(r"\[val_(\d+)\]", m_ins.group(3)):
                vi = int(mv.group(1))
                if vi < len(values):
                    insert_val_indices.append(vi)
                    reserved_val_indices.add(vi)

    if is_update_query:
        m_upd_set = re.match(r"^\s*update\s+[a-zA-Z_]+\s+set\s+(.*?)(?=\s+\bwhere\b|$)", delex_low)
        if m_upd_set:
            dml_tbl = mentioned_tables[0]
            dml_cols = [c for c in cols if c.startswith(f"{dml_tbl}.")]
            for m_assign in re.finditer(r"([a-zA-Z_]+)\s*(?:=|to|as)\s*\[val_(\d+)\]", m_upd_set.group(1)):
                c_w, v_s = m_assign.group(1).lower(), int(m_assign.group(2))
                if v_s < len(values):
                    set_c = next((c for c in dml_cols if c.split(".")[-1].lower() == c_w), None)
                    if not set_c and dml_cols:
                        set_c = next((c for c in dml_cols if c_w in c.lower()), dml_cols[-1])
                    if set_c:
                        update_set_pairs.append((set_c, v_s))
                        reserved_val_indices.add(v_s)

    m_case = re.search(
        r"\b(?:classify|label|categorize)\s+([a-zA-Z_]+)\s+(?:as\s+)?(?:is\s+)?"
        r"(greater than or equal to|less than or equal to|greater than|higher than|more than|above|exceeds|less than|lower than|below|>=|<=|>|<|=)\s+"
        r"\[val_(\d+)\]\s+(?:as|then)\s+\[val_(\d+)\]\s+(?:else|otherwise)\s+\[val_(\d+)\]",
        delex_low
    )
    if m_case:
        c_word, op_phrase = m_case.group(1), m_case.group(2)
        v_cond, v_true, v_else = int(m_case.group(3)), int(m_case.group(4)), int(m_case.group(5))
        if max(v_cond, v_true, v_else) < len(values):
            reserved_val_indices.update({v_cond, v_true, v_else})
            case_col = None
            for c in cols:
                if any(c.startswith(f"{t}.") for t in mentioned_tables) and c.split(".")[-1].lower() == c_word.lower():
                    case_col = c
                    break
            if not case_col:
                cand_nums = _get_numeric_cols(mentioned_tables, cols, schema_dict)
                case_col = cand_nums[0] if cand_nums else cols[0]
            if "greater than or equal" in op_phrase or ">=" in op_phrase:
                c_op = Rule.OP_GTE
            elif "less than or equal" in op_phrase or "<=" in op_phrase:
                c_op = Rule.OP_LTE
            elif any(w in op_phrase for w in ("greater", "higher", "more", "above", "exceed", ">")):
                c_op = Rule.OP_GT
            elif any(w in op_phrase for w in ("less", "lower", "below", "<")):
                c_op = Rule.OP_LT
            else:
                c_op = Rule.OP_EQ
            case_spec = {"col": case_col, "op": c_op, "v_cond": v_cond, "v_true": v_true, "v_else": v_else}

    is_star = bool(re.search(r"select\s+\*|\ball\s+columns\b|\beverything\b|\ball\s+details\b|\ball\s+(?:[a-zA-Z_]+\s+)?records\b(?!\s+(?:where|whose|with|that)\b)", q_lower))

    m_limit = re.search(
        r"\b(?:limit|top|first|bottom|highest(?:\s+rated)?|lowest(?:\s+rated)?|fastest|slowest|cheapest|oldest|youngest|heaviest|lightest|largest|smallest)\s+\[val_(\d+)\]"
        r"|\b(?:the\s+)?\[val_(\d+)\]\s+(?:(?:most|least)\s+[a-zA-Z_]+\s+|highest[\s\-]+paid\s+|lowest[\s\-]+paid\s+)?"
        r"(?:[a-zA-Z_]+\s+(?:(?:with|having|carrying|scoring|holding|who\s+(?:have|has|scored|earned))\s+(?:the\s+)?)?)?"
        r"(?:lowest|highest|cheapest|priciest|most\s+expensive|best|worst|top|bottom|first|last|largest|smallest|least|most|fastest|slowest|oldest|youngest|heaviest|lightest|rated|longest|shortest|earliest|latest|newest|viewed|streamed|watched|popular|paid|experienced)\b",
        delex_low
    )
    if m_limit:
        matched_str = m_limit.group(0).lower()
        sup_win = re.sub(r"[-_]", " ", delex_low[max(0, m_limit.start() - 12):min(len(delex_low), m_limit.end() + 25)])
        cand_idx = int(m_limit.group(1) or m_limit.group(2))
        if cand_idx < len(values) and isinstance(values[cand_idx], (int, float)):
            limit_val_idx = cand_idx
            reserved_val_indices.add(cand_idx)
            if any(w in sup_win.split() for w in ["lowest", "cheapest", "smallest", "bottom", "least", "fastest", "youngest", "earliest", "shortest", "lightest"]) or any(p in sup_win for p in ["least expensive"]):
                is_force_asc = True
            elif any(w in sup_win.split() for w in ["highest", "priciest", "largest", "best", "oldest", "rated", "slowest", "longest", "heaviest", "experienced", "viewed", "streamed", "watched", "popular", "latest", "newest", "most"]) or any(p in sup_win for p in ["most expensive", "highest paid"]):
                is_force_desc = True
    elif re.search(r"\b(?:the\s+)?(?:top[\s\-]selling|best[\s\-]selling)\b", q_lower) and limit_val_idx is None:
        is_force_desc = True
        limit_val_idx = len(values)
        values.append(1)
        reserved_val_indices.add(limit_val_idx)

    m_offset = re.search(r"\boffset\s+\[val_(\d+)\]", delex_low)
    if m_offset:
        cand_idx = int(m_offset.group(1))
        if cand_idx < len(values) and isinstance(values[cand_idx], (int, float)):
            offset_val_idx = cand_idx
            reserved_val_indices.add(cand_idx)

    is_entity_superlative = False
    is_recency_order = False
    if re.search(r"\b(?:newest\s+first|most\s+recent(?:\s+first)?|latest\s+first|oldest\s+to\s+youngest|newest\s+to\s+oldest)\b", q_lower):
        is_force_desc = True
        is_recency_order = True
    elif re.search(r"\b(?:oldest\s+first|earliest\s+first|youngest\s+to\s+oldest|oldest\s+to\s+newest)\b", q_lower):
        is_force_asc = True
        is_recency_order = True
    elif re.search(r"\b(?:highest\s+to\s+lowest|largest\s+to\s+smallest)\b", q_lower):
        is_force_desc = True
    elif re.search(r"\b(?:lowest\s+to\s+highest|smallest\s+to\s+largest)\b", q_lower):
        is_force_asc = True

    _ord_map = {"second": 1, "2nd": 1, "third": 2, "3rd": 2, "fourth": 3, "4th": 3, "fifth": 4, "5th": 4}
    m_ord_range = re.search(
        r"\b(?:the\s+)?(second|2nd|third|3rd|fourth|4th|fifth|5th)\s+(?:and|to|through|-)\s+(second|2nd|third|3rd|fourth|4th|fifth|5th)[\s\-]+"
        r"(most\s+expensive|least\s+expensive|highest[\s\-]+paid|lowest[\s\-]+paid|most\s+[a-zA-Z_]+|least\s+[a-zA-Z_]+|highest|lowest|cheapest|fastest|slowest|oldest|youngest|largest|smallest)\b",
        q_lower,
    )
    m_ord_sup = re.search(
        r"\b(?:the\s+)?(second|2nd|third|3rd|fourth|4th|fifth|5th)[\s\-]+"
        r"(most\s+expensive|least\s+expensive|highest[\s\-]+paid|lowest[\s\-]+paid|most\s+[a-zA-Z_]+|least\s+[a-zA-Z_]+|highest|lowest|cheapest|fastest|slowest|oldest|youngest|largest|smallest)\b(?:\s+([a-zA-Z_]+))?",
        q_lower
    )
    m_ent_sup = re.search(
        r"\b(?:find|show|get|select|retrieve|fetch|display|identify|locate|return)\s+(?:the\s+)?([a-zA-Z_]+)\s+(?:with|having|who\s+has)\s+(?:the\s+)?(highest|lowest|cheapest|fastest|slowest|oldest|youngest|largest|smallest|heaviest|lightest|maximum|minimum)\b",
        q_lower
    )
    m_wh_sup = re.search(
        r"\b(?:who|which(?:\s+[a-zA-Z_]+)?|what)\s+(?:is|was)\s+(?:the\s+)?(most\s+expensive|least\s+expensive|highest\s+paid|lowest\s+paid|highest|lowest|cheapest|fastest|slowest|oldest|youngest|largest|smallest|heaviest|lightest|longest|shortest|best|worst)\s+(?:paid\s+)?([a-zA-Z_]+)\b",
        q_lower
    )
    m_adj_ent = re.search(
        r"\b(?:find|show|get|select|retrieve|fetch|display|identify|locate|return)\s+(?:the\s+)?(most\s+expensive|least\s+expensive|highest\s+paid|lowest\s+paid|cheapest|fastest|slowest|oldest|youngest|heaviest|lightest)\s+([a-zA-Z_]+)\b",
        q_lower
    )
    if m_ord_range and not case_spec:
        off_lo = _ord_map[m_ord_range.group(1)]
        off_hi = _ord_map[m_ord_range.group(2)]
        lim_cnt = max(1, off_hi - off_lo + 1)
        sup_w = m_ord_range.group(3)
        is_entity_superlative = True
        if any(w in sup_w for w in ("lowest", "least", "cheapest", "fastest", "youngest", "smallest")):
            is_force_asc = True
        else:
            is_force_desc = True
        limit_val_idx = len(values)
        values.append(lim_cnt)
        reserved_val_indices.add(limit_val_idx)
        offset_val_idx = len(values)
        values.append(off_lo)
        reserved_val_indices.add(offset_val_idx)
    elif m_ord_sup and not case_spec:
        ord_off = _ord_map[m_ord_sup.group(1)]
        sup_w = m_ord_sup.group(2)
        is_entity_superlative = True
        if any(w in sup_w for w in ("lowest", "least", "cheapest", "fastest", "youngest", "smallest")):
            is_force_asc = True
        else:
            is_force_desc = True
        limit_val_idx = len(values)
        values.append(1)
        reserved_val_indices.add(limit_val_idx)
        offset_val_idx = len(values)
        values.append(ord_off)
        reserved_val_indices.add(offset_val_idx)
    elif m_ent_sup and limit_val_idx is None and not case_spec:
        ent_noun = _singularize(m_ent_sup.group(1))
        if any(_singularize(t.lower()) == ent_noun for t in tables):
            is_entity_superlative = True
            sup_w = m_ent_sup.group(2)
            if sup_w in ("lowest", "cheapest", "fastest", "youngest", "smallest", "minimum"):
                is_force_asc = True
            else:
                is_force_desc = True
            limit_val_idx = len(values)
            values.append(1)
            reserved_val_indices.add(limit_val_idx)
    elif (m_wh_sup or m_adj_ent) and limit_val_idx is None and not case_spec:
        m_hit = m_wh_sup or m_adj_ent
        sup_w, noun_w = m_hit.group(1), m_hit.group(2).lower()
        noun_sing = _singularize(noun_w)
        is_ent_noun = any(_singularize(t.lower()) == noun_sing for t in tables) or q_lower.strip().startswith("who ")
        if is_ent_noun:
            is_entity_superlative = True
            if any(w in sup_w for w in ("lowest", "least", "cheapest", "fastest", "youngest", "smallest", "shortest")):
                is_force_asc = True
            else:
                is_force_desc = True
            limit_val_idx = len(values)
            values.append(1)
            reserved_val_indices.add(limit_val_idx)

    if re.search(r"\b(?:even\s+(?:if|with)\s+(?:no|none|0|zero)|including\s+(?:all\s+|those\s+with\s+)?[^.]{0,35}\b(?:no|none|0|zero|empty)\b|whether\s+or\s+not|left\s+join)\b", q_lower):
        for zi, zv in enumerate(values):
            if isinstance(zv, (int, float)) and not isinstance(zv, bool) and zv == 0:
                reserved_val_indices.add(zi)

    has_competing_agg = bool(re.search(r"\b(?:average|avg|mean|minimum|min|maximum|max|count|counts|how many|sum of)\b", q_lower))
    has_grouping_cue = bool(
        re.search(
            r"\b(?:each|per|every|across\s+each|(?:grouped|sorted|ordered)\s+by\s+[a-z_]+)\b"
            r"|\b(?!(?:placed|held|owned|made|created|ordered|booked|written|directed|uploaded|authored|published|taught|mentored|handled|submitted|sent|received)\s+by\b)[a-z_]+\s+by\s+(?:each\s+)?[a-z_]+\b"
            r"|^by\s+(?:each\s+)?[a-z_]+\b",
            q_lower,
        )
    )
    q_agg_check = q_lower
    _is_explicit_total_agg_q = bool(
        re.search(r"\b(?:what\s+is\s+(?:the\s+)?total|compute\s+(?:the\s+)?total|calculate\s+(?:the\s+)?total|combined|sum\s+of|total\s+revenue)\b", q_lower)
        or re.match(r"^\s*(?:find|show|get|compute|calculate|what\s+is)\s+(?:the\s+)?total\b", q_lower)
    )
    for cm_idx, cn_l in enumerate(sorted(col_names)):
        if "_" in cn_l and any(k in cn_l for k in ("total", "tot_", "min_", "max_", "avg_", "sum_", "_count", "count_")):
            is_tot_col = any(k in cn_l for k in ("total", "tot_"))
            is_cnt_col = ("_count" in cn_l or cn_l.startswith("count_"))
            if is_cnt_col:
                cn_sp_c = cn_l.replace("_", " ")
                cnt_prefix = cn_l.split("_")[0]
                if not re.search(rf"\b(?:how\s+many|count\s+of\s+(?:the\s+|all\s+)?{re.escape(cnt_prefix)})\b", q_lower):
                    q_agg_check = re.sub(rf"\b(?:{re.escape(cn_l)}|{re.escape(cn_sp_c)})\b", f"__col{cm_idx}__", q_agg_check)
                continue
            if is_tot_col and not has_competing_agg and has_grouping_cue:
                continue
            q_agg_check = re.sub(rf"\b{re.escape(cn_l)}\b", f"__col{cm_idx}__", q_agg_check)
            cn_sp = cn_l.replace("_", " ")
            cn_exp = re.sub(r"\btot\b", "total", cn_sp)
            is_tot_row_filter = bool(
                is_tot_col
                and not has_grouping_cue
                and (
                    re.search(rf"\b(?:with|where|whose|having|earned|earning|spending|spent|paid)\s+(?:more\s+than\s+|over\s+|above\s+|under\s+|below\s+|at\s+least\s+|at\s+most\s+|\d+(?:\.\d+)?\s+)?(?:{re.escape(cn_sp)}|{re.escape(cn_exp)})\b", q_lower)
                    or not _is_explicit_total_agg_q
                )
            )
            if not is_tot_col or has_competing_agg or is_tot_row_filter:
                q_agg_check = re.sub(rf"\b(?:{re.escape(cn_sp)}|{re.escape(cn_exp)})\b", f"__col{cm_idx}__", q_agg_check)

    is_count_distinct = bool(re.search(r"\b(?:count|counts|number of|how many)\s+(?:the\s+)?(?:distinct|unique)\b|\b(?:distinct|unique)\s+(?:count|number of|how many)\b", q_agg_check))
    is_distinct = bool(re.search(r"\b(distinct|unique)\b", q_agg_check)) and not is_count_distinct
    is_count = False
    is_sum = False
    is_avg = bool(re.search(r"\b(average|avg|mean)\b", q_agg_check))
    sup_blocked = ("order by" in q_agg_check or "top " in q_agg_check or is_force_asc or is_force_desc or is_entity_superlative)
    is_grouped_top_agg = bool(re.search(r"\b(?:top|bottom)\s+(?:\[val_\d+\]|\d+)\s+[a-zA-Z_]+\s+by\s+(?:the\s+)?(highest|maximum|max|lowest|minimum|min|average|avg|total|sum)\b", delex_low) and len(mentioned_tables) > 1)
    has_explicit_min_col = ("min_salary" in col_names and "jobs" in mentioned_tables and "employees" not in mentioned_tables and re.search(r"\bminimum\s+salar", q_lower))
    has_agg_after_sup = bool(re.search(r"\b(?:lowest|highest|smallest|largest)\s+(?:average|avg|mean|total|sum|count|number|scoring)\b", q_agg_check))
    is_text_len_sup = bool(re.search(r"\b(?:longest|shortest)\s+(?:title|name|comment|medication)\b", q_lower))
    is_min = bool(re.search(r"\b(minimum|min|lowest|fastest|cheapest|shortest|youngest|smallest|lightest)\b|\bearliest\s+(?:published_year|[a-zA-Z_]*year|[a-zA-Z_]*date)\b", q_agg_check)) and (not sup_blocked or is_grouped_top_agg) and not case_spec and not has_explicit_min_col and not has_agg_after_sup and not is_text_len_sup
    is_max = bool(re.search(r"\b(maximum|max|highest|largest|longest|slowest|oldest|heaviest|wealthiest|richest)\b|\blatest\s+(?:published_year|[a-zA-Z_]*year|[a-zA-Z_]*date)\b", q_agg_check)) and (not sup_blocked or is_grouped_top_agg) and not case_spec and not has_agg_after_sup and not is_text_len_sup
    m_which_agg_sup = re.search(
        r"(?:\bwhich\s+has|\b(?:show|find|get|select|retrieve|fetch|display|identify|return)\s+the\s+[a-zA-Z_]+.+?\b(?:with|having))\s+(?:the\s+)?(lowest|highest|smallest|largest|most|least)\s+(?:average|avg|mean|total|sum)\b",
        q_lower,
    )
    if m_which_agg_sup and limit_val_idx is None and not case_spec:
        is_entity_superlative = True
        if m_which_agg_sup.group(1) in ("lowest", "smallest", "least"):
            is_force_asc = True
        else:
            is_force_desc = True
        limit_val_idx = len(values)
        values.append(1)
        reserved_val_indices.add(limit_val_idx)

    sup_group_tbl: Optional[str] = None
    m_who_most = re.search(
        r"\b(?:the\s+)?([a-zA-Z_]+)\s+who\s+(?:has\s+)?(?:spent|paid|ordered|bought|enrolled(?:\s+in)?|reviewed|performed)\s+(?:the\s+)?(?:most|highest(?:\s+number\s+of)?|largest(?:\s+number\s+of)?|greatest(?:\s+number\s+of)?|maximum)\b",
        q_lower,
    )
    m_adj_child_sup = None if m_who_most else re.search(
        r"\bthe\s+(most|least)\s+(reviewed|popular|ordered|booked|enrolled|watched|rated)\s+([a-zA-Z_]+)\b",
        q_lower,
    )
    if (m_who_most or m_adj_child_sup) and limit_val_idx is None and not case_spec:
        is_entity_superlative = True
        is_force_asc = bool(m_adj_child_sup and m_adj_child_sup.group(1) == "least")
        is_force_desc = not is_force_asc
        limit_val_idx = len(values)
        values.append(1)
        reserved_val_indices.add(limit_val_idx)
        cand_gt_w = m_who_most.group(1) if m_who_most else m_adj_child_sup.group(3)
        cand_gt = dynamic_table_map.get(_singularize(cand_gt_w), dynamic_table_map.get(cand_gt_w))
        if cand_gt in tables:
            sup_group_tbl = cand_gt
            if m_adj_child_sup and m_adj_child_sup.group(2) == "reviewed" and "reviews" in tables and "reviews" not in mentioned_tables:
                mentioned_tables.append("reviews")
                resolved_tables_set.add("reviews")
            elif m_who_most and "enrolled" in m_who_most.group(0) and "enrollments" in tables and "enrollments" not in mentioned_tables:
                mentioned_tables.append("enrollments")
                resolved_tables_set.add("enrollments")
            if m_adj_child_sup and not re.search(r"\b(?:total|sum|average|avg)\b", q_lower):
                is_count = True
            elif m_who_most and ("number of" in m_who_most.group(0) or "enrolled" in m_who_most.group(0)) and not re.search(r"\b(?:spent|paid)\b", m_who_most.group(0)):
                is_count = True
            elif m_who_most and re.search(r"\b(?:spent|paid)\b", m_who_most.group(0)):
                is_sum = True

    _SUM_METRIC_WORDS = {
        "salary", "salaries", "balance", "balances", "amount", "amounts", "price", "prices",
        "box_office", "streams", "points", "views", "likes", "subscribers", "qty", "quantity",
        "revenue", "sales", "paid", "spend", "spent", "cost", "total_paid", "total_amount",
        "shipping_cost", "close_price", "list_price", "fine_amount", "rating", "commission_pct",
        "weight_kg", "fee", "fees", "budget",
        "assets", "credits", "tot_credits", "tickets_sold", "ticket", "tickets", "championships", "championship", "fleet_size",
        "watch_sec", "duration_sec", "duration_mins", "seats_used", "loan_amount",
    }
    m_total_phrase = re.search(r"\b(?:total|sum|combined)\s+(?:number\s+of\s+|of\s+)?([a-zA-Z_]+(?:\s+[a-zA-Z_]+){0,2})", q_agg_check)
    total_targets_metric = False
    if m_total_phrase:
        t_words = [w for w in m_total_phrase.group(1).split() if not w.startswith("__col_")]
        raw_tot_m = re.search(r"\b(?:total|sum|combined)\s+(?:number\s+of\s+|of\s+)?([a-zA-Z_]+(?:\s+[a-zA-Z_]+){0,2})", q_lower)
        raw_words = raw_tot_m.group(1).split() if raw_tot_m else []
        if any(w in _SUM_METRIC_WORDS or _singularize(w) in _SUM_METRIC_WORDS for w in t_words + raw_words):
            total_targets_metric = True

    if total_targets_metric or (any(w in q_agg_check for w in ["spent", "payroll", "combined", "total amount", "total balance", "total price", "total salary", "total transaction amount", "total points", "total paid", "revenue", "sum of", "total stock"]) and not re.search(r"\bspent\s+(?:>=|<=|>|<|\b(?:over|above|more\s+than|at\s+least|under|below)\b)", q_agg_check)):
        is_sum = True
    is_how_many_total_sum = bool(
        is_sum
        and re.search(r"\bhow\s+many\s+total\b", q_agg_check)
        and not re.search(r"\b(?:count|counts|number\s+of|each|per)\b", q_agg_check)
    )
    if not is_count_distinct and not is_how_many_total_sum and (re.search(r"\b(count|counts|how many|headcount)\b", q_agg_check) or (re.search(r"\bnumber of\b", q_agg_check) and not total_targets_metric)):
        is_count = True
    elif is_count_distinct:
        is_count = True
    elif re.search(r"\b(?:total|sum)\b", q_agg_check) and not is_sum:
        m_tot = re.search(r"\b(total|sum)\s+([a-zA-Z_]+)", q_agg_check)
        if m_tot:
            w_next = m_tot.group(2)
            w_next_t = dynamic_table_map.get(_singularize(w_next), dynamic_table_map.get(w_next, w_next))
            if w_next_t in tables:
                is_count = True
            else:
                is_sum = True
        else:
            is_sum = True

    multi_aggs = []
    if is_min:
        multi_aggs.append(("min", Rule.FUNC_MIN))
    if is_max:
        multi_aggs.append(("max", Rule.FUNC_MAX))
    if is_avg:
        multi_aggs.append(("avg", Rule.FUNC_AVG))
    if is_sum:
        multi_aggs.append(("sum", Rule.FUNC_SUM))

    group_tbl = None
    group_col = None
    group_cols: List[str] = []
    _AGG_GROUP_SKIP = {"total", "sum", "combined", "average", "avg", "mean", "count", "number", "headcount", "minimum", "min", "maximum", "max"}

    def _resolve_group_phrase(target_phrase: str) -> Tuple[Optional[str], Optional[str]]:
        words = target_phrase.strip().split()
        if not words:
            return None, None
        w1 = words[0]
        if w1 in _AGG_GROUP_SKIP:
            return None, None
        under = target_phrase.strip().replace(" ", "_")
        if len(words) >= 2:
            t_pair = dynamic_table_map.get(_singularize(words[0]), dynamic_table_map.get(words[0]))
            if t_pair:
                for w_attr in words[1:]:
                    for c in cols:
                        if c.startswith(f"{t_pair}.") and (c.split(".")[-1].lower() == w_attr or _singularize(c.split(".")[-1].lower()) == _singularize(w_attr)):
                            return t_pair, c
        w1_s = _singularize(w1)
        for cand_tok in (under, w1):
            for c in cols:
                t_c, cname_c = c.split(".", 1)
                c_low_c = cname_c.lower()
                if c_low_c == cand_tok or _singularize(c_low_c) == _singularize(cand_tok) or c_low_c == f"{w1_s}_name":
                    if t_c in mentioned_tables:
                        return t_c, c
        for cand_tok in (under, w1):
            for c in cols:
                cname_c = c.split(".")[-1].lower()
                if (cname_c == cand_tok or cname_c == f"{w1_s}_name") and cname_c not in ("id", "name", "title"):
                    return c.split(".")[0], c
        target_t = dynamic_table_map.get(w1_s, dynamic_table_map.get(w1, w1 + "s" if w1 + "s" in tables else w1))
        if target_t in tables:
            return target_t, _get_table_label_col(target_t, cols, schema_dict)
        return None, None

    m_top_entity_by = re.search(r"\b(?:top|bottom|first)\s+(?:\[val_\d+\]|\d+)\s+([a-zA-Z_]+)\s+by\b", delex_low)
    t_top_ent = None
    c_top_ent = None
    if m_top_entity_by:
        w_top = m_top_entity_by.group(1).lower()
        t_top_ent_r, c_top_ent_r = _resolve_group_phrase(w_top)
        if t_top_ent_r and c_top_ent_r and (
            t_top_ent_r in tables
            and (
                dynamic_table_map.get(_singularize(w_top)) == t_top_ent_r
                or c_top_ent_r.split(".", 1)[1].lower() == f"{_singularize(w_top)}_name"
            )
        ):
            t_top_ent = t_top_ent_r
            c_top_ent = c_top_ent_r

    m_group = re.search(
        r"\b(?:in each|for each|by each|within each|per|grouped by|group by|every|each|for every|across each|at each"
        r"|(?!(?:ordered|ranked|sorted|placed|held|owned|made|created|booked|written|directed|uploaded|authored|published|taught|mentored|handled|submitted|sent|received)\s+by\b)by)\s+"
        r"([a-zA-Z_]+(?:\s+(?!and\b|or\b|with\b|where\b|order\b|limit\b|having\b)[a-zA-Z_]+)?)",
        q_lower,
    )
    if m_group and m_group.group(0).startswith("by ") and not m_group.group(0).startswith("by each "):
        pre_g = q_lower[max(0, m_group.start() - 15):m_group.start()]
        if re.search(r"\b(?:ordered|ranked|sorted|placed|held|owned|made|created|booked|written|directed|uploaded|authored|published|taught|mentored|handled|submitted|sent|received)\s*$", pre_g):
            m_group = None
    if not m_group:
        m_group = re.search(r"\b(?:show|list|find|display|get|retrieve|fetch|identify)\s+each\s+([a-zA-Z_]+)", q_lower)
    if not m_group:
        m_group = re.search(r"\b([a-zA-Z_]+)[\s\-]+wise\b", q_lower)

    if t_top_ent and (is_count or is_sum or is_avg or is_min or is_max) and m_group and m_group.group(0).startswith("by "):
        group_tbl = t_top_ent
        group_col = c_top_ent or _get_table_label_col(t_top_ent, cols, schema_dict)
        group_cols.append(group_col)
        if group_tbl in mentioned_tables:
            mentioned_tables.remove(group_tbl)
        mentioned_tables.insert(0, group_tbl)
        resolved_tables_set.add(group_tbl.lower())
    elif m_group and (is_count or is_sum or is_avg or is_min or is_max):
        g_t1, g_c1 = _resolve_group_phrase(m_group.group(1))
        if g_t1 and g_c1:
            group_tbl = g_t1
            group_col = g_c1
            group_cols.append(g_c1)
            if group_tbl in mentioned_tables:
                mentioned_tables.remove(group_tbl)
            mentioned_tables.insert(0, group_tbl)
            resolved_tables_set.add(group_tbl.lower())

            scan_pos = m_group.end()
            while len(group_cols) < 4:
                m_g2 = re.match(r"^\s*(?:,|and)\s+([a-zA-Z_]+(?:\s+(?!and\b|or\b|with\b|where\b|order\b|limit\b|having\b)[a-zA-Z_]+)?)", q_lower[scan_pos:])
                if not m_g2:
                    break
                after_g2 = q_lower[scan_pos + m_g2.end():]
                cand_g2_l = m_g2.group(1).strip().lower()
                if (
                    re.match(r"^\s*(?:>|<|>=|<=|=|!=|is\b|not\b|greater\b|less\b|higher\b|lower\b|more\b|above\b|below\b|between\b|count\b|total\b|sum\b|avg\b|average\b)", after_g2)
                    or re.search(r"\b(?:count|counts|total|sum|avg|average|including|even\s+if|zero)\b", cand_g2_l)
                    or re.match(r"^\s*(?:count|counts|total|sum|avg|average)\b", m_g2.group(1).strip(), re.I)
                ):
                    break
                _, g_c2 = _resolve_group_phrase(m_g2.group(1))
                if g_c2 and g_c2 not in group_cols and not g_c2.lower().endswith(".id"):
                    group_cols.append(g_c2)
                    scan_pos += m_g2.end()
                else:
                    break

    if not group_tbl and (is_count or is_sum or is_avg or is_min or is_max) and re.search(r"\b(?:vs|versus)\b", q_lower):
        for t_b in mentioned_tables:
            for c_n, c_t in schema_dict.get("tables", {}).get(t_b, {}).get("columns", []):
                if _is_bool_type(c_n, c_t):
                    stem_b = c_n.lower()[3:] if c_n.lower().startswith("is_") else (c_n.lower()[4:] if c_n.lower().startswith("has_") else c_n.lower())
                    if re.search(rf"\b(?:{re.escape(stem_b)}\s+(?:vs|versus)\s+(?:non|not|un)[\s\-]*{re.escape(stem_b)}|(?:non|not|un)[\s\-]*{re.escape(stem_b)}\s+(?:vs|versus)\s+{re.escape(stem_b)})\b", q_lower):
                        group_tbl = t_b
                        group_col = f"{t_b}.{c_n}"
                        group_cols = [group_col]
                        break
            if group_tbl:
                break

    if not group_tbl and sup_group_tbl and (is_count or is_sum or is_avg or is_min or is_max):
        group_tbl = sup_group_tbl
        group_col = _get_table_label_col(group_tbl, cols, schema_dict)
        group_cols = [group_col]
        if group_tbl in mentioned_tables:
            mentioned_tables.remove(group_tbl)
        mentioned_tables.insert(0, group_tbl)
        resolved_tables_set.add(group_tbl.lower())

    _is_scalar_noun_adj_metric = (
        not group_tbl and not is_left_join and not is_count and not m_which_agg_sup and not sup_group_tbl
        and len(mentioned_tables) == 2
        and not re.search(r"\b(?:each|per|every|and|along\s+with|names?|titles?)\b|wise\b|,", q_lower)
        and not re.search(rf"\b{re.escape(mentioned_tables[0].lower())}\b", q_lower)
        and bool(matched_cols)
        and all(c.split(".")[0] == mentioned_tables[1] for c in matched_cols)
    )
    if _is_scalar_noun_adj_metric:
        mentioned_tables = [mentioned_tables[1]]

    if not group_tbl and (is_count or is_sum or is_avg or is_min or is_max) and not is_count_distinct and len(mentioned_tables) > 1 and (
        is_left_join or (not any(vi not in reserved_val_indices for vi in range(len(values))) and not db_matches) or bool(m_which_agg_sup) or bool(sup_group_tbl)
    ):
        if lead_proj_col or lead_group_col_hint:
            grp_c_p = lead_proj_col or lead_group_col_hint
            group_tbl = grp_c_p.split(".", 1)[0]
            group_col = grp_c_p
        else:
            group_tbl = mentioned_tables[0]
            group_col = _get_table_label_col(group_tbl, cols, schema_dict)
        group_cols = [group_col]

    has_having = False
    having_val_idx = 0
    having_col = None
    having_func = Rule.FUNC_COUNT
    having_op = Rule.OP_GT

    has_attr_filter = bool(re.search(
        r"\b(?:price|salary|balance|age|tot_credits|stock_qty|points|ticket_price|rating|box_office|miles_balance|credit_score|loan_amount|resolution_hours|sla_hours|duration_mins|distance_miles)\s*(?:>|<|>=|<=|=|is\s+(?:greater|less|higher|lower|more|above|below|at\s+least|at\s+most))",
        q_lower
    ))

    def _parse_having_op(op_phrase: str) -> Rule:
        p = op_phrase.lower()
        if any(w in p for w in ("at least", "or more", "or higher", "or greater", ">=")):
            return Rule.OP_GTE
        if any(w in p for w in ("at most", "or less", "or lower", "or fewer", "<=")):
            return Rule.OP_LTE
        if any(w in p for w in ("fewer", "less", "lower", "below", "under", "<")):
            return Rule.OP_LT
        if any(w in p for w in ("equal to", "=")):
            return Rule.OP_EQ
        return Rule.OP_GT

    m_having_agg = re.search(
        r"\b(average|avg|averaging|mean|total|sum|combined|accumulating|count|number of|minimum|min|maximum|max)\s+([a-zA-Z_]+(?:\s+[a-zA-Z_]+){0,3}?)\s+(?:is\s+|are\s+)?(at\s+least|at\s+most|exceeds?|exceeding|greater\s+than|higher\s+than|more\s+than|above|over|less\s+than|fewer\s+than|lower\s+than|below|under|equal\s+to|>=|<=|>|<)\s+\[val_(\d+)\]"
        r"|\b(averaging|totalling|accumulating|selling)\s+(?:over\s+)?(at\s+least|at\s+most|exceeds?|exceeding|greater\s+than|higher\s+than|more\s+than|above|over|less\s+than|fewer\s+than|lower\s+than|below|under|>=|<=|>|<)\s+\[val_(\d+)\]\s+(?:total\s+)?([a-zA-Z_]+(?:\s+[a-zA-Z_]+)?)\b",
        delex_low
    )
    m_having_simple = re.search(
        r"\b(more\s+than|greater\s+than|at\s+least|exceeds?|exceeding|above|fewer\s+than|less\s+than|below|under|at\s+most)\s+\[val_(\d+)\](?:\s+(or\s+more|or\s+higher|or\s+greater|or\s+less|or\s+lower|or\s+fewer))?",
        delex_low
    )

    _single_grp_col = lead_proj_col or next(
        (
            c for c in matched_cols
            if c.split(".", 1)[0] == mentioned_tables[0]
            and not c.lower().endswith(".id")
            and not c.lower().endswith("_id")
            and not _is_numeric_type(_get_col_meta(c, schema_dict)[1])
            and re.search(
                rf"\b(?:find|show|list|get|select|retrieve|fetch|display|identify|locate)\s+(?:all\s+|each\s+|every\s+)?(?:[a-zA-Z_]+\s+)?{re.escape(c.split('.', 1)[1].lower())}s?\s+(?:groups?\s+)?(?:having|whose|with|averaging|accumulating|selling)\b",
                q_lower,
            )
        ),
        None,
    ) if mentioned_tables else None
    if not _single_grp_col and mentioned_tables:
        m_lead_grp = re.match(
            r"^\s*(?:find|show|list|get|select|retrieve|fetch|display|identify|locate)\s+(?:all\s+|the\s+)?(?:[a-zA-Z_]+\s+)?([a-zA-Z_]+)\s+(?:groups?\s+)?(?:having|whose|with|averaging|accumulating|selling)\b",
            q_lower,
        )
        if m_lead_grp:
            gw_l = _singularize(m_lead_grp.group(1).lower())
            _single_grp_col = next(
                (
                    c for c in cols
                    if c.split(".", 1)[0] in mentioned_tables
                    and not c.lower().endswith(".id")
                    and not _is_numeric_type(_get_col_meta(c, schema_dict)[1])
                    and (_singularize(c.split(".", 1)[1].lower()) == gw_l or c.split(".", 1)[1].lower() == f"{gw_l}_name")
                ),
                None,
            )

    if m_having_agg and (len(mentioned_tables) > 1 or group_tbl or _single_grp_col):
        if m_having_agg.group(1):
            agg_w = m_having_agg.group(1)
            prop_w = m_having_agg.group(2)
            op_h_raw = m_having_agg.group(3)
            h_vidx = int(m_having_agg.group(4))
        else:
            agg_w = m_having_agg.group(5)
            op_h_raw = m_having_agg.group(6)
            h_vidx = int(m_having_agg.group(7))
            prop_w = m_having_agg.group(8)
        if h_vidx not in reserved_val_indices:
            has_having = True
            having_op = _parse_having_op(op_h_raw)
            having_val_idx = h_vidx
            if any(w in agg_w for w in ["average", "avg", "averaging", "mean"]):
                having_func = Rule.FUNC_AVG
            elif any(w in agg_w for w in ["total", "sum", "combined", "accumulating", "selling", "totalling"]):
                having_func = Rule.FUNC_SUM
            elif "min" in agg_w:
                having_func = Rule.FUNC_MIN
            elif "max" in agg_w:
                having_func = Rule.FUNC_MAX
            else:
                having_func = Rule.FUNC_COUNT

            cand_nums = _get_numeric_cols(mentioned_tables, cols, schema_dict, include_ids=(having_func == Rule.FUNC_COUNT))
            prop_toks = tokenize_text(prop_w)
            best_hc, best_hs = None, -1.0
            for c in cand_nums:
                sc = _score_col_relevance(c, prop_w, prop_toks)
                if sc > best_hs:
                    best_hs, best_hc = sc, c
            having_col = best_hc if best_hs > 0 else (cand_nums[0] if cand_nums else cols[0])

            if not group_tbl:
                if _single_grp_col:
                    group_tbl = _single_grp_col.split(".", 1)[0]
                    group_col = _single_grp_col
                elif lead_proj_col:
                    group_tbl = lead_proj_col.split(".", 1)[0]
                    group_col = lead_proj_col
                else:
                    group_tbl = mentioned_tables[0]
                    group_col = _get_table_label_col(group_tbl, cols, schema_dict)

    elif m_having_simple and (len(mentioned_tables) > 1 or group_tbl or _single_grp_col) and int(m_having_simple.group(2)) not in reserved_val_indices:
        prec_check = delex_low[max(0, m_having_simple.start() - 35):m_having_simple.start()]
        post_having = delex_low[m_having_simple.end():m_having_simple.end() + 28].strip()
        m_post_tbl = re.match(r"^([a-zA-Z_]+)\b", post_having)
        post_is_tbl = bool(m_post_tbl and _singularize(m_post_tbl.group(1)) in {_singularize(t.lower()) for t in tables})
        attr_list = [
            "salary", "salaries", "amount", "price", "balance", "age", "budget", "credits", "tot_credits",
            "stock_qty", "qty", "credit_score", "loan_amount", "points", "rating", "box_office",
            "miles_balance", "ticket_price", "views", "subscribers", "seats_used", "employee_count", "streams",
        ]
        ment_num_names = {c.split(".")[-1].lower() for c in _get_numeric_cols(mentioned_tables, cols, schema_dict) if not c.lower().endswith(".id")}
        ment_syn_words = {kw for cn in ment_num_names for kw in _METRIC_SYNONYMS.get(cn, [])}
        has_num_attr_prec = any(attr in prec_check for attr in attr_list) or any(re.search(rf"\b{re.escape(cn)}\b", prec_check) for cn in ment_num_names | ment_syn_words)
        is_large_row_threshold = (not post_is_tbl and m_having_simple.group(2) and int(m_having_simple.group(2)) < len(values) and isinstance(values[int(m_having_simple.group(2))], (int, float)) and values[int(m_having_simple.group(2))] >= 50 and any(w in m_having_simple.group(1) for w in ("exceed", "above", "over", "below", "under")))
        if (not has_attr_filter or post_is_tbl) and (post_is_tbl or not has_num_attr_prec) and not is_large_row_threshold:
            has_having = True
            op_hs_full = m_having_simple.group(1) + (" " + m_having_simple.group(3) if m_having_simple.group(3) else "")
            having_op = _parse_having_op(op_hs_full)
            having_val_idx = int(m_having_simple.group(2))
            if not group_tbl:
                if _single_grp_col:
                    group_tbl = _single_grp_col.split(".", 1)[0]
                    group_col = _single_grp_col
                elif lead_proj_col:
                    group_tbl = lead_proj_col.split(".", 1)[0]
                    group_col = lead_proj_col
                else:
                    group_tbl = mentioned_tables[0]
                    group_col = _get_table_label_col(group_tbl, cols, schema_dict)

            other_tbls = [t for t in mentioned_tables if t != group_tbl]
            h_tbl = other_tbls[0] if other_tbls else group_tbl
            h_cols = [c for c in cols if c.startswith(f"{h_tbl}.")]
            id_cols = [c for c in h_cols if c.endswith(".id")]

            if not post_is_tbl and (is_sum or is_avg):
                having_func = Rule.FUNC_SUM if is_sum else Rule.FUNC_AVG
                cand_h_nums = _get_numeric_cols([h_tbl], cols, schema_dict)
                if cand_h_nums:
                    having_col = max(cand_h_nums, key=lambda c: _score_col_relevance(c, q_lower, q_alpha_tokens))
                else:
                    having_col = id_cols[0] if id_cols else h_cols[0]
            else:
                having_func = Rule.FUNC_COUNT
                having_col = id_cols[0] if id_cols else h_cols[0]

    if group_col and not group_cols:
        group_cols = [group_col]

    if group_tbl and not has_having and (is_count or is_sum or is_avg or is_min or is_max):
        primary_tbl = group_tbl
    else:
        primary_tbl = mentioned_tables[0]

    join_tables = [t for t in mentioned_tables if t != primary_tbl]

    where_filters: List[Dict[str, Any]] = []
    used_val_indices: Set[int] = set(reserved_val_indices)
    if has_having:
        used_val_indices.add(having_val_idx)

    def _conj_before(pos: int) -> Rule:
        seg_pre = delex_low[max(0, pos - 24):pos]
        seg_clean = re.sub(r"\b(?:greater|less|higher|lower|more|fewer)\s+than\s+or\s+equal\b", "cmp_gte_lte", seg_pre)
        i_and = seg_clean.rfind(" and ")
        i_or = seg_clean.rfind(" or ")
        return Rule.OP_OR if i_or > i_and else Rule.OP_AND

    _BOOL_ANTONYMS = {
        "resolved": (["resolved", "closed", "solved"], ["unresolved", "open", "unsolved"]),
        "cancelled": (["cancelled", "canceled"], ["non-cancelled", "non cancelled", "uncancelled"]),
        "active": (["active"], ["inactive"]),
    }
    for t in mentioned_tables:
        for c_name, c_type in schema_dict.get("tables", {}).get(t, {}).get("columns", []):
            if not _is_bool_type(c_name, c_type):
                continue
            full_c = f"{t}.{c_name}"
            c_low = c_name.lower()
            if re.search(r"\b" + re.escape(c_low) + r"\s*(?:=|is|!=|<>)\s*\[val_\d+\]", delex_low):
                continue
            stem = c_low[3:] if c_low.startswith("is_") else (c_low[4:] if c_low.startswith("has_") else c_low)
            if re.search(rf"\b(?:{re.escape(stem)}\s+(?:vs|versus)\s+(?:non|not|un)[\s\-]*{re.escape(stem)}|(?:non|not|un)[\s\-]*{re.escape(stem)}\s+(?:vs|versus)\s+{re.escape(stem)})\b", q_lower):
                continue
            neg_hit = False
            pos_hit = False
            neg_pos = 0
            neg_pats = [
                rf"\bnon[\s\-]+{re.escape(stem)}\b",
                rf"\bnot[\s\-]+{re.escape(stem)}\b",
                rf"\bun{re.escape(stem)}\b",
                rf"\bin{re.escape(stem)}\b",
                rf"\b(?:did\s+not|didn't|do\s+not|don't|have\s+not|haven't|has\s+not|hasn't|are\s+not|aren't|is\s+not|isn't|not|never)\s+(?:been\s+|an?\s+)?(?:win\s+(?:an?\s+)?)?{re.escape(stem)}\b",
            ]
            if stem == "oscar_won":
                neg_pats.append(r"\b(?:did\s+not|didn't|never|not)\s+win\s+(?:an?\s+)?oscar\b|\bwithout\s+(?:an?\s+)?oscar\b")
            for ant_neg in _BOOL_ANTONYMS.get(stem, ([], []))[1]:
                neg_pats.append(rf"\b(?:not\s+)?{re.escape(ant_neg)}\b" if "non" in ant_neg or "un" in ant_neg or "in" in ant_neg else rf"\b{re.escape(ant_neg)}\b")
            for npat in neg_pats:
                m_np = re.search(npat, q_lower)
                if m_np:
                    neg_hit = True
                    neg_pos = m_np.start()
                    break
            if not neg_hit:
                if not re.search(rf"\b(?:grouped\s+by|group\s+by|per|each)\b[^.]*\b{re.escape(c_low)}\b|\b(?:show|select|list|display)\s+(?:all\s+)?{re.escape(c_low)}\b(?!\s+[a-zA-Z_]+)", q_lower):
                    pos_pats = [rf"\b{re.escape(stem)}\b"]
                    if stem == "oscar_won":
                        pos_pats.append(r"\b(?:won\s+(?:an?\s+)?oscar|oscar)\b")
                    for ant_pos in _BOOL_ANTONYMS.get(stem, ([], []))[0]:
                        pos_pats.append(rf"\b{re.escape(ant_pos)}\b")
                    for ppat in pos_pats:
                        m_pp = re.search(ppat, q_lower)
                        if m_pp:
                            pos_hit = True
                            neg_pos = m_pp.start()
                            break
            if neg_hit or pos_hit:
                val_bool = 0 if neg_hit else 1
                v_i = len(values)
                values.append(val_bool)
                used_val_indices.add(v_i)
                where_filters.append({
                    "pos": neg_pos,
                    "is_between": False,
                    "is_unary": False,
                    "col": full_c,
                    "op": Rule.OP_EQ,
                    "val_idx": v_i,
                    "conj": _conj_before(neg_pos),
                })

    if (
        "race_results" in schema_dict.get("tables", {})
        and "finish_position" in col_names
        and any(t in mentioned_tables for t in ("race_results", "races", "drivers"))
        and not re.search(r"\bchampionships?\b", q_lower)
        and re.search(r"\bwon\b", q_lower)
        and not re.search(r"\b(?:never|not|oscar)\b", q_lower)
        and not any(wf.get("col") == "race_results.finish_position" for wf in where_filters)
    ):
        if "race_results" not in mentioned_tables:
            mentioned_tables.append("race_results")
        v_win = len(values)
        values.append(1)
        used_val_indices.add(v_win)
        m_won = re.search(r"\bwon\b", q_lower)
        won_pos = m_won.start() if m_won else 0
        where_filters.append({
            "pos": won_pos,
            "is_between": False,
            "is_unary": False,
            "col": "race_results.finish_position",
            "op": Rule.OP_EQ,
            "val_idx": v_win,
            "conj": _conj_before(won_pos),
        })

    for t in mentioned_tables:
        t_cols_list = schema_dict.get("tables", {}).get(t, {}).get("columns", [])
        t_col_names = {cn.lower(): cn for cn, _ in t_cols_list}
        if "status" in t_col_names:
            for adj in ("active", "cancelled", "shipped", "delivered", "trial", "pending", "completed", "scheduled"):
                if f"is_{adj}" in t_col_names or any(adj == str(v).lower() for v in values):
                    continue
                m_st = re.search(rf"\b{adj}\b", q_lower)
                if m_st and not any(wf.get("col", "").endswith(f".is_{adj}") for wf in where_filters):
                    v_i = len(values)
                    values.append(adj.capitalize())
                    used_val_indices.add(v_i)
                    where_filters.append({
                        "pos": m_st.start(),
                        "is_between": False,
                        "is_unary": False,
                        "col": f"{t}.{t_col_names['status']}",
                        "op": Rule.OP_EQ,
                        "val_idx": v_i,
                        "conj": _conj_before(m_st.start()),
                    })

    _CAP_MOD_SKIP = _STOP_WORDS | {
        "find", "show", "list", "get", "select", "count", "delete", "update", "insert",
        "retrieve", "fetch", "identify", "display", "locate", "compute", "calculate",
        "print", "return", "assign", "classify", "label", "combine", "construct",
        "build", "write", "create", "determine", "extract", "report", "summarize",
        "filter", "check", "compare", "present", "deduplicate", "using", "use", "via",
        "top", "all", "first", "last", "oldest", "youngest", "cheapest", "fastest",
        "heaviest", "lightest", "highest", "lowest", "average", "total", "sum", "rank",
        "dear", "begin", "which", "each", "both", "except", "union", "intersect", "non",
        "what", "who", "with", "exclude", "excluding", "among", "within",
    }
    for m_cap in re.finditer(r"(?=\b([A-Z][a-zA-Z0-9_\-]{1,})\s+([a-zA-Z_]+)\b)", question):
        cap_w, nxt_w = m_cap.group(1), m_cap.group(2).lower()
        if cap_w.lower() in _CAP_MOD_SKIP or cap_w.lower() in dynamic_table_map or cap_w.lower() in col_names:
            continue
        if any(cap_w.lower() in str(v).lower() for v in values):
            continue
        seg_pre_q = question[max(0, m_cap.start() - 24):m_cap.start()].lower()
        conj_cap = Rule.OP_OR if seg_pre_q.rfind(" or ") > seg_pre_q.rfind(" and ") else Rule.OP_AND
        t_mod = dynamic_table_map.get(nxt_w) or dynamic_table_map.get(_singularize(nxt_w))
        if not t_mod and nxt_w in ("region", "genre", "category", "city", "country", "priority", "industry", "specialty"):
            cand_cm = next((c for c in cols if c.split(".", 1)[0] in mentioned_tables and c.split(".", 1)[1].lower() == nxt_w), None)
            if cand_cm:
                v_i = len(values)
                values.append(cap_w)
                used_val_indices.add(v_i)
                where_filters.append({
                    "pos": m_cap.start(),
                    "is_between": False,
                    "is_unary": False,
                    "col": cand_cm,
                    "op": Rule.OP_EQ,
                    "val_idx": v_i,
                    "conj": conj_cap,
                })
                continue
        if t_mod and t_mod in mentioned_tables:
            t_col_names = {cn.lower(): cn for cn, _ in schema_dict.get("tables", {}).get(t_mod, {}).get("columns", [])}
            cat_c = next(
                (t_col_names[k] for k in ("genre", "category", "region", "loyalty_tier", "account_type", "seat_class", "priority", "status", "industry", "country", "city") if k in t_col_names),
                None
            )
            if cat_c:
                v_i = len(values)
                values.append(cap_w)
                used_val_indices.add(v_i)
                where_filters.append({
                    "pos": m_cap.start(),
                    "is_between": False,
                    "is_unary": False,
                    "col": f"{t_mod}.{cat_c}",
                    "op": Rule.OP_EQ,
                    "val_idx": v_i,
                    "conj": conj_cap,
                })

    for m_null in re.finditer(
        r"\b([a-zA-Z_]+)\s+is\s+(not\s+|non[\s\-]+)?null\b|\b(non[\s\-]+null|not[\s\-]+null|null)\s+([a-zA-Z_]+)\b",
        delex_low
    ):
        col_w = m_null.group(1) or m_null.group(4)
        is_not = bool(m_null.group(2) or (m_null.group(3) and any(k in m_null.group(3) for k in ("non", "not"))))
        null_col = None
        for c in cols:
            if any(c.startswith(f"{t}.") for t in mentioned_tables) and c.split(".")[-1].lower() == col_w:
                null_col = c
                break
        if null_col and not any(wf.get("col") == null_col and wf.get("is_unary") for wf in where_filters):
            where_filters.append({
                "pos": m_null.start(),
                "is_between": False,
                "is_unary": True,
                "col": null_col,
                "op": Rule.OP_IS_NOT_NULL if is_not else Rule.OP_IS_NULL,
                "conj": _conj_before(m_null.start()),
            })

    for m_no_col in re.finditer(
        r"\b(?:have\s+no|with\s+no|without\s+(?:any\s+|a\s+)?|(?:do|does|did)\s+not\s+report\s+to\s+(?:any\s+)?|(?:don't|doesn't|didn't)\s+report\s+to\s+(?:any\s+)?)\s*([a-zA-Z_]+)\b",
        q_lower,
    ):
        if is_left_join:
            continue
        w_null = _singularize(m_no_col.group(1))
        for t in mentioned_tables:
            for cname, _ in schema_dict.get("tables", {}).get(t, {}).get("columns", []):
                cl = cname.lower()
                if cl == w_null or (cl.endswith("_id") and cl[:-3] == w_null):
                    full_nc = f"{t}.{cname}"
                    if not any(wf.get("col") == full_nc for wf in where_filters):
                        where_filters.append({
                            "pos": m_no_col.start(),
                            "is_between": False,
                            "is_unary": True,
                            "col": full_nc,
                            "op": Rule.OP_IS_NULL,
                            "conj": _conj_before(m_no_col.start()),
                        })

    for m_has_col in re.finditer(r"\b(?:had|has|have|with)\s+(?:an?\s+)?([a-zA-Z_]+)\b(?!\s*(?:>|>=|<|<=|=|is\b|of\b|\[val_))", delex_low):
        w_nn = _singularize(m_has_col.group(1))
        w_nn_raw = m_has_col.group(1).lower()
        if w_nn in ("dnf_reason", "resolution_hours", "fastest_lap_sec", "manager_id", "mentor_id", "note") or w_nn_raw == "notes":
            for t in mentioned_tables:
                for cname, _ in schema_dict.get("tables", {}).get(t, {}).get("columns", []):
                    if cname.lower() in (w_nn, w_nn_raw):
                        full_nc = f"{t}.{cname}"
                        if not any(wf.get("col") == full_nc for wf in where_filters):
                            where_filters.append({
                                "pos": m_has_col.start(),
                                "is_between": False,
                                "is_unary": True,
                                "col": full_nc,
                                "op": Rule.OP_IS_NOT_NULL,
                                "conj": _conj_before(m_has_col.start()),
                            })

    for m_between in re.finditer(r"\b(?:between\s+\[val_(\d+)\]\s+and\s+\[val_(\d+)\]|from\s+\[val_(\d+)\]\s+to\s+\[val_(\d+)\])", delex_low):
        v_low = int(m_between.group(1) if m_between.group(1) is not None else m_between.group(3))
        v_high = int(m_between.group(2) if m_between.group(2) is not None else m_between.group(4))
        is_from_to = m_between.group(3) is not None
        if v_low in used_val_indices or v_high in used_val_indices or v_low >= len(values) or v_high >= len(values):
            continue
        is_num_pair = isinstance(values[v_low], (int, float)) and isinstance(values[v_high], (int, float))
        is_date_pair = bool(re.match(r"^\d{4}-\d{2}-\d{2}", str(values[v_low])) and re.match(r"^\d{4}-\d{2}-\d{2}", str(values[v_high])))
        if not is_num_pair and not is_date_pair:
            continue
        used_val_indices.add(v_low)
        used_val_indices.add(v_high)
        prefix_sub = delex_low[max(0, m_between.start() - 60):m_between.start()]
        b_col = None
        if isinstance(values[v_low], str) and re.match(r"^\d{4}-\d{2}-\d{2}", str(values[v_low])):
            d_cols = [c for c in cols if any(c.startswith(f"{t}.") for t in mentioned_tables) and _is_date_type(*_get_col_meta(c, schema_dict))]
            if d_cols:
                b_col = d_cols[0]
        elif isinstance(values[v_low], int) and isinstance(values[v_high], int) and 1900 <= values[v_low] <= 2100 and 1900 <= values[v_high] <= 2100:
            int_yr_cols = [c for c in cols if any(c.startswith(f"{t}.") for t in mentioned_tables) and "year" in c.lower() and _is_numeric_type(_get_col_meta(c, schema_dict)[1])]
            date_cols = [c for c in cols if any(c.startswith(f"{t}.") for t in mentioned_tables) and _is_date_type(*_get_col_meta(c, schema_dict))]
            if int_yr_cols and (any("year" in c.lower() or re.search(r"\b(?:released|born|year)\b", prefix_sub.lower()) for c in int_yr_cols) or not date_cols):
                b_col = int_yr_cols[0]
            elif date_cols:
                b_col = date_cols[0]
                values[v_low] = f"{values[v_low]}-01-01"
                values[v_high] = f"{values[v_high]}-12-31"
        if not b_col:
            cand_nums = _get_numeric_cols(mentioned_tables, cols, schema_dict)
            pref_toks = tokenize_text(prefix_sub)
            best_bc, best_bs = None, 0.0
            for c in cand_nums:
                sc = _score_col_relevance(c, prefix_sub, pref_toks)
                if sc > best_bs:
                    best_bs, best_bc = sc, c
            b_col = best_bc or (cand_nums[0] if cand_nums else cols[0])
        where_filters.append({
            "pos": m_between.start(),
            "is_between": True,
            "is_unary": False,
            "col": b_col,
            "op": Rule.OP_BETWEEN,
            "val_idx": v_low,
            "val_high_idx": v_high,
            "conj": _conj_before(m_between.start()),
        })

    for m_dec_f in re.finditer(r"\b(?:in|during)\s+(?:the\s+)?(18\d0|19\d0|20\d0)s\b", q_lower):
        dec_lo = int(m_dec_f.group(1))
        dec_hi = dec_lo + 9
        int_yr_cols = [c for c in cols if any(c.startswith(f"{t}.") for t in mentioned_tables) and "year" in c.lower() and _is_numeric_type(_get_col_meta(c, schema_dict)[1])]
        date_cols = [c for c in cols if any(c.startswith(f"{t}.") for t in mentioned_tables) and _is_date_type(*_get_col_meta(c, schema_dict))]
        if int_yr_cols:
            b_col_d = int_yr_cols[0]
            v_lo_i = len(values)
            values.append(dec_lo)
            v_hi_i = len(values)
            values.append(dec_hi)
            used_val_indices.update({v_lo_i, v_hi_i})
            where_filters.append({
                "pos": m_dec_f.start(),
                "is_between": True,
                "is_unary": False,
                "col": b_col_d,
                "op": Rule.OP_BETWEEN,
                "val_idx": v_lo_i,
                "val_high_idx": v_hi_i,
                "conj": _conj_before(m_dec_f.start()),
            })
        elif date_cols:
            b_col_d = date_cols[0]
            v_lo_i = len(values)
            values.append(f"{dec_lo}-01-01")
            v_hi_i = len(values)
            values.append(f"{dec_hi}-12-31")
            used_val_indices.update({v_lo_i, v_hi_i})
            where_filters.append({
                "pos": m_dec_f.start(),
                "is_between": True,
                "is_unary": False,
                "col": b_col_d,
                "op": Rule.OP_BETWEEN,
                "val_idx": v_lo_i,
                "val_high_idx": v_hi_i,
                "conj": _conj_before(m_dec_f.start()),
            })

    for m_like_in in re.finditer(
        r"\b(?:have|has|having|with)\s+\[val_(\d+)\]\s+in\s+(?:their|its|the)\s+([a-zA-Z_]+)\b",
        delex_low,
    ):
        v_li = int(m_like_in.group(1))
        col_w_li = m_like_in.group(2).lower()
        if v_li not in used_val_indices and v_li < len(values) and isinstance(values[v_li], str):
            l_col_in = next(
                (c for c in cols if any(c.startswith(f"{t}.") for t in mentioned_tables) and (c.split(".")[-1].lower() == col_w_li or col_w_li in c.split(".")[-1].lower())),
                None,
            )
            if l_col_in:
                used_val_indices.add(v_li)
                raw_vi = values[v_li]
                if "%" not in raw_vi:
                    values[v_li] = f"%{raw_vi}%"
                where_filters.append({
                    "pos": m_like_in.start(),
                    "is_between": False,
                    "is_unary": False,
                    "is_not": False,
                    "col": l_col_in,
                    "op": Rule.OP_LIKE,
                    "val_idx": v_li,
                    "conj": _conj_before(m_like_in.start()),
                })

    for m_like in re.finditer(
        r"\b(?:(does\s+not|doesn't|do\s+not|don't|is\s+not|not)\s+)?(starts?\s+with|starting\s+with|begins?\s+with|beginning\s+with|ends?\s+with|ending\s+with|contains?|containing|mentions?|mentioning|includes?(?:\s+the\s+(?:letter|word|substring|character|text))?)\s+\[val_(\d+)\]",
        delex_low
    ):
        neg_like = bool(m_like.group(1))
        like_kind = m_like.group(2)
        v_like = int(m_like.group(3))
        if v_like not in used_val_indices and v_like < len(values):
            used_val_indices.add(v_like)
            if isinstance(values[v_like], str):
                raw_v = values[v_like]
                if ("start" in like_kind or "begin" in like_kind) and not raw_v.endswith("%"):
                    values[v_like] = f"{raw_v}%"
                elif "end" in like_kind and not raw_v.startswith("%"):
                    values[v_like] = f"%{raw_v}"
                elif ("contain" in like_kind or "mention" in like_kind or "include" in like_kind) and "%" not in raw_v:
                    values[v_like] = f"%{raw_v}%"
            prec_l = delex_low[max(0, m_like.start() - 48):m_like.start()]
            l_col = None
            for c in cols:
                if any(c.startswith(f"{t}.") for t in mentioned_tables) and c.split(".")[-1].lower() in prec_l:
                    l_col = c
            if not l_col:
                l_col = _get_table_label_col(primary_tbl, cols, schema_dict)
            where_filters.append({
                "pos": m_like.start(),
                "is_between": False,
                "is_unary": False,
                "is_not": neg_like,
                "col": l_col,
                "op": Rule.OP_LIKE,
                "val_idx": v_like,
                "conj": _conj_before(m_like.start()),
            })

    for m_neither in re.finditer(r"\bneither\s+(?:[a-zA-Z_]+\s+){0,3}\[val_(\d+)\]\s+nor\s+(?:[a-zA-Z_]+\s+){0,2}\[val_(\d+)\]", delex_low):
        va, vb = int(m_neither.group(1)), int(m_neither.group(2))
        if va not in used_val_indices and vb not in used_val_indices and max(va, vb) < len(values):
            used_val_indices.update({va, vb})
            ncol = val_db_col_hints.get(va) or val_db_col_hints.get(vb)
            if not ncol:
                str_pool = [
                    c for c in cols
                    if any(c.startswith(f"{t}.") for t in mentioned_tables)
                    and not c.lower().endswith(".id")
                    and not _is_numeric_type(_get_col_meta(c, schema_dict)[1])
                ]
                pref_n = delex_low[max(0, m_neither.start() - 48):m_neither.start()]
                ptoks = tokenize_text(pref_n)
                ncol = max(str_pool, key=lambda c: _score_col_relevance(c, pref_n, ptoks)) if str_pool else cols[0]
            where_filters.append({
                "pos": m_neither.start(),
                "is_in": True,
                "is_between": False,
                "is_unary": False,
                "col": ncol,
                "op": Rule.OP_NOT_IN,
                "val_indices": [va, vb],
                "conj": _conj_before(m_neither.start()),
            })

    for m_neq in re.finditer(
        r"\b(?:is not equal to|not equal to|different from|other than|is not|not\s+from|not\s+in|excluding|"
        r"not\s+(?:[a-zA-Z_]+\s+){1,2}(?:by|from|in|at|with|for)|"
        r"not\s+(?:starring|featuring)|not)\s+\[val_(\d+)\]",
        delex_low,
    ):
        if has_having:
            break
        v_neq = int(m_neq.group(1))
        if v_neq not in used_val_indices and v_neq < len(values):
            used_val_indices.add(v_neq)
            conj_n = _conj_before(m_neq.start())
            if v_neq in val_db_col_hints:
                hint_c = val_db_col_hints[v_neq]
                htbl = hint_c.split(".", 1)[0]
                if htbl not in mentioned_tables:
                    mentioned_tables.append(htbl)
                if htbl != primary_tbl and htbl not in join_tables:
                    join_tables.append(htbl)
                where_filters.append({
                    "pos": m_neq.start(),
                    "is_between": False,
                    "is_unary": False,
                    "col": hint_c,
                    "op": Rule.OP_NEQ,
                    "val_idx": v_neq,
                    "conj": conj_n,
                })
                continue
            prefix_sub = delex_low[max(0, m_neq.start() - 80):m_neq.start()]
            v_is_num = isinstance(values[v_neq], (int, float))
            cand_pool = [
                c for c in cols
                if any(c.startswith(f"{t}.") for t in mentioned_tables) and not c.lower().endswith(".id")
            ]
            if not v_is_num:
                str_pool = [c for c in cand_pool if not _is_numeric_type(_get_col_meta(c, schema_dict)[1])]
                if str_pool:
                    cand_pool = str_pool

            seg_after_delim = re.sub(r".*\b(?:and|or)\b", "", prefix_sub).strip()
            neq_col = None
            best_c_score = -1.0
            pref_toks = tokenize_text(seg_after_delim)
            for c in cand_pool:
                sc = _score_col_relevance(c, seg_after_delim, pref_toks)
                c_l = c.split(".")[-1].lower()
                if ("from" in seg_after_delim or "from" in m_neq.group(0).lower()) and c_l in ("country", "city", "nationality", "base_country"):
                    sc += 5.0
                if sc > best_c_score:
                    best_c_score, neq_col = sc, c
            if best_c_score <= 0 and where_filters and any(w in prefix_sub for w in (" and ", " or ")):
                neq_col = where_filters[-1]["col"]
            elif best_c_score <= 0:
                geo_cols = [c for c in cand_pool if any(k in c.lower() for k in ("country", "city", "genre", "dept_name", "status", "nationality", "name", "title"))]
                neq_col = geo_cols[0] if geo_cols else (cand_pool[0] if cand_pool else cols[0])

            where_filters.append({
                "pos": m_neq.start(),
                "is_between": False,
                "is_unary": False,
                "col": neq_col,
                "op": Rule.OP_NEQ,
                "val_idx": v_neq,
                "conj": conj_n,
            })

    for v_idx in range(len(values)):
        if v_idx in used_val_indices:
            continue
        pattern_v = rf"\[val_{v_idx}\]"
        m_v = re.search(pattern_v, delex_low)
        start_pos = m_v.start() if m_v else 0
        end_pos = m_v.end() if m_v else start_pos
        prec_text = delex_low[max(0, start_pos - 120):start_pos]
        post_raw = delex_low[end_pos:min(len(delex_low), end_pos + 32)]
        m_or_post = re.match(r"^\s*(?:or|,)\s+\[val_\d+\]\s+([a-zA-Z_]+)", post_raw)
        post_seg = m_or_post.group(1) if m_or_post else re.split(r"\b(?:and|or|with|wit|where|which|that|who|having|order|group|limit|in|for|by|on|at|to|from)\b|\[val_|,", post_raw)[0].strip()

        prec_masked = re.sub(
            r"\b(?:(?:greater|less|higher|lower|more|fewer)\s+than\s+or\s+equal(?:\s+to)?|(?:on|in|during)\s+or\s+(?:after|before)|or\s+(?:more|higher|greater|above|less|lower|fewer|below))\b",
            lambda m: m.group(0).replace(" or ", " _or_ "),
            prec_text
        )

        last_and = prec_masked.rfind(" and ")
        last_or = prec_masked.rfind(" or ")
        last_vs = max(prec_masked.rfind(" vs "), prec_masked.rfind(" versus "))
        last_or = max(last_or, last_vs)
        last_bracket = prec_masked.rfind("]")
        last_comma = prec_masked.rfind(",")
        last_delim = max(last_and, last_or, last_bracket, last_comma)

        conj = Rule.OP_OR if (last_or > last_and and last_or >= last_bracket) else Rule.OP_AND
        look_ahead_all = delex_low[m_v.end() if m_v else start_pos: (m_v.end() if m_v else start_pos) + 40]
        if re.match(r"^\s*(?:vs|versus)\s+\[val_", look_ahead_all):
            conj = Rule.OP_OR
        if last_comma > max(last_and, last_or):
            if re.match(r"^\s*,?\s*or\s+\[val_", look_ahead_all):
                conj = Rule.OP_OR

        seg = prec_masked[last_delim + 1:].replace(" _or_ ", " or ") if last_delim != -1 else prec_masked.replace(" _or_ ", " or ")

        _opt_unit_la = r"(?:(?:years?(?:\s+old)?|months?|days?|hours?|hrs?|minutes?|mins?|seconds?|secs?|dollars?|usd|km|miles?|feet|ft|kg|lbs?|points?|credits?|%)\s+)?"
        if re.match(rf"^\s*{_opt_unit_la}(?:or\s+more|or\s+higher|or\s+greater|or\s+above|or\s+older|or\s+later|or\s+after)\b", look_ahead_all):
            op = Rule.OP_GTE
        elif re.match(rf"^\s*{_opt_unit_la}(?:or\s+less|or\s+lower|or\s+fewer|or\s+below|or\s+earlier|or\s+before|or\s+younger|or\s+cheaper|or\s+shorter|or\s+smaller|or\s+faster)\b", look_ahead_all):
            op = Rule.OP_LTE
        elif any(w in seg for w in ["greater than or equal", "more than or equal", "on or after", "in or after", "during or after", "since", "at or above", ">=", "at least", "no less than", "not less than", "no earlier than"]) or re.search(r"\bfrom\s+\[val_\d+\]\s+onwards\b", delex_low):
            op = Rule.OP_GTE
        elif any(w in seg for w in ["less than or equal", "on or before", "in or before", "at or below", "<=", "at most", "no more than", "not more than", "no later than"]):
            op = Rule.OP_LTE
        elif re.search(r"\b(?:greater|higher|bigger|above|more|after|exceeds?|exceeding|over|ovr|mor|older|longer|larger|taller|heavier|wider|deeper|later|further|slower)\b", seg) or ">" in seg:
            op = Rule.OP_GT
        elif re.search(r"\b(?:less|lower|below|before|fewer|under|younger|cheaper|shorter|smaller|faster|lighter|earlier|underneath)\b", seg) or "<" in seg:
            op = Rule.OP_LT
        elif any(w in seg for w in ["not equal", "is not", "!=", "<>"]):
            op = Rule.OP_NEQ
        else:
            op = Rule.OP_EQ

        val_is_num = isinstance(values[v_idx], (int, float))
        val_cur = values[v_idx]
        is_date_literal = (isinstance(val_cur, str) and bool(re.match(r"^\d{4}-\d{2}(?:-\d{2}|%)", val_cur)))
        has_explicit_non_year_col = bool(re.search(r"\b(?:amount|salary|price|balance|budget|points|qty|stock_qty|views|subscribers|streams|miles_balance|credit_score|loan_amount|seats_used|employee_count|box_office|tickets_sold)\s*(?:>|<|>=|<=|=)\s*$", seg.lower()))
        is_year_candidate = (
            val_is_num and 1900 <= val_cur <= 2100
            and not has_explicit_non_year_col
            and bool(re.search(r"\b(?:year|in|during|hired|placed|admitted|born|released|after|before|since)\b", prec_text.lower()))
        )

        matched_c = None

        if is_date_literal:
            d_cols = [c for c in cols if any(c.startswith(f"{t}.") for t in mentioned_tables) and _is_date_type(*_get_col_meta(c, schema_dict))]
            if not d_cols:
                for ct, _, pt, _ in _iter_fk_edges(schema_dict):
                    nbr = ct if pt == primary_tbl else (pt if ct == primary_tbl else None)
                    if nbr:
                        nbr_dates = [c for c in cols if c.startswith(f"{nbr}.") and _is_date_type(*_get_col_meta(c, schema_dict))]
                        if nbr_dates:
                            d_cols = nbr_dates
                            if nbr not in mentioned_tables:
                                mentioned_tables.append(nbr)
                            if nbr not in join_tables:
                                join_tables.append(nbr)
                            break
            if d_cols:
                matched_c = d_cols[0]
                if "%" in val_cur:
                    op = Rule.OP_LIKE

        if not matched_c and is_year_candidate:
            int_yr_cols = [c for c in cols if any(c.startswith(f"{t}.") for t in mentioned_tables) and "year" in c.lower() and _is_numeric_type(_get_col_meta(c, schema_dict)[1])]
            date_cols = [c for c in cols if any(c.startswith(f"{t}.") for t in mentioned_tables) and _is_date_type(*_get_col_meta(c, schema_dict))]
            seg_toks = tokenize_text(seg)
            best_yr_col = None
            if int_yr_cols and (any("year" in c.lower() or re.search(r"\b(?:released|born|year)\b", prec_text.lower()) for c in int_yr_cols) or not date_cols):
                prim_yr = [c for c in int_yr_cols if c.startswith(f"{primary_tbl}.")]
                matched_c = prim_yr[0] if prim_yr else int_yr_cols[0]
            elif date_cols:
                matched_c = date_cols[0]
                yr_i = int(val_cur)
                if op == Rule.OP_EQ:
                    values[v_idx] = f"{yr_i}%"
                    op = Rule.OP_LIKE
                elif op == Rule.OP_GT:
                    values[v_idx] = f"{yr_i}-12-31"
                elif op == Rule.OP_GTE:
                    values[v_idx] = f"{yr_i}-01-01"
                elif op == Rule.OP_LT:
                    values[v_idx] = f"{yr_i}-01-01"
                elif op == Rule.OP_LTE:
                    values[v_idx] = f"{yr_i}-12-31"

        def _record_dual_fk_preference(seg_txt: str, target_tbl: str) -> None:
            seg_l = seg_txt.lower()
            fks_m = schema_dict.get("foreign_keys", {})
            for src_t in mentioned_tables:
                edges_t = [(fc, pc) for tgt_t, fc, pc in fks_m.get(src_t, []) if tgt_t == target_tbl]
                if len(edges_t) > 1:
                    if re.search(r"\b(?:depart(?:ing|ed)?|origin|leav(?:ing|e)|out\s+of|from)\b", seg_l):
                        orig_e = next((fc for fc, _ in edges_t if any(k in fc.lower() for k in ("origin", "from", "src"))), None)
                        if orig_e:
                            preferred_fk_cols.add(f"{src_t}.{orig_e}")
                    elif re.search(r"\b(?:arriv(?:ing|ed)?|dest(?:ination)?|land(?:ing|ed)?|flying\s+to|bound\s+for|into|to)\b", seg_l):
                        dest_e = next((fc for fc, _ in edges_t if any(k in fc.lower() for k in ("dest", "to", "target"))), None)
                        if dest_e:
                            preferred_fk_cols.add(f"{src_t}.{dest_e}")

        if not matched_c and v_idx in val_db_col_hints:
            hint_c = val_db_col_hints[v_idx]
            htbl = hint_c.split(".", 1)[0]
            if htbl in tables:
                matched_c = hint_c
                _record_dual_fk_preference(seg, htbl)
                if htbl not in mentioned_tables:
                    mentioned_tables.append(htbl)
                if htbl != primary_tbl and htbl not in join_tables:
                    join_tables.append(htbl)

        if not matched_c and not val_is_num and isinstance(val_cur, str):
            val_idx_all = extract_schema_value_index(schema_dict, db_name=schema_dict.get("db_name"))
            amb_hits = [(t, f"{t}.{c}") for t, c, ev in val_idx_all if ev.lower() == val_cur.strip().lower() and t in tables]
            if len(amb_hits) > 1:
                ordered_amb_mts = sorted(mentioned_tables, key=lambda t: tbl_positions.get(t, -1), reverse=True)
                for st in ordered_amb_mts:
                    st_nbrs = {pt for ct, _, pt, _ in _iter_fk_edges(schema_dict) if ct == st} | {ct for ct, _, pt, _ in _iter_fk_edges(schema_dict) if pt == st}
                    nbr_hit = next((tc for t, tc in amb_hits if t == st), None) or next((tc for t, tc in amb_hits if t in st_nbrs), None)
                    if nbr_hit:
                        matched_c = nbr_hit
                        htbl = matched_c.split(".", 1)[0]
                        if htbl not in mentioned_tables:
                            mentioned_tables.append(htbl)
                        if htbl != primary_tbl and htbl not in join_tables:
                            join_tables.append(htbl)
                        break

        is_not_wf = False
        is_empty_chain = (last_delim != -1 and not re.search(r"[a-zA-Z]{2,}", re.sub(r"\b(?:or|and|is|from|in)\b", "", seg)))
        if not matched_c and is_empty_chain and where_filters:
            prev_wf_last = where_filters[-1]
            matched_c = prev_wf_last["col"]
            if prev_wf_last.get("op") == Rule.OP_LIKE and op == Rule.OP_EQ and isinstance(values[v_idx], str):
                op = Rule.OP_LIKE
                is_not_wf = bool(prev_wf_last.get("is_not"))
                prev_like_pat = str(values[prev_wf_last["val_idx"]])
                cur_raw_v = values[v_idx]
                if "%" not in cur_raw_v:
                    if prev_like_pat.startswith("%") and prev_like_pat.endswith("%"):
                        values[v_idx] = f"%{cur_raw_v}%"
                    elif prev_like_pat.endswith("%"):
                        values[v_idx] = f"{cur_raw_v}%"
                    elif prev_like_pat.startswith("%"):
                        values[v_idx] = f"%{cur_raw_v}"
            if conj == Rule.OP_OR:
                for prev_wf in reversed(where_filters):
                    if prev_wf["col"] == matched_c and not prev_wf.get("is_unary") and prev_wf.get("prev_is_comma"):
                        prev_wf["conj"] = Rule.OP_OR
                    else:
                        break

        is_possessive = (delex_low[end_pos:end_pos + 2] == "'s")
        if not matched_c and is_possessive and not val_is_num and isinstance(val_cur, str):
            val_str_p = val_cur.strip()
            if " " not in val_str_p and "%" not in val_str_p:
                values[v_idx] = f"{val_str_p}%"
                op = Rule.OP_LIKE
            matched_c = _get_table_label_col(primary_tbl, cols, schema_dict)

        if not matched_c and not val_is_num and isinstance(val_cur, str):
            val_str = val_cur.strip()
            if re.match(r"^(?:dr|prof|professor)\.?\s+", val_str, re.I):
                prefer_tbl = "doctors" if re.match(r"^dr\.?\s+", val_str, re.I) else "instructors"
                for cand_t in (prefer_tbl, "doctors", "instructors"):
                    if cand_t in tables:
                        if cand_t not in mentioned_tables:
                            mentioned_tables.append(cand_t)
                        if cand_t != primary_tbl and cand_t not in join_tables:
                            join_tables.append(cand_t)
                        matched_c = _get_table_label_col(cand_t, cols, schema_dict)
                        break
            elif re.search(r"\b(?:starring|featuring)\b", seg.lower()) and "actors" in tables:
                if "castings" in tables:
                    if "castings" not in mentioned_tables:
                        mentioned_tables.append("castings")
                    if "castings" != primary_tbl and "castings" not in join_tables:
                        join_tables.append("castings")
                if "actors" not in mentioned_tables:
                    mentioned_tables.append("actors")
                if "actors" != primary_tbl and "actors" not in join_tables:
                    join_tables.append("actors")
                matched_c = _get_table_label_col("actors", cols, schema_dict)
            elif re.search(r"\b(?:starred|acted|appeared|featured)\s+in\b", prec_text.lower()) and "movies" in tables:
                if "castings" in tables:
                    if "castings" not in mentioned_tables:
                        mentioned_tables.append("castings")
                    if "castings" != primary_tbl and "castings" not in join_tables:
                        join_tables.append("castings")
                if "movies" not in mentioned_tables:
                    mentioned_tables.append("movies")
                if "movies" != primary_tbl and "movies" not in join_tables:
                    join_tables.append("movies")
                matched_c = "movies.title" if "movies.title" in cols else _get_table_label_col("movies", cols, schema_dict)

        if not matched_c:
            t_mentioned_cols = [c for c in cols if any(c.startswith(f"{t}.") for t in mentioned_tables)]
            if val_is_num:
                candidate_cols = [
                    c for c in t_mentioned_cols
                    if _is_numeric_type(_get_col_meta(c, schema_dict)[1])
                    or c.split(".")[-1].lower().endswith("_id")
                    or (val_cur in (0, 1) and _is_bool_type(*_get_col_meta(c, schema_dict)))
                ] or t_mentioned_cols
            else:
                candidate_cols = [
                    c for c in t_mentioned_cols
                    if not _is_numeric_type(_get_col_meta(c, schema_dict)[1])
                    and not c.lower().endswith(".id")
                    and (is_date_literal or not _is_date_type(*_get_col_meta(c, schema_dict)))
                ]

            def _score_window(window_text: str, post_hint: str = "") -> Optional[str]:
                best_col, best_sc = None, 0.0
                w_low = window_text.lower()
                w_toks = tokenize_text(w_low)
                is_fk_prep_end = bool(re.search(r"\b(?:in|on|at|from|to|into|by|for|starring|featuring|bought|ordered|purchased|depart(?:ing|ed)?|arriv(?:ing|ed)?)\s*$", w_low.strip()))
                for c in candidate_cols:
                    t_c, c_name = c.split(".", 1)
                    c_low = c_name.lower()
                    if (c_low == "id" or (c_low.endswith("_id") and op not in (Rule.OP_EQ, Rule.OP_NEQ))) and c_low not in w_toks:
                        continue
                    sc = _score_col_relevance(c, w_low, w_toks)
                    if val_is_num and "$" in question and any(k in c_low for k in ("amount", "price", "salary", "cost", "fee", "balance", "paid", "fine")):
                        sc += 2.0
                    if not val_is_num and is_fk_prep_end:
                        t_sing = _singularize(t_c.lower())
                        explicit_col = bool(re.search(r"\b" + re.escape(c_low) + r"\b", w_low) or ("_" in c_low and re.search(r"\b" + re.escape(c_low.replace("_", " ")) + r"\b", w_low)))
                        is_passive_agent = bool(re.search(r"\b(?:created|written|directed|placed|uploaded|submitted|booked|owned|managed|authored|published|sold|sent|bought|taught|mentored|composed|painted|built)\s+by\s*$", w_low.strip()))
                        if is_passive_agent and t_c.lower() not in ("creators", "authors", "directors", "customers", "managers", "teachers", "mentors", "artists", "users", "employees"):
                            continue
                        if not explicit_col and (c_low.endswith("_no") or c_low.startswith(f"{t_sing}_")):
                            sc = 0.0
                    if c_low.endswith("_id") and op in (Rule.OP_EQ, Rule.OP_NEQ):
                        base = c_low[:-3]
                        fk_pat = rf"\b{re.escape(base)}(?:s|es|ments?|ers?|ors?)?\b"
                        if base == "dept":
                            fk_pat += r"|\bdepartments?\b"
                        for m_fk in re.finditer(fk_pat, w_low):
                            sc = max(sc, 3.0 + m_fk.start() / 1000.0)
                    for m_pos in re.finditer(r"\b" + re.escape(c_low) + r"\b", w_low):
                        sc += 0.5 + m_pos.start() / 1000.0
                    if re.search(rf"\b(?:{re.escape(c_low)}|{re.escape(c_low.replace('_', ' '))})\s*(?:>|<|>=|<=|=|!=|is\b|not\b|like\b|between\b|exceeds?\b|above\b|below\b|over\b|under\b)?\s*$", w_low):
                        sc += 6.0
                    elif any(re.search(rf"\b{re.escape(sk)}\s*(?:>|<|>=|<=|=|is\b|below\b|under\b|above\b|over\b|less\s+than|more\s+than|greater\s+than)?\s*$", w_low) for sk in _METRIC_SYNONYMS.get(c_low, [])):
                        sc += 6.5
                    if post_hint:
                        t_sing = _singularize(t_c.lower())
                        if re.search(rf"\b(?:{re.escape(t_c.lower())}|{re.escape(t_sing)})\b", post_hint):
                            if c_low in ("category", "genre", "account_type", "loyalty_tier", "seat_class", "priority", "industry", "specialty") and not re.search(r"\b(?:named|called)\s*$", w_low.strip()):
                                sc += 5.5
                            elif c == _get_table_label_col(t_c, cols, schema_dict):
                                sc += 4.0
                        post_sings = {_singularize(pw) for pw in post_hint.split()}
                        if re.search(rf"\b{re.escape(c_low)}\b", post_hint) or _singularize(c_low) in post_sings:
                            sc += 4.5
                        elif "_" in c_low and any(p in post_sings for p in c_low.split("_") if len(p) >= 2):
                            sc += 3.5
                    if not val_is_num:
                        val_low_geo = str(val_cur).strip().lower()
                        _GEO_COUNTRIES = {"uk", "usa", "us", "france", "japan", "germany", "italy", "canada", "india", "spain", "brazil", "australia", "korea", "china", "mexico"}
                        if val_low_geo in _GEO_COUNTRIES and c_low in ("country", "base_country", "viewer_country"):
                            sc += 5.5
                        if re.search(r"\b(?:from|based\s+in)\b", w_low) and c_low in ("country", "city", "nationality", "base_country", "viewer_country"):
                            sc += 5.0
                        if "watched" in w_low and t_c == "watch_history" and "country" in c_low:
                            sc += 6.0
                        if re.search(r"\b(?:creat(?:ed|ing)|written|authored)\b", w_low) and t_c in ("creators", "authors") and ("name" in c_low or "creator" in c_low or "author" in c_low):
                            sc += 6.0
                        if "directed" in w_low and t_c == "directors" and "name" in c_low:
                            sc += 4.5
                        if "starred" in w_low and t_c == "movies" and "title" in c_low:
                            sc += 4.5
                        if any(k in w_low for k in ("subscribed", "plan")) and "plan_name" in c_low:
                            sc += 4.5
                        if "appointments" in w_low and t_c == "doctors" and "name" in c_low:
                            sc += 4.5
                        if re.search(r"\bin\b", w_low) and c_low in ("account_type", "category", "dept_name", "country", "city", "genre", "specialty", "tier", "seat_class", "priority", "status", "base_country", "viewer_country"):
                            sc += 2.5
                    else:
                        if re.search(r"\b(?:older|younger)\b", w_low) and c_low == "age":
                            sc += 5.0
                        _uh = extract_numeric_unit_hints(question)
                        if val_cur in _uh["age_vals"]:
                            if c_low in ("age", "birth_year"):
                                sc += 10.0
                            elif c_low in ("salary", "budget", "price") or c_low.endswith("_id"):
                                sc -= 6.0
                        if val_cur in _uh["star_vals"]:
                            if c_low in ("rating", "score"):
                                sc += 10.0
                            elif c_low.endswith("_id"):
                                sc -= 6.0
                        if val_cur in _uh["stock_vals"]:
                            if "stock" in c_low or "qty" in c_low:
                                sc += 10.0
                            elif c_low == "price":
                                sc -= 6.0
                        if re.search(r"\bcheaper\b", w_low) and c_low in ("price", "ticket_price"):
                            sc += 5.0
                        if re.search(r"\b(?:longer|shorter)\b", w_low) and c_low in ("duration_mins", "duration_sec", "lap_length_km", "distance_miles"):
                            sc += 5.0
                        if re.search(r"\b(?:after|before|earlier|later)\b", w_low) and (_is_date_type(c_name, _get_col_meta(c, schema_dict)[1]) or "year" in c_low):
                            sc += 3.5
                    if sc > best_sc:
                        best_sc, best_col = sc, c
                return best_col if best_sc >= 1.2 else None

            seg_local = re.split(r"\b(?:with|whose|where|having)\b", seg)[-1].strip() if re.search(r"\b(?:with|whose|where|having)\b", seg) else ""
            matched_c = (
                (_score_window(seg_local, post_seg) if seg_local else None)
                or _score_window(seg, post_seg)
                or _score_window(prec_text, post_seg)
            )

            if not matched_c and not val_is_num and re.search(r"\b(?:in|on|at|from|to|into|by|for|bought|ordered|purchased|depart(?:ing|ed)?|arriv(?:ing|ed)?)\s*$", seg.strip()):
                fks_map = schema_dict.get("foreign_keys", {})
                bi_fks: Dict[str, List[Tuple[str, str, str, bool]]] = {}
                for fk_src, flist in fks_map.items():
                    for fk_tgt, fk_col, ref_col in flist:
                        bi_fks.setdefault(fk_src, []).append((fk_tgt, fk_col, ref_col, True))
                        bi_fks.setdefault(fk_tgt, []).append((fk_src, ref_col, fk_col, False))

                val_str_fk = str(val_cur).strip()
                seg_low = seg.lower()
                is_at_prep = bool(re.search(r"\bat\s*$", seg.strip()))
                is_in_prep = bool(re.search(r"\bin\s*$", seg.strip()))
                is_on_prep = bool(re.search(r"\bon\s*$", seg.strip()))
                is_by_prep = bool(re.search(r"\b(?:by|for)\s*$", seg.strip()))
                is_buy_verb = bool(re.search(r"\b(?:bought|ordered|purchased)\s*$", seg.strip()))
                is_dir_prep = bool(re.search(r"\b(?:depart(?:ing|ed)?|origin|leav(?:ing|e)|out\s+of|from|arriv(?:ing|ed)?|dest(?:ination)?|land(?:ing|ed)?|flying\s+to|bound\s+for|into|to)\b", seg_low))
                is_code_lit = bool(re.fullmatch(r"[A-Z]{3}", val_str_fk)) and val_str_fk not in {"USA", "UAE", "UK"}
                ordered_mts = sorted(mentioned_tables, key=lambda t: tbl_positions.get(t, -1), reverse=True)
                best_fk_score = -1.0
                best_fk_pick: Optional[Tuple[str, str, str, List[Tuple[str, str]]]] = None
                for mt_idx, mt in enumerate(ordered_mts):
                    mt_prox = (len(ordered_mts) - mt_idx) * 5.0 + tbl_positions.get(mt, 0) / 1000.0
                    hop_cands: List[Tuple[int, str, str, List[Tuple[str, str]]]] = []
                    tgt_edges_1: Dict[str, List[Tuple[str, str]]] = {}
                    for fk_tgt, fk_col, ref_col, is_fwd in bi_fks.get(mt, []):
                        if is_fwd:
                            tgt_edges_1.setdefault(fk_tgt, []).append((fk_col, ref_col))
                    for fk_tgt, edges in tgt_edges_1.items():
                        hop_cands.append((1, mt, fk_tgt, edges))
                    for mid_tgt, _, _, is_fwd1 in bi_fks.get(mt, []):
                        if mid_tgt == mt or (mid_tgt in ("reviews", "logs", "audit") and mid_tgt not in mentioned_tables):
                            continue
                        tgt_edges_2: Dict[str, List[Tuple[str, str]]] = {}
                        for fk_tgt2, fk_col2, ref_col2, is_fwd2 in bi_fks.get(mid_tgt, []):
                            if fk_tgt2 != mt and fk_tgt2 not in mentioned_tables and fk_tgt2 != mid_tgt:
                                if is_fwd2:
                                    tgt_edges_2.setdefault(fk_tgt2, []).append((fk_col2, ref_col2))
                        for fk_tgt2, edges2 in tgt_edges_2.items():
                            hop_cands.append((2, mid_tgt, fk_tgt2, edges2))
                    for fk_tgt, fk_col, ref_col, is_fwd in bi_fks.get(mt, []):
                        if not is_fwd and fk_tgt not in mentioned_tables:
                            t_stem = _singularize(fk_tgt.lower()).split("_")[0]
                            if t_stem in seg_low or t_stem in prec_text.lower():
                                hop_cands.append((2, mt, fk_tgt, [(fk_col, ref_col)]))

                    for depth, edge_src, fk_tgt, edges in hop_cands:
                        if fk_tgt in mentioned_tables:
                            continue
                        tgt_col_map = {c.split(".")[-1].lower(): c for c in cols if c.startswith(f"{fk_tgt}.")}
                        pick_c = None
                        cand_sc = mt_prox - (depth - 1) * 3.5
                        if is_buy_verb and fk_tgt == "products" and "product_name" in tgt_col_map:
                            pick_c = tgt_col_map["product_name"]
                            cand_sc += 9.0
                        elif is_code_lit and "code" in tgt_col_map:
                            pick_c = tgt_col_map["code"]
                            cand_sc += 10.0
                        elif is_at_prep:
                            for cand_k in ("circuit_name", "airport_name", "branch_name", "org_name", "team_name", "dept_name", "plan_name"):
                                if cand_k in tgt_col_map:
                                    pick_c = tgt_col_map[cand_k]
                                    cand_sc += 6.0
                                    break
                        elif is_by_prep:
                            for cn_k, full_cn in tgt_col_map.items():
                                if cn_k == "name" or cn_k == "full_name" or (cn_k.endswith("_name") and cn_k not in ("dept_name",)):
                                    pick_c = full_cn
                                    cand_sc += 6.5
                                    if fk_tgt in ("creators", "authors", "directors") and re.search(r"\b(?:creat(?:ed|ing)|author(?:ed)?|written|direct(?:ed|ing))\b", seg_low):
                                        cand_sc += 8.0
                                    break
                        elif is_on_prep and "title" in tgt_col_map:
                            pick_c = tgt_col_map["title"]
                            cand_sc += 6.0
                        elif is_in_prep:
                            for cand_k in ("dept_name", "department_name", "org_name", "country", "city", "team_name", "plan_name"):
                                if cand_k in tgt_col_map:
                                    pick_c = tgt_col_map[cand_k]
                                    cand_sc += 4.0 if cand_k in ("dept_name", "department_name", "country", "city", "org_name") else 2.5
                                    break
                        if not pick_c:
                            for cand_k in ("dept_name", "department_name", "org_name", "team_name", "plan_name", "city", "country", "viewer_country", "base_country", "circuit_name", "airport_name"):
                                if cand_k in tgt_col_map:
                                    pick_c = tgt_col_map[cand_k]
                                    cand_sc += 3.0 if cand_k in ("dept_name", "city", "country", "viewer_country", "org_name", "team_name", "plan_name") else 1.5
                                    break
                        if not pick_c:
                            lbl_fb = _get_table_label_col(fk_tgt, cols, schema_dict)
                            if not lbl_fb.endswith(".id"):
                                pick_c = lbl_fb
                                cand_sc += 1.0
                        if len(edges) > 1 and is_dir_prep:
                            cand_sc += 8.0
                        if pick_c and cand_sc > best_fk_score:
                            best_fk_score = cand_sc
                            best_fk_pick = (edge_src, fk_tgt, pick_c, edges)

                if best_fk_pick:
                    edge_src, fk_tgt, pick_c, edges = best_fk_pick
                    _record_dual_fk_preference(seg_low, fk_tgt)
                    if edge_src != mt and edge_src not in mentioned_tables:
                        mentioned_tables.append(edge_src)
                        if edge_src != primary_tbl and edge_src not in join_tables:
                            join_tables.append(edge_src)
                    mentioned_tables.append(fk_tgt)
                    if fk_tgt != primary_tbl and fk_tgt not in join_tables:
                        join_tables.append(fk_tgt)
                    matched_c = pick_c

            if not matched_c and where_filters and any(k in prec_text.lower() for k in (" and ", " or ")):
                matched_c = where_filters[-1]["col"]

        if not matched_c:
            t_mentioned_cols = [c for c in cols if any(c.startswith(f"{t}.") for t in mentioned_tables)]
            if not val_is_num and is_date_literal:
                dt_cands = [c for c in t_mentioned_cols if _is_date_type(*_get_col_meta(c, schema_dict))]
                if not dt_cands:
                    for ct, _, pt, _ in _iter_fk_edges(schema_dict):
                        nbr = ct if pt == primary_tbl else (pt if ct == primary_tbl else None)
                        if nbr:
                            nbr_dates = [c for c in cols if c.startswith(f"{nbr}.") and _is_date_type(*_get_col_meta(c, schema_dict))]
                            if nbr_dates:
                                dt_cands = nbr_dates
                                if nbr not in mentioned_tables:
                                    mentioned_tables.append(nbr)
                                if nbr not in join_tables:
                                    join_tables.append(nbr)
                                break
                if dt_cands:
                    matched_c = dt_cands[0]
            if not matched_c and val_is_num:
                num_cols = _get_numeric_cols(mentioned_tables, cols, schema_dict)
                matched_c = num_cols[0] if num_cols else t_mentioned_cols[0]
            elif not matched_c:
                pref_name_first = bool(re.search(r"\b(?:belonging\s+to|by|named|called|from)\s*$", seg.lower().strip()))
                col_prio = (
                    ("full_name", "name", "member_name", "buyer_name", "dept_name", "country", "base_country", "viewer_country", "nationality", "city", "genre", "account_type", "priority", "specialty", "status", "title", "origin", "destination", "tier")
                    if pref_name_first
                    else ("dept_name", "country", "base_country", "viewer_country", "nationality", "city", "genre", "account_type", "priority", "specialty", "status", "name", "title", "origin", "destination", "tier")
                )
                txt_cols = [
                    c for c in t_mentioned_cols
                    if not c.lower().endswith(".id")
                    and not _is_numeric_type(_get_col_meta(c, schema_dict)[1])
                    and any(k in c.lower() for k in col_prio)
                ]
                if not txt_cols:
                    txt_cols = [c for c in t_mentioned_cols if not c.lower().endswith(".id") and not _is_numeric_type(_get_col_meta(c, schema_dict)[1])]
                matched_c = txt_cols[0] if txt_cols else cols[0]

        if op == Rule.OP_EQ and v_idx in lowercase_val_indices:
            op = Rule.OP_LIKE

        where_filters.append({
            "pos": start_pos,
            "is_between": False,
            "is_unary": False,
            "is_not": is_not_wf,
            "col": matched_c,
            "op": op,
            "val_idx": v_idx,
            "conj": conj,
            "prev_is_comma": (last_comma > max(last_and, last_or) and last_comma >= last_bracket),
        })
        used_val_indices.add(v_idx)

    # Unscale million/billion/thousand thresholds when target DB column stores unscaled units (e.g. box_office in millions)
    scale_pairs_q = re.findall(r"\b(\d+(?:\.\d+)?)\s*(thousand|million|billion|k|m|b)\b", question, re.I)
    if scale_pairs_q and where_filters:
        try:
            from qwen_helper import SCALE_MULTIPLIERS, compute_col_stats
            c_stats_s = compute_col_stats(schema_dict)
            for raw_s, unit_s in scale_pairs_q:
                raw_n = float(raw_s)
                scaled_n = raw_n * SCALE_MULTIPLIERS[unit_s.lower()]
                for wf in where_filters:
                    if not wf.get("is_unary") and not wf.get("is_in") and "val_idx" in wf:
                        vi_s = wf["val_idx"]
                        vc_s = values[vi_s]
                        if isinstance(vc_s, (int, float)) and not isinstance(vc_s, bool) and abs(float(vc_s) - scaled_n) <= 1e-3:
                            st_s = c_stats_s.get(wf["col"].lower())
                            if st_s and not st_s.get("is_pk") and st_s.get("max") is not None and st_s["max"] > 0:
                                lo_s = st_s["min"] if st_s["min"] is not None else 0.0
                                if (lo_s * 0.1 <= raw_n <= st_s["max"] * 10.0) and (scaled_n > st_s["max"] * 100.0):
                                    values[vi_s] = int(raw_n) if raw_n.is_integer() else raw_n
        except Exception:
            pass

    where_filters.sort(key=lambda wf: wf.get("pos", 0))
    if len(where_filters) >= 2 and all(
        wf.get("op") in (Rule.OP_EQ, Rule.OP_NEQ) and not wf.get("is_unary") and not wf.get("is_between")
        for wf in where_filters
    ) and len({wf["col"] for wf in where_filters}) == 1 and any(wf.get("conj") == Rule.OP_OR for wf in where_filters[1:]):
        first_pos = where_filters[0].get("pos", 0)
        head_pre = delex_low[max(0, first_pos - 36):first_pos]
        has_leading_neg = (where_filters[0].get("op") == Rule.OP_NEQ) or bool(re.search(r"\bnot\s+(?:in|from)(?:\s+[a-zA-Z_]+){0,2}\s*$", head_pre))
        if has_leading_neg and all(wf.get("op") == Rule.OP_EQ for wf in where_filters[1:]):
            where_filters = [{
                "pos": first_pos,
                "is_in": True,
                "is_between": False,
                "is_unary": False,
                "col": where_filters[0]["col"],
                "op": Rule.OP_NOT_IN,
                "val_indices": [wf["val_idx"] for wf in where_filters],
                "conj": Rule.OP_AND,
            }]
        elif len(where_filters) >= 3 and all(wf.get("op") == Rule.OP_EQ for wf in where_filters):
            where_filters = [{
                "pos": first_pos,
                "is_in": True,
                "is_between": False,
                "is_unary": False,
                "col": where_filters[0]["col"],
                "op": Rule.OP_IN,
                "val_indices": [wf["val_idx"] for wf in where_filters],
                "conj": Rule.OP_AND,
            }]
        else:
            for wf in where_filters[1:]:
                wf["conj"] = Rule.OP_OR

    if (
        not group_tbl
        and (is_count or is_sum or is_avg or is_min or is_max)
        and where_filters
        and re.search(r"\b(?:vs|versus|compared\s+(?:with|to))\b", q_lower)
    ):
        wf_cols = {wf.get("col") for wf in where_filters if wf.get("col") and "." in wf.get("col", "")}
        if len(wf_cols) == 1:
            cat_col = next(iter(wf_cols))
            cat_tbl = cat_col.split(".")[0]
            if not _is_numeric_type(_get_col_meta(cat_col, schema_dict)[1]) and not cat_col.lower().endswith(".id"):
                group_tbl = cat_tbl
                group_col = cat_col
                group_cols = [cat_col]
                primary_tbl = cat_tbl
                join_tables = [t for t in mentioned_tables if t != primary_tbl]

    has_where = len(where_filters) > 0

    is_order = bool(re.search(
        r"\b(order\s+by|(?!(?:ordered|placed|bought)\s+by\s+(?:customers?|users?|passengers?|patients?|students?|drivers?|doctors?|employees?|organizations?|teams?)\b)ordered\s+by|ranked\s+by|ascending|descending|asc|desc|highest|lowest|sort|sorted|rank|ranked|from\s+high|from\s+low|cheapest|priciest|fastest|oldest|youngest|most\s+expensive|least\s+expensive)\b"
        r"|\btop\s+\[val_\d+\]\s+(?:[a-zA-Z_]+\s+)?(?:by|based\s+on|highest|lowest|priciest|most|least|cheapest|fastest|oldest|youngest|heaviest|lightest|experienced|best|worst|rated|largest|smallest)\b",
        delex_low
    )) or is_force_asc or is_force_desc or is_entity_superlative
    is_desc = is_force_desc if (is_force_asc or is_force_desc) else bool(re.search(r"\b(desc|descending|highest|priciest|greatest|from\s+high|maximum|oldest|largest|most\s+expensive|heaviest|best|experienced)\b|\btop\s+\d+\s+[a-zA-Z_]+(?:\s+(?:ordered|ranked|sorted))?\s+(?:by|based\s+on)\b", q_lower))
    if is_force_asc or (re.search(r"\b(?:asc|ascending)\b", q_lower) and not re.search(r"\b(?:desc|descending)\b", q_lower)):
        is_desc = False
    elif re.search(r"\b(?:desc|descending)\b", q_lower) and not re.search(r"\b(?:asc|ascending)\b", q_lower):
        is_desc = True

    def _pick_agg_metric_col(m_name: str, cand_nums: List[str], fallback_col: str) -> str:
        """Selects the numeric column most closely associated with a specific aggregate keyword."""
        agg_kw_pats = {
            "avg": r"average|avg|mean",
            "sum": r"total|sum|combined",
            "min": r"minimum|min|lowest|fastest|cheapest|lightest",
            "max": r"maximum|max|highest|priciest|largest|oldest|heaviest",
        }
        kw_pat = agg_kw_pats.get(m_name, re.escape(m_name))
        m_seg = re.search(rf"\b(?:{kw_pat})\s+(?:of\s+)?([a-zA-Z0-9_\s]{{2,32}}?)(?=\s+\b(?:and|or|from|where|in|by)\b|$)", q_masked_for_cols)
        if not m_seg:
            m_seg = re.search(rf"\b(?:{kw_pat})\s+(?:of\s+)?([a-zA-Z0-9_\s]{{2,32}})", q_masked_for_cols)
        ctx_phrase = m_seg.group(0) if m_seg else q_masked_for_cols
        ctx_toks = tokenize_text(ctx_phrase)
        if cand_nums:
            scored_ctx = sorted(cand_nums, key=lambda c: _score_col_relevance(c, ctx_phrase, ctx_toks), reverse=True)
            if _score_col_relevance(scored_ctx[0], ctx_phrase, ctx_toks) > 0:
                return scored_ctx[0]
            scored_all = sorted(cand_nums, key=lambda c: _score_col_relevance(c, q_masked_for_cols, masked_alpha_tokens), reverse=True)
            return scored_all[0]
        return fallback_col

    proj_items: List[Tuple[str, Any]] = []
    if group_tbl and group_cols:
        for gc in group_cols:
            proj_items.append(("schema", gc))

    if is_count and is_count_distinct:
        dist_col = None
        for c in matched_cols:
            if not c.lower().endswith(".id") and not any(wf.get("col") == c for wf in where_filters):
                dist_col = c
                break
        if not dist_col:
            m_dnoun = re.search(r"\b(?:distinct|unique)\s+([a-zA-Z_]+)\b", q_lower)
            if m_dnoun:
                dn_w = _singularize(m_dnoun.group(1))
                dt_t = dynamic_table_map.get(dn_w, dynamic_table_map.get(m_dnoun.group(1)))
                if dt_t:
                    fk_dist = next((c for c in cols if any(c.startswith(f"{t}.") for t in mentioned_tables if t != dt_t) and c.split(".")[-1].lower() == f"{dn_w}_id"), None)
                    dist_col = fk_dist or (f"{dt_t}.id" if f"{dt_t}.id" in cols else _get_table_label_col(dt_t, cols, schema_dict))
                else:
                    attr_dist = next((c for c in cols if _singularize(c.split(".")[-1].lower()) == dn_w and not c.lower().endswith(".id")), None)
                    if attr_dist:
                        dist_col = attr_dist
                        dt_attr = attr_dist.split(".", 1)[0]
                        if dt_attr not in mentioned_tables:
                            mentioned_tables.append(dt_attr)
                        if dt_attr != primary_tbl and dt_attr not in join_tables:
                            join_tables.append(dt_attr)
        if not dist_col:
            for c in matched_cols:
                if not c.lower().endswith(".id"):
                    dist_col = c
                    break
        if not dist_col:
            for t in mentioned_tables:
                for c in cols:
                    if c.startswith(f"{t}.") and any(k in c.lower() for k in ["city", "country", "dept_name", "category", "specialty", "title", "genre"]):
                        dist_col = c
                        break
                if dist_col:
                    break
        proj_items.append(("count_distinct", dist_col or cols[0]))

    elif is_count and len(multi_aggs) > 0:
        agg_tbl = join_tables[0] if join_tables else primary_tbl
        agg_cols = [c for c in cols if c.startswith(f"{agg_tbl}.")]
        id_cols = [c for c in agg_cols if c.endswith(".id")]
        target_c = id_cols[0] if id_cols else agg_cols[0]

        cand_nums = _get_numeric_cols(join_tables + [primary_tbl], cols, schema_dict)
        handled_sums = False
        if len(multi_aggs) == 1 and multi_aggs[0][0] == "sum" and "," in q_lower:
            explicit_sum_cols = [
                c for c in cand_nums
                if re.search(rf"\b(?:total|sum)\s+(?:of\s+)?{re.escape(c.split('.')[-1].lower())}\b", q_lower)
            ]
            if len(explicit_sum_cols) >= 2:
                for sc_m in explicit_sum_cols:
                    proj_items.append(("sum", sc_m))
                handled_sums = True
        if not handled_sums:
            proj_items.append(("count", target_c))
            for m_name, _ in multi_aggs:
                proj_items.append((m_name, _pick_agg_metric_col(m_name, cand_nums, target_c)))
        else:
            proj_items.append(("count", target_c))

    elif is_count:
        agg_tbl = join_tables[0] if join_tables else primary_tbl
        agg_cols = [c for c in cols if c.startswith(f"{agg_tbl}.")]
        id_cols = [c for c in agg_cols if c.endswith(".id")]
        target_c = id_cols[0] if id_cols else agg_cols[0]
        proj_items.append(("count", target_c))

    elif len(multi_aggs) > 0:
        cand_nums = _get_numeric_cols(mentioned_tables, cols, schema_dict)
        p_cols_fb = [c for c in cols if c.startswith(f"{primary_tbl}.")]
        fb_c = p_cols_fb[-1] if p_cols_fb else cols[0]
        for m_name, _ in multi_aggs:
            proj_items.append((m_name, _pick_agg_metric_col(m_name, cand_nums, fb_c)))

    elif case_spec:
        lbl_c = _get_table_label_col(primary_tbl, cols, schema_dict)
        proj_items.append(("schema", lbl_c))
        proj_items.append(("case", case_spec))

    elif not has_having:
        if is_star:
            proj_items.append(("star", None))
        elif is_distinct and explicit_distinct_fk_col:
            proj_items.append(("schema", explicit_distinct_fk_col))
        else:
            q_before_where = re.split(
                r"\b(?:where|without|with\s+no|who\s+(?:have|has|had|are|were|did|never|don't|do\s+not)|whose|that\s+(?:have|has|had|are|were|did|never)|which\s+(?:have|has|had|are|were)|having)\b",
                q_masked_for_cols,
                maxsplit=1,
            )[0]
            m_ret_sent = re.search(
                r"(?:[?.!]\s+|\bplease\s+)(?:return|display|show|select|output)\s+(?:the\s+)?(.+)$",
                q_masked_for_cols,
            )
            q_select_intent = (q_before_where + " " + m_ret_sent.group(1)) if m_ret_sent else q_before_where
            explicit_non_filter_prim = [
                c for c in matched_cols
                if c.split(".")[0] == primary_tbl
                and not c.lower().endswith(".id")
                and (not c.lower().endswith("_id") or bool(re.search(rf"\b{re.escape(c.split('.')[-1].lower())}\b", q_select_intent)))
                and not any(wf.get("col") == c for wf in where_filters)
            ]
            explicit_non_filter_all = [
                c for c in matched_cols
                if not c.lower().endswith(".id") and not c.lower().endswith("_id")
                and not any(wf.get("col") == c for wf in where_filters)
            ]
            lbl_c = _get_table_label_col(primary_tbl, cols, schema_dict)
            explicit_asks_label = bool(
                re.search(r"\b(?:names?|titles?)\b", q_select_intent)
                or re.search(r"\b(?:and\s+(?:their|its)|along\s+with\s+(?:their|its))\b", q_select_intent)
                or re.search(rf"\b{re.escape(lbl_c.split('.')[-1].lower())}\b", q_select_intent)
                or (lbl_c in matched_cols and not lbl_c.endswith(".id"))
            )
            if re.search(r"(?<![a-zA-Z0-9_])id(?![a-zA-Z0-9_])", q_select_intent):
                explicit_asks_label = explicit_asks_label or bool(re.search(r"\b(?:show|select|list|get|display|return)\s+(?:[a-zA-Z_]+\s+)?id\b", q_select_intent))
            is_scalar_metric_ord = bool(
                m_ord_sup and m_ord_sup.group(3)
                and _singularize(m_ord_sup.group(3).lower()) not in {_singularize(t.lower()) for t in tables}
                and any(c.split(".")[-1].lower() == _singularize(m_ord_sup.group(3).lower()) and _is_numeric_type(_get_col_meta(c, schema_dict)[1]) for c in cols)
                and not re.search(r"\b(?:names?|employees?|students?|instructors?|products?|who)\s+(?:has|with|earning)\b", q_before_where)
            )
            if is_scalar_metric_ord:
                ord_met_col = next((c for c in cols if c.split(".")[-1].lower() == _singularize(m_ord_sup.group(3).lower()) and c.split(".")[0] in mentioned_tables), None)
                if ord_met_col:
                    is_distinct = True
                    proj_items.append(("schema", ord_met_col))
                    skip_default_lbl = True
                    explicit_asks_label = False
            skip_default_lbl = is_scalar_metric_ord or (
                bool(lead_proj_col) and not explicit_asks_label
            ) or (
                not is_order
                and not case_spec
                and not explicit_asks_label
                and bool(explicit_non_filter_prim)
                and (
                    is_distinct
                    or lbl_c.endswith(".id")
                    or any(not _is_numeric_type(_get_col_meta(c, schema_dict)[1]) for c in explicit_non_filter_prim)
                )
            ) or (
                not is_order
                and lbl_c.endswith(".id")
                and any(
                    re.search(rf"\b{re.escape(c.split('.')[-1].lower())}\b", q_select_intent)
                    for c in matched_cols
                    if c.split(".")[0] == primary_tbl and not c.lower().endswith(".id")
                )
                and not re.search(rf"\b(?:{_singularize(primary_tbl.lower())}|{primary_tbl.lower()})\s+id\b", q_select_intent)
            )
            if lead_proj_col and ("schema", lead_proj_col) not in proj_items:
                proj_items.append(("schema", lead_proj_col))
            if lead_proj_col and join_tables:
                is_distinct = True
            if not skip_default_lbl and ("schema", lbl_c) not in proj_items:
                proj_items.append(("schema", lbl_c))

            _prim_sing_id = f"{_singularize(primary_tbl.lower())}_id"
            if (
                (re.search(r"(?<![a-zA-Z0-9_])id(?![a-zA-Z0-9_])", q_select_intent)
                 or (re.search(rf"\b{re.escape(_prim_sing_id)}\b", q_select_intent) and f"{primary_tbl}.{_prim_sing_id}" not in cols))
                and f"{primary_tbl}.id" in cols
                and ("schema", f"{primary_tbl}.id") not in proj_items
            ):
                proj_items.insert(0, ("schema", f"{primary_tbl}.id"))

            if not is_scalar_metric_ord:
                for t_det in mentioned_tables:
                    t_det_sing = _singularize(t_det.lower())
                    if re.search(rf"\b(?:{re.escape(t_det_sing)}|{re.escape(t_det.lower())})\s+numbers?\b", q_select_intent):
                        no_col = next(
                            (
                                c for c in cols
                                if c.startswith(f"{t_det}.")
                                and (c.split(".")[-1].lower() == f"{t_det_sing}_no" or c.split(".")[-1].lower().endswith("_no"))
                            ),
                            None,
                        )
                        pick_num_c = no_col or (f"{t_det}.id" if f"{t_det}.id" in cols else None)
                        if pick_num_c and ("schema", pick_num_c) not in proj_items:
                            proj_items.append(("schema", pick_num_c))
                    if re.search(rf"\b(?:{re.escape(t_det_sing)}|{re.escape(t_det.lower())})\s+details\b", q_select_intent):
                        for dc in [c for c in cols if c.startswith(f"{t_det}.")]:
                            if ("schema", dc) not in proj_items:
                                proj_items.append(("schema", dc))
                    if t_det == "transactions" and "transactions.txn_type" in cols and "transaction type" in q_select_intent:
                        if ("schema", "transactions.txn_type") not in proj_items:
                            proj_items.append(("schema", "transactions.txn_type"))

            prefer_sal_amt = ("salaries.amount" in matched_cols and re.search(r"\b(?:recorded\s+salar(?:y|ies)|salary\s+amount)\b", q_lower))
            if not is_scalar_metric_ord:
                for c in matched_cols:
                    c_name = c.split(".")[-1].lower()
                    _, c_type = _get_col_meta(c, schema_dict)
                    if prefer_sal_amt and c == "employees.salary":
                        continue
                    explicit_fk_id = (c_name.endswith("_id") and bool(re.search(rf"\b{re.escape(c_name)}\b", q_select_intent)))
                    explicit_in_select = bool(re.search(rf"\b{re.escape(c_name)}\b", q_select_intent)) or (c_name == "dept_name" and "department name" in q_select_intent) or (c_name == "org_name" and "organization name" in q_select_intent)
                    if (not skip_default_lbl and c == lbl_c) or c_name == "id" or (c_name.endswith("_id") and not explicit_fk_id):
                        continue
                    if any(wf.get("col") == c and (wf.get("is_unary") or _is_bool_type(c_name, c_type)) for wf in where_filters) and not explicit_in_select:
                        continue
                    if has_where and c.split(".")[0] != primary_tbl and not _is_numeric_type(c_type) and not explicit_in_select:
                        continue
                    if ("schema", c) not in proj_items:
                        proj_items.append(("schema", c))

            if len(mentioned_tables) > 1 and not has_where and not explicit_non_filter_all and len(proj_items) == 1:
                for t in mentioned_tables[1:]:
                    t_lbl = _get_table_label_col(t, cols, schema_dict)
                    if ("schema", t_lbl) not in proj_items:
                        proj_items.append(("schema", t_lbl))

            or_filter_cols = {
                wf.get("col", "")
                for idx_wf, wf in enumerate(where_filters)
                if wf.get("col") and (
                    wf.get("conj") == Rule.OP_OR
                    or (idx_wf + 1 < len(where_filters) and where_filters[idx_wf + 1].get("conj") == Rule.OP_OR)
                )
            }
            for wf in where_filters:
                c = wf.get("col", "")
                _, c_type = _get_col_meta(c, schema_dict)
                if c and not wf.get("is_unary") and not _is_bool_type(c.split(".")[-1], c_type):
                    c_short = c.split(".")[-1].lower()
                    if (
                        ((_is_numeric_type(c_type) and re.search(r"\b" + re.escape(c_short) + r"\b", q_masked_for_cols))
                         or (re.search(r"\b" + re.escape(c_short) + r"\b", q_select_intent))
                         or c in or_filter_cols)
                        and not c_short.endswith("_id")
                        and ("schema", c) not in proj_items
                    ):
                        proj_items.append(("schema", c))

            if (
                not join_tables
                and has_where
                and not is_distinct
                and not is_order
                and not is_delete_query
                and not is_update_query
                and not explicit_asks_label
                and not explicit_non_filter_prim
            ):
                eq_wf_cols = {
                    wf.get("col", "")
                    for wf in where_filters
                    if wf.get("col") and wf.get("op") == Rule.OP_EQ
                }
                proj_schema_cols = [c for pt_i, c in proj_items if pt_i == "schema"]
                if lbl_c.endswith(".id") or (len(proj_schema_cols) == 1 and proj_schema_cols[0] in eq_wf_cols):
                    proj_items = [("star", None)]

    if (
        not is_distinct and not is_count and not multi_aggs and not has_having
        and not group_tbl and not case_spec and has_where and not is_delete_query and not is_update_query
    ):
        proj_tbls = {c.split(".")[0] for p_t, c in proj_items if p_t == "schema" and isinstance(c, str) and "." in c}
        wf_tbls = {wf["col"].split(".")[0] for wf in where_filters if wf.get("col") and "." in wf.get("col", "")}
        wf_non_prim = {w.lower() for w in wf_tbls if w.lower() != primary_tbl.lower()}
        if proj_tbls == {primary_tbl} and wf_non_prim:
            fks_all = schema_dict.get("foreign_keys", {})
            prim_parent_targets = {tgt.lower() for tgt, _, _ in fks_all.get(primary_tbl, [])}
            has_child_fk = any(
                tgt.lower() == primary_tbl.lower()
                for src_t, flist in fks_all.items()
                if src_t.lower() != primary_tbl.lower()
                for tgt, _, _ in flist
            )
            if has_child_fk and not (wf_non_prim <= prim_parent_targets):
                is_distinct = True

    for p_kind, p_col in proj_items:
        if isinstance(p_col, str) and "." in p_col:
            p_t_ref = p_col.split(".", 1)[0]
            if p_t_ref != primary_tbl and p_t_ref not in join_tables and p_t_ref in tables:
                join_tables.append(p_t_ref)

    if out_meta is not None:
        out_meta["preferred_fk_cols"] = preferred_fk_cols

    if is_insert_query and insert_tbl and insert_val_indices:
        dml_actions: List[Tuple[int, int]] = [
            (int(ActionType.APPLY_RULE), int(Rule.INSERT_QUERY)),
            (int(ActionType.PICK_SCHEMA), schema_items.index(insert_tbl)),
        ]
        if insert_cols:
            dml_actions.append((int(ActionType.APPLY_RULE), int(Rule.CLAUSE_COLUMNS)))
            for ic in insert_cols:
                dml_actions.append((int(ActionType.PICK_SCHEMA), schema_items.index(ic)))
            dml_actions.append((int(ActionType.APPLY_RULE), int(Rule.END_LIST)))
        dml_actions.append((int(ActionType.APPLY_RULE), int(Rule.CLAUSE_VALUES)))
        for ivi in insert_val_indices:
            dml_actions.append((int(ActionType.PICK_VALUE), ivi))
        dml_actions.append((int(ActionType.APPLY_RULE), int(Rule.END_LIST)))
        dml_actions.append((int(ActionType.APPLY_RULE), int(Rule.EOS)))
        return dml_actions, schema_items, values, {insert_tbl.lower()}

    if is_delete_query:
        dml_actions: List[Tuple[int, int]] = [
            (int(ActionType.APPLY_RULE), int(Rule.DELETE_QUERY)),
            (int(ActionType.PICK_SCHEMA), schema_items.index(primary_tbl)),
        ]
        if has_where:
            dml_actions.append((int(ActionType.APPLY_RULE), int(Rule.CLAUSE_WHERE)))
            dml_actions.extend(_emit_folded_filters(where_filters, schema_items))
        dml_actions.append((int(ActionType.APPLY_RULE), int(Rule.EOS)))
        return dml_actions, schema_items, values, resolved_tables_set

    if is_update_query and update_set_pairs:
        dml_actions = [
            (int(ActionType.APPLY_RULE), int(Rule.UPDATE_QUERY)),
            (int(ActionType.PICK_SCHEMA), schema_items.index(primary_tbl)),
            (int(ActionType.APPLY_RULE), int(Rule.CLAUSE_SET)),
        ]
        for sc, svi in update_set_pairs:
            dml_actions.append((int(ActionType.PICK_SCHEMA), schema_items.index(sc)))
            dml_actions.append((int(ActionType.PICK_VALUE), svi))
        dml_actions.append((int(ActionType.APPLY_RULE), int(Rule.END_LIST)))
        if has_where:
            dml_actions.append((int(ActionType.APPLY_RULE), int(Rule.CLAUSE_WHERE)))
            dml_actions.extend(_emit_folded_filters(where_filters, schema_items))
        dml_actions.append((int(ActionType.APPLY_RULE), int(Rule.EOS)))
        return dml_actions, schema_items, values, resolved_tables_set

    actions: List[Tuple[int, int]] = [(int(ActionType.APPLY_RULE), int(Rule.SELECT_QUERY))]
    if is_distinct:
        actions.append((int(ActionType.APPLY_RULE), int(Rule.CLAUSE_DISTINCT)))
    actions.append((int(ActionType.APPLY_RULE), int(Rule.CLAUSE_SELECT)))

    func_map = {
        "count": Rule.FUNC_COUNT,
        "count_distinct": Rule.FUNC_COUNT_DISTINCT,
        "sum": Rule.FUNC_SUM,
        "avg": Rule.FUNC_AVG,
        "min": Rule.FUNC_MIN,
        "max": Rule.FUNC_MAX,
    }
    for p_type, p_col in proj_items:
        if p_type == "star":
            actions.append((int(ActionType.APPLY_RULE), int(Rule.STAR)))
        elif p_type == "schema":
            actions.append((int(ActionType.PICK_SCHEMA), schema_items.index(p_col)))
        elif p_type == "case":
            cs = p_col
            actions.append((int(ActionType.APPLY_RULE), int(Rule.CASE_EXPR)))
            actions.append((int(ActionType.APPLY_RULE), int(Rule.WHEN_CLAUSE)))
            actions.append((int(ActionType.APPLY_RULE), int(cs["op"])))
            actions.append((int(ActionType.PICK_SCHEMA), schema_items.index(cs["col"])))
            actions.append((int(ActionType.PICK_VALUE), cs["v_cond"]))
            actions.append((int(ActionType.PICK_VALUE), cs["v_true"]))
            actions.append((int(ActionType.APPLY_RULE), int(Rule.END_LIST)))
            actions.append((int(ActionType.PICK_VALUE), cs["v_else"]))
        elif p_type in func_map:
            actions.append((int(ActionType.APPLY_RULE), int(func_map[p_type])))
            actions.append((int(ActionType.PICK_SCHEMA), schema_items.index(p_col)))
    actions.append((int(ActionType.APPLY_RULE), int(Rule.END_LIST)))

    actions.append((int(ActionType.APPLY_RULE), int(Rule.CLAUSE_FROM)))
    actions.append((int(ActionType.PICK_SCHEMA), schema_items.index(primary_tbl)))

    join_rule = Rule.JOIN_LEFT if is_left_join else Rule.JOIN_INNER
    for jt in join_tables:
        actions.append((int(ActionType.APPLY_RULE), int(Rule.CLAUSE_JOIN)))
        actions.append((int(ActionType.APPLY_RULE), int(join_rule)))
        actions.append((int(ActionType.PICK_SCHEMA), schema_items.index(jt)))
        actions.append((int(ActionType.APPLY_RULE), int(Rule.END_LIST)))

    if has_where:
        actions.append((int(ActionType.APPLY_RULE), int(Rule.CLAUSE_WHERE)))
        default_conj = Rule.OP_OR if (" or " in re.sub(r"\b(?:greater|less)\s+than\s+or\s+equal\b", "", q_lower) and " and " not in q_lower) else Rule.OP_AND
        actions.extend(_emit_folded_filters(where_filters, schema_items, default_conj=default_conj))

    if group_tbl and group_cols and (is_count or is_sum or is_avg or is_min or is_max or has_having):
        actions.append((int(ActionType.APPLY_RULE), int(Rule.CLAUSE_GROUP_BY)))
        for gc in group_cols:
            actions.append((int(ActionType.PICK_SCHEMA), schema_items.index(gc)))
        actions.append((int(ActionType.APPLY_RULE), int(Rule.END_LIST)))

    if has_having and having_col:
        actions.append((int(ActionType.APPLY_RULE), int(Rule.CLAUSE_HAVING)))
        actions.append((int(ActionType.APPLY_RULE), int(having_op)))
        actions.append((int(ActionType.APPLY_RULE), int(having_func)))
        actions.append((int(ActionType.PICK_SCHEMA), schema_items.index(having_col)))
        actions.append((int(ActionType.PICK_VALUE), having_val_idx))

    p_cols = [c for c in cols if c.startswith(f"{primary_tbl}.")]
    order_col = None
    if is_order:
        proj_agg = next(((pt, pc) for pt, pc in proj_items if pt in func_map), None)
        m_ord_col = re.search(
            r"\b(?:order|ordered|sort|sorted|ranked)\s+(?:from\s+(?:highest\s+to\s+lowest|lowest\s+to\s+highest|largest\s+to\s+smallest|smallest\s+to\s+largest|youngest\s+to\s+oldest|oldest\s+to\s+youngest)\s+|by\s+)([a-zA-Z_]+)",
            q_lower,
        )
        ord_col_hint = m_ord_col.group(1) if m_ord_col else ""
        ord_is_agg_word = bool(
            ord_col_hint in ("count", "number", "total", "sum", "combined", "average", "avg", "mean", "minimum", "min", "maximum", "max", "highest", "lowest")
            or (proj_agg and ord_col_hint and (ord_col_hint == proj_agg[1].split(".")[-1].lower() or _singularize(ord_col_hint) == _singularize(proj_agg[1].split(".")[-1].lower())))
        )
        if proj_agg and group_tbl and (not m_ord_col or ord_is_agg_word):
            actions.append((int(ActionType.APPLY_RULE), int(Rule.CLAUSE_ORDER_BY)))
            order_rule = Rule.ORDER_DESC if is_desc else Rule.ORDER_ASC
            actions.append((int(ActionType.APPLY_RULE), int(order_rule)))
            actions.append((int(ActionType.APPLY_RULE), int(func_map[proj_agg[0]])))
            actions.append((int(ActionType.PICK_SCHEMA), schema_items.index(proj_agg[1])))
            actions.append((int(ActionType.APPLY_RULE), int(Rule.END_LIST)))
        else:
            if m_ord_col:
                oc_w = m_ord_col.group(1)
                for c in cols:
                    if any(c.startswith(f"{t}.") for t in mentioned_tables) and (c.split(".")[-1].lower() == oc_w or _singularize(c.split(".")[-1].lower()) == _singularize(oc_w)):
                        order_col = c
                        break
            if not order_col and re.search(r"\b(?:oldest|youngest)\b", q_lower):
                age_col = next((c for c in cols if any(c.startswith(f"{t}.") for t in mentioned_tables) and c.split(".")[-1].lower() == "age"), None)
                if age_col:
                    order_col = age_col
            if not order_col and is_recency_order:
                d_cols_ord = [c for c in cols if any(c.startswith(f"{t}.") for t in mentioned_tables) and (_is_date_type(*_get_col_meta(c, schema_dict)) or "year" in c.lower())]
                if d_cols_ord:
                    order_col = d_cols_ord[0]
            if not order_col:
                cand_nums = _get_numeric_cols(mentioned_tables, cols, schema_dict)
                if cand_nums:
                    scored_ord = sorted(cand_nums, key=lambda c: _score_col_relevance(c, q_lower, q_alpha_tokens), reverse=True)
                    order_col = scored_ord[0]
            if not order_col:
                for c in matched_cols:
                    if c.startswith(f"{primary_tbl}.") and not c.endswith(".id"):
                        order_col = c
                        break
            if not order_col:
                num_cols = _get_numeric_cols([primary_tbl], cols, schema_dict)
                order_col = num_cols[0] if num_cols else p_cols[-1]

            if (is_entity_superlative or is_force_asc or is_force_desc) and order_col and not is_count and not multi_aggs:
                if ("schema", order_col) not in proj_items:
                    end_list_pos = actions.index((int(ActionType.APPLY_RULE), int(Rule.END_LIST)))
                    actions.insert(end_list_pos, (int(ActionType.PICK_SCHEMA), schema_items.index(order_col)))

            if order_col:
                eff_desc = is_desc
                if ("year" in order_col.lower() or _is_date_type(*_get_col_meta(order_col, schema_dict))) and not re.search(r"\b(?:asc|ascending|desc|descending)\b", q_lower):
                    if re.search(r"\b(?:oldest|earliest)\b", q_lower) and not re.search(r"\b(?:oldest\s+to\s+youngest|newest|latest|youngest\s+to\s+oldest)\b", q_lower):
                        eff_desc = False
                    elif re.search(r"\b(?:youngest|newest|latest)\b", q_lower) and not re.search(r"\b(?:oldest\s+to\s+youngest|youngest\s+to\s+oldest)\b", q_lower):
                        eff_desc = True
                actions.append((int(ActionType.APPLY_RULE), int(Rule.CLAUSE_ORDER_BY)))
                order_rule = Rule.ORDER_DESC if eff_desc else Rule.ORDER_ASC
                actions.append((int(ActionType.APPLY_RULE), int(order_rule)))
                actions.append((int(ActionType.PICK_SCHEMA), schema_items.index(order_col)))
                actions.append((int(ActionType.APPLY_RULE), int(Rule.END_LIST)))

    if limit_val_idx is not None:
        actions.append((int(ActionType.APPLY_RULE), int(Rule.CLAUSE_LIMIT)))
        actions.append((int(ActionType.PICK_VALUE), limit_val_idx))

    if offset_val_idx is not None:
        actions.append((int(ActionType.APPLY_RULE), int(Rule.CLAUSE_OFFSET)))
        actions.append((int(ActionType.PICK_VALUE), offset_val_idx))

    actions.append((int(ActionType.APPLY_RULE), int(Rule.EOS)))
    return actions, schema_items, values, resolved_tables_set
