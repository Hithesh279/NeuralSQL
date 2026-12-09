"""In-memory SQLite execution sandbox, range validation, and Brain #1 SQL auditing."""

import re
import sqlite3
from typing import Any, Dict, List, Optional, Set, Tuple

import sqlglot
from sqlglot import exp

from data_generator import schema_dict_to_item_list
from database import extract_schema_value_index, sqlite_query_timeout
from preprocessor import (
    COMMON_ABBREVIATIONS,
    NATURAL_SYNONYM_STEMS,
    _singularize,
    extract_numeric_unit_hints,
)
from router import (
    _STOP_WORDS,
    _expand_query_abbreviations,
    _get_col_meta,
    _is_date_type,
    _is_numeric_type,
    check_construct_guards,
)


def create_sqlite_sandbox(schema_dict: Dict[str, Any]) -> sqlite3.Connection:
    """
    Creates an in-memory sqlite3 database populated with real SEED_DATA rows when available
    (or two distinct synthetic rows per table) so EG validates both syntax and query behavior.
    """
    conn = sqlite3.connect(":memory:")
    cursor = conn.cursor()

    seed_tables: Dict[str, List[Tuple[Any, ...]]] = {}
    try:
        from database import SEED_DATA
        db_key = (schema_dict.get("db_name") or "").strip().lower()
        if not db_key:
            sc_tbl_set = set(schema_dict.get("tables", {}).keys())
            db_key = next((k for k, v in SEED_DATA.items() if sc_tbl_set and sc_tbl_set == set(v.keys())), "")
        seed_tables = schema_dict.get("sample_rows") or SEED_DATA.get(db_key, {})
    except Exception:
        seed_tables = {}

    tables = schema_dict.get("tables", {})
    for t_name, t_info in tables.items():
        cols = t_info.get("columns", [])
        col_defs = []
        row1, row2 = [], []
        for idx_c, (c_name, c_type) in enumerate(cols):
            c_type_upper = c_type.upper()
            if "INT" in c_type_upper and "BOOL" not in c_type_upper:
                sql_t = "INTEGER"
                row1.append(1)
                row2.append(2 if idx_c == 0 else 10)
            elif "DECIMAL" in c_type_upper or "FLOAT" in c_type_upper or "REAL" in c_type_upper:
                sql_t = "REAL"
                row1.append(100.0)
                row2.append(250.0)
            elif "DATE" in c_type_upper:
                sql_t = "TEXT"
                row1.append("2023-01-01")
                row2.append("2024-06-01")
            elif "BOOL" in c_type_upper:
                sql_t = "INTEGER"
                row1.append(1)
                row2.append(0)
            else:
                sql_t = "TEXT"
                row1.append("sample")
                row2.append("sample_2")
            col_defs.append(f'"{c_name}" {sql_t}')

        create_sql = f'CREATE TABLE IF NOT EXISTS "{t_name}" ({", ".join(col_defs)})'
        cursor.execute(create_sql)

        rows_to_ins = seed_tables.get(t_name) if isinstance(seed_tables, dict) else None
        if rows_to_ins:
            q_marks = ", ".join(["?"] * len(cols))
            for r_tup in rows_to_ins[:25]:
                if len(r_tup) == len(cols):
                    try:
                        cursor.execute(f'INSERT INTO "{t_name}" VALUES ({q_marks})', r_tup)
                    except Exception:
                        pass
        else:
            q_marks = ", ".join(["?"] * len(cols))
            for r_tup in (tuple(row1), tuple(row2)):
                try:
                    cursor.execute(f'INSERT INTO "{t_name}" VALUES ({q_marks})', r_tup)
                except Exception:
                    pass

    conn.commit()
    return conn


def execute_dry_run_with_rows(conn: sqlite3.Connection, sql: str) -> Tuple[bool, Optional[str], int]:
    """Dry-runs SQL inside a savepoint and returns `(success, error_message, row_count)`."""
    cursor = conn.cursor()
    cursor.execute("SAVEPOINT eg_sandbox")
    success = False
    err_msg = None
    row_count = 0

    try:
        sql_strip = sql.strip().rstrip(";")
        with sqlite_query_timeout(conn):
            if sql_strip.upper() in ("BEGIN", "COMMIT", "ROLLBACK"):
                success = True
            elif sql_strip.upper().startswith("TRUNCATE TABLE"):
                t_name = sql_strip.split()[-1].strip('"')
                cursor.execute(f'DELETE FROM "{t_name}"')
                success = True
            else:
                cursor.execute(sql_strip)
                if sql_strip.upper().startswith("SELECT") or sql_strip.upper().startswith("WITH"):
                    fetched = cursor.fetchall()
                    row_count = len(fetched)
                success = True
    except Exception as e:
        success = False
        err_msg = str(e)
    finally:
        cursor.execute("ROLLBACK TO eg_sandbox")
        cursor.execute("RELEASE SAVEPOINT eg_sandbox")

    return success, err_msg, row_count


def execute_dry_run(conn: sqlite3.Connection, sql: str) -> Tuple[bool, Optional[str]]:
    """
    Dry-runs a SQL query inside a rolled-back savepoint so DDL/DML mutations are safe.
    Returns (success: bool, error_message: Optional[str]).
    """
    ok, err, _ = execute_dry_run_with_rows(conn, sql)
    return ok, err


def is_vacuous_range_predicate(
    cmp_node: exp.Expression,
    val: float,
    col_stat: Optional[Dict[str, Any]],
    countable_hint: bool = False,
) -> bool:
    """Detects implausible threshold comparisons against live numeric column min/max bounds."""
    if not col_stat:
        return False
    col_min = col_stat.get("min")
    col_max = col_stat.get("max")
    if (
        countable_hint
        and isinstance(cmp_node, (exp.GT, exp.GTE))
        and isinstance(col_min, (int, float))
        and 0 < val <= 20
        and col_min >= val * 10
    ):
        return True
    if (
        isinstance(cmp_node, (exp.LT, exp.LTE, exp.GT, exp.GTE))
        and isinstance(col_max, (int, float))
        and col_max > 0
        and val >= col_max * 10
    ):
        return True
    return False


def has_range_or_metric_mismatch(sql: str, question: str, col_stats: Dict[str, Dict[str, Any]]) -> List[str]:
    """Detects live column-range mismatches, bare aggregate answers, SUM vs COUNT, and truncated month formats."""
    if not (sql or "").strip().lower().startswith(("select", "with")):
        return []
    issues: List[str] = []
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return ["parse_error"]

    q = (question or "").lower()
    countable_hint = bool(re.search(r"\b(?:at\s+least|more\s+than|over|flights|employees|accounts|orders|reviews|patients|movies|bookings|tickets)\b", q))
    if col_stats:
        alias_to_tbl = {(t.alias or t.name).lower(): t.name.lower() for t in tree.find_all(exp.Table) if t.name}
        single_tbl = next(iter(alias_to_tbl.values())) if len(set(alias_to_tbl.values())) == 1 else ""
        for cmp_node in tree.find_all((exp.GTE, exp.GT, exp.LTE, exp.LT)):
            col = cmp_node.find(exp.Column)
            lit = cmp_node.find(exp.Literal)
            if col and lit and lit.is_number:
                try:
                    val = float(lit.this)
                except Exception:
                    continue
                t_key = alias_to_tbl.get((col.table or "").lower(), (col.table or "").lower()) or single_tbl
                key = f"{t_key}.{col.name}".lower() if t_key else None
                st = col_stats.get(key) if key else None
                if is_vacuous_range_predicate(cmp_node, val, st, countable_hint=countable_hint):
                    issues.append(f"range_mismatch:{key}={val}_vs_bounds_{st.get('min')}_{st.get('max')}")

    is_scalar_agg_ask = bool(re.match(r"^\s*(?:what\s+is|compute|calculate|get|find|show|give|display)?\s*(?:me\s+)?(?:the\s+)?(?:total|combined|average|avg|mean|sum|min|minimum|max|maximum|count|number\s+of)\b", q))
    if not is_scalar_agg_ask and re.search(r"\b(?:who|which|names?\s+of|titles?\s+of|more\s+\w+\s+than|higher\s+\w+\s+than|greater\s+than)\b", q):
        selects = list(tree.find_all(exp.Select))
        if selects:
            top_exprs = selects[0].expressions
            if len(top_exprs) == 1:
                inner_expr = top_exprs[0].unalias() if hasattr(top_exprs[0], "unalias") else top_exprs[0]
                if isinstance(inner_expr, (exp.Avg, exp.Sum, exp.Min, exp.Max)):
                    issues.append("bare_aggregate_for_entity_question")

    if re.search(r"\b(?:(?:tickets|units|items|seats)\s+(?:were\s+)?sold|total\s+quantity|combined\s+salari|total\s+revenue)\b", q):
        if "SUM(" not in (sql or "").upper():
            issues.append("missing_sum_for_quantity")

    if re.search(r"\b(?:month|monthly|month[\-\s]by[\-\s]month|year\s+and\s+month|year-month)\b", q):
        if "'%Y'" in (sql or "") and "'%Y-%m'" not in (sql or ""):
            issues.append("truncated_month_granularity")

    return issues


_LEXICAL_STOPWORDS = {
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "with", "by", "from",
    "is", "are", "was", "were", "be", "been", "have", "has", "had", "do", "does",
    "did", "who", "what", "which", "where", "when", "how", "many", "much", "show",
    "list", "find", "get", "give", "me", "all", "every", "each", "their", "them",
    "that", "this", "those", "these", "and", "or", "not", "than", "more", "less",
    "most", "least", "only", "also", "just", "any", "there", "number", "count",
    "fetch", "retrieve", "display", "return", "name", "names", "title", "titles",
    "active", "available", "total", "combined", "unique", "distinct", "min", "max",
    "avg", "average", "sum", "over", "under", "above", "below", "between", "before",
    "after", "during", "since", "higher", "lower", "greater", "fewer", "longer",
    "shorter", "larger", "smaller", "bigger", "older", "younger", "running", "located",
    "positioned", "holding", "working", "paid", "made", "used", "using", "based", "medical",
}


def brain1_token_coverage(question: str, sql: str, db_id: str, schema_dict: Dict[str, Any]) -> float:
    """Checks what fraction of schema-relevant domain words in `question` appear in Brain #1 SQL."""
    schema_word_set: Set[str] = set()
    schema_id_set: Set[str] = set()
    for t_n, info in schema_dict.get("tables", {}).items():
        tl = t_n.lower()
        schema_id_set.add(tl)
        for p in re.findall(r"[a-z]+", tl):
            schema_word_set.add(p)
            schema_word_set.add(_singularize(p))
        for c_n, _ in info.get("columns", []):
            cl = c_n.lower()
            schema_id_set.add(cl)
            for p in re.findall(r"[a-z]+", cl):
                schema_word_set.add(p)
                schema_word_set.add(_singularize(p))

    q_words = [
        w for w in re.findall(r"[a-z]{3,}", (question or "").lower())
        if w not in _LEXICAL_STOPWORDS and w != (db_id or "").lower()
    ]
    if not q_words:
        return 1.0

    def _is_domain_word(w: str) -> bool:
        ws = _singularize(w)
        syn = NATURAL_SYNONYM_STEMS.get(w) or COMMON_ABBREVIATIONS.get(w) or ""
        if w in schema_word_set or ws in schema_word_set or (syn and syn in schema_word_set):
            return True
        if len(w) >= 5 and any(sw.startswith(w[:5]) for sw in schema_word_set):
            return True
        return False

    domain_words = [w for w in q_words if _is_domain_word(w)]
    if not domain_words:
        return 0.5
    sql_low = (sql or "").lower()
    sql_words = set(re.findall(r"[a-z_]+", sql_low))
    for tok in list(sql_words):
        for p in tok.split("_"):
            if p:
                sql_words.add(p)
                sql_words.add(_singularize(p))
    _COV_ABBREV = {
        "department": "dept", "departments": "dept",
        "organization": "org", "organizations": "org",
        "employee": "emp", "employees": "emp",
    }
    covered = 0
    for w in domain_words:
        ws = _singularize(w)
        syn = NATURAL_SYNONYM_STEMS.get(w) or COMMON_ABBREVIATIONS.get(w) or _COV_ABBREV.get(w) or ""
        if (
            w in sql_words
            or ws in sql_words
            or (syn and (syn in sql_words or f"{syn}_id" in sql_words))
            or (len(w) >= 5 and any(sw.startswith(w[:5]) for sw in sql_words))
        ):
            covered += 1
    return covered / len(domain_words)


_AUDIT_STOP_WORDS = {
    "who", "what", "which", "where", "when", "how", "many", "much", "does", "did", "do",
    "has", "have", "had", "are", "was", "were", "is", "be", "been", "being", "will", "would",
    "the", "a", "an", "all", "every", "each", "any", "some", "company", "database", "system",
    "currently", "already", "yet", "still", "ever", "together", "combined", "across", "overall",
    "alongside", "recorded", "assigned", "based", "located", "working", "using", "held", "taken",
    "placed", "made", "given", "received", "worth", "named", "called", "titled", "show", "find",
    "list", "get", "select", "give", "name", "tell", "display", "retrieve", "fetch", "identify",
    "compute", "calculate", "count", "rank", "sort", "order", "return", "per", "for", "from",
    "with", "without", "into", "onto", "than", "only", "just", "also", "between", "among",
    "within", "both", "neither", "either", "not", "never", "zero", "none", "more", "less",
    "most", "least", "over", "under", "above", "below", "at", "on", "in", "to", "by", "of",
    "and", "or", "their", "they", "them", "its", "our", "his", "her", "those", "these", "that",
    "this", "people", "staff", "members", "items", "entries", "records", "rows", "dollars",
    "percent", "percentage", "descending", "ascending", "asc", "desc", "unique", "distinct",
    "single", "multiple", "same", "first", "last", "second", "third", "fourth", "fifth",
    "highest", "lowest", "largest", "smallest", "biggest", "oldest", "youngest", "cheapest",
    "priciest", "longest", "shortest", "fastest", "slowest", "heaviest", "lightest", "average",
    "avg", "mean", "sum", "total", "min", "max", "minimum", "maximum", "number", "count",
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "me", "we",
    "sell", "paid", "earn", "earns", "earning", "make", "makes", "making", "remain", "kept",
    "during", "having", "fewer", "lower", "longer", "higher", "greater", "smaller", "larger",
    "shorter", "older", "younger", "bigger", "wider", "deeper", "heavier", "lighter", "earlier",
    "later", "before", "after", "since", "until", "through", "holding", "taking", "place",
    "positioned", "dispatched", "published", "occurring", "occurred", "employing", "workers",
    "reporting", "directly", "including", "empty", "even", "booked", "estimated", "computed",
    "hired", "sold", "whom", "whose", "being", "used", "strictly", "months", "month", "years",
    "year", "days", "day", "january", "february", "march", "april", "june", "july", "august",
    "september", "october", "november", "december",
    "sorted", "running", "cumulative", "chronologically", "chronological", "appearing",
    "spanning", "transaction", "start", "new", "letter", "character", "word", "substring", "digit",
    "pairs", "first", "second", "working",
}


def _audit_brain1_sql(
    question: str,
    sql: str,
    schema_dict: Dict[str, Any],
    db_matches: List[Dict[str, Any]],
    values: List[Any],
    conn: Optional[sqlite3.Connection] = None,
) -> List[str]:
    """
    Audits a Brain #1 candidate for groundedness, unit alignment, construct completeness,
    and domain-word coverage. Any violation triggers demotion to Brain #2 (Qwen 1.5B).
    """
    if re.match(r"^\s*(?:BEGIN|COMMIT|ROLLBACK|SAVEPOINT)\b", sql or "", re.I):
        return []
    issues = check_construct_guards(question, sql)
    q_low = (question or "").lower()
    s_low = (sql or "").lower()
    if ("left join" in s_low) and re.search(r"\b(?:including|even\s+if)\b", q_low):
        issues = [t for t in issues if t != "missing_negation"]

    m_wh = re.search(r"\b(?:WHERE|HAVING)\b(.*)$", sql or "", flags=re.I | re.S)
    known_vals: set = set()
    if m_wh:
        cond_part = m_wh.group(1)
        known_vals = {str(m.get("value", "")).strip().lower() for m in (db_matches or [])}
        db_name_hint = schema_dict.get("db_name")
        try:
            from database import SEED_DATA
            if not db_name_hint:
                sc_tbls = set(schema_dict.get("tables", {}).keys())
                for k_db, s_tbls in SEED_DATA.items():
                    if sc_tbls and sc_tbls.issubset(set(s_tbls.keys())):
                        db_name_hint = k_db
                        break
            for _, _, ev in extract_schema_value_index(schema_dict, db_name=db_name_hint):
                known_vals.add(str(ev).strip().lower())
            if db_name_hint and db_name_hint in SEED_DATA:
                for rows_t in SEED_DATA[db_name_hint].values():
                    for row_vals in rows_t:
                        for cell in row_vals:
                            if isinstance(cell, str):
                                known_vals.add(cell.strip().lower())
        except Exception:
            pass
        if conn is not None:
            try:
                for tn in schema_dict.get("tables", {}):
                    for r in conn.execute(f"SELECT * FROM {tn} LIMIT 25").fetchall():
                        for cell in r:
                            if isinstance(cell, str):
                                known_vals.add(cell.strip().lower())
            except Exception:
                pass

        for m_lit in re.finditer(r"'([^']+)'", cond_part):
            lit = m_lit.group(1).strip()
            lit_l = lit.lower()
            if re.match(r"^\d{4}(?:-\d{2}(?:-\d{2})?)?%?$", lit_l):
                continue
            was_quoted = (f"'{lit_l}'" in q_low or f'"{lit_l}"' in q_low)
            if was_quoted:
                continue
            if "%" in lit_l:
                core_l = lit_l.strip("%")
                if core_l and core_l in q_low and (" " not in core_l or any(core_l in kv for kv in known_vals)):
                    continue
            if lit_l in known_vals or any(lit_l == kv for kv in known_vals):
                continue
            if lit and lit[0].isupper() and lit_l not in _AUDIT_STOP_WORDS and re.search(rf"\b{re.escape(lit)}\b", question or ""):
                continue
            if known_vals:
                issues.append(f"ungrounded_literal:{lit}")

    uh = extract_numeric_unit_hints(question)
    if uh["age_vals"] and not any(k in s_low for k in (".age", " age", "birth_year", "birth_date")):
        issues.append("age_unit_mismatch")
    if uh["star_vals"] and not any(k in s_low for k in (".rating", " rating", ".score", " score")):
        issues.append("star_unit_mismatch")
    if uh["stock_vals"] and not any(k in s_low for k in ("stock", "qty")):
        issues.append("stock_unit_mismatch")
    if re.search(r"\b(?:million|billion)\b", q_low) and any(
        isinstance(v, (int, float)) and 0 < abs(v) < 1000 and str(int(v)) in s_low for v in values
    ):
        issues.append("scale_unit_mismatch")
    if re.search(r"\b(?:combined\s+salaries|total\s+payroll)\b", q_low) and "salaries." in s_low and "employees.salary" in " ".join(schema_dict_to_item_list(schema_dict)).lower():
        issues.append("wrong_salaries_table")
    if re.search(r"\b(?:do\s+not|does\s+not|don't|doesn't)\s+report\s+to\b|\bno\s+manager\b", q_low) and "is null" not in s_low:
        if not ("left join" in s_low and re.search(r"\b(?:including|even\s+if)\b", q_low)):
            issues.append("wrong_self_fk_direction")

    if re.search(r"\b([A-Za-z0-9_]+)\s+or\s+([A-Za-z0-9_]+)\b", q_low):
        m_or_lit = re.search(r"\b([A-Za-z][A-Za-z0-9_-]{2,})\s+or\s+([A-Za-z][A-Za-z0-9_-]{2,})\b", question or "")
        if m_or_lit:
            w1, w2 = m_or_lit.group(1).lower(), m_or_lit.group(2).lower()
            stop_or = {"more", "less", "lower", "higher", "older", "younger", "earlier", "later", "fewer", "greater", "equal", "both", "either", "none", "zero", "before", "after"}
            if w1 not in stop_or and w2 not in stop_or:
                if (w1 in s_low) ^ (w2 in s_low) or ("where" not in s_low):
                    issues.append("missing_or_branch")

    q_words = [w for w in re.findall(r"[a-z]{3,}", q_low) if w not in _AUDIT_STOP_WORDS and w not in _STOP_WORDS]
    db_name_w = (schema_dict.get("db_name") or "").strip().lower()
    q_words = [w for w in q_words if w != db_name_w]
    if len(q_words) >= 4:
        s_ident_low = s_low
        grounded = 0
        for w in q_words:
            ws = _singularize(w)
            w_stem = w[:4] if len(w) >= 5 else w
            syn = NATURAL_SYNONYM_STEMS.get(w) or COMMON_ABBREVIATIONS.get(w) or ""
            if (
                w in s_ident_low
                or ws in s_ident_low
                or (len(w_stem) >= 4 and w_stem in s_ident_low)
                or (syn and syn in s_ident_low)
                or any(w in str(m.get("value", "")).lower() or w in str(m.get("column", "")).lower() for m in (db_matches or []))
                or any(w in kv for kv in known_vals)
            ):
                grounded += 1
        ungrounded = len(q_words) - grounded
        if ungrounded >= 2 and (grounded / len(q_words) < 0.45):
            issues.append(f"low_coverage:{grounded}/{len(q_words)}")

    m_sel_id = re.match(r"^\s*select\s+(?:distinct\s+)?([a-z_][a-z0-9_]*)\.id\s+from\b", s_low)
    if m_sel_id and not re.search(r"\b(?:id|ids|identifier|code|number)\b", q_low):
        sel_tbl = m_sel_id.group(1)
        tbl_cols = [c[0].lower() for c in schema_dict.get("tables", {}).get(sel_tbl, {}).get("columns", [])]
        if any(any(w in cn for w in q_words) and cn != "id" for cn in tbl_cols):
            issues.append("selected_id_over_descriptor")

    for hm in (db_matches or []):
        hv = str(hm.get("value", "")).strip()
        if hv and hv.lower() not in s_low:
            issues.append(f"missing_db_value:{hv}")
    if re.search(r"\b(?:distinct\s+pairs|pairs\s+of)\b", q_low) and re.search(r"\bjoin\b", s_low) is None:
        issues.append("missing_self_join_pairs")
    if re.search(r"\bwith\s+the\s+(?:most|fewest|highest|lowest|largest|smallest)\b", q_low) and "group by" in s_low and "order by" not in s_low:
        issues.append("missing_group_order_limit")

    return issues


def _constraint_missing_count(
    sql_text: str,
    question: str,
    schema_dict: Dict[str, Any],
    db_matches_for_q: List[Dict[str, Any]],
    values: List[Any],
) -> int:
    s_low = (sql_text or "").lower()
    s_flat = s_low.replace(" ", "")
    q_exp_l = _expand_query_abbreviations(question).lower()
    missing = 0
    if re.match(r"^\s*update\s+", q_exp_l) and not s_low.lstrip().startswith("update"):
        missing += 3
    if re.match(r"^\s*delete\s+", q_exp_l) and not s_low.lstrip().startswith("delete"):
        missing += 3
    has_neg_q = bool(re.search(r"\b(?:not|never|without|except|excluding|neither|nor)\b", q_exp_l))
    if has_neg_q:
        has_neg_sql = any(tok in s_low for tok in ("!=", "<>", " not ", "is null", "except", "= 0")) or ("having max(" in s_low and "<=" in s_low)
        if not has_neg_sql:
            missing += 2
    if re.search(r"\b(?:how many|count|number of)\s+(?:the\s+)?(?:distinct|unique)\b", q_exp_l):
        if "count(distinct" not in s_flat:
            missing += 2
    is_left_zero_q = bool(re.search(r"\b(?:left\s+join|including\s+empty|even\s+(?:if|with)\s+(?:none|zero|0)|(?:including|with)\s+[^.]{0,35}\b(?:0|zero)\b|(?:using|with|default(?:ing)?\s+to)\s+(?:0|zero)\s+(?:for|if|when)\b)", q_exp_l))
    if is_left_zero_q and "left join" not in s_low:
        missing += 2
    if re.search(r"\b(?:starts?\s+with|starting\s+with|begins?\s+with|beginning\s+with|ends?\s+with|ending\s+with|contains?|containing)\b", q_exp_l) and " like " not in s_low and " glob " not in s_low:
        missing += 2
    if re.search(r"\b(?:older than|younger than|cheaper than|longer than|shorter than|faster than|slower than|larger than|smaller than|earlier than|later than|greater than|higher than|lower than|less than|more than|fewer than|exceeds?|exceeding|above|below|at least|at most|or more|or higher|or greater|or less|or lower|or fewer|on or after|in or after|on or before|in or before)\b", q_exp_l):
        if not any(tok in s_low for tok in (">", "<", "between", "order by", "not in")):
            missing += 2
        elif "never " in q_exp_l and "more than" in q_exp_l and "<=" in s_low and "having max(" in s_low:
            pass
    if re.search(r"\b(?:order(?:ed)?\s+by|sort(?:ed)?\s+by|ranked\s+by|(?:top\s+\d+|rank).*?\bbased\s+on)\b", q_exp_l) and "order by" not in s_low:
        missing += 2
    if re.search(r"\b(?:2nd|second|3rd|third|4th|fourth|5th|fifth|second-level)\b", q_exp_l) and not any(tok in s_low for tok in ("offset", "row_number", "dense_rank", "rank(", "join creators gm", "join")):
        missing += 2
    if re.search(r"\b(?:cte|ctes|multi[\s\-]cte|with order totals|with route counts|compute .+,\s*then list)\b", q_exp_l) or re.match(r"^\s*with\s+[a-z_]+\s+(?:totals|counts|wins)\s+per\b", q_exp_l):
        if not s_low.lstrip().startswith("with "):
            missing += 2
    if re.search(r"\b(?:window\s+function|row_number|row\s+numbers?|dense_rank|dense\s+rank|rank\(|over\s*\(|partition\s+by|running\s+(?:total|count|sum|balance)|cumulative|lag\b|lead\b|previous\s+\w+\s+\w+|next\s+\w+\s+\w+|share\s+percentage|percentage\s+share|difference\s+between\s+their\s+\w+\s+and)\b", q_exp_l):
        if " over " not in s_low and " over(" not in s_low:
            missing += 2
    if re.search(r"\brow[\s_]?number\b", q_exp_l) and "row_number" not in s_low:
        missing += 2
    if re.search(r"\bdense[\s_]?rank\b", q_exp_l) and "dense_rank" not in s_low:
        missing += 2
    if re.search(r"(?<![a-z_])rank\s*\(", q_exp_l) and not re.search(r"(?<![a-z_])rank\s*\(", s_low):
        missing += 2
    if re.search(r"\b(?:using\s+lag|lag\s*\()", q_exp_l) and "lag(" not in s_low:
        missing += 2
    if re.search(r"\b(?:using\s+lead|lead\s*\()", q_exp_l) and "lead(" not in s_low:
        missing += 2
    if re.search(r"\b(?:classify|label|categorize)\b.+\b(?:to\b.+?\bas\b|when\b|\bas\b.+\bas\b)", q_exp_l) and "case when" not in s_low:
        missing += 2
    if re.search(r"\b(?:odd\s+number|even\s+number|divisible\s+by\s+\d+)\b", q_exp_l) and "%" not in s_low:
        missing += 2
    if re.search(r"\b(?:percentage|ratio)\b|\b(?:what|compute|calculate)\s+(?:the\s+)?percent\b", q_exp_l) and "/" not in s_low:
        missing += 2
    if re.search(r"\b(?:sales?\s+revenue|total\s+revenue|quantity\s*\*\s*unit_price|price\s*\*\s*(?:qty|quantity)|seats_used\s+exceeds\s+\d+%)\b", q_exp_l) and "*" not in s_low and "/" not in s_low:
        missing += 2
    if re.search(r"\b(?:year-month|month[\s\-]?wise|year[\s\-]?wise|per month|each month|per year|strftime)\b", q_exp_l) and "strftime" not in s_low:
        missing += 2
    if re.search(r"\b(?:domain|after @|first name|longer than \d+ char|fewer than \d+ char|at least \d+ char|longest title|exceeds \d+ char|length\s*(?:is\s*(?:strictly\s*)?)?(?:<=|>=|<|>|exceeds|greater)|by\s+length\s+of|whose\s+\w+\s+mentions|more than \d+ words|contains a number|decade|even years)\b", q_exp_l):
        if not any(fn in s_low for fn in ("length(", "substr(", "instr(", "replace(", "glob", "like '%", "% 2", "/ 10")):
            missing += 2
    if re.search(r"\bpairs?\s+of\b.+\bsame\b|\bhave\s+the\s+same\b", q_exp_l) and "<" not in s_low and "having" not in s_low:
        missing += 2
    if re.search(r"\bmultiple\s+[a-zA-Z_]+\b", q_exp_l) and "having" not in s_low and "distinct" not in s_low:
        missing += 2
    if re.search(r"\b(?:summing|sum\s+of)\b", q_exp_l) and not re.search(r"\b(?:average|avg|mean)\b", q_exp_l) and "avg(" in s_low:
        missing += 2
    if re.match(r"^\s*(?:update|increase|decrease|raise|reduce|boost|cut)\s+", q_exp_l) and not s_low.lstrip().startswith("update "):
        missing += 3
    if re.match(r"^\s*delete\s+", q_exp_l) and not s_low.lstrip().startswith("delete "):
        missing += 3
    if (re.search(r"\bintersect\b", q_exp_l) or re.search(r"\bwho\s+(?:both|\w+\s+both)\b", q_exp_l)) and "intersect" not in s_low:
        missing += 2
    if re.search(r"\b(?:except|but\s+no|but\s+never)\b", q_exp_l) and "except" not in s_low and "not in" not in s_low and "not exists" not in s_low:
        missing += 2
    if re.search(r"\b(?:enrolled in all|starred in all|competed in every|reviewed every|bought every|borrowed every|at every branch|all of whose|whose\s+[a-zA-Z_]+\s+all|whose\s+entire\s+filmography|where\s+(?:every|all|no)\s+[a-zA-Z_]+(?:\s+[a-zA-Z_]+)*\s+(?:is|are|was|were|has|have|earns?|cost)|everyone\s+in|anyone\s+in)\b", q_exp_l):
        if "having" not in s_low and "(select" not in s_flat and "not exists" not in s_low:
            missing += 2
    if re.search(r"\b(?:their\s+own|their\s+(?:department|team|album|channel|author|priority|senior)|that\s+genre)\b", q_exp_l) and s_low.count("select") < 2 and "<>" not in s_low and "!=" not in s_low and " join " not in s_low:
        missing += 2
    if re.match(r"^\s*(?:update|delete)\b", q_exp_l) and re.search(r"\b(?:in\s*\(\s*select|for\s+products\s+priced|linked\s+to|authored\s+by)\b", q_exp_l) and "(select" not in s_flat:
        missing += 2
    if re.search(r"\b(?:grand-mentor|manager is inactive|unverified mentee|joined earlier than their manager|reporting\s+(?:directly\s+)?to|direct\s+reports?|junior\s+agents|exceeds \d+%|sla_hours|differs?\s+from|different\s+[a-zA-Z_]+\s+than|matches\s+their)\b", q_exp_l) and s_low.count("select") < 2 and "<>" not in s_low and "!=" not in s_low and "*" not in s_low and "join" not in s_low:
        missing += 2
    if (
        re.search(r"\bcount\b.+\b(?:>=|<=|>|<|at\s+least|at\s+most|more\s+than|less\s+than|under|below|above|over)\b.+\bvs\b|\b(?:vs|versus)\s+(?:non[\s\-]|other\b|open\b|inactive\b|unreturned\b|unsold\b|undelivered\b)", q_exp_l)
    ):
        if "case when" not in s_low and not ("group by" in s_low and "compare" in q_exp_l):
            missing += 2
    elif re.search(r"\b(?:vs|versus)\b", q_exp_l) and "case when" not in s_low and "group by" not in s_low:
        missing += 2
    if re.search(r"\bspread\s*\(\s*max\s*-\s*min\s*\)|\bdifference\s+between\s+highest\b", q_exp_l) and "-" not in s_low:
        missing += 2
    if re.search(r"\brounded\s+to\s+\d+\s+decimal\b", q_exp_l) and "round(" not in s_low:
        missing += 2
    if ("origin" in q_exp_l or "departing" in q_exp_l) and ("destination" in q_exp_l or "arriving" in q_exp_l) and s_low.count("airports") < 2 and "p_orig" not in s_low and "p_dest" not in s_low:
        missing += 2
    if re.search(r"\bhow\s+many\s+distinct\b", q_exp_l) and "distinct" not in s_low:
        missing += 2
    if "case when" not in s_low and not any(sep in s_low for sep in (" or ", " intersect ", " union ", " except ")):
        _eq_vals: Dict[str, Set[str]] = {}
        for _mc in re.finditer(r"([a-zA-Z_]+\.[a-zA-Z_]+)\s*=\s*'([^']*)'", s_low):
            _eq_vals.setdefault(_mc.group(1), set()).add(_mc.group(2))
        if any(len(vs) > 1 for vs in _eq_vals.values()):
            missing += 3
    for m_bad_str in re.finditer(r"([a-zA-Z_]+\.[a-zA-Z_]+)\s*(?:>=|<=|>|<)\s*'[^']*'", sql_text):
        col_ref = m_bad_str.group(1)
        cname_b, ctype_b = _get_col_meta(col_ref, schema_dict)
        if not _is_numeric_type(ctype_b) and not _is_date_type(cname_b, ctype_b):
            missing += 2
    if re.match(r"^\s*(?:find|show|list)\s+(?:all\s+)?[a-zA-Z_]+\s+(?:with|whose|paid|earning)\b", q_exp_l) and re.search(r"\b(?:more|higher|less|lower|beats|exceeds)\b", q_exp_l):
        if re.match(r"^\s*select\s+(?:avg|sum|min|max)\s*\(", s_low) and "group by" not in s_low:
            missing += 3
    if any(bad_lit in s_low for bad_lit in (" = 'with'", " = 'as'", " = 'matches'", " = 'differs'", " = 'exclude'", " = 'retrieve'", " = 'fetch'", " = 'display'", " = 'identify'", " = 'combine'", " = 'options'", " = 'levels'", " = 'labels'", " = 'groups'", " = 'divisible'", ".is_resolved = 'resolved'")):
        missing += 3
    for hm in db_matches_for_q:
        if hm["value"].lower() not in s_low:
            missing += 1
    sql_num_tokens = set(re.findall(r"(?<![A-Za-z0-9_.])\d+(?:\.\d+)?(?![A-Za-z0-9_])", s_low))
    for val_item in values:
        if isinstance(val_item, (int, float)) and not isinstance(val_item, bool):
            if is_left_zero_q and val_item == 0:
                continue
            cand_variants = []
            for div in (1.0, 1e3, 1e6, 1e9):
                v_scaled = float(val_item) / div
                if div == 1.0 or (abs(v_scaled) >= 0.01 and abs(val_item) >= div * 0.5):
                    s_v = str(int(v_scaled)) if v_scaled.is_integer() else str(round(v_scaled, 6)).rstrip("0").rstrip(".")
                    cand_variants.append(s_v)
            if any(sv in sql_num_tokens or sv in s_low for sv in cand_variants):
                continue
            s_num = cand_variants[0] if cand_variants else str(val_item)
            frac_s = str(round(float(val_item) / 100.0, 6)).rstrip("0").rstrip(".")
            dec_s = str(round(1.0 - float(val_item) / 100.0, 6)).rstrip("0").rstrip(".")
            inc_s = str(round(1.0 + float(val_item) / 100.0, 6)).rstrip("0").rstrip(".")
            if (f"{s_num}%" in q_exp_l or re.search(rf"\b{re.escape(s_num)}\s*(?:%|percent)\b", q_exp_l)) and any(fs in s_low or fs.lstrip("0") in s_low for fs in (frac_s, dec_s, inc_s)):
                continue
            missing += 1
    return missing
