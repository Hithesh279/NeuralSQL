import json
import os
import shutil
import sqlite3
import sys
import textwrap
from typing import Any, Dict, List

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from data_generator import SCHEMAS
from database import BUILTIN_DISPLAY_NAMES, SEED_DATA, quote_ident

GLOSSARY_PATH = os.path.join(PROJECT_ROOT, "schema_descriptions.json")
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "web_static", "data", "schemas.json")
PY_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "web_static", "py")

BRAIN1_ASSET_FILES = [
    "preprocessor.py",
    "ast_grammar.py",
    "synthesizers.py",
    "router.py",
    "sandbox_audit.py",
    "schema_descriptions.json",
]

BRAIN1_ENTRY_SOURCE = textwrap.dedent('''\
import json
import os
import re
import sqlite3
import sys
import time
import types
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Tuple


_DB_VALUE_SKIP_WORDS = {
    "a", "an", "the", "in", "on", "at", "by", "to", "of", "for", "with", "from",
    "is", "are", "was", "were", "be", "or", "and", "not", "no", "yes", "all",
    "new", "old", "high", "low", "top", "big", "small", "active", "inactive",
}

_MODULES: Dict[str, Any] = {}


def _quote_ident(identifier: str) -> str:
    return '"' + str(identifier).replace('"', '""') + '"'


def _schema_dict_to_item_list(schema_dict: Dict[str, Any]) -> List[str]:
    items: List[str] = []
    tables = schema_dict.get("tables", {})
    for t_name, t_info in sorted(tables.items()):
        items.append(t_name)
        for col_name, _ in t_info.get("columns", []):
            items.append(f"{t_name}.{col_name}")
    return items


@contextmanager
def _sqlite_query_timeout(conn: sqlite3.Connection, timeout_sec: Optional[float] = 3.0):
    t_limit = 3.0 if timeout_sec is None else max(0.0, float(timeout_sec))
    if t_limit <= 0.0:
        yield
        return
    deadline = time.monotonic() + t_limit

    def _progress_handler() -> int:
        return 1 if time.monotonic() > deadline else 0

    conn.set_progress_handler(_progress_handler, 10000)
    try:
        yield
    finally:
        try:
            conn.set_progress_handler(None, 0)
        except Exception:
            pass


def _extract_schema_value_index(
    schema_dict: Dict[str, Any],
    db_name: Optional[str] = None,
    conn: Optional[sqlite3.Connection] = None,
) -> List[Tuple[str, str, str]]:
    tables = schema_dict.get("tables", {})
    if not tables:
        return []

    rows_by_table: Dict[str, List[Tuple[str, str]]] = {}

    if conn is not None:
        cur = conn.cursor()
        for t_name, t_info in tables.items():
            t_rows: List[Tuple[str, str]] = []
            for c_name, c_type in t_info.get("columns", []):
                c_up = str(c_type).upper()
                if any(k in c_up for k in ("INT", "DECIMAL", "FLOAT", "REAL", "DOUBLE", "NUMERIC", "BOOL")):
                    continue
                try:
                    cur.execute(
                        f"SELECT DISTINCT {_quote_ident(c_name)} FROM {_quote_ident(t_name)} "
                        f"WHERE {_quote_ident(c_name)} IS NOT NULL LIMIT 200"
                    )
                    for (val,) in cur.fetchall():
                        if isinstance(val, str):
                            t_rows.append((c_name, val))
                except Exception:
                    continue
            if t_rows:
                rows_by_table[t_name] = t_rows
    elif isinstance(schema_dict.get("sample_rows"), dict):
        for t_name, t_info in tables.items():
            cols = t_info.get("columns", [])
            s_rows = schema_dict["sample_rows"].get(t_name, [])
            t_rows = []
            for row in s_rows:
                for col_idx, (c_name, c_type) in enumerate(cols):
                    if col_idx >= len(row):
                        continue
                    val = row[col_idx]
                    c_up = str(c_type).upper()
                    if isinstance(val, str) and not any(k in c_up for k in ("BOOL", "DATE", "TIME")):
                        t_rows.append((c_name, val))
            if t_rows:
                rows_by_table[t_name] = t_rows

    seen = set()
    index: List[Tuple[str, str, str]] = []
    for t_name, pairs in rows_by_table.items():
        for c_name, val in pairs:
            v_clean = val.strip()
            v_low = v_clean.lower()
            if len(v_clean) < 2 or len(v_clean) > 60:
                continue
            if re.fullmatch(r"[\\d.,\\-:/]+", v_clean) or v_low in _DB_VALUE_SKIP_WORDS:
                continue
            if (t_name, c_name, v_clean) not in seen:
                seen.add((t_name, c_name, v_clean))
                index.append((t_name, c_name, v_clean))
    return index


def _find_matching_db_values(
    question: str,
    schema_dict: Dict[str, Any],
    db_name: Optional[str] = None,
    conn: Optional[sqlite3.Connection] = None,
) -> List[Dict[str, Any]]:
    value_index = _extract_schema_value_index(schema_dict, db_name=db_name, conn=conn)
    if not value_index:
        return []

    tables_low = {t.lower() for t in schema_dict.get("tables", {})}
    col_lows = {
        c[0].lower()
        for t_info in schema_dict.get("tables", {}).values()
        for c in t_info.get("columns", [])
    }

    sorted_vals = sorted(value_index, key=lambda x: len(x[2]), reverse=True)
    matches: List[Dict[str, Any]] = []
    used_spans: List[Tuple[int, int]] = []

    for t_name, c_name, val in sorted_vals:
        v_low = val.lower()
        if v_low in tables_low or v_low in col_lows:
            continue
        pat = re.compile(rf"(?<![a-zA-Z0-9_]){re.escape(val)}(?![a-zA-Z0-9_])", re.IGNORECASE)
        for m in pat.finditer(question):
            s_idx, e_idx = m.start(), m.end()
            if any(not (e_idx <= us or s_idx >= ue) for us, ue in used_spans):
                continue
            used_spans.append((s_idx, e_idx))
            matches.append({
                "table": t_name,
                "column": c_name,
                "value": val,
                "start": s_idx,
                "end": e_idx,
                "matched_text": m.group(0),
            })

    matches.sort(key=lambda item: item["start"])
    return matches


def _compute_col_stats(
    schema_dict: Dict[str, Any],
    eg_conn: Optional[sqlite3.Connection] = None,
) -> Dict[str, Dict[str, Any]]:
    tables_dict = schema_dict.get("tables", {})
    sample_rows = schema_dict.get("sample_rows") if isinstance(schema_dict.get("sample_rows"), dict) else {}
    stats: Dict[str, Dict[str, Any]] = {}
    for t_name, t_info in tables_dict.items():
        cols_t = t_info.get("columns", [])
        rows_t = sample_rows.get(t_name)
        if not rows_t and eg_conn is not None:
            try:
                rows_t = eg_conn.execute(f"SELECT * FROM {_quote_ident(t_name)} LIMIT 50").fetchall()
            except Exception:
                rows_t = None
        for idx_c, (cn, _ct) in enumerate(cols_t):
            key = f"{t_name}.{cn}".lower()
            is_pk = idx_c == 0 and cn.lower() == "id"
            lo = hi = None
            if rows_t:
                nums = [
                    float(r[idx_c])
                    for r in rows_t
                    if idx_c < len(r) and isinstance(r[idx_c], (int, float)) and not isinstance(r[idx_c], bool)
                ]
                if nums:
                    lo, hi = min(nums), max(nums)
            stats[key] = {"min": lo, "max": hi, "is_pk": is_pk}
    return stats


def _install_shims() -> None:
    if "numpy" not in sys.modules:
        np_mod = types.ModuleType("numpy")
        np_mod.ndarray = Any
        sys.modules["numpy"] = np_mod

    if "data_generator" not in sys.modules:
        dg = types.ModuleType("data_generator")
        dg.schema_dict_to_item_list = _schema_dict_to_item_list
        sys.modules["data_generator"] = dg

    if "database" not in sys.modules:
        dbm = types.ModuleType("database")
        dbm.SEED_DATA = {}
        dbm.quote_ident = _quote_ident
        dbm.sqlite_query_timeout = _sqlite_query_timeout
        dbm.extract_schema_value_index = _extract_schema_value_index
        dbm.find_matching_db_values = _find_matching_db_values
        sys.modules["database"] = dbm

    if "qwen_helper" not in sys.modules:
        qh = types.ModuleType("qwen_helper")
        qh.SCALE_MULTIPLIERS = {
            "thousand": 1e3,
            "k": 1e3,
            "million": 1e6,
            "m": 1e6,
            "billion": 1e9,
            "b": 1e9,
        }
        qh.compute_col_stats = _compute_col_stats
        sys.modules["qwen_helper"] = qh


def init_brain1(py_dir: Optional[str] = None) -> None:
    target_dir = py_dir or os.path.dirname(os.path.abspath(__file__))
    if target_dir and target_dir not in sys.path:
        sys.path.insert(0, target_dir)
    _install_shims()

    if _MODULES:
        return

    import ast_grammar
    import preprocessor
    import router
    import sandbox_audit
    import synthesizers

    _MODULES["ast_grammar"] = ast_grammar
    _MODULES["preprocessor"] = preprocessor
    _MODULES["router"] = router
    _MODULES["sandbox_audit"] = sandbox_audit
    _MODULES["synthesizers"] = synthesizers


def _normalize_schema_dict(db_id: str, schema_dict: Dict[str, Any], seed_sql: List[str]) -> Dict[str, Any]:
    tables_out: Dict[str, Any] = {}
    for t_name, t_info in (schema_dict.get("tables") or {}).items():
        cols = [(str(c[0]), str(c[1])) for c in (t_info.get("columns") or [])]
        tables_out[str(t_name)] = {
            "columns": cols,
            "primary_key": t_info.get("primary_key") or (cols[0][0] if cols else "id"),
        }

    fks_out: Dict[str, List[Tuple[str, str, str]]] = {}
    for t_name, fk_list in (schema_dict.get("foreign_keys") or {}).items():
        fks_out[str(t_name)] = [(str(item[0]), str(item[1]), str(item[2])) for item in (fk_list or [])]

    work: Dict[str, Any] = {
        "db_name": db_id or schema_dict.get("db_name") or "default",
        "tables": tables_out,
        "foreign_keys": fks_out,
    }

    sample_rows = schema_dict.get("sample_rows")
    if isinstance(sample_rows, dict) and sample_rows:
        work["sample_rows"] = {
            str(k): [tuple(r) for r in v]
            for k, v in sample_rows.items()
            if isinstance(v, list)
        }
        return work

    ddl = schema_dict.get("ddl") or ""
    if ddl or seed_sql:
        mem_conn = sqlite3.connect(":memory:")
        try:
            if ddl:
                mem_conn.executescript(ddl)
            if seed_sql:
                for stmt in seed_sql:
                    if stmt and str(stmt).strip():
                        mem_conn.execute(str(stmt))
            mem_conn.commit()
            extracted: Dict[str, List[Tuple[Any, ...]]] = {}
            for t_name in tables_out:
                try:
                    rows = mem_conn.execute(f"SELECT * FROM {_quote_ident(t_name)} LIMIT 50").fetchall()
                    if rows:
                        extracted[t_name] = rows
                except Exception:
                    continue
            if extracted:
                work["sample_rows"] = extracted
        except Exception:
            pass
        finally:
            mem_conn.close()

    return work


def run_brain1_query(payload_input: Any) -> str:
    t0 = time.perf_counter()
    if not _MODULES:
        init_brain1()

    payload = json.loads(payload_input) if isinstance(payload_input, str) else dict(payload_input or {})
    db_id = str(payload.get("db_id") or "default").strip().lower()
    question = str(payload.get("question") or "").strip()
    raw_schema = payload.get("schema_dict") or {}
    seed_sql = list(payload.get("seed_sql") or [])

    schema_dict = _normalize_schema_dict(db_id, raw_schema, seed_sql)
    ast_grammar = _MODULES["ast_grammar"]
    preprocessor = _MODULES["preprocessor"]
    router = _MODULES["router"]
    sandbox_audit = _MODULES["sandbox_audit"]
    synthesizers = _MODULES["synthesizers"]

    _, values = preprocessor.delexicalize(router._normalize_quantity_idioms(question))
    schema_items = _schema_dict_to_item_list(schema_dict)
    fks = schema_dict.get("foreign_keys", {})
    candidates: List[Dict[str, Any]] = []

    preferred = {
        t.lower()
        for t in schema_dict.get("tables", {})
        if t.lower() in question.lower() or t.rstrip("s").lower() in question.lower()
    }

    synth_specs = [
        (synthesizers.generate_subquery, 20.0),
        (synthesizers.generate_anti_join_query, 22.0),
        (synthesizers.generate_self_join_query, 23.0),
        (synthesizers.generate_window_query, 25.0),
        (synthesizers.generate_dual_fk_route_query, 24.5),
        (synthesizers.generate_computed_query, 21.5),
    ]
    for fn, sc in synth_specs:
        try:
            sql_out = fn(question, schema_dict)
            if sql_out:
                candidates.append({"sql": sql_out, "score": sc})
        except Exception:
            pass

    conn = sandbox_audit.create_sqlite_sandbox(schema_dict)
    try:
        db_matches_for_q = _find_matching_db_values(question, schema_dict, db_name=db_id, conn=conn)
        try:
            adv_sql = synthesizers.generate_advanced_sql_query(
                question, schema_dict, db_matches=db_matches_for_q
            )
            if adv_sql:
                candidates.append({"sql": adv_sql, "score": 23.5})
        except Exception:
            pass

        is_explicit_dml_ddl = bool(re.match(
            r"^\\s*(?:create\\s+table|drop\\s+table|alter\\s+table|truncate\\s+table)\\b",
            question.lower(),
        ))
        if not is_explicit_dml_ddl:
            try:
                exact_meta: Dict[str, Any] = {}
                exact_acts, _, exact_vals, resolved_tbls = synthesizers.synthesize_exact_actions(
                    question, schema_dict, out_meta=exact_meta
                )
                merged_preferred = preferred | resolved_tbls
                exact_sql = ast_grammar.actions_to_sql(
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

        if not candidates:
            fallback_tbl = schema_items[0] if schema_items else "records"
            candidates.append({"sql": f"SELECT * FROM {fallback_tbl}", "score": -999.0})

        candidates.sort(key=lambda c: c["score"], reverse=True)
        col_stats = _compute_col_stats(schema_dict, eg_conn=conn)
        complex_tags = router.should_force_qwen(question)

        for cand in candidates:
            cand["_orig_score"] = cand.get("score", 0.0)
            audit_issues = sandbox_audit._audit_brain1_sql(
                question, cand["sql"], schema_dict, db_matches_for_q, values, conn=conn
            )
            audit_issues.extend(sandbox_audit.has_range_or_metric_mismatch(cand["sql"], question, col_stats))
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
        eg_passed = False
        best_rows = 0

        for cand in candidates:
            passed, _, r_cnt = sandbox_audit.execute_dry_run_with_rows(conn, cand["sql"])
            if passed:
                best_cand = cand
                best_sql = cand["sql"]
                best_score = cand.get("score", 0.0)
                eg_passed = True
                best_rows = r_cnt
                break

        best_missing = sandbox_audit._constraint_missing_count(
            best_sql, question, schema_dict, db_matches_for_q, values
        )
        best_audit = best_cand.get("audit_issues", [])
        b1_range = (
            sandbox_audit.has_range_or_metric_mismatch(best_sql, question, col_stats)
            if eg_passed
            else ["exec_fail"]
        )
        b1_cov = sandbox_audit.brain1_token_coverage(question, best_sql, db_id, schema_dict)
        is_inj_attempt = bool(re.search(r";\\s*(?:drop|delete|alter|truncate)\\b", question, re.I))
        consensus_needed = router.needs_consensus_mode(
            best_sql,
            best_rows if eg_passed else 0,
            b1_cov,
            complex_tags,
            b1_range,
            best_audit,
            best_missing,
        )
        escalate_to_llm = bool((not is_inj_attempt) and ((not eg_passed) or consensus_needed or best_score < 10.0))
    finally:
        conn.close()

    if (
        "left join" in best_sql.lower()
        and "coalesce(" not in best_sql.lower()
        and re.search(r"\\b(?:0|zero|empty|none|unreviewed)\\b", question.lower())
    ):
        if "sum(" in best_sql.lower():
            best_sql = re.sub(r"\\bSUM\\(([^()]+)\\)", r"COALESCE(SUM(\\1), 0)", best_sql, flags=re.I)
        if "avg(" in best_sql.lower():
            best_sql = re.sub(r"\\bAVG\\(([^()]+)\\)", r"COALESCE(AVG(\\1), 0)", best_sql, flags=re.I)

    expects_empty_ok = bool(re.search(r"\\b(?:no|none|null|never|without|zero|0|except|neither|nor|same)\\b", question, re.I))
    all_warnings = list(dict.fromkeys(list(best_audit) + ([x for x in b1_range if x != "exec_fail"])))
    if eg_passed and best_rows > 0 and not all_warnings and best_missing == 0 and not complex_tags:
        confidence = "high"
        reason = "Clean zero-warning Brain #1 query verified in SQLite sandbox."
    elif eg_passed and not all_warnings and best_missing == 0 and (best_rows > 0 or expects_empty_ok):
        confidence = "medium"
        reason = f"Complex pattern flagged ({', '.join(complex_tags)})" if complex_tags else "Verified in SQLite sandbox."
    else:
        confidence = "verify"
        parts: List[str] = []
        if not eg_passed:
            parts.append("SQLite dry-run failed")
        if complex_tags:
            parts.append("Complex query: " + ", ".join(complex_tags))
        if all_warnings:
            parts.append("Warnings: " + ", ".join(all_warnings[:3]))
        if best_missing > 0:
            parts.append(f"Missing constraints: {best_missing}")
        if eg_passed and best_rows == 0 and not expects_empty_ok:
            parts.append("0 rows returned")
        reason = "; ".join(parts) if parts else "Candidate escalation recommended."

    brain1_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return json.dumps({
        "sql": best_sql,
        "confidence": confidence,
        "escalate_to_llm": escalate_to_llm,
        "reason": reason,
        "brain1_ms": brain1_ms,
    })
''')

STARTER_QUESTIONS: Dict[str, List[Dict[str, str]]] = {
    "hr": [
        {
            "question": "Find employees whose salary is greater than the average salary",
            "sql": "SELECT name, salary FROM employees WHERE salary > (SELECT AVG(salary) FROM employees) ORDER BY salary DESC",
        },
        {
            "question": "Show each department name and average employee salary",
            "sql": "SELECT d.dept_name, ROUND(AVG(e.salary), 2) AS avg_salary FROM departments d INNER JOIN employees e ON d.id = e.dept_id GROUP BY d.dept_name ORDER BY avg_salary DESC",
        },
        {
            "question": "Find the top 3 highest paid active employees",
            "sql": "SELECT name, salary, age FROM employees WHERE is_active = 1 ORDER BY salary DESC LIMIT 3",
        },
    ],
    "ecommerce": [
        {
            "question": "Find products with price higher than the average product price",
            "sql": "SELECT product_name, price, stock_qty FROM products WHERE price > (SELECT AVG(price) FROM products) ORDER BY price DESC",
        },
        {
            "question": "Show total revenue per product ordered from highest to lowest",
            "sql": "SELECT p.product_name, ROUND(SUM(oi.quantity * oi.unit_price), 2) AS total_revenue FROM products p INNER JOIN order_items oi ON p.id = oi.product_id GROUP BY p.product_name ORDER BY total_revenue DESC",
        },
        {
            "question": "Find customers who have placed more than 1 order",
            "sql": "SELECT c.name, c.country, COUNT(o.id) AS order_count FROM customers c INNER JOIN orders o ON c.id = o.customer_id GROUP BY c.id, c.name, c.country HAVING COUNT(o.id) > 1",
        },
    ],
    "university": [
        {
            "question": "Top two highest-paid instructors in each department",
            "sql": "WITH ranked AS (SELECT instructors.name, instructors.salary, departments.dept_name, DENSE_RANK() OVER (PARTITION BY instructors.dept_id ORDER BY instructors.salary DESC) AS rank FROM instructors INNER JOIN departments ON instructors.dept_id = departments.id) SELECT name, salary, dept_name, rank FROM ranked WHERE rank <= 2",
        },
        {
            "question": "Total enrollments in each department",
            "sql": "SELECT d.dept_name, COUNT(e.id) AS total_enrollments FROM departments d LEFT JOIN courses c ON d.id = c.dept_id LEFT JOIN enrollments e ON c.id = e.course_id GROUP BY d.dept_name ORDER BY total_enrollments DESC",
        },
        {
            "question": "Find students enrolled in more than one course",
            "sql": "SELECT s.name, s.tot_credits, COUNT(e.id) AS course_count FROM students s INNER JOIN enrollments e ON s.id = e.student_id GROUP BY s.id, s.name, s.tot_credits HAVING COUNT(e.id) > 1",
        },
    ],
    "banking": [
        {
            "question": "Show total balance by customer sorted highest first",
            "sql": "SELECT c.name, c.credit_score, ROUND(SUM(a.balance), 2) AS total_balance FROM customers c INNER JOIN accounts a ON c.id = a.customer_id GROUP BY c.id, c.name, c.credit_score ORDER BY total_balance DESC",
        },
        {
            "question": "Find total transaction amount by transaction type",
            "sql": "SELECT txn_type, COUNT(*) AS txn_count, ROUND(SUM(amount), 2) AS total_amount FROM transactions GROUP BY txn_type ORDER BY total_amount DESC",
        },
        {
            "question": "Find customers with credit score above 750",
            "sql": "SELECT name, credit_score, city FROM customers WHERE credit_score > 750 ORDER BY credit_score DESC",
        },
    ],
    "healthcare": [
        {
            "question": "Show each department and number of doctors",
            "sql": "SELECT d.dept_name, COUNT(doc.id) AS doctor_count FROM departments d LEFT JOIN doctors doc ON d.id = doc.dept_id GROUP BY d.dept_name ORDER BY doctor_count DESC",
        },
        {
            "question": "Find completed appointments with patient and doctor names",
            "sql": "SELECT p.name AS patient_name, doc.name AS doctor_name, a.appt_date FROM appointments a INNER JOIN patients p ON a.patient_id = p.id INNER JOIN doctors doc ON a.doctor_id = doc.id WHERE a.status = 'Completed' ORDER BY a.appt_date DESC",
        },
        {
            "question": "Find patients older than 30 ordered by age descending",
            "sql": "SELECT name, age, gender, admission_date FROM patients WHERE age > 30 ORDER BY age DESC",
        },
    ],
    "airlines": [
        {
            "question": "Show each airline name and total active flights",
            "sql": "SELECT a.airline_name, COUNT(f.id) AS active_flights FROM airlines a LEFT JOIN flights f ON a.id = f.airline_id AND f.is_cancelled = 0 GROUP BY a.airline_name ORDER BY active_flights DESC",
        },
        {
            "question": "Show flights with origin and destination airport codes",
            "sql": "SELECT f.flight_no, orig.code AS origin_code, dest.code AS dest_code, f.ticket_price FROM flights f INNER JOIN airports orig ON f.origin_airport_id = orig.id INNER JOIN airports dest ON f.dest_airport_id = dest.id ORDER BY f.ticket_price DESC",
        },
        {
            "question": "Find passengers who have never made a booking",
            "sql": "SELECT full_name, nationality, loyalty_tier FROM passengers WHERE id NOT IN (SELECT DISTINCT passenger_id FROM bookings WHERE passenger_id IS NOT NULL)",
        },
    ],
    "cinema": [
        {
            "question": "Find movies with rating above 8.0 ordered by box office descending",
            "sql": "SELECT title, genre, release_year, box_office, rating FROM movies WHERE rating > 8.0 ORDER BY box_office DESC",
        },
        {
            "question": "Show each director and average rating of their movies",
            "sql": "SELECT d.name AS director_name, ROUND(AVG(m.rating), 2) AS avg_rating, COUNT(m.id) AS movie_count FROM directors d INNER JOIN movies m ON d.id = m.director_id GROUP BY d.name ORDER BY avg_rating DESC",
        },
        {
            "question": "Show total tickets sold per movie",
            "sql": "SELECT m.title, SUM(s.tickets_sold) AS total_tickets FROM movies m INNER JOIN screenings s ON m.id = s.movie_id GROUP BY m.title ORDER BY total_tickets DESC",
        },
    ],
    "motorsport": [
        {
            "question": "Show each team name and total points scored",
            "sql": "SELECT t.team_name, ROUND(SUM(rr.points), 2) AS total_points FROM teams t INNER JOIN drivers d ON t.id = d.team_id INNER JOIN race_results rr ON d.id = rr.driver_id GROUP BY t.team_name ORDER BY total_points DESC",
        },
        {
            "question": "Find drivers ordered by salary descending",
            "sql": "SELECT d.name, t.team_name, d.nationality, d.salary FROM drivers d INNER JOIN teams t ON d.team_id = t.id ORDER BY d.salary DESC",
        },
        {
            "question": "Find race results where dnf_reason is not null",
            "sql": "SELECT d.name AS driver_name, r.race_name, rr.dnf_reason FROM race_results rr INNER JOIN drivers d ON rr.driver_id = d.id INNER JOIN races r ON rr.race_id = r.id WHERE rr.dnf_reason IS NOT NULL",
        },
    ],
    "enterprise_saas": [
        {
            "question": "Find each user and their manager name",
            "sql": "SELECT u.name AS user_name, u.role, COALESCE(m.name, 'Top-Level') AS manager_name FROM users u LEFT JOIN users m ON u.manager_id = m.id",
        },
        {
            "question": "Find organizations with unresolved support tickets",
            "sql": "SELECT o.org_name, COUNT(st.id) AS open_tickets FROM organizations o INNER JOIN support_tickets st ON o.id = st.org_id WHERE st.is_resolved = 0 GROUP BY o.org_name ORDER BY open_tickets DESC",
        },
        {
            "question": "Show active subscriptions with plan name and monthly price",
            "sql": "SELECT o.org_name, p.plan_name, p.monthly_price, s.seats_used FROM subscriptions s INNER JOIN organizations o ON s.org_id = o.id INNER JOIN plans p ON s.plan_id = p.id WHERE s.status = 'Active' ORDER BY p.monthly_price DESC",
        },
    ],
}


def map_sqlite_type(col_type: str) -> str:
    upper = col_type.upper()
    if "INT" in upper or "BOOL" in upper:
        return "INTEGER"
    if "DECIMAL" in upper or "FLOAT" in upper or "REAL" in upper or "DOUBLE" in upper:
        return "REAL"
    return "TEXT"


def format_sql_literal(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (int, float)):
        return str(value)
    escaped = str(value).replace("'", "''")
    return f"'{escaped}'"


def build_ddl(schema_dict: Dict[str, Any]) -> str:
    tables = schema_dict.get("tables", {})
    fks = schema_dict.get("foreign_keys", {})
    statements: List[str] = []

    for table_name, table_info in tables.items():
        cols = table_info.get("columns", [])
        pk = table_info.get("primary_key")
        col_lines: List[str] = []
        for col_name, col_type in cols:
            sql_type = map_sqlite_type(col_type)
            pk_suffix = " PRIMARY KEY" if pk and col_name == pk else ""
            col_lines.append(f"  {quote_ident(col_name)} {sql_type}{pk_suffix}")

        seen_fks = set()
        for parent_table, from_col, to_col in fks.get(table_name, []):
            if parent_table == table_name and from_col == "id":
                continue
            if not any(c[0] == from_col for c in cols):
                continue
            fk_key = (from_col, parent_table, to_col)
            if fk_key in seen_fks:
                continue
            seen_fks.add(fk_key)
            col_lines.append(
                f"  FOREIGN KEY ({quote_ident(from_col)}) REFERENCES {quote_ident(parent_table)}({quote_ident(to_col)})"
            )

        body = ",\n".join(col_lines)
        statements.append(f"CREATE TABLE {quote_ident(table_name)} (\n{body}\n);")

    return "\n\n".join(statements)


def build_seed_inserts(db_id: str, schema_dict: Dict[str, Any]) -> List[str]:
    db_seeds = SEED_DATA.get(db_id, {})
    inserts: List[str] = []
    for table_name in schema_dict.get("tables", {}):
        rows = db_seeds.get(table_name, [])
        for row in rows:
            vals = ", ".join(format_sql_literal(v) for v in row)
            inserts.append(f"INSERT INTO {quote_ident(table_name)} VALUES ({vals});")
    return inserts


def verify_database_export(db_entry: Dict[str, Any]) -> int:
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(db_entry["ddl"])
        for stmt in db_entry["seed_sql"]:
            conn.execute(stmt)
        conn.commit()

        verified_count = 0
        for starter in db_entry["starter_questions"]:
            cur = conn.execute(starter["sql"])
            cur.fetchall()
            verified_count += 1
        return verified_count
    finally:
        conn.close()


def export_all() -> Dict[str, Any]:
    with open(GLOSSARY_PATH, "r", encoding="utf-8") as f:
        glossaries: Dict[str, List[str]] = json.load(f)

    databases: Dict[str, Any] = {}
    total_starters = 0

    for db_id, schema_dict in SCHEMAS.items():
        ddl = build_ddl(schema_dict)
        seed_sql = build_seed_inserts(db_id, schema_dict)
        starters = STARTER_QUESTIONS.get(db_id, [])
        if len(starters) != 3:
            raise ValueError(f"Expected 3 starter questions for '{db_id}', got {len(starters)}")

        entry = {
            "db_id": db_id,
            "display_name": BUILTIN_DISPLAY_NAMES.get(db_id, db_id.upper()),
            "tables": schema_dict.get("tables", {}),
            "foreign_keys": schema_dict.get("foreign_keys", {}),
            "ddl": ddl,
            "glossary": glossaries.get(db_id, []),
            "seed_sql": seed_sql,
            "starter_questions": starters,
        }
        verified = verify_database_export(entry)
        total_starters += verified
        databases[db_id] = entry

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    payload = {
        "version": "1.0.0",
        "databases": databases,
    }
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    export_brain1_bundle()
    print(
        f"Exported {len(databases)} databases, verified {total_starters} starter queries "
        f"with 0 SQLite errors, and bundled Brain #1 into {PY_OUTPUT_DIR}"
    )
    return payload


def export_brain1_bundle() -> None:
    os.makedirs(PY_OUTPUT_DIR, exist_ok=True)
    pycache_dir = os.path.join(PY_OUTPUT_DIR, "__pycache__")
    if os.path.isdir(pycache_dir):
        shutil.rmtree(pycache_dir, ignore_errors=True)
    for filename in BRAIN1_ASSET_FILES:
        src_path = os.path.join(PROJECT_ROOT, filename)
        dst_path = os.path.join(PY_OUTPUT_DIR, filename)
        shutil.copy2(src_path, dst_path)
    entry_path = os.path.join(PY_OUTPUT_DIR, "brain1_entry.py")
    with open(entry_path, "w", encoding="utf-8") as f:
        f.write(BRAIN1_ENTRY_SOURCE)


if __name__ == "__main__":
    export_all()
