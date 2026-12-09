"""
qwen_helper.py: Offline Quantized Qwen-2.5-Coder-1.5B-SQL-Writer Helper (Brain #2).
Runs strictly offline using local GGUF weights (`checkpoints/qwen_sql_writer/Qwen-2.5-Coder-1.5B-SQL-Writer.Q4_K_M.gguf`)
served locally via Ollama (`http://127.0.0.1:11434`) with `-- PLAN:` SQLite diagnostic self-repair.
Zero internet and zero cloud APIs required at runtime.
"""

import csv
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import sqlglot
from sqlglot import exp

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_QWEN_DIR = os.path.join(BASE_DIR, "checkpoints", "qwen_sql_writer")
DEFAULT_GGUF_NAME = "Qwen-2.5-Coder-1.5B-SQL-Writer.Q4_K_M.gguf"
GLOSSARY_PATH = os.path.join(BASE_DIR, "schema_descriptions.json")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL_TAG = (
    os.environ.get("OLLAMA_MODEL")
    or os.environ.get("OLLAMA_SQL_MODEL")
    or "qwen-sql-writer:latest"
)

_QWEN_LOCK = threading.Lock()
_QWEN_STATE: Dict[str, Any] = {
    "ready": False,
    "checked": False,
    "last_check_ts": 0.0,
    "last_autostart_ts": 0.0,
    "model_tag": OLLAMA_MODEL_TAG,
    "gguf_path": os.path.join(DEFAULT_QWEN_DIR, DEFAULT_GGUF_NAME),
    "error": None,
}
_OLLAMA_PROC: Optional[subprocess.Popen] = None
_OLLAMA_CALL_STATS: Dict[str, Any] = {
    "calls": 0,
    "total_sec": 0.0,
    "truncated_count": 0,
}


def _get_active_model_tag() -> str:
    return (
        os.environ.get("OLLAMA_MODEL")
        or os.environ.get("OLLAMA_SQL_MODEL")
        or OLLAMA_MODEL_TAG
    ).strip()


def _is_custom_model_tag(model_tag: Optional[str] = None) -> bool:
    tag = (model_tag or _get_active_model_tag()).strip().lower()
    base = tag.split(":", 1)[0]
    return base != "qwen-sql-writer"


def _is_reasoning_mode() -> bool:
    flag = os.environ.get("OLLAMA_REASONING_MODE", "0").strip().lower() in ("1", "true", "yes")
    return flag or _is_custom_model_tag()


def get_ollama_call_stats() -> Dict[str, Any]:
    calls = int(_OLLAMA_CALL_STATS["calls"])
    total_sec = float(_OLLAMA_CALL_STATS["total_sec"])
    return {
        "calls": calls,
        "total_sec": round(total_sec, 3),
        "avg_sec": round(total_sec / calls, 3) if calls > 0 else 0.0,
        "truncated_count": int(_OLLAMA_CALL_STATS["truncated_count"]),
    }


def reset_ollama_call_stats() -> None:
    _OLLAMA_CALL_STATS["calls"] = 0
    _OLLAMA_CALL_STATS["total_sec"] = 0.0
    _OLLAMA_CALL_STATS["truncated_count"] = 0


def _is_model_installed(target_tag: str, installed_names: Optional[Set[str]]) -> bool:
    if not installed_names:
        return False
    t_low = target_tag.strip().lower()
    if t_low in installed_names:
        return True
    if ":" not in t_low:
        if f"{t_low}:latest" in installed_names:
            return True
        return any(n.split(":", 1)[0] == t_low for n in installed_names)
    return False


def _is_local_ollama_url(url: str) -> bool:
    try:
        host = (urllib.parse.urlparse(url).hostname or "").strip().lower()
        return host in ("", "127.0.0.1", "localhost", "::1")
    except Exception:
        return False


def _probe_ollama_tags(timeout: float = 1.5) -> Tuple[bool, Optional[set], Optional[str]]:
    """Checks `/api/tags` cleanly and returns (reachable, installed_model_names, error)."""
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=timeout) as resp:
            tags_data = json.loads(resp.read().decode("utf-8"))
            names: Set[str] = set()
            for m in tags_data.get("models", []):
                full_name = (m.get("name") or "").strip().lower()
                if full_name:
                    names.add(full_name)
                    names.add(full_name.split(":", 1)[0])
            return True, names, None
    except Exception as e:
        return False, None, str(e)


def _try_auto_start_ollama() -> bool:
    """Starts a headless `ollama serve` daemon when targeting localhost and Ollama is installed."""
    global _OLLAMA_PROC
    if os.environ.get("OLLAMA_AUTO_START", "1") == "0":
        return False
    if not _is_local_ollama_url(OLLAMA_URL):
        return False
    if not os.path.exists(_QWEN_STATE["gguf_path"]):
        return False
    if not shutil.which("ollama"):
        return False

    now = time.monotonic()
    if now - _QWEN_STATE["last_autostart_ts"] < 15.0:
        return False
    _QWEN_STATE["last_autostart_ts"] = now

    try:
        kwargs: Dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
        }
        if os.name == "nt":
            # Win32 CREATE_NO_WINDOW and DETACHED_PROCESS are mutually exclusive; only use CREATE_NO_WINDOW
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        else:
            kwargs["start_new_session"] = True
        _OLLAMA_PROC = subprocess.Popen(["ollama", "serve"], **kwargs)
    except Exception as e:
        _QWEN_STATE["error"] = f"Failed to start local ollama serve: {e}"
        return False

    for _ in range(16):
        time.sleep(0.35)
        if _OLLAMA_PROC.poll() is not None:
            return False
        ok, _, _ = _probe_ollama_tags(timeout=0.5)
        if ok:
            return True
    return False


def get_llm_helper_status(probe: bool = False) -> Dict[str, Any]:
    """Returns offline availability and readiness of the configured Ollama SQL helper."""
    gguf_path = _QWEN_STATE["gguf_path"]
    active_tag = _get_active_model_tag()
    if _QWEN_STATE["model_tag"] != active_tag:
        _QWEN_STATE["model_tag"] = active_tag
        _QWEN_STATE["ready"] = False
    if probe and not _QWEN_STATE["ready"]:
        ok, names, err = _probe_ollama_tags(timeout=0.5)
        if ok and _is_model_installed(active_tag, names):
            _QWEN_STATE["ready"] = True
            _QWEN_STATE["checked"] = True
            _QWEN_STATE["error"] = None
        elif not ok and err:
            _QWEN_STATE["error"] = f"Ollama not reachable: {err}"
    size_mb = round(os.path.getsize(gguf_path) / (1024 * 1024), 2) if os.path.exists(gguf_path) else 0.0
    return {
        "model": "Qwen-2.5-Coder-1.5B-SQL-Writer (Q4_K_M)" if not _is_custom_model_tag(active_tag) else active_tag,
        "ollama_tag": active_tag,
        "gguf_on_disk": os.path.exists(gguf_path),
        "size_mb": size_mb,
        "ready": bool(_QWEN_STATE["ready"]),
        "error": _QWEN_STATE["error"],
    }


def _check_and_register_ollama() -> bool:
    """Checks local Ollama daemon and verifies or registers the active model tag."""
    active_tag = _get_active_model_tag()
    with _QWEN_LOCK:
        if _QWEN_STATE["model_tag"] != active_tag:
            _QWEN_STATE["model_tag"] = active_tag
            _QWEN_STATE["ready"] = False
        if _QWEN_STATE["ready"]:
            return True

        ok, names, err = _probe_ollama_tags(timeout=0.5)
        if not ok:
            if _try_auto_start_ollama():
                ok, names, err = _probe_ollama_tags(timeout=1.0)

        if not ok or names is None:
            _QWEN_STATE["checked"] = True
            _QWEN_STATE["last_check_ts"] = time.monotonic()
            _QWEN_STATE["error"] = f"Ollama not reachable: {err}"
            return False

        if _is_model_installed(active_tag, names):
            _QWEN_STATE["ready"] = True
            _QWEN_STATE["checked"] = True
            _QWEN_STATE["error"] = None
            return True

        if _is_custom_model_tag(active_tag) or _is_reasoning_mode():
            _QWEN_STATE["checked"] = True
            _QWEN_STATE["last_check_ts"] = time.monotonic()
            _QWEN_STATE["error"] = f"Custom model '{active_tag}' is not installed in Ollama."
            return False

        mf_path = os.path.join(DEFAULT_QWEN_DIR, "Modelfile")
        gguf_path = _QWEN_STATE["gguf_path"]
        if os.path.exists(gguf_path):
            needs_regen = not os.path.exists(mf_path)
            if not needs_regen:
                try:
                    with open(mf_path, "r", encoding="utf-8") as f:
                        mf_lines = f.read().splitlines()
                    from_line = next((ln.strip() for ln in mf_lines if ln.strip().upper().startswith("FROM ")), "")
                    from_path = from_line[5:].strip().strip('"').strip("'") if from_line else ""
                    if not from_path or not os.path.exists(from_path):
                        needs_regen = True
                except Exception:
                    needs_regen = True

            if needs_regen:
                modelfile_txt = (
                    f'FROM "{os.path.abspath(gguf_path)}"\n'
                    'TEMPLATE """{{- if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{- end }}'
                    '{{- range .Messages }}\n<|im_start|>{{ .Role }}\n{{ .Content }}<|im_end|>\n{{- end }}'
                    '<|im_start|>assistant\n"""\n'
                    'PARAMETER stop "<|im_start|>"\n'
                    'PARAMETER stop "<|im_end|>"\n'
                    "PARAMETER temperature 0.0\n"
                    "PARAMETER num_ctx 2048\n"
                )
                with open(mf_path, "w", encoding="utf-8") as f:
                    f.write(modelfile_txt)
            try:
                res = subprocess.run(["ollama", "create", active_tag, "-f", mf_path], capture_output=True, text=True, timeout=60)
                if res.returncode == 0:
                    _QWEN_STATE["ready"] = True
                    _QWEN_STATE["checked"] = True
                    _QWEN_STATE["error"] = None
                    return True
                _QWEN_STATE["error"] = res.stderr.strip() or res.stdout.strip()
            except Exception as e:
                _QWEN_STATE["error"] = str(e)
        _QWEN_STATE["checked"] = True
        _QWEN_STATE["last_check_ts"] = time.monotonic()
        return False


def verify_ollama_ready(
    ollama_url: str = OLLAMA_URL,
    model_name: Optional[str] = None,
    strict: bool = False,
) -> bool:
    """Fails loudly if Ollama or the expected SQL writer model is unavailable."""
    target_tag = (model_name or _get_active_model_tag()).strip()
    try:
        with urllib.request.urlopen(f"{ollama_url}/api/tags", timeout=3.0) as resp:
            tags_data = json.loads(resp.read().decode("utf-8"))
        installed: Set[str] = set()
        models: List[str] = []
        for m in tags_data.get("models", []):
            full_name = (m.get("name") or "").strip()
            if full_name:
                models.append(full_name)
                installed.add(full_name.lower())
                installed.add(full_name.lower().split(":", 1)[0])
        if not _is_model_installed(target_tag, installed):
            if _is_local_ollama_url(ollama_url) and not _is_custom_model_tag(target_tag) and _check_and_register_ollama():
                return True
            msg = f"[CRITICAL] Ollama is running at {ollama_url}, but model '{target_tag}' is not loaded. Found: {models}"
            if strict:
                raise RuntimeError(msg)
            print(msg, file=sys.stderr, flush=True)
            return False
        return True
    except Exception as exc:
        if _is_local_ollama_url(ollama_url) and not _is_custom_model_tag(target_tag) and _check_and_register_ollama():
            return True
        msg = f"[CRITICAL] Brain #2 (Ollama at {ollama_url}) is UNREACHABLE ({exc}). Running Brain #1 only!"
        if strict:
            raise RuntimeError(msg) from exc
        print(msg, file=sys.stderr, flush=True)
        return False


SCALE_MULTIPLIERS: Dict[str, float] = {
    "thousand": 1e3,
    "k": 1e3,
    "million": 1e6,
    "m": 1e6,
    "billion": 1e9,
    "b": 1e9,
}


def compute_col_stats(
    schema_dict: Dict[str, Any],
    eg_conn: Optional[sqlite3.Connection] = None,
) -> Dict[str, Dict[str, Any]]:
    """Computes `{ 'table.col': {'min': float|None, 'max': float|None, 'is_pk': bool} }` from seeds or SQLite."""
    tables_dict = schema_dict.get("tables", {})
    all_tables = list(tables_dict.keys())
    db_key = (schema_dict.get("db_name") or "").strip().lower()
    seed_rows_map: Dict[str, List[Tuple]] = {}
    try:
        from database import SEED_DATA, quote_ident
        if not db_key:
            db_key = next((k for k, v in SEED_DATA.items() if set(all_tables) == set(v.keys())), "")
        seed_rows_map = schema_dict.get("sample_rows") or SEED_DATA.get(db_key, {}) or {}
    except Exception:
        quote_ident = lambda x: x  # noqa: E731

    stats: Dict[str, Dict[str, Any]] = {}
    for t_name in all_tables:
        cols_t = tables_dict[t_name].get("columns", [])
        rows_t = seed_rows_map.get(t_name)
        if not rows_t and eg_conn is not None:
            try:
                rows_t = eg_conn.execute(f"SELECT * FROM {quote_ident(t_name)} LIMIT 50").fetchall()
            except Exception:
                rows_t = None
        for idx_c, (cn, _ct) in enumerate(cols_t):
            key = f"{t_name}.{cn}".lower()
            is_pk = (idx_c == 0 and cn.lower() == "id")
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


def build_scale_hints(question: str, col_stats: Dict[str, Dict[str, Any]]) -> List[str]:
    """Detects million/billion/thousand scaled prompts whose target DB column already stores unscaled units."""
    hints: List[str] = []
    seen_keys: Set[str] = set()
    ql = (question or "").lower()
    if re.search(r"\bfive\s+figures\b", ql):
        hints.append("NUMERIC IDIOM: 'five figures' means >= 10000.")
    if re.search(r"\bsix\s+figures\b", ql):
        hints.append("NUMERIC IDIOM: 'six figures' means >= 100000 (100k), NOT 60000.")
    if re.search(r"\bseven\s+figures\b", ql):
        hints.append("NUMERIC IDIOM: 'seven figures' means >= 1000000 (1M).")
    for num_str, unit in re.findall(r"\b(\d+(?:\.\d+)?)\s*(thousand|million|billion|k|m|b)\b", question or "", re.I):
        raw_num = float(num_str)
        scaled_num = raw_num * SCALE_MULTIPLIERS[unit.lower()]
        for col_key, st in (col_stats or {}).items():
            if st.get("is_pk") or st.get("max") is None or st["max"] <= 0:
                continue
            lo = st["min"] if st["min"] is not None else 0.0
            if (lo * 0.1 <= raw_num <= st["max"] * 10.0) and (scaled_num > st["max"] * 100.0):
                if col_key not in seen_keys:
                    seen_keys.add(col_key)
                    hints.append(
                        f"UNIT SCALE: {col_key} is already stored in {unit.lower()}s "
                        f"(range [{st['min']}..{st['max']}]). Compare directly with {num_str}, "
                        f"NOT {int(scaled_num)}, and do NOT multiply {col_key}."
                    )
    return hints


def _fmt_ident(ident: str) -> str:
    """Quotes non-standard SQLite identifiers cleanly while preserving crisp standard names."""
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", ident):
        return ident
    return '"' + ident.replace('"', '""') + '"'


def _build_sqlite_ddl(schema_dict: Dict[str, Any]) -> str:
    """Formats full SQLite CREATE TABLE DDL with explicit FOREIGN KEY constraints."""
    fks = schema_dict.get("foreign_keys", {})
    lines: List[str] = []
    for t_name, t_info in schema_dict.get("tables", {}).items():
        col_defs = [f"  {_fmt_ident(c_name)} {c_type}" for c_name, c_type in t_info.get("columns", [])]
        if isinstance(fks, dict):
            for pt, fc, pc in fks.get(t_name, []):
                col_defs.append(f"  FOREIGN KEY ({_fmt_ident(fc)}) REFERENCES {_fmt_ident(pt)}({_fmt_ident(pc)})")
        lines.append(f"CREATE TABLE {_fmt_ident(t_name)} (\n" + ",\n".join(col_defs) + "\n);")
    return "\n\n".join(lines)


def result_signature(rows: List[Tuple], sql: str) -> Tuple:
    """Normalized execution equivalence key for Candidate-#0 & Qwen consensus voting."""
    norm = [tuple(round(v, 4) if isinstance(v, float) else v for v in r) for r in (rows or [])]
    if re.search(r"\bORDER\s+BY\b", sql or "", re.I):
        return ("ordered", tuple(norm))
    return ("unordered", frozenset(norm))


def _clean_generated_sql(raw: str) -> str:
    txt = (raw or "").strip()
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S | re.I).strip()
    if "<think>" in txt.lower() and "</think>" not in txt.lower():
        txt = re.sub(r"^.*?<think>", "", txt, flags=re.S | re.I).strip()
    fence_matches = re.findall(r"```(?:sql)?\s*(.*?)```", txt, flags=re.S | re.I)
    if fence_matches:
        txt = fence_matches[-1].strip()
    if re.match(r"^\s*(?:--\s*)?PLAN\b|^\s*--", txt, re.I) and "\n" not in txt:
        m_inline = re.search(
            r"(?:[.:;?!]\s+|\s+-\s+)((?:WITH|SELECT|INSERT|UPDATE|DELETE|CREATE|ALTER|DROP|BEGIN|COMMIT|ROLLBACK)\b.*)",
            txt,
            flags=re.I,
        )
        if m_inline:
            txt = m_inline.group(1).strip()
    txt = re.sub(r"(?im)^\s*(?:--\s*)?PLAN\s*:[^\n]*\n?", "", txt).strip()
    txt = re.sub(r"(?m)^\s*--[^\n]*\n?", "", txt).strip()
    m_sql_kw = re.search(
        r"(?:^|\n|\bSQL\s*:\s*)\s*((?:SELECT|WITH|INSERT|UPDATE|DELETE|CREATE|ALTER|DROP|BEGIN|COMMIT|ROLLBACK)\b.*)",
        txt,
        flags=re.S | re.I,
    )
    if m_sql_kw and not re.match(r"^(?:SELECT|WITH|INSERT|UPDATE|DELETE|CREATE|ALTER|DROP|BEGIN|COMMIT|ROLLBACK)\b", txt, flags=re.I):
        txt = m_sql_kw.group(1).strip()
    if ";" in txt:
        txt = txt.split(";", 1)[0].strip()
    return txt


def _fix_sqlite_not_in_nulls(sql: str) -> str:
    """Injects `fk IS NOT NULL` inside SQLite `NOT IN (SELECT ...)` subqueries missing NULL guards."""
    if not sql or "not in" not in sql.lower():
        return sql

    def _patch_sub(match: re.Match) -> str:
        col_expr = match.group(1).strip()
        tail = match.group(2)
        if re.search(rf"\b{re.escape(col_expr)}\s+is\s+not\s+null\b|\bis\s+not\s+null\b", tail, flags=re.I):
            return match.group(0)
        # Split before GROUP BY / HAVING / ORDER BY / LIMIT inside the subquery
        m_clause = re.search(r"\s+(GROUP\s+BY|HAVING|ORDER\s+BY|LIMIT)\b", tail, flags=re.I)
        if m_clause:
            body, post = tail[:m_clause.start()], tail[m_clause.start():]
        else:
            body, post = tail, ""
        if re.search(r"\bWHERE\b", body, flags=re.I):
            patched = f"{body} AND {col_expr} IS NOT NULL{post}"
        else:
            patched = f"{body} WHERE {col_expr} IS NOT NULL{post}"
        return f"NOT IN (SELECT {col_expr}{patched})"

    return re.sub(
        r"\bNOT\s+IN\s*\(\s*SELECT\s+(?:DISTINCT\s+)?([a-zA-Z_][a-zA-Z0-9_.]*)([^()]*)\)",
        _patch_sub,
        sql,
        flags=re.I,
    )


def _strip_db_qualifier(sql: str, schema_dict: Optional[Dict[str, Any]]) -> str:
    """Strips redundant `<db_name>.<table>` schema prefixes hallucinated for single-DB SQLite."""
    if not sql or not isinstance(schema_dict, dict):
        return sql
    db_id = (schema_dict.get("db_name") or "").strip()
    tbls = set((schema_dict.get("tables") or {}).keys())
    tbls_l = {t.lower() for t in tbls}
    if not db_id or db_id.lower() in tbls_l or "." not in sql:
        return sql
    t_alt = "|".join(re.escape(t) for t in sorted(tbls, key=len, reverse=True))
    if not t_alt:
        return sql
    return re.sub(rf"\b{re.escape(db_id)}\.(?=(?:{t_alt})\b)", "", sql, flags=re.I)


def _call_ollama_chat(
    messages: List[Dict[str, str]],
    timeout: float = 18.0,
    temperature: float = 0.0,
    num_predict: int = 160,
) -> Optional[str]:
    reasoning = _is_reasoning_mode()
    effective_num_predict = max(num_predict, 1024) if reasoning else num_predict
    effective_timeout = max(timeout, 60.0) if reasoning else timeout
    stop_tokens = (
        ["<|im_end|>"]
        if reasoning
        else ["<|im_end|>", ";\n\n", "CREATE TABLE", "Database:", "\n\nNote:", "\n\nExplanation:"]
    )
    num_threads = max(1, (os.cpu_count() or 4) // 2)
    payload = json.dumps({
        "model": _get_active_model_tag(),
        "stream": False,
        "keep_alive": "15m",
        "options": {
            "temperature": temperature,
            "num_predict": effective_num_predict,
            "num_ctx": 2048,
            "num_thread": num_threads,
            "stop": stop_tokens,
        },
        "messages": messages,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{OLLAMA_URL}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=effective_timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed = time.monotonic() - t0
    _OLLAMA_CALL_STATS["calls"] += 1
    _OLLAMA_CALL_STATS["total_sec"] += elapsed
    if data.get("done_reason") == "length":
        _OLLAMA_CALL_STATS["truncated_count"] += 1
    return _fix_sqlite_not_in_nulls(_clean_generated_sql(data.get("message", {}).get("content", "")))


def _select_construct_examples(question: str) -> str:
    """Selects 1-2 compact SQLite exemplars matching hard relational patterns in `question`."""
    ql = question.lower()
    shots: List[str] = []
    if re.search(r"\b(?:every|all|each|entire)\b", ql) and (
        re.search(r"\b(?:more\s+than|greater\s+than|at\s+least|at\s+most|over|above|under|below|less\s+than|>=|<=|>|<|exceed|holds?)\b", ql)
        or re.search(r"\b(?:enrolled|starred|competed|reviewed|bought|borrowed|held|hold|shipped|branches|courses|movies|products|races|filmography|all of whose|where all|whose .* all)\b", ql)
    ):
        shots.append(
            "-- Universal quantifier ('every/all X satisfies condition'):\n"
            "SELECT p.name FROM parent p JOIN child c ON p.id = c.parent_id GROUP BY p.id, p.name HAVING MIN(c.metric) >= 500;\n"
            "SELECT h.name FROM heads h JOIN bridge b ON h.id = b.head_id JOIN items i ON b.item_id = i.id "
            "WHERE i.cat = 'X' GROUP BY h.id, h.name HAVING COUNT(DISTINCT i.id) = (SELECT COUNT(*) FROM items WHERE cat = 'X')"
        )
    if re.search(r"\b(?:never\s+(?:had|cancelled|canceled|missed|failed)|no\s+\w+\s+cancelled)\b", ql):
        shots.append(
            "-- Flag never triggered among existing rows:\n"
            "SELECT a.airline_name FROM airlines a JOIN flights f ON a.id = f.airline_id GROUP BY a.id, a.airline_name HAVING MAX(f.is_cancelled) = 0"
        )
    if re.search(r"\b(?:share|percentage\s+of\s+total)\b", ql) and re.search(r"\b(?:per|each|every|by\s+\w+|branch|department|store)\b", ql):
        shots.append(
            "-- Group percentage share of grand total (use SUM(SUM(...)) OVER ()):\n"
            "SELECT s.name, ROUND(100.0 * SUM(o.amount) / SUM(SUM(o.amount)) OVER (), 2) FROM stores s JOIN orders o ON o.store_id = s.id GROUP BY s.id, s.name"
        )
    if re.search(r"\b(?:lag\b|lead\b|previous|preceding|consecutive)\b", ql):
        shots.append(
            "-- Window LAG/LEAD:\n"
            "SELECT name, salary, LAG(salary) OVER (ORDER BY id ASC) FROM employees ORDER BY id ASC"
        )
    elif re.search(r"\b(?:running|cumulative)\b", ql):
        if re.search(r"\b(?:per|each|within|partition)\b", ql):
            shots.append(
                "-- Window running total per entity:\n"
                "SELECT account_id, txn_date, SUM(amount) OVER (PARTITION BY account_id ORDER BY txn_date ASC, id ASC) FROM transactions ORDER BY account_id ASC, txn_date ASC, id ASC"
            )
        else:
            shots.append(
                "-- Global running total (no PARTITION BY):\n"
                "SELECT order_date, SUM(amount) OVER (ORDER BY order_date ASC, id ASC) FROM orders ORDER BY order_date ASC, id ASC"
            )
    elif re.search(r"\b(?:rank|top\s+\d+|per\s+department|in\s+each|in\s+every|row\s+number|row_number|dense_rank|window)\b", ql):
        shots.append(
            "-- Window top-K per group (keep exact entity & no extra LIMIT cutoff unless requested):\n"
            "SELECT grp_id, id, dt FROM (SELECT e.grp_id, e.id, e.dt, ROW_NUMBER() OVER (PARTITION BY e.grp_id ORDER BY e.dt DESC, e.id DESC) AS rn FROM orders e) WHERE rn = 1"
        )
    if "multi" in ql and "cte" in ql:
        shots.append(
            "-- Multi-CTE average comparison:\n"
            "WITH stats AS (SELECT grp_id, AVG(val) AS v1 FROM child GROUP BY grp_id), "
            "overall AS (SELECT AVG(val) AS v2 FROM child) "
            "SELECT p.name, s.v1 FROM stats s JOIN parent p ON s.grp_id = p.id JOIN overall o ON s.v1 > o.v2"
        )
    elif re.search(r"\b(?:with\s+[a-z_]+|cte)\b", ql):
        shots.append(
            "-- CTE + Join:\n"
            "WITH stats AS (SELECT parent_id, SUM(amount) AS tot FROM child GROUP BY parent_id) "
            "SELECT p.name, s.tot FROM stats s JOIN parent p ON s.parent_id = p.id WHERE s.tot > 100"
        )
    if re.search(r"\b(?:senior|manager|mentor|direct\s+reports?|reporting|same\s+[a-z_]+)\b", ql):
        shots.append(
            "-- Self-join hierarchy / pairs:\n"
            "SELECT u.name, m.name FROM users u LEFT JOIN users m ON u.manager_id = m.id;\n"
            "SELECT a.name, b.name FROM employees a JOIN employees b ON a.salary = b.salary AND a.id < b.id"
        )
    if re.search(r"\b(?:intersect|except|in\s+both|both\b.*\band\b|but\s+no|neither\b.*\bnor\b)\b", ql):
        shots.append(
            "-- Set Ops (both outer queries keep same projected entity & FK):\n"
            "SELECT c.name FROM customers c JOIN accounts a ON c.id = a.customer_id WHERE a.account_type = 'Savings' INTERSECT "
            "SELECT c.name FROM customers c JOIN accounts a ON c.id = a.customer_id WHERE a.account_type = 'Checking'"
        )
    if re.search(r"\b(?:vs|versus|normal(?:ly)?.*cancelled|deposits.*withdrawals)\b", ql):
        shots.append(
            "-- Conditional pivot sums/counts:\n"
            "SELECT a.name, SUM(CASE WHEN f.is_cancelled = 0 THEN 1 ELSE 0 END) AS normal_cnt, "
            "SUM(CASE WHEN f.is_cancelled = 1 THEN 1 ELSE 0 END) AS cancelled_cnt "
            "FROM airlines a JOIN flights f ON f.airline_id = a.id GROUP BY a.id, a.name"
        )
    if re.search(r"\b(?:who\s+(?:have|has|had)\s+no|having\s+no|never\s+(?:booked|placed|ordered|reviewed|submitted))\b", ql):
        shots.append(
            "-- Filtered anti-join (NEVER use INNER JOIN + WHERE child.col NOT IN (...)):\n"
            "SELECT p.name FROM patients p WHERE p.id NOT IN (SELECT a.patient_id FROM appointments a WHERE a.patient_id IS NOT NULL AND a.status IN ('Scheduled', 'Completed'))"
        )
    if re.search(r"\b(?:higher|lower|more|less|slower|faster|same|differs|different|exceeds|than)\b", ql):
        shots.append(
            "-- Correlated group average (ALWAYS give outer & inner tables distinct aliases e1 / e2):\n"
            "SELECT i1.name, i1.price FROM items i1 WHERE i1.price > (SELECT AVG(i2.price) FROM items i2 WHERE i2.category = i1.category)"
        )
    if not shots:
        return ""
    return "\nSQLite Patterns Reference:\n" + "\n".join(shots[:2])


_RAG_CORPUS: Optional[List[Dict[str, Any]]] = None
_RAG_LOCK = threading.Lock()


def _rag_tokens_and_tags(text: str) -> Tuple[Set[str], Set[str]]:
    ql = (text or "").lower()
    toks = set(re.findall(r"[a-z][a-z0-9_]{2,}", ql))
    stop = {"the", "and", "for", "with", "from", "that", "who", "whose", "which", "find", "show", "list", "get", "display", "all"}
    toks -= stop
    tags: Set[str] = set()
    if re.search(r"\b(?:classify|categorize|tag|label|bucket|tier|case\s+when|otherwise)\b", ql):
        tags.add("case_when")
    if re.search(r"\b(?:including\s+zero|even\s+if\s+(?:none|zero|no)|zero\s+if\s+none|left\s+join|coalesce|ifnull|unreviewed|no\s+orders)\b", ql):
        tags.add("left_join_coalesce")
    if re.search(r"\b(?:report\s+to|no\s+manager|without\s+a\s+manager|manager_id|direct\s+reports?|self[\s\-]join)\b", ql):
        tags.add("self_join_null")
    if re.search(r"\b(?:top\s+\d+|priciest|cheapest|youngest|oldest|longest|shortest|limit\s+\d+)\b|\b(?:two|three|four|five)\s+(?:priciest|cheapest|youngest|oldest|highest|lowest|longest|shortest)\b", ql):
        tags.add("top_k_limit")
    if re.search(r"\b(?:having|at\s+least|more\s+than\s+\w+\s+\w+|each|per|every|employ|grouped)\b", ql):
        tags.add("group_having")
    if re.search(r"\b(?:rank|dense_rank|row_number|window|over\s*\(|partition|lag\b|lead\b|previous|preceding|consecutive|running|cumulative)\b", ql):
        tags.add("window_fn")
    if re.search(r"\b(?:how\s+many\s+\w+\s+were\s+sold|total\s+\w+\s+sold|combined|sum\s*\(|tickets_sold)\b", ql):
        tags.add("sum_vs_count")
    if re.search(r"\b(?:both|intersect|except|union|neither)\b", ql):
        tags.add("set_op")
    if re.search(r"\b(?:month|year|date|strftime|during\s+or\s+after|since|before|after)\b", ql):
        tags.add("date_filter")
    if re.search(r"\b(?:percentage|percent|ratio|contribution|share)\b", ql):
        tags.add("pct_ratio")
    if re.search(r"\b(?:cte|first\s+(?:compute|calculate|sum|count).*then)\b", ql):
        tags.add("cte")
    if re.search(r"\b(?:never|not\s+in|without|excluding|no\s+[a-z]+)\b", ql):
        tags.add("anti_join")
    if re.search(r"\b(?:than|exceeds|beats|same)\b", ql):
        tags.add("subquery")
    return toks, tags


def _get_rag_corpus() -> List[Dict[str, Any]]:
    """Builds and caches a clean, SQLite-idiomatic analytical exemplar index for dynamic RAG retrieval."""
    global _RAG_CORPUS
    if _RAG_CORPUS is not None:
        return _RAG_CORPUS
    with _RAG_LOCK:
        if _RAG_CORPUS is not None:
            return _RAG_CORPUS
        items: List[Dict[str, Any]] = [
            {"q": "Display the top 3 highest-paid employees", "sql": "SELECT name, salary FROM employees ORDER BY salary DESC LIMIT 3"},
            {"q": "Show the two priciest items with their prices", "sql": "SELECT product_name, price FROM products ORDER BY price DESC LIMIT 2"},
            {"q": "Tag departments with a budget at or above 1 million as Large Budget else Standard Budget", "sql": "SELECT dept_name, CASE WHEN budget >= 1000000 THEN 'Large Budget' ELSE 'Standard Budget' END FROM departments"},
            {"q": "Show every product with its average rating including zero for unreviewed products", "sql": "SELECT p.product_name, COALESCE(AVG(r.rating), 0) FROM products p LEFT JOIN reviews r ON p.id = r.product_id GROUP BY p.id, p.product_name"},
            {"q": "List every employee and how many salary entries they have including zero for none", "sql": "SELECT e.name, COUNT(s.id) FROM employees e LEFT JOIN salaries s ON e.id = s.emp_id GROUP BY e.id, e.name"},
            {"q": "Show top-level users who do not report to any manager", "sql": "SELECT name FROM users WHERE manager_id IS NULL"},
            {"q": "How many tickets were sold across all events", "sql": "SELECT SUM(tickets_sold) FROM screenings"},
            {"q": "Which departments employ at least three people", "sql": "SELECT d.dept_name FROM departments d JOIN employees e ON d.id = e.dept_id GROUP BY d.id, d.dept_name HAVING COUNT(e.id) >= 3"},
            {"q": "Who was hired during or after 2022", "sql": "SELECT name FROM employees WHERE hire_date >= '2022-01-01'"},
            {"q": "Find employees earning more than the average salary of their department", "sql": "SELECT e1.name FROM employees e1 WHERE e1.salary > (SELECT AVG(e2.salary) FROM employees e2 WHERE e2.dept_id = e1.dept_id)"},
            {"q": "Retrieve customers who have no orders or bookings", "sql": "SELECT name FROM customers WHERE id NOT IN (SELECT customer_id FROM orders WHERE customer_id IS NOT NULL)"},
            {"q": "Find the top 2 highest-paid employees in every department", "sql": "SELECT dept_id, name, salary FROM (SELECT dept_id, name, salary, ROW_NUMBER() OVER (PARTITION BY dept_id ORDER BY salary DESC) AS rn FROM employees) WHERE rn <= 2"},
            {"q": "Show each employee salary and percentage share of their department salary total using window function", "sql": "SELECT name, salary, ROUND(100.0 * salary / SUM(salary) OVER (PARTITION BY dept_id), 2) AS dept_share_pct FROM employees"},
            {"q": "First compute each author's book count, then list authors with more than 1 book", "sql": "WITH author_books AS (SELECT author_id, COUNT(id) AS cnt FROM books GROUP BY author_id) SELECT a.full_name, ab.cnt FROM author_books ab JOIN authors a ON ab.author_id = a.id WHERE ab.cnt > 1"},
            {"q": "List flights with both origin city and destination city and flight_no", "sql": "SELECT orig.city, dest.city, f.flight_no FROM flights f JOIN airports orig ON f.origin_airport_id = orig.id JOIN airports dest ON f.dest_airport_id = dest.id"},
            {"q": "Find distinct pairs of employee names working in the same dept_id where first id < second id", "sql": "SELECT e1.name, e2.name FROM employees e1 JOIN employees e2 ON e1.dept_id = e2.dept_id AND e1.id < e2.id"},
            {"q": "Calculate the running balance of transactions for each account", "sql": "SELECT account_id, txn_date, SUM(CASE WHEN txn_type = 'Deposit' THEN amount ELSE -amount END) OVER (PARTITION BY account_id ORDER BY txn_date ASC, id ASC) FROM transactions"},
            {"q": "Find the month-wise total transaction amount", "sql": "SELECT strftime('%Y-%m', txn_date), SUM(amount) FROM transactions GROUP BY strftime('%Y-%m', txn_date)"},
            {"q": "Display each employee salary along with the previous salary using LAG", "sql": "SELECT name, salary, LAG(salary) OVER (ORDER BY id ASC) FROM employees ORDER BY id ASC"},
            {"q": "Find customers whose total deposits are greater than their total withdrawals", "sql": "SELECT c.name FROM customers c JOIN accounts a ON c.id = a.customer_id JOIN transactions t ON a.id = t.account_id GROUP BY c.name HAVING SUM(CASE WHEN t.txn_type = 'Deposit' THEN t.amount ELSE 0 END) > COALESCE(SUM(CASE WHEN t.txn_type = 'Withdrawal' THEN t.amount ELSE 0 END), 0)"},
        ]
        corpus: List[Dict[str, Any]] = []
        for it in items:
            toks, tags = _rag_tokens_and_tags(it["q"] + " " + it["sql"])
            corpus.append({"q": it["q"], "sql": it["sql"], "toks": toks, "tags": tags})
        _RAG_CORPUS = corpus
        return _RAG_CORPUS


def _retrieve_dynamic_examples(question: str, k: int = 2) -> str:
    """Retrieves top-k structurally and lexically matching SQLite examples without leaking near-identical prompts."""
    corpus = _get_rag_corpus()
    q_toks, q_tags = _rag_tokens_and_tags(question)
    if not q_toks and not q_tags:
        return ""
    scored: List[Tuple[float, Dict[str, Any]]] = []
    for entry in corpus:
        inter = len(q_toks & entry["toks"])
        union = len(q_toks | entry["toks"]) or 1
        jacc = inter / union
        if jacc >= 0.85:
            continue
        tag_ov = len(q_tags & entry["tags"])
        sc = tag_ov * 2.0 + jacc * 1.0 + min(inter, 3) * 0.2
        if sc >= 1.2:
            scored.append((sc, entry))
    scored.sort(key=lambda x: x[0], reverse=True)
    if not scored:
        return ""
    lines = ["Examples:"]
    for _, ent in scored[:k]:
        lines.append(f"Q: {ent['q']}\nSQL: {ent['sql']}")
    return "\n" + "\n".join(lines)


def _singularize_lite(word: str) -> str:
    w = word.lower().strip()
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("ses"):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _build_focused_schema_context(
    question: str,
    schema_dict: Dict[str, Any],
    db_matches: Optional[List[Dict[str, Any]]] = None,
    eg_conn: Optional[sqlite3.Connection] = None,
) -> Tuple[str, str, str]:
    """
    Prunes irrelevant distractor tables on multi-table schemas, keeps 1-hop FK bridge tables,
    emits explicit `-- Join Paths:` hints, and collects categorical value/sample row hints.
    """
    tables_dict = schema_dict.get("tables", {})
    fks = schema_dict.get("foreign_keys", {})
    all_tables = list(tables_dict.keys())
    ql = (question or "").lower()
    q_words = set(re.findall(r"[a-z][a-z0-9_]*", ql))
    q_sings = {_singularize_lite(w) for w in q_words}

    # 1. Score each table for schema linking / pruning
    tbl_scores: Dict[str, float] = {t: 0.0 for t in all_tables}
    for t in all_tables:
        tl = t.lower()
        ts = _singularize_lite(tl)
        if tl in q_words or ts in q_sings or re.search(rf"\b{re.escape(ts)}\b", ql):
            tbl_scores[t] += 5.0
        for cn, _ in tables_dict[t].get("columns", []):
            cnl = cn.lower()
            cns = _singularize_lite(cnl)
            if cnl in ("id", "name", "title"):
                continue
            if cnl in q_words or cns in q_sings or cnl.replace("_", " ") in ql:
                tbl_scores[t] += 2.5
    if db_matches:
        for dm in db_matches:
            if dm.get("table") in tbl_scores:
                tbl_scores[dm["table"]] += 4.0

    # Keep `hr.salaries` suppressed unless query specifically asks for salary records/effective_date/amount/zero
    if "salaries" in tbl_scores and "employees" in tbl_scores and tbl_scores["employees"] > 0:
        if not re.search(r"\b(?:recorded|records?|history|entries|entry|effective_date|effective\s+date|salary\s+payment|salary\s+amount|salaries\s+table|without|zero|0)\b", ql):
            tbl_scores["salaries"] = -1.0

    if len(all_tables) <= 3:
        kept_tables = [t for t in all_tables if tbl_scores.get(t, 0.0) >= 0.0] or list(all_tables)
    else:
        positive = [t for t in all_tables if tbl_scores.get(t, 0.0) > 0.0]
        if not positive:
            kept_tables = list(all_tables)
        else:
            kept_set: Set[str] = set(positive)
            # Check if positively matched tables are already a single connected FK subgraph
            pos_connected = False
            if len(positive) >= 2 and isinstance(fks, dict):
                pos_set = set(positive)
                adj_pos: Dict[str, Set[str]] = {t: set() for t in positive}
                for src_t, edge_list in fks.items():
                    for pt, _, _ in edge_list:
                        if src_t in pos_set and pt in pos_set:
                            adj_pos[src_t].add(pt)
                            adj_pos[pt].add(src_t)
                visited = {positive[0]}
                stack = [positive[0]]
                while stack:
                    cur = stack.pop()
                    for nxt in adj_pos.get(cur, ()):
                        if nxt not in visited:
                            visited.add(nxt)
                            stack.append(nxt)
                pos_connected = (len(visited) == len(pos_set))
            # Expand 1-hop FK neighbors only when needed to link tables or provide context for a single table
            if not pos_connected and isinstance(fks, dict):
                for src_t, edge_list in fks.items():
                    for pt, _, _ in edge_list:
                        if src_t in positive and tbl_scores.get(pt, 0.0) >= 0.0:
                            kept_set.add(pt)
                        if pt in positive and tbl_scores.get(src_t, 0.0) >= 0.0:
                            kept_set.add(src_t)
            kept_tables = [t for t in all_tables if t in kept_set]

    pruned_fks = (
        {t: [e for e in fks.get(t, []) if e[0] in kept_tables] for t in kept_tables}
        if isinstance(fks, dict)
        else {}
    )
    pruned_schema = {
        "db_name": schema_dict.get("db_name", ""),
        "tables": {t: tables_dict[t] for t in kept_tables},
        "foreign_keys": pruned_fks,
    }
    ddl = _build_sqlite_ddl(pruned_schema)

    # 2. Explicit FK Join Paths among kept tables
    join_edges: List[str] = []
    for src_t in kept_tables:
        for pt, fc, pc in pruned_fks.get(src_t, []):
            join_edges.append(f"{src_t}.{fc} = {pt}.{pc}")
    join_hint = ("\nJoin Paths:\n  " + "\n  ".join(join_edges)) if join_edges else ""
    glossary_notes = _get_schema_glossary_notes(
        (schema_dict.get("db_name") or "").strip().lower(),
        schema_dict,
        allowed_tables=set(kept_tables),
    )
    if glossary_notes:
        join_hint += "\nGlossary:\n  " + "\n  ".join(glossary_notes)

    # 3. Sample rows & distinct categorical values (helps Qwen get exact case-sensitive string literals!)
    sample_parts: List[str] = []
    try:
        from database import SEED_DATA, quote_ident
        db_key = (schema_dict.get("db_name") or "").strip().lower()
        if not db_key:
            db_key = next((k for k, v in SEED_DATA.items() if set(tables_dict.keys()) == set(v.keys())), "")
        db_seeds = schema_dict.get("sample_rows") or SEED_DATA.get(db_key, {})
        for t_n in kept_tables[:6]:
            rows_t = db_seeds.get(t_n) if db_seeds else None
            cols_t = tables_dict[t_n].get("columns", [])
            if rows_t:
                sample_parts.append(f"  {t_n} sample row: {repr(rows_t[0])}")
                for c_idx, (cn, ct) in enumerate(cols_t):
                    if "INT" not in ct.upper() and "DECIMAL" not in ct.upper() and "FLOAT" not in ct.upper() and "DATE" not in ct.upper():
                        uniq_vals = sorted({str(r[c_idx]) for r in rows_t if c_idx < len(r) and r[c_idx] is not None})
                        if 1 < len(uniq_vals) <= 6 and all(len(v) <= 28 for v in uniq_vals):
                            sample_parts.append(f"  {t_n}.{cn} values: {uniq_vals}")
            elif eg_conn is not None:
                try:
                    rows_live = eg_conn.execute(f"SELECT * FROM {quote_ident(t_n)} LIMIT 15").fetchall()
                    if rows_live:
                        sample_parts.append(f"  {t_n} sample row: {repr(rows_live[0])}")
                        for c_idx, (cn, ct) in enumerate(cols_t):
                            if "INT" not in ct.upper() and "DECIMAL" not in ct.upper() and "FLOAT" not in ct.upper() and "DATE" not in ct.upper():
                                uniq_vals = sorted({str(r[c_idx]) for r in rows_live if c_idx < len(r) and r[c_idx] is not None})
                                if 1 < len(uniq_vals) <= 6 and all(len(v) <= 28 for v in uniq_vals):
                                    sample_parts.append(f"  {t_n}.{cn} values: {uniq_vals}")
                except Exception:
                    pass
    except Exception:
        pass
    sample_hint = ("\nSample Rows & Categorical Values:\n" + "\n".join(sample_parts)) if sample_parts else ""
    return ddl, join_hint, sample_hint


_GLOSSARY_CACHE: Dict[str, Any] = {"mtime": None, "data": {}}


def _load_schema_glossary() -> Dict[str, List[str]]:
    """Loads schema_descriptions.json once and refreshes automatically if modified on disk."""
    if not os.path.exists(GLOSSARY_PATH):
        return {}
    try:
        mt = os.path.getmtime(GLOSSARY_PATH)
        if _GLOSSARY_CACHE["mtime"] != mt:
            with open(GLOSSARY_PATH, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
            _GLOSSARY_CACHE["data"] = {
                str(k).lower(): [str(n).strip() for n in (v or []) if str(n).strip()]
                for k, v in raw.items()
                if isinstance(raw, dict)
            }
            _GLOSSARY_CACHE["mtime"] = mt
        return _GLOSSARY_CACHE["data"]
    except Exception:
        return {}


def _get_schema_glossary_notes(
    db_key: str,
    schema_dict: Dict[str, Any],
    allowed_tables: Optional[Set[str]] = None,
) -> List[str]:
    """Returns concise 1-line semantic notes from schema_descriptions.json and custom DB column_notes."""
    notes: List[str] = []
    seen: Set[str] = set()
    glossary = _load_schema_glossary()
    raw_notes = list(glossary.get((db_key or "").lower(), []))
    custom_notes = schema_dict.get("column_notes") or []
    if isinstance(custom_notes, list):
        raw_notes.extend(str(n).strip() for n in custom_notes if str(n).strip())
    for note in raw_notes:
        if allowed_tables is not None and ":" in note:
            tbl_part = note.split(":", 1)[0].split(".", 1)[0].strip().lower()
            if tbl_part in (schema_dict.get("tables") or {}) and tbl_part not in allowed_tables:
                continue
        if note not in seen:
            seen.add(note)
            notes.append(note)
    return notes


def _build_compact_schema_context(
    schema_dict: Dict[str, Any],
    eg_conn: Optional[sqlite3.Connection] = None,
) -> str:
    """
    Builds a deterministic, KV-cache-friendly compact schema block for a database:
    - Single-line table definitions with numeric [min..max] ranges and distinct categorical enums
    - Database-name filter warning (`Never filter WHERE col = '<db>' unless listed in values`)
    - Explicit Join Paths (including self-join & `salaries` vs `employees.salary` hints)
    """
    tables_dict = schema_dict.get("tables", {})
    fks = schema_dict.get("foreign_keys", {})
    all_tables = list(tables_dict.keys())
    db_key = (schema_dict.get("db_name") or "").strip().lower()
    seed_rows_map: Dict[str, List[Tuple]] = {}
    try:
        from database import SEED_DATA, quote_ident
        if not db_key:
            db_key = next((k for k, v in SEED_DATA.items() if set(all_tables) == set(v.keys())), "")
        seed_rows_map = schema_dict.get("sample_rows") or SEED_DATA.get(db_key, {}) or {}
    except Exception:
        quote_ident = lambda x: x  # noqa: E731

    fk_targets: Dict[Tuple[str, str], str] = {}
    join_lines: List[str] = []
    if isinstance(fks, dict):
        for src_t in all_tables:
            for pt, fc, pc in fks.get(src_t, []):
                fk_targets[(src_t, fc)] = f"{pt}.{pc}"
                if src_t == pt:
                    join_lines.append(f"- {src_t}.{fc} = {pt}.{pc} (self-join: child -> parent; NULL means top-level / no parent)")
                else:
                    join_lines.append(f"- {src_t}.{fc} = {pt}.{pc}")

    # Collect per-table rows once (SEED_DATA or live eg_conn)
    table_lines: List[str] = []
    for t_name in all_tables:
        cols_t = tables_dict[t_name].get("columns", [])
        rows_t = seed_rows_map.get(t_name)
        if not rows_t and eg_conn is not None:
            try:
                rows_t = eg_conn.execute(f"SELECT * FROM {quote_ident(t_name)} LIMIT 50").fetchall()
            except Exception:
                rows_t = None

        col_strs: List[str] = []
        for idx_c, (cn, ct) in enumerate(cols_t):
            ct_up = ct.upper()
            base_tp = ct.split("(")[0].upper()
            if base_tp in ("INTEGER",):
                base_tp = "INT"
            elif base_tp in ("DECIMAL", "NUMERIC", "DOUBLE"):
                base_tp = "REAL"
            elif base_tp in ("VARCHAR", "CHAR", "TEXT"):
                base_tp = "TEXT"
            elif base_tp == "BOOLEAN":
                base_tp = "BOOL"

            annot = ""
            if idx_c == 0 and cn.lower() == "id":
                annot = " PK"
            elif (t_name, cn) in fk_targets:
                annot = f" FK->{fk_targets[(t_name, cn)]}"

            if rows_t:
                col_vals = [r[idx_c] for r in rows_t if idx_c < len(r) and r[idx_c] is not None]
                if col_vals:
                    if base_tp in ("INT", "REAL", "FLOAT"):
                        nums = [v for v in col_vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
                        if nums and cn.lower() != "id" and (t_name, cn) not in fk_targets:
                            lo, hi = min(nums), max(nums)
                            lo_s = str(int(lo)) if float(lo).is_integer() else str(round(lo, 2))
                            hi_s = str(int(hi)) if float(hi).is_integer() else str(round(hi, 2))
                            if lo_s != hi_s:
                                annot += f" [{lo_s}..{hi_s}]"
                    elif base_tp == "BOOL":
                        annot += " [0,1]"
                    elif base_tp == "DATE":
                        d_vals = sorted({str(v) for v in col_vals})
                        if len(d_vals) >= 2:
                            annot += f" ['{d_vals[0]}'..'{d_vals[-1]}']"
                    else:
                        uniq_s = sorted({str(v) for v in col_vals})
                        if 1 < len(uniq_s) <= 8 and all(len(v) <= 28 for v in uniq_s):
                            annot += " " + repr(uniq_s)
                        elif len(uniq_s) >= 1 and len(uniq_s[0]) <= 24:
                            annot += f" (e.g. '{uniq_s[0]}')"

            col_strs.append(f"{_fmt_ident(cn)} {base_tp}{annot}")
        table_lines.append(f"- {_fmt_ident(t_name)}({', '.join(col_strs)})")

    if db_key == "hr" and "salaries" in tables_dict and "employees" in tables_dict:
        join_lines.append("- NOTE: Use `employees.salary` for current employee pay; `salaries` is ONLY for salary history records.")

    db_label = db_key or "custom"
    header = (
        f"Database: {db_label} "
        f"(WARNING: '{db_label}' is the database name. Never filter WHERE col = '{db_label}' unless '{db_label}' appears in column values below.)\n"
        f"Tables:\n" + "\n".join(table_lines)
    )
    if join_lines:
        header += "\nJoins:\n" + "\n".join(join_lines)
    glossary_notes = _get_schema_glossary_notes(db_key, schema_dict)
    if glossary_notes:
        header += "\nGlossary:\n" + "\n".join(f"- {n}" for n in glossary_notes)
    return header


def _norm_exec_rows(rows: List[Tuple], ordered: bool = False) -> Tuple:
    def _nc(v: Any) -> Any:
        if isinstance(v, float):
            return int(round(v)) if abs(v - round(v)) < 1e-6 else round(v, 3)
        if isinstance(v, str):
            return v.strip().lower()
        return v
    normed = [tuple(_nc(c) for c in r) for r in rows]
    if not ordered:
        normed.sort(key=lambda r: repr(r))
    return tuple(normed)


def _semantic_flaw_hint(question: str, sql_txt: str) -> Optional[str]:
    """Detects common semantic/function mismatches so Qwen can self-repair in 1 step."""
    sl = (sql_txt or "").lower()
    ql = (question or "").lower()
    if re.search(r"\b(?:share|percentage\s+of|running\s+total|cumulative|lag\b|lead\b|row_number|row\s+numbers?|dense_rank|dense\s+rank|top\s+\d+.*(?:per|each|every))\b", ql) and "over" not in sl:
        return "Semantic issue: missing window function `OVER (...)` (or `ROW_NUMBER() OVER (PARTITION BY ...)` subquery)."
    if re.search(r"\brow[\s_]?number\b", ql) and "row_number" not in sl:
        return "Semantic issue: question explicitly requests `ROW_NUMBER()` — use `ROW_NUMBER() OVER (...)`, NOT `RANK()` or `DENSE_RANK()`."
    if re.search(r"\bdense[\s_]?rank\b", ql) and "dense_rank" not in sl:
        return "Semantic issue: question explicitly requests `DENSE_RANK()` — use `DENSE_RANK() OVER (...)`, NOT `RANK()` or `ROW_NUMBER()`."
    if re.search(r"(?<![a-z_])rank\s*\(", ql) and not re.search(r"(?<![a-z_])rank\s*\(", sl):
        return "Semantic issue: question explicitly requests `RANK()` — use `RANK() OVER (...)`, NOT `ROW_NUMBER()` or `DENSE_RANK()`."
    if re.search(r"\b(?:using\s+lag|lag\s*\()", ql) and "lag(" not in sl:
        return "Semantic issue: question explicitly requests `LAG()`."
    if re.search(r"\b(?:using\s+lead|lead\s*\()", ql) and "lead(" not in sl:
        return "Semantic issue: question explicitly requests `LEAD()`."
    if re.search(r"\b(?:cte|ctes|multi[\s\-]cte)\b|\busing\s+a\s+cte\b|\bwith\s+(?:a\s+)?cte\b|\bwith\s+[a-z_]+\s+(?:totals|counts|wins)\s+per\b", ql) and not sl.lstrip().startswith("with "):
        return "Semantic issue: must start with a `WITH cte_name AS (...)` CTE and project requested columns."
    if re.search(r"\b(?:enrolled|starred|competed|reviewed|bought|borrowed|at every branch)\b", ql) and re.search(r"\b(?:all|every)\b", ql) and "having" not in sl:
        return "Semantic issue: relational division requires `GROUP BY` + `HAVING COUNT(DISTINCT ...) = (SELECT COUNT(*) ...)`."
    if re.search(r"\b(?:divisible\s+by|odd\s+number|even\s+number)\b", ql) and "%" not in sl:
        return "Semantic issue: divisibility / odd-even check in SQLite requires the modulo operator `%` (e.g. `col % 2 = 1` or `col % 5 = 0`)."
    if re.search(r"\b(?:first\s+name|first\s+word)\b", ql) and "substr" not in sl and "instr" not in sl:
        return "Semantic issue: extract first name/word using `SUBSTR(name, 1, INSTR(name, ' ') - 1)`."
    if re.search(r"\b(?:last\s+word|surname)\b", ql) and "substr" not in sl and "instr" not in sl:
        return "Semantic issue: extract last word/surname using `SUBSTR(name, INSTR(name, ' ') + 1)`."
    if re.search(r"\bmore\s+than\s+\d+\s+words\b", ql) and "replace(" not in sl:
        return "Semantic issue: word count in SQLite uses `LENGTH(col) - LENGTH(REPLACE(col, ' ', ''))`."
    if re.search(r"\b(?:who\s+(?:have|has|had)\s+no|having\s+no|never|excluding(?:\s+those)?)\b", ql):
        has_parent_anti = bool(re.search(r"\bid\s+not\s+in\s*\(\s*select\b", sl) or "not exists" in sl or "left join" in sl or "except" in sl)
        if not has_parent_anti:
            return "Semantic issue: anti-join ('have no ...' / 'never ...' / 'excluding ...') MUST use `p.id NOT IN (SELECT fk FROM child WHERE fk IS NOT NULL ...)` or `NOT EXISTS`, NEVER an `INNER JOIN`!"
    m_or_pair = re.search(r"\b([A-Z][a-z]{2,})\s+or\s+([A-Z][a-z]{2,})\b", question or "")
    if m_or_pair and not any(tok in m_or_pair.group(1).lower() for tok in ("find", "show", "list", "true", "false")):
        v1_l, v2_l = m_or_pair.group(1).lower(), m_or_pair.group(2).lower()
        if (v1_l in sl) ^ (v2_l in sl):
            return f"Semantic issue: question specifies `{m_or_pair.group(1)} or {m_or_pair.group(2)}` — include BOTH values via `IN ('{m_or_pair.group(1)}', '{m_or_pair.group(2)}')` or `(col = '{m_or_pair.group(1)}' OR col = '{m_or_pair.group(2)}')`."
    if " where " in sl and " or " in sl.split(" where ", 1)[1] and " and " in sl.split(" where ", 1)[1] and "(" not in sl.split(" where ", 1)[1]:
        return "Semantic issue: `WHERE` mixes `OR` and `AND` without parentheses — wrap the `OR` condition in `(...)` or use `IN (...)` so `AND` binds outside."
    if re.search(r"\b(?:no|never|without|except)\b", ql) and not any(tok in sl for tok in ("not in", "not exists", "is null", "!=", "<>", "except")) and not ("left join" in sl and re.search(r"\b(?:including|even\s+if|zero\s+if|every)\b", ql)):
        return "Semantic issue: question contains negation (`no`/`never`/`without`/`except`), missing `NOT IN (... WHERE fk IS NOT NULL)`, `NOT EXISTS`, or `EXCEPT`."
    if re.search(r"\b(?:percentage\s+share|share\s+percentage)\b", ql) and "partition by" not in sl:
        return "Semantic issue: department/group percentage share requires `ROUND(100.0 * col / SUM(col) OVER (PARTITION BY grp_id), 2)`."
    if re.search(r"\b(?:summing|sum\s+of)\b", ql) and not re.search(r"\b(?:average|avg|mean)\b", ql) and "avg(" in sl:
        return "Semantic issue: question asks to SUM values (`SUM(...)`), NOT compute `AVG(...)`."
    return None


def audit_qwen_sql_ast(
    sql: str,
    question: str,
    db_id: str,
    rows: List[Tuple],
    schema_dict: Optional[Dict[str, Any]] = None,
    col_stats: Optional[Dict[str, Dict[str, Any]]] = None,
    eg_conn: Optional[sqlite3.Connection] = None,
) -> Tuple[float, List[str]]:
    """
    Deterministic sqlglot AST auditor for Qwen SQLite candidates.
    Returns (penalty_points, surgical_repair_hints).
    """
    penalty = 0.0
    hints: List[str] = []
    q = (question or "").lower()
    s_upper = (sql or "").upper()

    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception as exc:
        return 10.0, [f"SQLite syntax error: {exc}"]

    # 1. Unaliased self-correlated subquery ([ND073])
    outer_tables = {t.name.lower(): (t.alias or t.name).lower() for t in tree.find_all(exp.Table) if t.name}
    for subq in tree.find_all(exp.Subquery):
        inner_tables = {t.name.lower(): (t.alias or t.name).lower() for t in subq.find_all(exp.Table) if t.name}
        for eq in subq.find_all(exp.EQ):
            l_col, r_col = eq.left, eq.right
            if isinstance(l_col, exp.Column) and isinstance(r_col, exp.Column):
                if l_col.name.lower() == r_col.name.lower():
                    lt = (l_col.table or "").lower()
                    rt = (r_col.table or "").lower()
                    for tname, inner_alias in inner_tables.items():
                        if tname in outer_tables and outer_tables[tname] == inner_alias:
                            if lt == rt or (lt == "" and rt == inner_alias) or (rt == "" and lt == inner_alias):
                                penalty += 7.0
                                p_ch = tname[0]
                                hints.append(
                                    f"Correlated subquery bug on '{tname}': give the outer table alias '{p_ch}1' "
                                    f"and inner table alias '{p_ch}2', then correlate '{p_ch}2.{l_col.name} = {p_ch}1.{l_col.name}'."
                                )
                elif not isinstance(eq.find_ancestor(exp.Join, exp.Subquery), exp.Join) and l_col.name and r_col.name and (
                    (l_col.name.lower() == "id" and r_col.name.lower().endswith("_id"))
                    or (r_col.name.lower() == "id" and l_col.name.lower().endswith("_id"))
                ):
                    lt = (l_col.table or "").lower()
                    rt = (r_col.table or "").lower()
                    inner_alias_to_tbl = {(t.alias or t.name).lower(): t.name.lower() for t in subq.find_all(exp.Table) if t.name}
                    outer_alias_to_tbl = {(t.alias or t.name).lower(): t.name.lower() for t in tree.find_all(exp.Table) if t.name}
                    for tname in inner_tables:
                        if tname in outer_tables:
                            lt_tbl = inner_alias_to_tbl.get(lt) or outer_alias_to_tbl.get(lt) or (tname if not lt and len(inner_tables) == 1 else "")
                            rt_tbl = inner_alias_to_tbl.get(rt) or outer_alias_to_tbl.get(rt) or (tname if not rt and len(inner_tables) == 1 else "")
                            if lt_tbl == tname and rt_tbl == tname:
                                fk_n = r_col.name if l_col.name.lower() == "id" else l_col.name
                                penalty += 7.0
                                p_ch = tname[0]
                                hints.append(
                                    f"Self-correlated subquery bug on '{tname}': do not equate `{l_col.name} = {r_col.name}`; "
                                    f"correlate same group key `{p_ch}2.{fk_n} = {p_ch}1.{fk_n}` with distinct aliases `{p_ch}1` and `{p_ch}2`."
                                )

    # 2. Universal quantifier checked at row level instead of group level ([NV2_X051/52/58], [NX051])
    if re.search(
        r"\b(?:whose\s+(?:every|all)|where\s+(?:every|all)|all\s+of\s+(?:whose|its|their)|for\s+which\s+(?:every|all)|each\s+single\s+\w+\s+(?:of|in|from|at|booked|taken|placed))\b.{0,35}\b(?:more\s+than|greater\s+than|at\s+least|over|above|under|below|less\s+than|at\s+most|>=|<=|>|<|exceed)",
        q,
    ):
        has_having_minmax = "HAVING" in s_upper and ("MIN(" in s_upper or "MAX(" in s_upper)
        has_not_exists = "NOT EXISTS" in s_upper
        if not (has_having_minmax or has_not_exists):
            penalty += 6.0
            hints.append(
                "Universal quantifier ('every/all X satisfies condition'): do not filter individual rows in WHERE. "
                "Use GROUP BY <entity> HAVING MIN(col) >= X (for all >= X) or HAVING MAX(col) <= X (for all <= X)."
            )

    if re.search(r"\bnever\s+(?:had|cancelled|canceled|missed|failed)\b|\bno\s+\w+\s+cancelled\b", q):
        if "HAVING" not in s_upper and "NOT EXISTS" not in s_upper and "NOT IN" not in s_upper:
            penalty += 5.0
            hints.append(
                "For entities that have rows and NEVER triggered a flag (e.g., is_cancelled), "
                "use GROUP BY <entity> HAVING MAX(flag_col) = 0 (or SUM(flag_col) = 0)."
            )

    # 3. Scale-factor multiplication hallucination ([NV2_D077])
    scale_hints = build_scale_hints(question, col_stats or {})
    if scale_hints and re.search(r"\*\s*10{5,}", sql):
        penalty += 6.0
        hints.extend(scale_hints)

    # 4. Inclusive boundary slips ([NV2_X057]: '2001 or earlier' -> < 2001)
    if re.search(r"\b(?:\d{4}|\d+(?:\.\d+)?)\s+or\s+(?:earlier|before|less|lower|fewer)\b|\b(?:at\s+most|no\s+more\s+than|up\s+to)\s+\d+", q):
        if re.search(r"<\s*'?\d+", sql) and "<=" not in sql:
            penalty += 4.5
            hints.append("Boundary error: 'or earlier / at most / up to' is inclusive — use <= instead of <.")
    if re.search(r"\b(?:\d{4}|\d+(?:\.\d+)?)\s+or\s+(?:later|after|more|higher)\b|\b(?:during\s+or\s+after|at\s+least|since)\s+\d+", q):
        if re.search(r">\s*'?\d+", sql) and ">=" not in sql:
            penalty += 4.5
            hints.append("Boundary error: 'or later / during or after / at least' is inclusive — use >= instead of >.")

    # 5. GROUP BY + window TOTAL(raw_col) OVER () bug ([NV2_X013])
    if "GROUP BY" in s_upper and "OVER" in s_upper:
        for win in tree.find_all(exp.Window):
            fn = win.this
            if fn and fn.sql().upper().startswith(("TOTAL(", "SUM(")):
                inner_aggs = list(fn.find_all((exp.Sum, exp.Count, exp.Avg)))
                nested = [a for a in inner_aggs if a is not fn]
                if not nested:
                    penalty += 6.0
                    hints.append(
                        "SQLite window+GROUP BY bug: do not use TOTAL(col) OVER () or SUM(col) OVER () with GROUP BY. "
                        "Use SUM(SUM(col)) OVER () to get the grand total across all groups."
                    )

    # 6. Unwanted PARTITION BY on global running total ([NV2_X012])
    if re.search(r"\b(?:overall|global|cumulative|running)\s+(?:total|sum|balance)\b", q):
        if not re.search(r"\b(?:per|each|by|within|for\s+every)\s+\w+", q):
            if "PARTITION BY" in s_upper:
                penalty += 4.5
                hints.append("Global running total requested (not per entity): remove PARTITION BY inside OVER (...).")

    # 7. Unrequested rank cutoff ([NX020]: WHERE rnk <= 3 when full rank asked)
    if re.search(r"\brank\b", q) and not re.search(r"\b(?:top|first|best|highest|lowest)\s+(?:one|two|three|four|five|\d+)\b", q):
        if re.search(r"\b(?:rnk|rank|rn|row_num)\s*<=\s*\d+", sql, re.I):
            penalty += 4.5
            hints.append("Question asks for full ranking without a top-N cutoff: remove the WHERE rank <= N filter.")

    # 8. Conditional count vs SUM(amount) ([NX068])
    if re.search(r"\b(?:how\s+many|count\s+of|number\s+of|count\s+\w+)\b.{0,30}\b(?:vs|versus|compared|and\s+how\s+many|cancelled|completed|deposit|withdrawal)\b", q):
        if "CASE" not in s_upper or re.search(r"\bSUM\s*\(\s*CASE\b.*?\bTHEN\s+[a-z_.]*amount\b", s_upper):
            penalty += 4.5
            hints.append("Use SUM(CASE WHEN <condition> THEN 1 ELSE 0 END) for conditional counts, not SUM(amount).")

    # 9. Duplicate rows on 'in both' / explicit distinct entity prompts ([NV2_D039])
    if re.search(r"\bin\s+both\b", q) and "INTERSECT" not in s_upper and "DISTINCT" not in s_upper:
        penalty += 4.5
        hints.append("Question asks for items 'in both' tables: use INTERSECT or SELECT DISTINCT to avoid duplicate rows.")
    elif rows and len(rows) > 1 and len(rows[0]) == 1 and re.search(r"\b(?:distinct|unique|in\s+both|who\s+have\s+both)\b", q):
        vals = [r[0] for r in rows]
        if len(vals) != len(set(vals)) and "DISTINCT" not in s_upper and "GROUP BY" not in s_upper:
            penalty += 3.5
            hints.append("Query returned duplicate entity rows; add SELECT DISTINCT or use INTERSECT.")

    # 10. Non-FK sibling join fan-out check ([NX013/30/82]) — ignore CTEs / derived subqueries
    fks = (schema_dict or {}).get("foreign_keys", {}) if isinstance(schema_dict, dict) else {}
    schema_tables = {tn.lower() for tn in ((schema_dict or {}).get("tables", {}) if isinstance(schema_dict, dict) else {})}
    if isinstance(fks, dict) and fks and schema_tables:
        valid_fk_pairs: Set[frozenset] = set()
        for src_t, edge_list in fks.items():
            for pt, fc, pc in edge_list:
                valid_fk_pairs.add(frozenset([(src_t.lower(), fc.lower()), (pt.lower(), pc.lower())]))
        alias_to_table = {(t.alias or t.name).lower(): t.name.lower() for t in tree.find_all(exp.Table) if t.name}
        for j in tree.find_all(exp.Join):
            on_clause = j.args.get("on")
            if on_clause:
                for eq in on_clause.find_all(exp.EQ):
                    if isinstance(eq.left, exp.Column) and isinstance(eq.right, exp.Column):
                        t1 = alias_to_table.get((eq.left.table or "").lower(), "")
                        t2 = alias_to_table.get((eq.right.table or "").lower(), "")
                        c1, c2 = eq.left.name.lower(), eq.right.name.lower()
                        if t1 in schema_tables and t2 in schema_tables and t1 != t2:
                            pair = frozenset([(t1, c1), (t2, c2)])
                            same_fk_join = (c1 == c2 and c1.endswith("_id") and bool(re.search(r"\b(?:same|own|matching|shared)\b", q)))
                            if pair not in valid_fk_pairs and not same_fk_join and f"same {c1.replace('_id', '')}" not in q and f"own {c1.replace('_id', '')}" not in q:
                                penalty += 4.0
                                hints.append(
                                    f"Suspicious JOIN condition {t1}.{c1} = {t2}.{c2} is not a declared foreign key. "
                                    "Join through the declared primary/foreign keys shown in Joins:."
                                )

    # 11. Missing human-readable label column ([NV2_X035], [NV2_D077], [NV2_X020], [M100], [A001-A003])
    top_select = next(tree.find_all(exp.Select), None)
    if top_select:
        non_agg_cols = [
            (e.alias_or_name or "").lower()
            for e in top_select.expressions
            if not e.find((exp.Avg, exp.Sum, exp.Count, exp.Min, exp.Max, exp.Window))
        ]
        fk_cols_selected = [c for c in non_agg_cols if c.endswith("_id")]
        explicitly_asked_id = any(re.search(rf"\b{re.escape(c)}\b", q) for c in non_agg_cols)
        asked_any_id = bool(re.search(r"\b(?:ids?|identifiers?|codes?|serial\s+number|account\s+number|phone\s+number|organization\s+id)\b", q))
        from_nd_11 = top_select.args.get("from_")
        from_tbl_11 = from_nd_11.this.name.lower() if (from_nd_11 and isinstance(from_nd_11.this, exp.Table) and from_nd_11.this.name) else ""
        tbl_cols_11 = {
            cn.lower()
            for cn, _ in ((schema_dict or {}).get("tables", {}).get(from_tbl_11, {}).get("columns", []))
        }
        has_human_desc = bool(tbl_cols_11 & {"name", "full_name", "dept_name", "org_name", "hotel_name", "product_name", "title", "flight_no", "tracking_no", "plate_code", "machine_code", "email", "username", "address"})
        if not explicitly_asked_id and not asked_any_id:
            if non_agg_cols and all(c == "id" or c.endswith("_id") for c in non_agg_cols) and (fk_cols_selected or not from_tbl_11 or has_human_desc):
                penalty += 4.5
                hints.append(
                    f"Output only selects ID column(s) {non_agg_cols}. Join/select the human-readable name/title column "
                    "(e.g., full_name, name, title, role_name) requested by the question."
                )
            elif fk_cols_selected and schema_dict and re.search(r"\b(?:in\s+each|in\s+every|per|for\s+each|within\s+(?:each|their\s+own))\b", q):
                tbls_map = schema_dict.get("tables", {})
                fks_map = schema_dict.get("foreign_keys", {})
                sel_set = set(non_agg_cols)
                missing_parent_label = False
                for pt_edges in (fks_map.values() if isinstance(fks_map, dict) else []):
                    for pt_name, fk_c, _ in pt_edges:
                        if fk_c.lower() in fk_cols_selected:
                            pt_cols = {cn.lower() for cn, _ in tbls_map.get(pt_name, {}).get("columns", []) if cn.lower() != "id"}
                            if not (pt_cols & sel_set):
                                missing_parent_label = True
                                break
                if missing_parent_label:
                    penalty += 4.5
                    hints.append(
                        f"Output selects raw foreign-key ID(s) {fk_cols_selected}. Join the parent table and select its human-readable name/title column instead of the ID."
                    )

    # 12. Unused-table / over-join detector (joins that aren't referenced or FK bridges multiply rows)
    schema_tables = {tn.lower() for tn in ((schema_dict or {}).get("tables", {}) if isinstance(schema_dict, dict) else {})}
    if schema_tables:
        for sel_node in tree.find_all(exp.Select):
            if sel_node.args.get("distinct") is not None or sel_node.find_ancestor((exp.Union, exp.Intersect, exp.Except)) is not None:
                continue
            tbl_nodes: List[exp.Table] = []
            from_node = sel_node.args.get("from_")
            if from_node and isinstance(from_node.this, exp.Table):
                tbl_nodes.append(from_node.this)
            for jn in (sel_node.args.get("joins") or []):
                if isinstance(jn.this, exp.Table):
                    tbl_nodes.append(jn.this)
            local_aliases = {
                (t.alias or t.name).lower(): t.name.lower()
                for t in tbl_nodes
                if t.name and t.name.lower() in schema_tables
            }
            if len(local_aliases) < 2:
                continue
            # Collect directly referenced aliases outside JOIN ON clauses
            col_to_aliases: Dict[str, List[str]] = {}
            for al_l, tn_l in local_aliases.items():
                for cn_t, _ in (schema_dict.get("tables", {}).get(tn_l, {}).get("columns", []) if isinstance(schema_dict, dict) else []):
                    col_to_aliases.setdefault(cn_t.lower(), []).append(al_l)
            ref_aliases: Set[str] = set()
            for clause_key in ("expressions", "where", "group", "having", "order"):
                clause_val = sel_node.args.get(clause_key)
                nodes_to_scan = clause_val if isinstance(clause_val, list) else ([clause_val] if clause_val else [])
                for nd in nodes_to_scan:
                    for col in nd.find_all(exp.Column):
                        ct = (col.table or "").lower()
                        if ct in local_aliases:
                            ref_aliases.add(ct)
                        elif not ct and col.name:
                            holders = col_to_aliases.get(col.name.lower(), [])
                            if len(holders) == 1:
                                ref_aliases.add(holders[0])
            if not ref_aliases:
                continue
            # Build local ON-graph to keep bridge tables connecting referenced aliases
            on_adj: Dict[str, Set[str]] = {a: set() for a in local_aliases}
            for jn in (sel_node.args.get("joins") or []):
                on_c = jn.args.get("on")
                if on_c:
                    for eq in on_c.find_all(exp.EQ):
                        if isinstance(eq.left, exp.Column) and isinstance(eq.right, exp.Column):
                            a1 = (eq.left.table or "").lower()
                            a2 = (eq.right.table or "").lower()
                            if a1 in local_aliases and a2 in local_aliases and a1 != a2:
                                on_adj[a1].add(a2)
                                on_adj[a2].add(a1)
            needed_aliases: Set[str] = set(ref_aliases)
            ref_list = list(ref_aliases)
            for idx_a in range(len(ref_list)):
                src_a = ref_list[idx_a]
                # BFS shortest path to other referenced aliases
                parent_map: Dict[str, Optional[str]] = {src_a: None}
                queue_bfs = [src_a]
                while queue_bfs:
                    cur_a = queue_bfs.pop(0)
                    for nb_a in on_adj.get(cur_a, ()):
                        if nb_a not in parent_map:
                            parent_map[nb_a] = cur_a
                            queue_bfs.append(nb_a)
                for dst_a in ref_list[idx_a + 1:]:
                    if dst_a in parent_map:
                        walk: Optional[str] = dst_a
                        while walk is not None:
                            needed_aliases.add(walk)
                            walk = parent_map[walk]
            for jn in (sel_node.args.get("joins") or []):
                if isinstance(jn.this, exp.Table):
                    ja = (jn.this.alias or jn.this.name).lower()
                    if ja in local_aliases and ja not in needed_aliases:
                        penalty += 4.5
                        hints.append(f"Table '{local_aliases[ja]}' is joined but unused and can multiply rows; remove the unnecessary JOIN.")

    # 13. Execution-grounded tie-LIMIT 1 check (shadow LIMIT 2 probe on sort metric)
    if (
        eg_conn is not None
        and isinstance(tree, exp.Select)
        and tree.args.get("order") is not None
        and tree.args.get("limit") is not None
        and not re.search(r"\b(?:one|single|any\s+one|only\s+one|a\s+single|top\s+1|first\s+1)\b", q)
    ):
        try:
            lim_expr = tree.args["limit"].expression
            if lim_expr and lim_expr.is_number and int(lim_expr.this) == 1 and tree.args["order"].expressions:
                probe_tree = tree.copy()
                probe_tree.set("expressions", [tree.args["order"].expressions[0].this.copy()])
                probe_tree.args["limit"].set("expression", exp.Literal.number(2))
                probe_rows = eg_conn.execute(probe_tree.sql(dialect="sqlite")).fetchall()
                if len(probe_rows) == 2 and probe_rows[0][0] == probe_rows[1][0] and probe_rows[0][0] is not None:
                    penalty += 4.0
                    hints.append(
                        "Top 2 rows tie on the sort metric; replace LIMIT 1 with WHERE metric = (SELECT MAX/MIN(metric) ...) or DENSE_RANK() = 1 so ties are preserved."
                    )
        except Exception:
            pass

    # 14. Zero-row predicate relaxation diagnosis against live DB column values
    expects_empty_ok = bool(re.search(r"\b(?:no|none|null|never|without|zero|0|except|neither|nor|same)\b", q))
    if eg_conn is not None and len(rows) == 0 and not expects_empty_ok:
        alias_map = {(t.alias or t.name).lower(): t.name for t in tree.find_all(exp.Table) if t.name}
        single_tbl = next(iter(alias_map.values()), None) if len(alias_map) == 1 else None
        for eq in tree.find_all(exp.EQ):
            col_n = eq.left if isinstance(eq.left, exp.Column) else (eq.right if isinstance(eq.right, exp.Column) else None)
            lit_n = eq.right if isinstance(eq.right, exp.Literal) else (eq.left if isinstance(eq.left, exp.Literal) else None)
            if col_n and lit_n and lit_n.is_string and col_n.name:
                tbl_real = alias_map.get((col_n.table or "").lower()) or single_tbl
                if tbl_real and tbl_real.lower() in schema_tables:
                    try:
                        live_vals = [
                            str(r[0])
                            for r in eg_conn.execute(f"SELECT DISTINCT {col_n.name} FROM {tbl_real} LIMIT 12").fetchall()
                            if r[0] is not None
                        ]
                        lit_s = str(lit_n.this)
                        if live_vals and lit_s not in live_vals:
                            penalty += 3.5
                            hints.append(
                                f"No rows matched {tbl_real}.{col_n.name} = '{lit_s}'; actual values in {tbl_real}.{col_n.name} are {live_vals[:6]}."
                            )
                    except Exception:
                        pass

    # 15. Sort-direction inversion check (top-level ORDER BY and window OVER (ORDER BY ...))
    ord_nodes = []
    if isinstance(tree, exp.Select) and tree.args.get("order"):
        ord_nodes.append(tree.args.get("order"))
    for w_nd in tree.find_all(exp.Window):
        if w_nd.args.get("order"):
            ord_nodes.append(w_nd.args.get("order"))
    for ord_nd in ord_nodes:
        if ord_nd and ord_nd.expressions:
            first_ord = ord_nd.expressions[0]
            is_desc_ord = bool(first_ord.args.get("desc"))
            if re.search(r"\b(?:oldest\s+to\s+youngest|highest\s+to\s+lowest|largest\s+to\s+smallest|most\s+to\s+fewest|biggest\s+to\s+smallest|newest\s+to\s+oldest|descending)\b", q) and not is_desc_ord:
                penalty += 7.0
                hints.append("Sort order inverted: prompt asks for descending order (oldest/highest/largest/most first) — use ORDER BY ... DESC, not ASC.")
                break
            elif re.search(r"\b(?:youngest\s+to\s+oldest|lowest\s+to\s+highest|smallest\s+to\s+largest|fewest\s+to\s+most|ascending)\b", q) and is_desc_ord:
                penalty += 7.0
                hints.append("Sort order inverted: prompt asks for ascending order — use ORDER BY ... ASC, not DESC.")
                break

    # 16. Single-table COUNT(numeric_scalar_col) trap (e.g. COUNT(championships) instead of ORDER BY championships)
    if isinstance(tree, exp.Select) and not (tree.args.get("joins") or []) and col_stats:
        from_nd = tree.args.get("from_")
        single_tbl = from_nd.this.name.lower() if (from_nd and isinstance(from_nd.this, exp.Table) and from_nd.this.name) else ""
        if single_tbl:
            for cnt_node in tree.find_all(exp.Count):
                inner_c = cnt_node.this
                if isinstance(inner_c, exp.Column) and inner_c.name:
                    cn_l = inner_c.name.lower()
                    st_c = col_stats.get(f"{single_tbl}.{cn_l}")
                    if cn_l != "id" and not cn_l.endswith("_id") and st_c and st_c.get("min") is not None:
                        penalty += 6.0
                        hints.append(
                            f"Do not apply COUNT({inner_c.name}) on single table '{single_tbl}'; "
                            f"use '{inner_c.name}' directly for sorting or SUM({inner_c.name})."
                        )

    # 17. Explicit requested schema column omitted (e.g. 'each dept_name' answered with dept_id only)
    if schema_dict:
        explicit_cols = {
            c_name.lower()
            for t_info in schema_dict.get("tables", {}).values()
            for c_name, _ in t_info.get("columns", [])
            if ("_" in c_name or c_name.lower() in ("title", "name", "email", "country", "city", "rating", "salary", "price"))
            and not c_name.lower().endswith("_id")
            and re.search(rf"\b{re.escape(c_name.lower())}\b", q)
        }
        sql_col_names = {c.name.lower() for c in tree.find_all(exp.Column) if c.name}
        missing_exp = [cn for cn in sorted(explicit_cols) if cn not in sql_col_names]
        if missing_exp:
            penalty += 5.0
            hints.append(
                f"Question explicitly asks for schema column(s) {missing_exp}, which are missing — join the parent table and select/use them."
            )

    # 18. Guessed hardcoded FK integer literal (e.g. WHERE dept_id = 1 when '1' never appears in question)
    q_nums = set(re.findall(r"\b\d+\b", q))
    for eq in tree.find_all(exp.EQ):
        col_n = eq.left if isinstance(eq.left, exp.Column) else (eq.right if isinstance(eq.right, exp.Column) else None)
        lit_n = eq.right if isinstance(eq.right, exp.Literal) else (eq.left if isinstance(eq.left, exp.Literal) else None)
        if col_n and lit_n and lit_n.is_number and col_n.name and col_n.name.lower().endswith("_id"):
            lit_s = str(lit_n.this).strip()
            if lit_s not in q_nums:
                penalty += 6.0
                hints.append(
                    f"Hardcoded FK literal '{col_n.name} = {lit_s}' does not appear in the question — join the parent table by name/attribute instead."
                )

    # 19. Boolean OR inside IN (...) expression (e.g. dept_id IN ((SELECT ...) OR (SELECT ...)) evaluates to IN (1) in SQLite)
    for in_node in tree.find_all(exp.In):
        if any(e.find(exp.Or) is not None or isinstance(e, exp.Or) for e in (in_node.expressions or [])):
            penalty += 7.0
            hints.append(
                "Invalid SQLite IN ((SELECT ...) OR (SELECT ...)): evaluates boolean OR to 1. Use IN ('A', 'B') or JOIN with (col = 'A' OR col = 'B')."
            )

    # 20. Explicit >=2-digit numeric threshold omitted or hallucinated (ignores 4-digit decades converted to 1990/1999)
    s_all_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", sql or ""))
    for n_raw in re.findall(r"(?<![a-zA-Z0-9_.])\b(\d{2,})(?:\.\d+)?\b(?![a-zA-Z0-9_])", q):
        if re.fullmatch(r"(?:18|19|20)\d0", n_raw) and f"{n_raw}s" in q:
            continue
        nv = float(n_raw)
        variants = {n_raw}
        for div in (1e3, 1e6, 1e9):
            vs = nv / div
            if abs(vs) >= 0.01 and nv >= div * 0.5:
                variants.add(str(int(vs)) if vs.is_integer() else str(round(vs, 4)).rstrip("0").rstrip("."))
        if "%" in q or "percent" in q:
            variants.add(str(round(nv / 100.0, 4)).rstrip("0").rstrip("."))
        if not any(v in s_all_nums or v in (sql or "") for v in variants):
            penalty += 5.0
            hints.append(f"Question specifies numeric threshold '{n_raw}', which is missing from the SQL.")
    if isinstance(tree, exp.Except) and "except" in q and tree.this is not None:
        q_pre_exc = q.split("except", 1)[0]
        left_sql = tree.this.sql(dialect="sqlite")
        left_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", left_sql))
        for n_pre in re.findall(r"(?<![a-zA-Z0-9_.])\b(\d{2,})(?:\.\d+)?\b(?![a-zA-Z0-9_])", q_pre_exc):
            if n_pre not in left_nums and n_pre not in left_sql:
                penalty += 6.0
                hints.append(f"Threshold '{n_pre}' applies to the main SELECT before EXCEPT; keep the filter on the left SELECT branch.")
    _ord_num_map = {"first": "1", "second": "2", "third": "3", "fourth": "4", "fifth": "5"}
    m_ord_f = re.search(r"\b(?:above|over|below|under|on|at)\s+(?:the\s+)?(first|second|third|fourth|fifth)\s+(?:floor|tier|level|grade|stage)\b", q)
    if m_ord_f:
        ord_d = _ord_num_map[m_ord_f.group(1)]
        if ord_d not in s_all_nums:
            penalty += 5.0
            hints.append(f"Question filters on '{m_ord_f.group(0)}' (numeric value {ord_d}); add WHERE clause comparing against {ord_d}.")

    # 21. Per-group top-K answered with global LIMIT K instead of PARTITION BY / correlated MAX/MIN ([A004], [A006])
    if (
        isinstance(tree, exp.Select)
        and tree.args.get("limit") is not None
        and "PARTITION BY" not in s_upper
        and "GROUP BY" not in s_upper
        and re.search(r"\b(?:in\s+each|in\s+every|for\s+each|for\s+every|per|within\s+(?:each|their\s+own))\s+(?:the\s+)?[a-z_]+\b", q)
        and re.search(r"\b(?:top|highest|lowest|youngest|oldest|fastest|slowest|earliest|latest|largest|smallest|priciest|cheapest|best|worst)\b", q)
    ):
        penalty += 6.5
        hints.append(
            "Question asks for top-K / extreme entity IN EACH group — do not use global LIMIT K; "
            "use ROW_NUMBER() OVER (PARTITION BY group_col ORDER BY metric DESC) AS rn with WHERE rn <= K."
        )

    # 22. Oldest/youngest person sorted/compared by hire_date instead of age / birth_year ([A002], [A020])
    if re.search(r"\b(?:oldest|youngest)\b", q) and schema_dict:
        tbl_cols_all = {
            c_name.lower()
            for t_n in outer_tables
            for c_name, _ in schema_dict.get("tables", {}).get(t_n, {}).get("columns", [])
        }
        has_age_or_birth = bool(tbl_cols_all & {"age", "birth_year"})
        if has_age_or_birth and re.search(r"\b(?:hire_date|admission_date|created_date)\b", s_upper) and not re.search(r"\b(?:age|birth_year)\b", s_upper):
            penalty += 6.0
            hints.append("For 'oldest' or 'youngest', compare/order by 'age' (or 'birth_year'), NOT 'hire_date'.")

    # 23. Unrequested `hr.salaries` table hijack when `employees.salary` is requested ([M073], [A097], [A160])
    if "salaries" in outer_tables and "employees" in schema_tables:
        if not re.search(r"\b(?:effective_date|effective\s+date|salary\s+payment|salary\s+record|records?|history|amount|entries|salaries\s+table)\b", q):
            penalty += 5.5
            hints.append("Use `employees.salary` for current employee pay; do NOT join `salaries` unless history/payment/effective_date is requested.")

    # 24. LIKE wildcard direction mismatch ('includes/contains letter z' vs 'ends with n')
    for m_inc in re.finditer(r"\b(?:includes?|contains?|containing)\s+(?:the\s+)?(?:letter\s+)?['\"]?([a-z0-9])['\"]?\b", q):
        ch_inc = m_inc.group(1)
        if re.search(rf"\bLIKE\s+'%{re.escape(ch_inc)}'", sql or "", re.I):
            penalty += 5.5
            hints.append(f"Pattern '{m_inc.group(0)}' means anywhere in the string — use LIKE '%{ch_inc}%', not LIKE '%{ch_inc}'.")
    for m_end in re.finditer(r"\bends?\s+with\s+(?:the\s+)?(?:letter\s+)?['\"]?([a-z0-9]{1,6})['\"]?\b", q):
        ch_end = m_end.group(1)
        if re.search(rf"\bLIKE\s+'%?{re.escape(ch_end)}%'", sql or "", re.I):
            penalty += 5.5
            hints.append(f"Pattern '{m_end.group(0)}' means ends with '{ch_end}' — use LIKE '%{ch_end}' (no trailing %).")
    for m_st in re.finditer(r"\b(?:starts?|begins?)\s+with\s+(?:the\s+)?(?:letter\s+)?['\"]?([a-z0-9]{1,6})['\"]?\b", q):
        ch_st = m_st.group(1)
        if re.search(rf"\bLIKE\s+'%{re.escape(ch_st)}%?'", sql or "", re.I):
            penalty += 5.5
            hints.append(f"Pattern '{m_st.group(0)}' means starts with '{ch_st}' — use LIKE '{ch_st}%' (no leading %).")

    # 25. Unrequested boolean/flag WHERE condition (e.g., WHERE returned = 0 when 'returned'/'unreturned' never asked)
    _BOOL_FLAG_CUES = {
        "returned": ("returned", "unreturned", "not returned", "overdue", "still out", "open"),
        "is_active": ("active", "inactive", "enabled", "disabled"),
        "is_paid": ("paid", "unpaid", "settled"),
        "is_resolved": ("resolved", "unresolved", "open", "closed"),
        "is_cancelled": ("cancelled", "canceled", "uncancelled"),
        "passed": ("passed", "passing", "failed", "failing"),
    }
    for eq in tree.find_all(exp.EQ):
        c_n = eq.left if isinstance(eq.left, exp.Column) else (eq.right if isinstance(eq.right, exp.Column) else None)
        l_n = eq.right if isinstance(eq.right, exp.Literal) else (eq.left if isinstance(eq.left, exp.Literal) else None)
        if c_n and l_n and l_n.is_number and c_n.name:
            cn_l = c_n.name.lower()
            if cn_l in _BOOL_FLAG_CUES and str(l_n.this).strip() in ("0", "1"):
                cues = _BOOL_FLAG_CUES[cn_l]
                if not any(re.search(rf"\b{re.escape(w)}\b", q) for w in (cn_l,) + cues):
                    penalty += 5.5
                    hints.append(f"Unrequested filter `{c_n.name} = {l_n.this}` was not requested in the question; remove it.")

    return penalty, hints


def score_qwen_candidate(
    question: str,
    sql: str,
    db_id: str,
    rows: List[Tuple],
    exec_votes: int,
    schema_dict: Optional[Dict[str, Any]] = None,
    col_stats: Optional[Dict[str, Dict[str, Any]]] = None,
    eg_conn: Optional[sqlite3.Connection] = None,
) -> Tuple[float, List[str]]:
    """Scores an executable SQLite candidate by execution consensus + structural intent + AST compliance."""
    score = 4.0
    score += min(exec_votes, 3) * 1.5
    score += 2.0 if len(rows) > 0 else 0.0
    flaws: List[str] = []

    q = (question or "").lower()
    s = (sql or "").upper()
    sl = (sql or "").lower()

    # 0. Deterministic AST Auditor
    ast_pen, ast_hints = audit_qwen_sql_ast(
        sql, question, db_id, rows, schema_dict=schema_dict, col_stats=col_stats, eg_conn=eg_conn
    )
    if ast_pen > 0.0:
        score -= ast_pen
        flaws.extend(ast_hints)

    # 1. Existing semantic/window/precedence flaw checks
    sem_msg = _semantic_flaw_hint(question, sql)
    if sem_msg:
        score -= 4.5
        flaws.append(sem_msg)

    # 2. Missing aggregation when question asks for a summary metric (ignore column names like total_amount / total_paid)
    if re.search(r"\b(?:average|avg|how\s+many|count\s+how|number\s+of|combined)\b|\b(?:sum|total)(?!_)\s+(?!amount\b|paid\b|credits\b|spending\b)[a-z]+", q):
        if not re.search(r"\b(?:AVG|SUM|COUNT|TOTAL|MAX|MIN)\s*\(", s):
            score -= 6.0
            flaws.append("Question asks for an aggregate (AVG/SUM/COUNT), but SQL returns raw unaggregated rows.")

    # 3. Missing GROUP BY on per-entity aggregation
    if (
        re.search(r"\b(?:per|for\s+each|for\s+every|grouped\s+by)\b|\bby\s+(?:department|country|city|status|genre|team|branch|airline|type|plan|month|year|account|product|customer|organization|org_id)\b", q)
        and re.search(r"\b(?:average|avg|total|sum|count|how\s+many|number\s+of)\b", q)
    ) or re.search(r"\b[a-z]+s\s+averaging\b", q):
        if "GROUP BY" not in s and "OVER" not in s:
            score -= 5.0
            flaws.append("Question asks for metrics per group/entity, so you must include GROUP BY.")

    # 4. Spider UNION hack instead of CASE WHEN (do NOT match column name `loyalty tier` / `tier` column lookups)
    if re.search(r"\b(?:classify|categorize|tag|label|bucket)\b", q):
        if "CASE" not in s:
            score -= 6.0
            flaws.append("Use CASE WHEN ... THEN ... ELSE ... END to classify rows; do not use UNION.")
        if "UNION" in s and "CASE" not in s:
            score -= 4.0

    # 5. LEFT JOIN + COUNT(*) / missing COALESCE traps
    if re.search(r"\b(?:including\s+zero|even\s+if\s+(?:none|zero|no)|zero\s+if\s+none|zero\s+for\s+none|with\s+0\b)\b", q):
        if "LEFT JOIN" not in s:
            score -= 5.0
            flaws.append("Use LEFT JOIN from the parent table so items with zero matches are kept.")
        if re.search(r"\bCOUNT\s*\(\s*\*\s*\)", s):
            score -= 3.5
            flaws.append("Use COUNT(child.id) instead of COUNT(*) with LEFT JOIN so unmatched rows count as 0, not 1.")
        if re.search(r"\b(?:avg|average|sum|total)\b", q) and re.search(r"\b(?:AVG|SUM|TOTAL)\s*\(", s) and not re.search(r"\b(?:COALESCE|IFNULL)\b", s):
            score -= 3.5
            flaws.append("Wrap AVG/SUM in COALESCE(..., 0) so unmatched rows return 0 instead of NULL.")

    # 6. Hierarchy negation direction ("does not report to any manager")
    if re.search(r"\b(?:do\s+not|does\s+not|don't|doesn't)\s+report\s+to\b|\bno\s+manager\b|\bwithout\s+a\s+manager\b", q):
        if "IS NULL" not in s and not ("LEFT JOIN" in s and re.search(r"\b(?:including|even\s+if|every)\b", q)):
            score -= 5.0
            flaws.append("Users who do not report to any manager have manager_id IS NULL (do not use id NOT IN).")

    # 7. Database-name filter trap returning 0 rows
    if db_id and len(rows) == 0 and re.search(rf"=\s*['\"]{re.escape(db_id)}['\"]", sql, re.I):
        score -= 8.0
        flaws.append(f"'{db_id}' is the database name, not a filter value. Remove the WHERE ... = '{db_id}' condition.")

    # 8. Counting parent table directly for child-count questions ("departments employing > 1 employee")
    if re.search(r"\b(?:employ|have|has|with|more\s+than)\b.*\b(?:employees?|people|orders?|students?|patients?|reviews?|flights?|movies?|bookings?|tickets?)\b", q):
        if "JOIN" not in s and "WHERE" not in s and "HAVING" in s:
            score -= 4.5
            flaws.append("Join the child table before counting; do not COUNT(*) on the parent table alone.")

    # 9. Explicit sold/tickets/units quantity SUM check ("how many tickets were sold")
    if re.search(r"\b(?:how\s+many\s+(?:tickets|units|items|seats)\s+(?:were\s+)?sold|total\s+(?:tickets|units)\s+sold)\b", q) and "SUM(" not in s:
        score -= 5.0
        flaws.append("Question asks for total quantity/tickets sold — use SUM(tickets_sold) / SUM(quantity), NOT COUNT(*).")

    # 10. Cardinality threshold ("more than one / at least two <entity>") requires HAVING COUNT, not plain IN
    if re.search(
        r"\b(?:more\s+than\s+(?:one|1|two|2|three|3|four|4|five|5|\d+)|at\s+least\s+(?:two|2|three|3|four|4|five|5))\s+"
        r"(?:[a-z]+\s+)?(?:employees?|people|orders?|students?|patients?|reviews?|flights?|movies?|bookings?|tickets?|"
        r"projects?|courses?|products?|items?|purchases?|loans?|accounts?|branches?|doctors?|users?|customers?|members?|"
        r"instructors?|drivers?|vehicles?|rooms?|sessions?|trips?|shipments?|claims?|policies?|enrollments?|"
        r"subscriptions?|transactions?|payments?|records?|posts?|comments?|tracks?|albums?|books?)\b",
        q,
    ):
        if "HAVING" not in s and "COUNT(" not in s:
            score -= 4.5
            flaws.append("Threshold 'more than one / at least N' requires `GROUP BY` + `HAVING COUNT(...) > N`, not plain `IN`.")

    return round(score, 3), flaws


def _select_best_by_execution_voting(
    candidates: List[Dict[str, Any]],
    question: str,
    eg_conn: Optional[sqlite3.Connection],
    dry_run_fn: Optional[Callable[[sqlite3.Connection, str], Tuple[bool, Optional[str]]]],
    score_base: float,
    db_id: str = "",
    schema_dict: Optional[Dict[str, Any]] = None,
    col_stats: Optional[Dict[str, Dict[str, Any]]] = None,
    brain1_candidate: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Executes Qwen + optional Candidate #0 against SQLite and reranks by result-signature equivalence classes."""
    if (not candidates and not brain1_candidate) or eg_conn is None or dry_run_fn is None:
        return candidates

    expects_empty_ok = bool(re.search(r"\b(?:no|none|null|never|without|zero|0|except|neither|nor|same)\b", question, re.I))
    has_win_cue = bool(re.search(r"\b(?:window|over|partition|row_number|dense_rank|rank\(|lag\b|lead\b|running|cumulative)\b", question, re.I))
    has_cte_cue = bool(re.search(r"\b(?:cte|with\s+[a-z_]+)\b", question, re.I))

    all_pool: List[Dict[str, Any]] = list(candidates)
    if brain1_candidate and brain1_candidate.get("sql"):
        all_pool.append({
            **brain1_candidate,
            "source": "brain1_cand0",
            "vote_weight": 1.0,
        })

    evaluated: List[Dict[str, Any]] = []
    class_weights: Counter = Counter()

    for c in all_pool:
        sql = c["sql"]
        sl = sql.strip().lower()
        is_explicit_write = bool(re.search(r"\b(?:create|drop|alter|insert|update|delete|add\s+column|rename|begin|commit|rollback|transaction)\b", question, re.I))
        if not is_explicit_write and not sl.startswith(("select", "with")):
            ok = False
        else:
            ok, _ = dry_run_fn(eg_conn, sql)
        sig: Optional[Tuple] = None
        rows: List[Tuple] = []
        r_cnt = -1
        if ok:
            if sl.startswith(("select", "with")):
                try:
                    rows = eg_conn.execute(sql).fetchall()
                    r_cnt = len(rows)
                    sig = result_signature(rows, sql)
                    class_weights[sig] += float(c.get("vote_weight", 1.0))
                except Exception:
                    ok = False
            else:
                sig = ("DML_OK", sl[:64])
                class_weights[sig] += float(c.get("vote_weight", 1.0))
                r_cnt = 1
        evaluated.append({
            **c,
            "_ok": ok,
            "_sig": sig,
            "_rows": rows,
            "_r_cnt": r_cnt,
        })

    p1_had_issue = False
    for idx_ev, ev in enumerate(evaluated):
        if not ev["_ok"]:
            if idx_ev == 0:
                p1_had_issue = True
            ev["score"] = score_base - 20.0
            continue
        sl = ev["sql"].lower()
        votes = class_weights.get(ev["_sig"], 1.0) if ev["_sig"] is not None else 0.0
        if ev["_r_cnt"] == 0 and not expects_empty_ok:
            votes = min(1.0, votes)
        sc, flaws = score_qwen_candidate(
            question, ev["sql"], db_id, ev["_rows"], int(round(votes)),
            schema_dict=schema_dict, col_stats=col_stats, eg_conn=eg_conn,
        )
        if idx_ev == 0:
            p1_had_issue = bool(flaws) or (ev["_r_cnt"] == 0 and not expects_empty_ok)
        # Candidate #0 carries its own Brain #1 range/construct/coverage penalty if flagged
        is_b1 = (ev.get("source") == "brain1_cand0")
        b1_extra_pen = 0.0
        if is_b1:
            b1_audit = ev.get("audit_issues") or []
            flaws = list(dict.fromkeys(list(flaws) + list(b1_audit)))
            b1_extra_pen = len(b1_audit) * 3.5

        # Equivalence-class score: votes * 2.5 - AST/flaw penalties (+ non-empty preference)
        ast_pen = max(0.0, (4.0 + min(int(round(votes)), 3) * 1.5 + (2.0 if ev["_r_cnt"] > 0 else 0.0)) - sc)
        flaw_tier_pen = 3.5 if flaws else 0.0
        net_score = (votes * 2.5) - ast_pen - b1_extra_pen - flaw_tier_pen
        if ev["_r_cnt"] > 0:
            net_score += 2.0
        elif not expects_empty_ok:
            net_score -= 2.5

        if has_win_cue and "over" in sl:
            net_score += 0.5
        if has_cte_cue and sl.lstrip().startswith("with "):
            net_score += 0.5
        if "group by" in sl and "order by" in sl and ev["_r_cnt"] > 0 and len(ev["_rows"][0]) == 1 and re.search(r"\border\s+by\s+(?:count|sum|avg|min|max)\s*\(", sl):
            net_score -= 1.0
        if re.search(r"\b(?:summing|total\s+value|total\s+sum|sum\s+of)\b", question, re.I) and not re.search(r"\b(?:average|avg|mean)\b", question, re.I):
            if "sum(" in sl and "avg(" not in sl:
                net_score += 0.8
            elif "avg(" in sl:
                net_score -= 4.0

        # Step 2B Tie-break: protect clean, high-coverage Candidate #0 when it has zero AST flaws
        if is_b1:
            b1_flagged = bool(ev.get("audit_issues")) or bool(ev.get("force_qwen"))
            is_clean_b1 = (
                not flaws
                and not b1_flagged
                and ev.get("cov", 1.0) >= 0.85
            )
            if ev.get("orig_score", 0.0) >= 20.0 and is_clean_b1 and ev["_r_cnt"] > 0:
                net_score += 2.8
            elif is_clean_b1 and ev["_r_cnt"] > 0:
                net_score -= 0.10
            else:
                net_score -= 0.25
        else:
            if idx_ev == 0:
                net_score += 0.30 if (not flaws and ev["_r_cnt"] > 0) else 0.15
            if "_repaired" in ev.get("source", "") and not flaws:
                net_score += 0.25 if p1_had_issue else 0.10

        ev["exec_votes"] = round(votes, 2)
        ev["exec_rows"] = ev["_r_cnt"]
        ev["flaws"] = flaws
        ev["ast_penalty"] = round(ast_pen + b1_extra_pen, 2)
        ev["score"] = round(score_base + net_score, 3)

    evaluated.sort(key=lambda e: (1 if e["_ok"] else 0, e["score"]), reverse=True)
    for ev in evaluated:
        ev.pop("_ok", None)
        ev.pop("_sig", None)
        ev.pop("_rows", None)
        ev.pop("_r_cnt", None)
    return evaluated


def generate_qwen_sql_candidates(
    question: str,
    schema_dict: Dict[str, Any],
    db_matches: Optional[List[Dict[str, Any]]] = None,
    eg_conn: Optional[sqlite3.Connection] = None,
    dry_run_fn: Optional[Callable[[sqlite3.Connection, str], Tuple[bool, Optional[str]]]] = None,
    score_base: float = 12.0,
    brain1_candidate: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Generates SQLite SQL using offline `qwen-sql-writer` (Qwen-2.5-Coder GGUF via Ollama),
    supporting Candidate-#0 Consensus short-circuit, Pass-2 `-- PLAN:` diagnostic repair,
    and execution equivalence-class voting.
    """
    if not _check_and_register_ollama():
        return []

    db_id = (schema_dict.get("db_name") or "").strip().lower()
    compact_schema = _build_compact_schema_context(schema_dict, eg_conn=eg_conn)
    col_stats = compute_col_stats(schema_dict, eg_conn=eg_conn)
    scale_hints = build_scale_hints(question, col_stats)

    hint = ""
    if db_matches:
        hint = "\nMatched database values: " + ", ".join(
            f"{m['table']}.{m['column']} = '{m['value']}'" for m in db_matches
        )
    if scale_hints:
        hint += "\n" + "\n".join(scale_hints)

    rag_hint = _retrieve_dynamic_examples(question, k=1)
    examples_hint = _select_construct_examples(question)

    sys_msg = (
        "You are an expert SQLite developer. Output ONLY one executable SQLite SQL query without markdown or explanation.\n"
        "Critical SQLite rules:\n"
        "1. Use ONLY exact table/column names and Joins listed in the schema. Never filter by the database name unless it is an actual value in a column.\n"
        "2. Inside `col NOT IN (SELECT fk FROM t ...)`, ALWAYS include `WHERE fk IS NOT NULL`.\n"
        "3. For correlated comparisons ('of their own department/team'), correlate with distinct outer/inner aliases (`WHERE e2.grp_id = e1.grp_id`).\n"
        "4. For top-K per group, use `ROW_NUMBER() OVER (PARTITION BY grp ORDER BY metric DESC) AS rn` and `WHERE rn <= K`, NOT global `LIMIT 1`.\n"
        "5. For 'classify/tag/label', ALWAYS use `CASE WHEN ... THEN ... ELSE ... END` (NEVER `UNION`). For 'including zero/even if none', use `LEFT JOIN` + `COUNT(child.id)` + `COALESCE(AVG/SUM(...), 0)`.\n"
        "6. For hierarchy 'does not report to any manager', use `WHERE manager_id IS NULL`. For universal quantifiers ('every/all X >= Y'), use `GROUP BY parent HAVING MIN(col) >= Y`.\n"
        "7. Use SQLite `LENGTH()`, `SUBSTR()`, `INSTR()`, `GLOB '*[0-9]*'`, `ROUND(100.0 * ..., 2)`, `strftime('%Y-%m', col)`, `OVER (...)`, `SUM(SUM(...)) OVER ()`, and `WITH cte AS (...)`.\n"
        "8. When asked 'Who / Which / List <entity>', select the human-readable name/title first (not bare IDs); include metrics when requested or ordering/aggregating."
    )
    user_msg = f"{compact_schema}{rag_hint}{examples_hint}{hint}\n\nQuestion:\n{question.strip()}"
    messages = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]

    try:
        sql1 = _call_ollama_chat(messages, temperature=0.0)
        if sql1:
            sql1 = _strip_db_qualifier(sql1, schema_dict)
    except Exception:
        return []
    if not sql1:
        return []

    is_explicit_write = bool(re.search(r"\b(?:create|drop|alter|insert|update|delete|add\s+column|rename|begin|commit|rollback|transaction)\b", question, re.I))
    expects_empty_ok = bool(re.search(r"\b(?:no|none|null|never|without|zero|0|except|neither|nor|same)\b", question, re.I))
    candidates: List[Dict[str, Any]] = [
        {"sql": sql1, "score": score_base, "source": "qwen_sql_writer", "vote_weight": 1.0}
    ]
    by_sql_key: Dict[str, Dict[str, Any]] = {sql1.strip().lower(): candidates[0]}

    # Evaluate Pass 1 greedy (and Candidate #0 if Consensus Mode supplied one)
    ok1 = True
    err1 = None
    flaws1: List[str] = []
    zero_rows_1 = False
    disagreed_with_b1 = False
    repair_clean_ok = False

    if eg_conn is not None and dry_run_fn is not None:
        sl1 = sql1.strip().lower()
        if not is_explicit_write and not sl1.startswith(("select", "with")):
            ok1 = False
            err1 = "Do NOT output CREATE TABLE or non-SELECT statements. Output ONLY a single executable SELECT or WITH query."
        else:
            ok1, err1 = dry_run_fn(eg_conn, sql1)

        rows1: List[Tuple] = []
        if ok1 and sl1.startswith(("select", "with")):
            try:
                rows1 = eg_conn.execute(sql1).fetchall()
            except Exception as e:
                ok1, err1 = False, str(e)

        sig1 = None
        if ok1:
            sig1 = result_signature(rows1, sql1) if sl1.startswith(("select", "with")) else ("DML_OK", sl1[:64])
            sc1, flaws1 = score_qwen_candidate(
                question, sql1, db_id, rows1, exec_votes=1,
                schema_dict=schema_dict, col_stats=col_stats, eg_conn=eg_conn,
            )
            if len(rows1) == 0 and not expects_empty_ok:
                zero_rows_1 = True
                if not any("No rows matched" in f for f in flaws1):
                    flaws1.append("Query returned 0 rows — check Join Paths or overly strict WHERE conditions.")

        # Check Candidate #0 agreement short-circuit
        b1_ok = False
        b1_rows: List[Tuple] = []
        b1_sig = None
        b1_flaws: List[str] = []
        if brain1_candidate and brain1_candidate.get("sql"):
            b1_sql = brain1_candidate["sql"]
            b1_sl = b1_sql.strip().lower()
            b1_ok, _ = dry_run_fn(eg_conn, b1_sql)
            if b1_ok and b1_sl.startswith(("select", "with")):
                try:
                    b1_rows = eg_conn.execute(b1_sql).fetchall()
                    b1_sig = result_signature(b1_rows, b1_sql)
                    _, b1_flaws = score_qwen_candidate(
                        question, b1_sql, db_id, b1_rows, exec_votes=1,
                        schema_dict=schema_dict, col_stats=col_stats, eg_conn=eg_conn,
                    )
                except Exception:
                    b1_ok = False
            elif b1_ok:
                b1_sig = ("DML_OK", b1_sl[:64])

            b1_has_issues = bool(brain1_candidate.get("audit_issues") or b1_flaws)

            def _is_row_superset(super_rows: List[Tuple], sub_rows: List[Tuple], is_ordered: bool) -> bool:
                if not super_rows or len(super_rows) != len(sub_rows):
                    return False
                if len(super_rows[0]) < len(sub_rows[0]):
                    return False
                ns = _norm_exec_rows(super_rows, ordered=is_ordered)
                nb = _norm_exec_rows(sub_rows, ordered=is_ordered)
                if len(ns) != len(nb):
                    return False
                for sr, br in zip(ns, nb):
                    s_pool = list(sr)
                    for bv in br:
                        if bv in s_pool:
                            s_pool.remove(bv)
                        else:
                            return False
                return True

            is_ord_q = ("order by" in b1_sl and "order by" in sl1)
            b1_super_agree = (
                b1_sig is not None
                and sig1 is not None
                and b1_sig != sig1
                and _is_row_superset(b1_rows, rows1, is_ord_q)
            )
            if (
                b1_ok and ok1
                and not flaws1 and not b1_has_issues
                and (len(rows1) > 0 or expects_empty_ok)
                and (len(b1_rows) > 0 or expects_empty_ok)
                and (b1_sig == sig1 or b1_super_agree)
            ):
                if b1_super_agree and len(b1_rows[0]) > len(rows1[0]) and (brain1_candidate.get("orig_score", 0.0) >= 20.0 or (brain1_candidate.get("cov", 1.0) >= 0.85 and not brain1_candidate.get("force_qwen"))):
                    return [{
                        "sql": b1_sql,
                        "score": round(score_base + 7.5, 3),
                        "source": "brain1_cand0",
                        "exec_votes": 2.0,
                        "exec_rows": len(b1_rows),
                        "flaws": [],
                        "consensus_short_circuit": True,
                    }]
                candidates[0]["exec_votes"] = 2.0
                candidates[0]["exec_rows"] = len(rows1)
                candidates[0]["flaws"] = []
                candidates[0]["consensus_short_circuit"] = True
                candidates[0]["score"] = round(score_base + 7.5, 3)
                return candidates

            b1_untrusted = (
                not b1_ok
                or b1_has_issues
                or (brain1_candidate.get("cov", 1.0) < 0.70)
                or bool(brain1_candidate.get("force_qwen"))
                or (len(b1_rows) == 0)
            )
            if ok1 and not flaws1 and not zero_rows_1 and b1_untrusted:
                candidates[0]["exec_votes"] = 1.0
                candidates[0]["exec_rows"] = len(rows1)
                candidates[0]["flaws"] = []
                candidates[0]["score"] = round(score_base + max(0.5, sc1 - 4.0), 3)
                return candidates

            if b1_ok and ok1 and b1_sig != sig1 and len(b1_rows) > 0 and brain1_candidate.get("orig_score", 0.0) >= 20.0:
                disagreed_with_b1 = True
            elif not ok1 or zero_rows_1:
                disagreed_with_b1 = True
        else:
            # No Candidate #0: return immediately in 1 call if Pass 1 is clean & non-empty
            if ok1 and not flaws1 and (len(rows1) > 0 or expects_empty_ok):
                candidates[0]["exec_votes"] = 1
                candidates[0]["exec_rows"] = len(rows1)
                candidates[0]["flaws"] = []
                candidates[0]["score"] = round(score_base + max(0.5, sc1 - 4.0), 3)
                return candidates

        # Pass-2 Structured `-- PLAN:` Diagnostic Repair
        err_sem = []
        if not ok1:
            if "reverse(" in sql1.lower():
                err_sem.append("REVERSE() DOES NOT EXIST IN SQLITE. Replace the entire expression with `SUBSTR(name, INSTR(name, ' ') + 1)`.")
            sem_err_hint = _semantic_flaw_hint(question, sql1)
            if sem_err_hint:
                err_sem.append(sem_err_hint)
        repair_parts = ([f"SQLite error: {err1}"] if (not ok1 and err1) else []) + err_sem + list(flaws1)
        if not repair_parts and disagreed_with_b1:
            repair_parts.append(
                f"Alternative SQL candidate produced a different result set ({len(b1_rows)} rows). "
                "Re-check tables, JOIN keys, GROUP BY/HAVING granularity, and SELECT columns."
            )
        if repair_parts:
            bullet_issues = "\n".join(f"- {p}" for p in repair_parts[:4])
            repair_msgs = messages + [
                {"role": "assistant", "content": sql1},
                {
                    "role": "user",
                    "content": (
                        f"Previous SQL failed audit:\n{bullet_issues}\n\n"
                        "Write line 1 as `-- PLAN: <short fix>`, press newline, then write ONLY the corrected executable SQLite query on line 2 starting with SELECT or WITH (no code fences ```)."
                    ),
                },
            ]
            try:
                sql2 = _call_ollama_chat(repair_msgs, temperature=0.0, num_predict=260)
                if sql2:
                    sql2 = _strip_db_qualifier(sql2, schema_dict)
                    k2 = sql2.strip().lower()
                    if k2 in by_sql_key:
                        by_sql_key[k2]["vote_weight"] = min(1.5, by_sql_key[k2].get("vote_weight", 1.0) + 0.25)
                    else:
                        c2 = {
                            "sql": sql2,
                            "score": score_base + 0.5,
                            "source": "qwen_sql_writer_repaired",
                            "vote_weight": 1.0,
                        }
                        by_sql_key[k2] = c2
                        candidates.append(c2)
                        sl2 = sql2.strip().lower()
                        if is_explicit_write or sl2.startswith(("select", "with")):
                            ok2, _ = dry_run_fn(eg_conn, sql2)
                            if ok2:
                                rows2 = eg_conn.execute(sql2).fetchall() if sl2.startswith(("select", "with")) else []
                                _, flaws2 = score_qwen_candidate(
                                    question, sql2, db_id, rows2, exec_votes=1,
                                    schema_dict=schema_dict, col_stats=col_stats, eg_conn=eg_conn,
                                )
                                if not flaws2 and (len(rows2) > 0 or expects_empty_ok):
                                    repair_clean_ok = True
            except Exception:
                pass

    # Only spend 1 fallback sample when Pass 1 itself failed/flawed/0-rows AND Pass-2 repair did not already resolve cleanly
    if (not ok1 or flaws1 or zero_rows_1) and not repair_clean_ok:
        for temp in (0.45,):
            if len(candidates) >= 4:
                break
            try:
                sql_alt = _call_ollama_chat(messages, timeout=14.0, temperature=temp)
                if sql_alt:
                    sql_alt = _strip_db_qualifier(sql_alt, schema_dict)
                    ka = sql_alt.strip().lower()
                    if ka in by_sql_key:
                        by_sql_key[ka]["vote_weight"] = min(1.5, by_sql_key[ka].get("vote_weight", 1.0) + 0.25)
                    else:
                        ca = {
                            "sql": sql_alt,
                            "score": score_base - 0.1,
                            "source": "qwen_sql_writer",
                            "vote_weight": 1.0,
                        }
                        by_sql_key[ka] = ca
                        candidates.append(ca)
            except Exception:
                pass

    return _select_best_by_execution_voting(
        candidates, question, eg_conn, dry_run_fn, score_base, db_id=db_id,
        schema_dict=schema_dict, col_stats=col_stats, brain1_candidate=brain1_candidate,
    )


def refine_sql_with_feedback(
    question: str,
    previous_sql: str,
    user_correction: str,
    schema_dict: Dict[str, Any],
    eg_conn: Optional[sqlite3.Connection] = None,
    dry_run_fn: Optional[Callable[[sqlite3.Connection, str], Tuple[bool, Optional[str]]]] = None,
) -> Dict[str, Any]:
    """
    1-Click Follow-Up SQL Refinement reusing the static schema prefix and `-- PLAN:` repair path.
    Returns dict with keys: sql, error, flaws, confidence, eg_passed.
    """
    if not _check_and_register_ollama():
        return {
            "sql": previous_sql,
            "error": "Offline Brain #2 (Ollama) is currently unavailable.",
            "flaws": ["ollama_unavailable"],
            "confidence": "verify",
            "eg_passed": False,
        }

    db_id = (schema_dict.get("db_name") or "").strip().lower()
    compact_schema = _build_compact_schema_context(schema_dict, eg_conn=eg_conn)
    col_stats = compute_col_stats(schema_dict, eg_conn=eg_conn)
    sys_msg = (
        "You are an expert SQLite developer. Revise the previous SQL query cleanly per user feedback. "
        "Output ONLY `-- PLAN: <1-line summary>` followed by one executable SQLite query without markdown fences."
    )
    user_msg = (
        f"{compact_schema}\n\n"
        f"Original Question:\n{(question or '').strip()}\n\n"
        f"Previous SQL:\n{(previous_sql or '').strip()}\n\n"
        f"User Correction:\n{(user_correction or '').strip()}\n\n"
        "Write ONE short line starting with `-- PLAN:`, then the revised executable SQLite SQL."
    )
    messages = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]

    refined_sql = ""
    err_msg: Optional[str] = None
    flaws: List[str] = []
    eg_ok = False
    for attempt in range(2):
        try:
            call_msgs = messages if attempt == 0 else (
                messages + [
                    {"role": "assistant", "content": refined_sql},
                    {"role": "user", "content": f"That SQL failed check ({err_msg or '; '.join(flaws[:3])}). Fix it cleanly."},
                ]
            )
            cand = _call_ollama_chat(call_msgs, temperature=0.0, num_predict=260) or ""
        except Exception as exc:
            err_msg = str(exc)
            break
        if not cand.strip():
            err_msg = "Model returned empty SQL."
            continue
        refined_sql = cand
        if eg_conn is None or dry_run_fn is None:
            eg_ok = True
            break
        eg_ok, err_msg = dry_run_fn(eg_conn, refined_sql)
        if eg_ok:
            rows = eg_conn.execute(refined_sql).fetchall() if refined_sql.strip().lower().startswith(("select", "with")) else []
            _, flaws = score_qwen_candidate(
                f"{question} {user_correction}", refined_sql, db_id, rows, exec_votes=1,
                schema_dict=schema_dict, col_stats=col_stats, eg_conn=eg_conn,
            )
            if not flaws:
                break

    conf = "medium" if (eg_ok and not flaws) else "verify"
    return {
        "sql": refined_sql or previous_sql,
        "error": None if eg_ok else err_msg,
        "flaws": flaws,
        "confidence": conf,
        "eg_passed": eg_ok,
    }
