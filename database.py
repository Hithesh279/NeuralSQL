"""
database.py: In-memory & Persistent SQLite database engine with realistic seed data
across all 9 built-in schemas and user-created custom databases.
Includes strict identifier/path validation, comment-aware read-only guards, and safe identifier quoting.
"""

import os
import re
import json
import time
import uuid
import shutil
import sqlite3
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional, Union

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CUSTOM_DBS_DIR = os.path.join(BASE_DIR, "custom_databases")
REGISTRY_FILE = os.path.join(CUSTOM_DBS_DIR, "registry.json")
os.makedirs(CUSTOM_DBS_DIR, exist_ok=True)

_REGISTRY_LOCK = threading.Lock()
_SESSION_CLEANUP_LOCK = threading.Lock()
_LAST_SESSION_CLEANUP_TS = 0.0

SESSION_IDLE_TTL_SEC = 30 * 60
SESSIONS_MAX_TOTAL_BYTES = 100 * 1024 * 1024
PUBLIC_MAX_CSV_FILE_BYTES = 5 * 1024 * 1024
PUBLIC_MAX_CSV_TOTAL_BYTES = 10 * 1024 * 1024
PUBLIC_MAX_SQLITE_BYTES = 10 * 1024 * 1024
PUBLIC_MAX_CUSTOM_DBS_PER_SESSION = 2

_DB_ID_PATTERN = re.compile(r"^[a-z0-9_]{1,64}$")
_UUID4_PATTERN = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")
_READ_ONLY_PREFIXES = ("SELECT", "WITH", "EXPLAIN", "PRAGMA")


def is_public_mode() -> bool:
    """Returns True when running in registration-free public sandbox mode (PUBLIC_MODE=1)."""
    return os.environ.get("PUBLIC_MODE", "0").strip().lower() in ("1", "true", "yes")


def get_query_timeout_sec() -> float:
    """Returns the per-query SQLite execution timeout in seconds (default 3.0s)."""
    try:
        return max(0.0, float(os.environ.get("SQLITE_QUERY_TIMEOUT_SEC", "3.0")))
    except Exception:
        return 3.0


def get_sessions_root() -> str:
    """Returns root directory for anonymous session sandboxes (`/tmp/sessions` on Linux/Render)."""
    override = os.environ.get("SESSION_STORAGE_DIR", "").strip()
    if override:
        return os.path.abspath(override)
    if os.name != "nt":
        return "/tmp/sessions"
    return os.path.join(tempfile.gettempdir(), "sessions")


def validate_session_id(session_id: Optional[str]) -> str:
    """Validates a canonical lowercase UUID4 session identifier to prevent path traversal."""
    raw = (session_id or "").strip().lower()
    if not _UUID4_PATTERN.match(raw):
        raise ValueError("Invalid session_id format.")
    parsed = uuid.UUID(raw, version=4)
    return str(parsed)


def get_session_dir(session_id: str, create: bool = True) -> str:
    """Resolves an isolated session directory under `/tmp/sessions/<session_id>/`."""
    clean_sid = validate_session_id(session_id)
    root = os.path.abspath(get_sessions_root())
    target = os.path.abspath(os.path.join(root, clean_sid))
    if os.path.commonpath([root, target]) != root:
        raise ValueError("Unsafe session path.")
    if create or os.path.isdir(target):
        os.makedirs(target, exist_ok=True)
        marker = os.path.join(target, ".last_active")
        try:
            with open(marker, "w", encoding="utf-8") as f:
                f.write(str(time.time()))
        except Exception:
            pass
    return target


def _dir_size_bytes(path: str) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for fname in files:
            try:
                total += os.path.getsize(os.path.join(root, fname))
            except OSError:
                pass
    return total


def _session_last_active(path: str) -> float:
    marker = os.path.join(path, ".last_active")
    try:
        if os.path.exists(marker):
            return os.path.getmtime(marker)
        return os.path.getmtime(path)
    except OSError:
        return 0.0


def cleanup_expired_sessions(
    active_session_id: Optional[str] = None,
    force: bool = False,
) -> Dict[str, int]:
    """
    Removes idle session directories older than 30 minutes and enforces the ~100 MB
    total disk cap across `/tmp/sessions/`.
    """
    global _LAST_SESSION_CLEANUP_TS
    now = time.time()
    if not force and (now - _LAST_SESSION_CLEANUP_TS) < 30.0:
        return {"removed_expired": 0, "removed_evicted": 0}

    with _SESSION_CLEANUP_LOCK:
        now = time.time()
        if not force and (now - _LAST_SESSION_CLEANUP_TS) < 30.0:
            return {"removed_expired": 0, "removed_evicted": 0}
        _LAST_SESSION_CLEANUP_TS = now

        root = get_sessions_root()
        if not os.path.isdir(root):
            return {"removed_expired": 0, "removed_evicted": 0}

        removed_expired = 0
        removed_evicted = 0
        survivors: List[Tuple[str, float, int, bool]] = []

        for entry in os.listdir(root):
            full_path = os.path.join(root, entry)
            if not os.path.isdir(full_path):
                continue
            is_active = bool(active_session_id and entry == active_session_id)
            last_act = _session_last_active(full_path)
            if not is_active and (now - last_act) > SESSION_IDLE_TTL_SEC:
                shutil.rmtree(full_path, ignore_errors=True)
                removed_expired += 1
                continue
            survivors.append((full_path, last_act, _dir_size_bytes(full_path), is_active))

        total_bytes = sum(item[2] for item in survivors)
        if total_bytes > SESSIONS_MAX_TOTAL_BYTES:
            # Evict oldest non-active sessions first, then oldest active if still over cap
            survivors.sort(key=lambda item: (item[3], item[1]))
            for full_path, _, sz, _ in survivors:
                if total_bytes <= SESSIONS_MAX_TOTAL_BYTES:
                    break
                shutil.rmtree(full_path, ignore_errors=True)
                total_bytes -= sz
                removed_evicted += 1

        return {"removed_expired": removed_expired, "removed_evicted": removed_evicted}


@contextmanager
def sqlite_query_timeout(conn: sqlite3.Connection, timeout_sec: Optional[float] = None):
    """Aborts long-running SQLite queries (e.g. accidental cross-joins) via `set_progress_handler`."""
    t_limit = get_query_timeout_sec() if timeout_sec is None else max(0.0, float(timeout_sec))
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


_WRITE_AUTHORIZER_ACTIONS = {
    getattr(sqlite3, name)
    for name in (
        "SQLITE_INSERT", "SQLITE_UPDATE", "SQLITE_DELETE",
        "SQLITE_CREATE_TABLE", "SQLITE_CREATE_INDEX", "SQLITE_CREATE_TRIGGER",
        "SQLITE_CREATE_VIEW", "SQLITE_CREATE_VTABLE",
        "SQLITE_DROP_TABLE", "SQLITE_DROP_INDEX", "SQLITE_DROP_TRIGGER",
        "SQLITE_DROP_VIEW", "SQLITE_DROP_VTABLE",
        "SQLITE_ALTER_TABLE", "SQLITE_REINDEX", "SQLITE_VACUUM",
    )
    if hasattr(sqlite3, name)
}
_ATTACH_AUTHORIZER_ACTIONS = {
    getattr(sqlite3, name)
    for name in ("SQLITE_ATTACH", "SQLITE_DETACH")
    if hasattr(sqlite3, name)
}


def harden_public_sqlite_connection(conn: sqlite3.Connection, block_writes: bool = False) -> None:
    """Installs a SQLite authorizer blocking ATTACH/DETACH/load_extension/PRAGMA (and writes when read-only)."""
    if not is_public_mode():
        return

    def _authorizer(action_code, arg1, arg2, dbname, source):
        if action_code in _ATTACH_AUTHORIZER_ACTIONS:
            return sqlite3.SQLITE_DENY
        if action_code == getattr(sqlite3, "SQLITE_PRAGMA", -1):
            if (arg1 or "").strip().lower() == "table_info":
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY
        if action_code == sqlite3.SQLITE_FUNCTION and (arg1 or "").strip().lower() == "load_extension":
            return sqlite3.SQLITE_DENY
        if block_writes and action_code in _WRITE_AUTHORIZER_ACTIONS:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    conn.set_authorizer(_authorizer)

BUILTIN_DISPLAY_NAMES: Dict[str, str] = {
    "hr": "HR System",
    "ecommerce": "E-Commerce",
    "university": "University",
    "banking": "Banking & Finance",
    "healthcare": "Healthcare",
    "airlines": "Airlines & Flights",
    "cinema": "Cinema & Movies",
    "motorsport": "Motorsport Analytics",
    "enterprise_saas": "Enterprise SaaS",
}


def strip_leading_sql_comments(sql: str) -> str:
    """Strips leading whitespace and SQL line/block comments (-- and /* ... */)."""
    txt = (sql or "").lstrip()
    while True:
        if txt.startswith("--"):
            nl = txt.find("\n")
            txt = "" if nl == -1 else txt[nl + 1:].lstrip()
        elif txt.startswith("/*"):
            end = txt.find("*/")
            txt = "" if end == -1 else txt[end + 2:].lstrip()
        else:
            break
    return txt


def validate_db_id(db_id: str) -> str:
    """Normalizes and strictly validates a database ID to prevent path traversal."""
    cleaned = re.sub(r"[\s\-]+", "_", (db_id or "").strip().lower())
    if not _DB_ID_PATTERN.match(cleaned):
        raise ValueError(
            f"Invalid database ID '{db_id}'. Use 1-64 lowercase alphanumeric characters or underscores."
        )
    return cleaned


def sanitize_table_name(name: str) -> str:
    """Sanitizes a user-supplied table name into a safe SQL identifier."""
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", (name or "").strip().lower()).strip("_")
    if not cleaned:
        cleaned = "table_1"
    if cleaned[0].isdigit():
        cleaned = f"t_{cleaned}"
    return cleaned[:64]


def quote_ident(identifier: str) -> str:
    """Safely quotes a SQLite identifier with double quotes."""
    return '"' + str(identifier).replace('"', '""') + '"'


def _safe_db_path(db_id: str, custom_dir: Optional[str] = None) -> str:
    """Resolves a validated db_id to a path strictly inside `custom_dir` (or CUSTOM_DBS_DIR)."""
    clean_id = validate_db_id(db_id)
    base_dir = os.path.abspath(custom_dir or CUSTOM_DBS_DIR)
    os.makedirs(base_dir, exist_ok=True)
    target = os.path.abspath(os.path.join(base_dir, f"{clean_id}.db"))
    if os.path.commonpath([base_dir, target]) != base_dir:
        raise ValueError(f"Unsafe database path for '{db_id}'.")
    return target


def introspect_sqlite_db(conn_or_path: Union[sqlite3.Connection, str]) -> Dict[str, Any]:
    """
    Introspects an SQLite database to extract tables, columns, data types,
    primary keys, and foreign keys into a standard schema dictionary.
    """
    should_close = False
    if isinstance(conn_or_path, str):
        conn = sqlite3.connect(conn_or_path)
        should_close = True
    else:
        conn = conn_or_path

    try:
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';")
        tables = [r[0] for r in cursor.fetchall()]

        schema: Dict[str, Any] = {"tables": {}, "foreign_keys": {}}

        for t_name in tables:
            q_tbl = quote_ident(t_name)
            cursor.execute(f"PRAGMA table_info({q_tbl});")
            cols = []
            pk = None
            for row in cursor.fetchall():
                col_name = row[1]
                col_type = (row[2] or "TEXT").upper()
                if "INT" in col_type:
                    std_type = "INT"
                elif any(k in col_type for k in ("FLOAT", "REAL", "DECIMAL", "DOUBLE", "NUMERIC")):
                    std_type = "DECIMAL"
                elif "DATE" in col_type or "TIME" in col_type:
                    std_type = "DATE"
                elif "BOOL" in col_type:
                    std_type = "BOOLEAN"
                else:
                    std_type = "VARCHAR(100)"

                cols.append((col_name, std_type))
                if row[5]:
                    pk = col_name

            schema["tables"][t_name] = {
                "columns": cols,
                "primary_key": pk or (cols[0][0] if cols else "id")
            }

            cursor.execute(f"PRAGMA foreign_key_list({q_tbl});")
            fks = []
            for row in cursor.fetchall():
                parent_table = row[2]
                from_col = row[3]
                to_col = row[4] or "id"
                fks.append((parent_table, from_col, to_col))

            if fks:
                schema["foreign_keys"][t_name] = fks

        return schema
    finally:
        if should_close:
            conn.close()


def load_custom_schemas(custom_dir: Optional[str] = None) -> Dict[str, Any]:
    """Loads all registered custom databases from registry.json (thread-safe)."""
    reg_file = _registry_path_for(custom_dir)
    with _REGISTRY_LOCK:
        if not os.path.exists(reg_file):
            return {}
        try:
            with open(reg_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}


def save_custom_schemas(registry: Dict[str, Any], custom_dir: Optional[str] = None):
    """Persists the custom database registry to disk atomically and thread-safely."""
    reg_file = _registry_path_for(custom_dir)
    reg_dir = os.path.dirname(os.path.abspath(reg_file))
    with _REGISTRY_LOCK:
        os.makedirs(reg_dir, exist_ok=True)
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=reg_dir,
                prefix="registry_",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                json.dump(registry, tmp, indent=2)
                tmp.flush()
                os.fsync(tmp.fileno())
                tmp_path = tmp.name
            os.replace(tmp_path, reg_file)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass


def _check_custom_id_available(clean_id: str) -> None:
    """Prevents creating a brand-new custom DB with a reserved or built-in schema ID."""
    from data_generator import SCHEMAS
    if clean_id == "auto" or clean_id in SCHEMAS:
        raise ValueError(
            f"Database ID '{clean_id}' is reserved. Use Customize Active DB to modify built-in schemas, or pick another ID."
        )


def _registry_path_for(db_dir: Optional[str] = None) -> str:
    """Returns registry path honoring session `db_dir` or runtime overrides to CUSTOM_DBS_DIR."""
    if db_dir is not None:
        return os.path.join(os.path.abspath(db_dir), "registry.json")
    if os.path.dirname(os.path.abspath(REGISTRY_FILE)) == os.path.abspath(CUSTOM_DBS_DIR):
        return REGISTRY_FILE
    return os.path.join(CUSTOM_DBS_DIR, "registry.json")


def _enforce_public_custom_db_quota(clean_id: str, custom_dir: Optional[str] = None) -> None:
    """Enforces the per-session custom DB count cap when running in PUBLIC_MODE=1."""
    if not is_public_mode():
        return
    registry = load_custom_schemas(custom_dir=custom_dir)
    if clean_id not in registry and len(registry) >= PUBLIC_MAX_CUSTOM_DBS_PER_SESSION:
        raise ValueError(
            f"Public sandbox limit reached: maximum {PUBLIC_MAX_CUSTOM_DBS_PER_SESSION} custom databases per session. "
            "Delete an existing custom database first."
        )


def _finalize_custom_registration(
    clean_id: str,
    target_path: str,
    existed_before: bool,
    empty_msg: str,
    display_name: Optional[str],
    populate_fn,
    column_notes: Optional[List[str]] = None,
    custom_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Shared custom-DB creation/registration helper with empty-table validation and failure cleanup."""
    _enforce_public_custom_db_quota(clean_id, custom_dir=custom_dir)
    try:
        populate_fn(target_path)
        schema = introspect_sqlite_db(target_path)
        if not schema.get("tables"):
            raise ValueError(empty_msg)
    except Exception:
        if not existed_before and os.path.exists(target_path):
            try:
                os.remove(target_path)
            except Exception:
                pass
        raise

    schema["db_name"] = clean_id
    clean_notes = [str(n).strip() for n in (column_notes or []) if str(n).strip()]
    registry = load_custom_schemas(custom_dir=custom_dir)
    entry: Dict[str, Any] = {
        "display_name": display_name or clean_id.replace("_", " ").title(),
        "schema": schema,
        "path": target_path,
        "is_custom": True,
    }
    if clean_notes:
        entry["column_notes"] = clean_notes
    registry[clean_id] = entry
    save_custom_schemas(registry, custom_dir=custom_dir)
    return registry[clean_id]


def register_custom_sqlite_file(
    db_id: str,
    file_path: str,
    display_name: Optional[str] = None,
    column_notes: Optional[List[str]] = None,
    custom_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Registers an existing SQLite file into the custom database store."""
    clean_id = validate_db_id(db_id)
    _check_custom_id_available(clean_id)
    target_path = _safe_db_path(clean_id, custom_dir=custom_dir)
    existed_before = os.path.exists(target_path)

    def _copy_if_needed(dst: str) -> None:
        if os.path.abspath(file_path) != os.path.abspath(dst):
            shutil.copyfile(file_path, dst)

    return _finalize_custom_registration(
        clean_id, target_path, existed_before,
        "Uploaded SQLite file contains no user tables.",
        display_name, _copy_if_needed, column_notes=column_notes, custom_dir=custom_dir,
    )


def create_custom_database_from_sql(
    db_id: str,
    sql_script: str,
    display_name: Optional[str] = None,
    column_notes: Optional[List[str]] = None,
    custom_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Creates a new custom SQLite database from raw DDL/DML SQL statements."""
    clean_id = validate_db_id(db_id)
    _check_custom_id_available(clean_id)
    target_path = _safe_db_path(clean_id, custom_dir=custom_dir)
    existed_before = os.path.exists(target_path)

    def _exec_script(dst: str) -> None:
        conn = sqlite3.connect(dst)
        harden_public_sqlite_connection(conn, block_writes=False)
        try:
            with sqlite_query_timeout(conn):
                conn.cursor().executescript(sql_script)
            conn.commit()
        finally:
            conn.close()

    return _finalize_custom_registration(
        clean_id, target_path, existed_before,
        "SQL script did not create any tables.",
        display_name, _exec_script, column_notes=column_notes, custom_dir=custom_dir,
    )


def create_custom_database_from_csvs(
    db_id: str,
    csv_dict: Dict[str, Any],
    display_name: Optional[str] = None,
    column_notes: Optional[List[str]] = None,
    custom_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Creates a custom SQLite database from one or more CSV files or DataFrames.
    csv_dict: {table_name: csv_file_path_or_dataframe}
    """
    clean_id = validate_db_id(db_id)
    _check_custom_id_available(clean_id)
    target_path = _safe_db_path(clean_id, custom_dir=custom_dir)
    existed_before = os.path.exists(target_path)

    def _import_csvs(dst: str) -> None:
        conn = sqlite3.connect(dst)
        try:
            for t_name, csv_source in csv_dict.items():
                clean_t = sanitize_table_name(t_name)
                df = csv_source if isinstance(csv_source, pd.DataFrame) else pd.read_csv(csv_source)
                df.to_sql(clean_t, conn, if_exists="replace", index=False)
            conn.commit()
        finally:
            conn.close()

    return _finalize_custom_registration(
        clean_id, target_path, existed_before,
        "CSV import did not produce any tables.",
        display_name, _import_csvs, column_notes=column_notes, custom_dir=custom_dir,
    )


def save_custom_column_notes(
    db_id: str,
    column_notes: List[str],
    custom_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Attaches or updates 1-line column glossary notes for a custom or customized built-in DB."""
    from data_generator import SCHEMAS
    clean_id = validate_db_id(db_id)
    if clean_id == "auto":
        raise ValueError("Cannot attach column notes to 'auto'.")
    if is_public_mode() and clean_id in SCHEMAS:
        raise PermissionError("Built-in databases are read-only in public mode.")
    clean_notes = [str(n).strip() for n in (column_notes or []) if str(n).strip()]
    registry = load_custom_schemas(custom_dir=custom_dir)
    if clean_id not in registry:
        if clean_id not in SCHEMAS:
            raise ValueError(f"Database '{db_id}' not found.")
        db_path = init_builtin_database_file(clean_id)
        schema = introspect_sqlite_db(db_path)
        schema["db_name"] = clean_id
        registry = load_custom_schemas(custom_dir=custom_dir)
        registry[clean_id] = {
            "display_name": BUILTIN_DISPLAY_NAMES.get(clean_id, clean_id.upper()),
            "schema": schema,
            "path": db_path,
            "is_custom": False,
            "is_customized_builtin": False,
        }
    registry[clean_id]["column_notes"] = clean_notes
    save_custom_schemas(registry, custom_dir=custom_dir)
    return {"db_id": clean_id, "column_notes": clean_notes}


def delete_custom_database(db_id: str, custom_dir: Optional[str] = None) -> bool:
    """Deletes a custom database and its SQLite file."""
    from data_generator import SCHEMAS
    clean_id = validate_db_id(db_id)
    if is_public_mode() and clean_id in SCHEMAS:
        raise PermissionError(f"Built-in database '{clean_id}' cannot be deleted in public mode.")
    registry = load_custom_schemas(custom_dir=custom_dir)
    if clean_id in registry:
        db_path = registry[clean_id].get("path")
        if db_path and os.path.exists(db_path):
            try:
                os.remove(db_path)
            except Exception:
                pass
        del registry[clean_id]
        save_custom_schemas(registry, custom_dir=custom_dir)
        return True
    return False


def init_builtin_database_file(db_name: str) -> str:
    """
    Initializes a persistent SQLite file in custom_databases/{db_name}.db
    for a built-in database, pre-populating it with its standard schema and seed data.
    """
    from data_generator import SCHEMAS
    db_clean = validate_db_id(db_name)
    target_path = _safe_db_path(db_clean)

    if os.path.exists(target_path):
        return target_path

    conn = sqlite3.connect(target_path)
    try:
        cursor = conn.cursor()
        schema_dict = SCHEMAS.get(db_clean, {})
        tables = schema_dict.get("tables", {})
        db_seeds = SEED_DATA.get(db_clean, {})

        for t_name, t_info in tables.items():
            cols = t_info.get("columns", [])
            col_defs = []
            for c_name, c_type in cols:
                c_type_upper = c_type.upper()
                if "INT" in c_type_upper:
                    sql_t = "INTEGER"
                elif "DECIMAL" in c_type_upper or "FLOAT" in c_type_upper:
                    sql_t = "REAL"
                else:
                    sql_t = "TEXT"
                col_defs.append(f"{quote_ident(c_name)} {sql_t}")

            create_sql = f"CREATE TABLE IF NOT EXISTS {quote_ident(t_name)} ({', '.join(col_defs)});"
            cursor.execute(create_sql)

            if t_name in db_seeds:
                rows = db_seeds[t_name]
                placeholders = ", ".join(["?"] * len(cols))
                insert_sql = f"INSERT INTO {quote_ident(t_name)} VALUES ({placeholders})"
                cursor.executemany(insert_sql, rows)

        conn.commit()
    finally:
        conn.close()

    return _complete_init_builtin_entry(db_clean, target_path, SCHEMAS)

def _build_registry_entry(
    db_clean: str,
    db_path: str,
    schemas_map: Dict[str, Any],
    existing_display: Optional[str] = None,
    force_customized_builtin: Optional[bool] = None,
) -> Dict[str, Any]:
    """Introspects a persisted SQLite DB, restores built-in FKs, and builds its registry record."""
    schema = introspect_sqlite_db(db_path)
    schema["db_name"] = db_clean
    if db_clean in schemas_map and "foreign_keys" in schemas_map[db_clean]:
        for k, v in schemas_map[db_clean]["foreign_keys"].items():
            if k in schema["tables"]:
                schema["foreign_keys"].setdefault(k, v)
    is_custom_builtin = (db_clean in schemas_map) if force_customized_builtin is None else force_customized_builtin
    disp = existing_display or BUILTIN_DISPLAY_NAMES.get(db_clean, db_clean.replace("_", " ").title())
    return {
        "display_name": disp,
        "schema": schema,
        "path": db_path,
        "is_custom": not is_custom_builtin,
        "is_customized_builtin": is_custom_builtin,
    }


def _resolve_or_init_db_path(
    db_id: str,
    schemas_map: Dict[str, Any],
    custom_dir: Optional[str] = None,
) -> Tuple[str, str, Dict[str, Any]]:
    """Resolves an existing registry DB path or materializes a built-in DB file on demand."""
    db_clean = validate_db_id(db_id)
    registry = load_custom_schemas(custom_dir=custom_dir)
    if db_clean in registry:
        db_path = registry[db_clean].get("path")
        if not db_path or not os.path.exists(db_path):
            db_path = _safe_db_path(db_clean, custom_dir=custom_dir)
        return db_clean, db_path, registry
    if db_clean in schemas_map:
        if is_public_mode():
            raise PermissionError(f"Built-in database '{db_clean}' is strictly read-only in public mode.")
        db_path = init_builtin_database_file(db_clean)
        return db_clean, db_path, load_custom_schemas()
    raise ValueError(f"Database '{db_id}' not found.")


def _complete_init_builtin_entry(db_clean: str, target_path: str, schemas_map: Dict[str, Any]) -> str:
    registry = load_custom_schemas()
    registry[db_clean] = _build_registry_entry(
        db_clean, target_path, schemas_map, force_customized_builtin=True
    )
    save_custom_schemas(registry)
    return target_path


def customize_database_with_sql(
    db_id: str,
    sql_script: str,
    custom_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Executes SQL script (DDL or DML) on any database (built-in or custom).
    If it is a built-in database (local mode only), persists it into custom_databases/{db_id}.db
    and introspects the updated schema so new tables, columns, or rows are immediately active.
    """
    from data_generator import SCHEMAS
    db_clean, db_path, registry = _resolve_or_init_db_path(db_id, SCHEMAS, custom_dir=custom_dir)

    conn = sqlite3.connect(db_path)
    harden_public_sqlite_connection(conn, block_writes=False)
    try:
        cursor = conn.cursor()
        with sqlite_query_timeout(conn):
            cursor.executescript(sql_script)
        conn.commit()
    finally:
        conn.close()

    registry[db_clean] = _build_registry_entry(
        db_clean, db_path, SCHEMAS, existing_display=registry.get(db_clean, {}).get("display_name")
    )
    save_custom_schemas(registry, custom_dir=custom_dir)
    return registry[db_clean]


def add_csv_to_database(
    db_id: str,
    csv_dict: Dict[str, Any],
    custom_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Adds or replaces tables from CSV files or DataFrames in any database (built-in or custom)."""
    from data_generator import SCHEMAS
    db_clean, db_path, registry = _resolve_or_init_db_path(db_id, SCHEMAS, custom_dir=custom_dir)

    conn = sqlite3.connect(db_path)
    try:
        for tbl_name, csv_source in csv_dict.items():
            clean_tbl = sanitize_table_name(tbl_name)
            df = csv_source if isinstance(csv_source, pd.DataFrame) else pd.read_csv(csv_source)
            df.to_sql(clean_tbl, conn, if_exists="replace", index=False)
        conn.commit()
    finally:
        conn.close()

    registry[db_clean] = _build_registry_entry(
        db_clean, db_path, SCHEMAS, existing_display=registry.get(db_clean, {}).get("display_name")
    )
    save_custom_schemas(registry, custom_dir=custom_dir)
    return registry[db_clean]


def reset_builtin_database(db_name: str, custom_dir: Optional[str] = None) -> bool:
    """Resets a customized built-in database back to its clean factory default state."""
    from data_generator import SCHEMAS
    db_clean = validate_db_id(db_name)
    if is_public_mode() and db_clean in SCHEMAS:
        raise PermissionError(f"Built-in database '{db_clean}' cannot be modified or reset in public mode.")
    registry = load_custom_schemas(custom_dir=custom_dir)
    if db_clean in registry and registry[db_clean].get("is_customized_builtin"):
        path = registry[db_clean].get("path")
        if path and os.path.exists(path):
            try:
                os.remove(path)
            except Exception:
                pass
        del registry[db_clean]
        save_custom_schemas(registry, custom_dir=custom_dir)
        return True
    return False


def get_database_ddl(db_name: str, custom_dir: Optional[str] = None) -> str:
    """Extracts the complete CREATE TABLE DDL for all tables in a database."""
    conn = get_populated_database(db_name, read_only=True, custom_dir=custom_dir)
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';")
        rows = cursor.fetchall()
    finally:
        conn.close()

    ddl_statements = []
    for name, sql in rows:
        if sql:
            ddl_statements.append(f"{sql.strip()};")
        else:
            ddl_statements.append(f"-- Table {name} has no SQL schema")
    return "\n\n".join(ddl_statements)


def get_all_schemas(custom_dir: Optional[str] = None) -> Dict[str, Any]:
    """
    Returns a unified dictionary mapping database IDs to their schema definitions
    (both built-in and user-uploaded custom databases).
    """
    from data_generator import SCHEMAS
    combined = {k: dict(v, db_name=v.get("db_name", k)) for k, v in SCHEMAS.items()}
    custom = load_custom_schemas(custom_dir=custom_dir)
    for db_id, info in custom.items():
        if is_public_mode() and db_id in SCHEMAS:
            continue
        schema_copy = dict(info["schema"])
        schema_copy.setdefault("db_name", db_id)
        if info.get("path"):
            schema_copy["_db_path"] = info["path"]
        if info.get("column_notes"):
            schema_copy["column_notes"] = list(info["column_notes"])
        combined[db_id] = schema_copy
    return combined


# Realistic seed datasets
SEED_DATA = {
    "hr": {
        "departments": [
            (1, "Engineering", 1500000),
            (2, "Marketing", 600000),
            (3, "Finance", 900000),
            (4, "Sales", 800000),
            (5, "Human Resources", 400000)
        ],
        "employees": [
            (1, "Alice Johnson", 1, 95000, "2021-03-15", 32, 1),
            (2, "Bob Smith", 2, 62000, "2020-07-01", 28, 1),
            (3, "Charlie Brown", 1, 115000, "2018-11-20", 41, 1),
            (4, "Diana Prince", 3, 105000, "2019-05-12", 36, 1),
            (5, "Evan Wright", 4, 48000, "2023-01-10", 24, 1),
            (6, "Fiona Gallagher", 2, 74000, "2019-08-25", 30, 1),
            (7, "George Clark", 5, 58000, "2022-04-18", 29, 1),
            (8, "Hannah Abbott", 1, 88000, "2021-09-05", 27, 1),
            (9, "Ian Malcolm", 3, 125000, "2017-02-14", 45, 1),
            (10, "Julia Roberts", 4, 78000, "2020-10-30", 35, 1)
        ],
        "jobs": [
            (1, "Software Engineer", 80000, 140000),
            (2, "Marketing Manager", 60000, 100000),
            (3, "Financial Analyst", 70000, 120000),
            (4, "Sales Representative", 45000, 85000),
            (5, "HR Specialist", 50000, 80000)
        ],
        "salaries": [
            (1, 1, 95000, "2023-01-01"),
            (2, 2, 62000, "2023-01-01"),
            (3, 3, 115000, "2023-01-01"),
            (4, 4, 105000, "2023-01-01"),
            (5, 5, 48000, "2023-01-01")
        ]
    },
    "ecommerce": {
        "customers": [
            (1, "Alice Smith", "alice@example.com", "USA"),
            (2, "Bob Jones", "bob@example.co.uk", "UK"),
            (3, "Carlos Ray", "carlos@example.ca", "Canada"),
            (4, "Daniel Kim", "daniel@example.com", "USA"),
            (5, "Emma Watson", "emma@example.de", "Germany")
        ],
        "products": [
            (1, "MacBook Pro 16", 2499.00, 25),
            (2, "Wireless Mouse", 29.99, 150),
            (3, "Mechanical Keyboard", 89.99, 80),
            (4, "4K Monitor 27-inch", 349.50, 40),
            (5, "USB-C Multiport Hub", 45.00, 200),
            (6, "Noise-Cancelling Headphones", 199.99, 60)
        ],
        "orders": [
            (1, 1, "2023-10-01", 2528.99, "Delivered"),
            (2, 2, "2023-10-05", 89.99, "Shipped"),
            (3, 3, "2023-10-12", 394.50, "Processing"),
            (4, 4, "2023-10-15", 199.99, "Delivered"),
            (5, 1, "2023-10-20", 349.50, "Delivered")
        ],
        "order_items": [
            (1, 1, 1, 1, 2499.00),
            (2, 1, 2, 1, 29.99),
            (3, 2, 3, 1, 89.99),
            (4, 3, 4, 1, 349.50),
            (5, 3, 5, 1, 45.00),
            (6, 4, 6, 1, 199.99),
            (7, 5, 4, 1, 349.50)
        ],
        "reviews": [
            (1, 1, 1, 5, "Unbelievable performance and battery life!"),
            (2, 2, 1, 4, "Great mouse, very comfortable."),
            (3, 3, 2, 5, "Best mechanical keyboard I have used."),
            (4, 4, 3, 4, "Crisp display, good color accuracy."),
            (5, 6, 4, 5, "Amazing sound quality and noise cancellation.")
        ]
    },
    "university": {
        "departments": [
            (1, "Computer Science", "Turing Hall"),
            (2, "Mathematics", "Euclid Building"),
            (3, "Physics", "Newton Complex"),
            (4, "Literature", "Shakespeare Tower")
        ],
        "instructors": [
            (1, "Dr. Alan Turing", 1, 110000),
            (2, "Dr. Ada Lovelace", 1, 125000),
            (3, "Dr. Claude Shannon", 1, 108000),
            (4, "Dr. Carl Gauss", 2, 105000),
            (5, "Dr. Leonhard Euler", 2, 112000),
            (6, "Dr. Emmy Noether", 2, 102000),
            (7, "Dr. Richard Feynman", 3, 115000),
            (8, "Dr. Marie Curie", 3, 130000),
            (9, "Dr. Albert Einstein", 3, 128000),
            (10, "Dr. Virginia Woolf", 4, 90000),
            (11, "Dr. William Shakespeare", 4, 95000),
            (12, "Dr. Jane Austen", 4, 88000)
        ],
        "courses": [
            (101, "Intro to Computer Science", 1, 4),
            (102, "Data Structures and Algorithms", 1, 4),
            (201, "Linear Algebra", 2, 3),
            (301, "Quantum Mechanics", 3, 4),
            (401, "Modernist Literature", 4, 3)
        ],
        "students": [
            (1, "Alexander Pope", 1, 115),
            (2, "Beatrice Wood", 1, 92),
            (3, "Christopher Robin", 2, 60),
            (4, "Dana Scully", 3, 124),
            (5, "Eric Foreman", 4, 78)
        ],
        "enrollments": [
            (1, 1, 101, "A"),
            (2, 1, 102, "A"),
            (3, 2, 101, "B+"),
            (4, 3, 201, "A-"),
            (5, 4, 301, "A"),
            (6, 5, 401, "B")
        ]
    },
    "banking": {
        "customers": [
            (1, "Johnathan Doe", 760, "Chicago"),
            (2, "Sarah Connor", 810, "New York"),
            (3, "Bruce Wayne", 850, "Gotham"),
            (4, "Peter Parker", 680, "Queens"),
            (5, "Clark Kent", 790, "Metropolis")
        ],
        "branches": [
            (1, "Downtown Chicago Branch", "Chicago", 50000000),
            (2, "Midtown Manhattan Branch", "New York", 120000000),
            (3, "Gotham Central Branch", "Gotham", 95000000)
        ],
        "accounts": [
            (101, 1, 1, 14500.50, "Checking"),
            (102, 1, 1, 62000.00, "Savings"),
            (103, 2, 2, 28500.00, "Checking"),
            (104, 3, 3, 1500000.00, "Investment"),
            (105, 4, 2, 3200.75, "Checking"),
            (106, 5, 1, 18900.00, "Savings")
        ],
        "transactions": [
            (1, 101, 500.00, "2023-10-01", "Deposit"),
            (2, 101, 120.50, "2023-10-03", "Withdrawal"),
            (3, 103, 2500.00, "2023-10-05", "Deposit"),
            (4, 104, 50000.00, "2023-10-10", "Transfer"),
            (5, 105, 75.00, "2023-10-12", "Withdrawal")
        ],
        "loans": [
            (1, 1, 1, 25000.00),
            (2, 4, 2, 15000.00),
            (3, 5, 1, 35000.00)
        ]
    },
    "healthcare": {
        "departments": [
            (1, "Cardiology", 3),
            (2, "Neurology", 4),
            (3, "Pediatrics", 2),
            (4, "Orthopedics", 1)
        ],
        "doctors": [
            (1, "Dr. Gregory House", 2, "Diagnostics / Neurology"),
            (2, "Dr. Meredith Grey", 1, "General & Cardiac Surgery"),
            (3, "Dr. Stephen Strange", 2, "Neuro-surgery"),
            (4, "Dr. Leonard McCoy", 3, "Pediatrics")
        ],
        "patients": [
            (1, "Eleanor Vance", 34, "Female", "2023-10-01"),
            (2, "Arthur Dent", 42, "Male", "2023-10-03"),
            (3, "Ford Prefect", 29, "Male", "2023-10-07"),
            (4, "Trillian Astra", 28, "Female", "2023-10-10"),
            (5, "Marvin Android", 65, "Male", "2023-10-12")
        ],
        "appointments": [
            (101, 1, 1, "2023-10-05", "Completed"),
            (102, 2, 2, "2023-10-08", "Completed"),
            (103, 3, 3, "2023-10-12", "Scheduled"),
            (104, 4, 4, "2023-10-15", "Scheduled")
        ],
        "prescriptions": [
            (1, 1, 1, "Lisinopril", "10mg daily"),
            (2, 2, 2, "Atorvastatin", "20mg daily"),
            (3, 3, 3, "Metformin", "500mg twice daily"),
            (4, 5, 1, "Aspirin", "81mg daily")
        ]
    },
    "airlines": {
        "airlines": [
            (1, "Delta Air Lines", "DL", "USA", 900),
            (2, "Lufthansa", "LH", "Germany", 280),
            (3, "Emirates", "EK", "UAE", 260),
            (4, "IndiGo", "6E", "India", 350),
            (5, "Pacific Wings", "PW", "Canada", 45)
        ],
        "airports": [
            (1, "John F Kennedy Intl", "JFK", "New York", "USA", 13),
            (2, "Frankfurt Airport", "FRA", "Frankfurt", "Germany", 364),
            (3, "Dubai Intl", "DXB", "Dubai", "UAE", 62),
            (4, "Heathrow Airport", "LHR", "London", "UK", 83),
            (5, "Denver Intl", "DEN", "Denver", "USA", 5434)
        ],
        "flights": [
            (1, "DL101", 1, 1, 4, "2024-03-10", 3451, 820.50, 0),
            (2, "LH400", 2, 2, 1, "2024-03-12", 3855, 950.00, 0),
            (3, "EK202", 3, 3, 1, "2024-03-15", 6849, 1450.00, 0),
            (4, "DL205", 1, 5, 1, "2024-04-01", 1626, 310.00, 1),
            (5, "LH902", 2, 2, 4, "2024-04-05", 406, 210.00, 0),
            (6, "EK001", 3, 3, 4, "2023-11-20", 3414, 1100.00, 0)
        ],
        "passengers": [
            (1, "Olivia Carter", "USA", "Gold", 75000),
            (2, "Lukas Weber", "Germany", "Silver", 28000),
            (3, "Aarav Patel", "India", "Platinum", 142000),
            (4, "Sophia Chen", "USA", "Bronze", 4500),
            (5, "Noah Reid", "UK", "Gold", 61000)
        ],
        "bookings": [
            (1, 1, 1, "Business", 32.0, "2024-02-01", 1850.00),
            (2, 2, 2, "Economy", 20.0, "2024-02-15", 950.00),
            (3, 3, 3, "First", 40.0, "2024-02-20", 4200.00),
            (4, 1, 3, "Business", 30.0, "2024-02-25", 1900.00),
            (5, 5, 4, "Economy", 15.0, "2024-03-01", 210.00),
            (6, 6, 1, "Economy", 23.0, "2023-10-12", 1100.00)
        ]
    },
    "cinema": {
        "directors": [
            (1, "Christopher Nolan", "UK", 1970),
            (2, "Denis Villeneuve", "Canada", 1967),
            (3, "Greta Gerwig", "USA", 1983),
            (4, "Hayao Miyazaki", "Japan", 1941),
            (5, "Sofia Coppola", "USA", 1971)
        ],
        "movies": [
            (1, "Inception", 1, "Sci-Fi", 2010, 148, 836.8, 8.8, 1),
            (2, "Dune Part Two", 2, "Sci-Fi", 2024, 166, 714.4, 8.5, 0),
            (3, "Oppenheimer", 1, "Drama", 2023, 180, 976.0, 8.4, 1),
            (4, "Barbie", 3, "Comedy", 2023, 114, 1445.6, 6.9, 1),
            (5, "Spirited Away", 4, "Animation", 2001, 125, 395.8, 8.6, 1),
            (6, "Arrival", 2, "Sci-Fi", 2016, 116, 203.4, 7.9, 1)
        ],
        "actors": [
            (1, "Leonardo DiCaprio", "USA", 1974),
            (2, "Timothee Chalamet", "USA", 1995),
            (3, "Cillian Murphy", "Ireland", 1976),
            (4, "Margot Robbie", "Australia", 1990),
            (5, "Amy Adams", "USA", 1974),
            (6, "Keanu Reeves", "Canada", 1964)
        ],
        "castings": [
            (1, 1, 1, "Dom Cobb", 20000000.0),
            (2, 1, 3, "Robert Fischer", 3000000.0),
            (3, 2, 2, "Paul Atreides", 8000000.0),
            (4, 3, 3, "J. Robert Oppenheimer", 10000000.0),
            (5, 4, 4, "Barbie", 12500000.0),
            (6, 6, 5, "Louise Banks", 7000000.0)
        ],
        "screenings": [
            (1, 1, "New York", "2023-07-15", 450),
            (2, 2, "London", "2024-03-10", 820),
            (3, 3, "New York", "2023-07-21", 980),
            (4, 3, "Chicago", "2023-08-05", 640),
            (5, 4, "Los Angeles", "2023-07-22", 1120)
        ]
    },
    "motorsport": {
        "teams": [
            (1, "Red Bull Racing", "UK", 135.0, 6),
            (2, "Scuderia Ferrari", "Italy", 135.0, 16),
            (3, "Mercedes AMG", "Germany", 135.0, 8),
            (4, "McLaren", "UK", 135.0, 8),
            (5, "Williams", "UK", 120.0, 9)
        ],
        "drivers": [
            (1, "Max Verstappen", 1, "Netherlands", 1, 55000000.0),
            (2, "Charles Leclerc", 2, "Monaco", 16, 34000000.0),
            (3, "Lewis Hamilton", 3, "UK", 44, 45000000.0),
            (4, "Lando Norris", 4, "UK", 4, 25000000.0),
            (5, "Carlos Sainz", 2, "Spain", 55, 18000000.0),
            (6, "Alex Albon", 5, "Thailand", 23, 8000000.0)
        ],
        "circuits": [
            (1, "Monza", "Italy", 5.793),
            (2, "Silverstone", "UK", 5.891),
            (3, "Suzuka", "Japan", 5.807),
            (4, "Monaco", "Monaco", 3.337)
        ],
        "races": [
            (1, "Italian Grand Prix", 1, "2024-09-01", 53),
            (2, "British Grand Prix", 2, "2024-07-07", 52),
            (3, "Japanese Grand Prix", 3, "2024-04-07", 53),
            (4, "Monaco Grand Prix", 4, "2024-05-26", 78)
        ],
        "race_results": [
            (1, 1, 2, 1, 25.0, 81.432, None),
            (2, 1, 4, 3, 16.0, 81.095, None),
            (3, 1, 1, 6, 8.0, 82.110, None),
            (4, 2, 3, 1, 25.0, 87.215, None),
            (5, 2, 1, 2, 18.0, 87.501, None),
            (6, 2, 2, 14, 0.0, None, "Engine Failure"),
            (7, 3, 1, 1, 26.0, 93.706, None),
            (8, 3, 5, 3, 15.0, 94.120, None),
            (9, 4, 2, 1, 25.0, 74.165, None),
            (10, 4, 3, 7, 6.0, 72.165, None),
            (11, 4, 4, 4, 12.0, 73.800, None)
        ]
    },
    "enterprise_saas": {
        "organizations": [
            (1, "Acme Cloud", "Technology", "USA", 450),
            (2, "Nordic Health", "Healthcare", "Sweden", 1200),
            (3, "Apex FinTech", "Finance", "UK", 220),
            (4, "Orion Logistics", "Supply Chain", "Germany", 800),
            (5, "Echo Media", "Media", "USA", 90)
        ],
        "users": [
            (1, "Alice Morgan", 1, None, "VP Engineering", 1, "2021-01-15"),
            (2, "Bob Lin", 1, 1, "Staff Engineer", 1, "2021-06-01"),
            (3, "Clara Diaz", 1, 1, "Product Manager", 1, "2022-03-10"),
            (4, "David Patel", 2, None, "CTO", 1, "2020-11-05"),
            (5, "Eva Novak", 2, 4, "Security Lead", 0, "2021-09-20"),
            (6, "Frank Meyer", 3, None, "Operations Lead", 1, "2023-02-14")
        ],
        "plans": [
            (1, "Starter", 49.00, 10, 48),
            (2, "Growth", 199.00, 50, 12),
            (3, "Enterprise", 999.00, 500, 2)
        ],
        "subscriptions": [
            (1, 1, 3, "2023-01-01", "Active", 310),
            (2, 2, 3, "2022-06-15", "Active", 480),
            (3, 3, 2, "2023-09-01", "Active", 42),
            (4, 4, 2, "2022-11-01", "Cancelled", 0),
            (5, 5, 1, "2024-01-10", "Trial", 6)
        ],
        "support_tickets": [
            (1, 1, 2, "High", 3.5, "2024-04-01", 1),
            (2, 1, 2, "Critical", 1.2, "2024-04-10", 1),
            (3, 2, 4, "High", 6.0, "2024-04-12", 1),
            (4, 3, 6, "Medium", None, "2024-04-18", 0),
            (5, 2, 5, "Low", None, "2024-04-20", 0)
        ]
    }
}


def open_readonly_sqlite_connection(db_path: str) -> sqlite3.Connection:
    """Opens a persistent SQLite file strictly using `file:<uri>?mode=ro` physical read-only mode."""
    abs_uri = Path(os.path.abspath(db_path)).as_uri()
    return sqlite3.connect(f"{abs_uri}?mode=ro", uri=True, check_same_thread=False)


def get_populated_database(
    db_name: str,
    schema_dict: Optional[Dict[str, Any]] = None,
    read_only: bool = False,
    custom_dir: Optional[str] = None,
) -> sqlite3.Connection:
    """
    Returns an SQLite connection for the selected database.
    - If the database is a custom/persisted DB and `read_only=True`, opens with `file:...?mode=ro`.
    - If the database is a built-in schema, creates an in-memory SQLite connection loaded with rich seed data.
    """
    from data_generator import SCHEMAS
    db_clean = db_name.strip().lower()
    custom_registry = load_custom_schemas(custom_dir=custom_dir)

    if db_clean in custom_registry and not (is_public_mode() and db_clean in SCHEMAS):
        db_path = custom_registry[db_clean].get("path")
        if db_path and os.path.exists(db_path):
            if read_only:
                conn = open_readonly_sqlite_connection(db_path)
            else:
                conn = sqlite3.connect(db_path, check_same_thread=False)
            harden_public_sqlite_connection(conn, block_writes=read_only)
            return conn

    conn = sqlite3.connect(":memory:", check_same_thread=False)
    cursor = conn.cursor()

    if schema_dict is None:
        schema_dict = SCHEMAS.get(db_clean, {})

    tables = schema_dict.get("tables", {})
    db_seeds = SEED_DATA.get(db_clean, {})

    for t_name, t_info in tables.items():
        cols = t_info.get("columns", [])
        col_defs = []
        for c_name, c_type in cols:
            c_type_upper = c_type.upper()
            if "INT" in c_type_upper:
                sql_t = "INTEGER"
            elif "DECIMAL" in c_type_upper or "FLOAT" in c_type_upper:
                sql_t = "REAL"
            elif "BOOL" in c_type_upper:
                sql_t = "INTEGER"
            else:
                sql_t = "TEXT"
            col_defs.append(f"{quote_ident(c_name)} {sql_t}")

        create_sql = f"CREATE TABLE IF NOT EXISTS {quote_ident(t_name)} ({', '.join(col_defs)});"
        cursor.execute(create_sql)

        if t_name in db_seeds:
            rows = db_seeds[t_name]
            placeholders = ", ".join(["?"] * len(cols))
            insert_sql = f"INSERT INTO {quote_ident(t_name)} VALUES ({placeholders})"
            cursor.executemany(insert_sql, rows)

    conn.commit()
    harden_public_sqlite_connection(conn, block_writes=read_only or (is_public_mode() and db_clean in SCHEMAS))
    return conn


def execute_query(
    conn: sqlite3.Connection,
    sql: str,
    read_only: bool = False
) -> Tuple[bool, List[str], List[Tuple], Optional[str]]:
    """
    Executes a SQL query on the connection and returns:
    (success, column_names, rows, error_message)
    When read_only=True, blocks mutating statements (DROP/DELETE/UPDATE/INSERT/ALTER/CREATE).
    """
    cursor = conn.cursor()
    try:
        sql_clean = sql.strip().rstrip(";").strip()
        if not sql_clean:
            return False, [], [], "Empty SQL query."

        effective_sql = strip_leading_sql_comments(sql_clean)
        upper_sql = effective_sql.upper()
        if upper_sql in ("BEGIN", "COMMIT", "ROLLBACK"):
            return True, ["Status"], [(f"Transaction {upper_sql} executed successfully",)], None

        if read_only and not upper_sql.startswith(_READ_ONLY_PREFIXES):
            return False, [], [], "Read-only mode blocked a mutating SQL statement."

        with sqlite_query_timeout(conn):
            cursor.execute(sql_clean)
            if upper_sql.startswith(_READ_ONLY_PREFIXES):
                rows = cursor.fetchall()
                col_names = [desc[0] for desc in cursor.description] if cursor.description else []
                return True, col_names, rows, None
            else:
                conn.commit()
                return True, ["Affected Rows"], [(cursor.rowcount,)], None
    except sqlite3.OperationalError as e:
        if "interrupted" in str(e).lower():
            return False, [], [], f"Query timed out after {get_query_timeout_sec():.1f}s limit."
        return False, [], [], str(e)
    except Exception as e:
        return False, [], [], str(e)


def execute_interactive_query_capped(
    conn: sqlite3.Connection,
    sql: str,
    row_cap: int = 200,
) -> Tuple[bool, List[str], List[Tuple], Optional[str], bool, int]:
    """
    Executes a read-only interactive query with a safety cap (default 200 rows) applied ONLY
    at UI/API boundaries (never in eval harnesses).
    Returns (success, col_names, capped_rows, error, truncated, total_row_count).
    """
    ok, cols, rows, err = execute_query(conn, sql, read_only=True)
    if not ok:
        return False, [], [], err, False, 0
    total_cnt = len(rows)
    truncated = total_cnt > row_cap
    return True, cols, rows[:row_cap], None, truncated, total_cnt


_DB_VALUE_SKIP_WORDS = {
    "id", "name", "status", "type", "date", "amount", "city", "country", "email",
    "title", "order", "orders", "user", "users", "product", "products", "active",
    "open", "closed", "high", "low", "all", "null", "true", "false", "unknown",
}


def extract_schema_value_index(
    schema_dict: Dict[str, Any],
    db_name: Optional[str] = None,
    conn: Optional[sqlite3.Connection] = None,
) -> List[Tuple[str, str, str]]:
    """
    Collects distinct text/entity cell values `(table, column, value)` from seeded
    or custom SQLite tables so query literals can be bound cleanly offline.
    """
    tables = schema_dict.get("tables", {})
    if not tables:
        return []

    target_db = (db_name or schema_dict.get("db_name") or "").strip().lower()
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
                        f"SELECT DISTINCT {quote_ident(c_name)} FROM {quote_ident(t_name)} "
                        f"WHERE {quote_ident(c_name)} IS NOT NULL LIMIT 200"
                    )
                    for (val,) in cur.fetchall():
                        if isinstance(val, str):
                            t_rows.append((c_name, val))
                except Exception:
                    continue
            if t_rows:
                rows_by_table[t_name] = t_rows
    else:
        custom_path = schema_dict.get("_db_path")
        if not custom_path:
            custom_registry = load_custom_schemas()
            custom_path = custom_registry.get(target_db, {}).get("path") if target_db in custom_registry else None
        if custom_path and os.path.exists(custom_path):
            c_conn = open_readonly_sqlite_connection(custom_path)
            try:
                return extract_schema_value_index(schema_dict, db_name=target_db, conn=c_conn)
            finally:
                c_conn.close()

        # Infer built-in db from explicit db_name or matching seed schema
        seed_map = SEED_DATA.get(target_db)
        if seed_map is None:
            from data_generator import SCHEMAS
            for cand_db, cand_schema in SCHEMAS.items():
                if set(cand_schema.get("tables", {}).keys()) == set(tables.keys()):
                    seed_map = SEED_DATA.get(cand_db)
                    break

        if seed_map:
            for t_name, t_info in tables.items():
                cols = t_info.get("columns", [])
                seed_rows = seed_map.get(t_name, [])
                t_rows = []
                for row in seed_rows:
                    for col_idx, (c_name, c_type) in enumerate(cols):
                        if col_idx >= len(row):
                            continue
                        val = row[col_idx]
                        c_up = str(c_type).upper()
                        if isinstance(val, str) and not any(k in c_up for k in ("BOOL", "DATE", "TIME")):
                            t_rows.append((c_name, val))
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
            if re.fullmatch(r"[\d.,\-:/]+", v_clean) or v_low in _DB_VALUE_SKIP_WORDS:
                continue
            if (t_name, c_name, v_clean) not in seen:
                seen.add((t_name, c_name, v_clean))
                index.append((t_name, c_name, v_clean))
    return index


def find_matching_db_values(
    question: str,
    schema_dict: Dict[str, Any],
    db_name: Optional[str] = None,
    conn: Optional[sqlite3.Connection] = None,
) -> List[Dict[str, Any]]:
    """
    Scans active database text values against `question` (longest non-overlapping spans first)
    so entities like `'MacBook Pro 16'`, `'Leonardo DiCaprio'`, `'Engineering'`, or `'USA'`
    bind cleanly to their exact column and DB casing.
    """
    value_index = extract_schema_value_index(schema_dict, db_name=db_name, conn=conn)
    if not value_index:
        return []

    tables_low = {t.lower() for t in schema_dict.get("tables", {})}
    col_lows = {
        c[0].lower()
        for t_info in schema_dict.get("tables", {}).values()
        for c in t_info.get("columns", [])
    }

    # Prefer longest exact entity strings first (e.g. 'MacBook Pro 16' before 'Pro', 'New York' before 'York')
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
