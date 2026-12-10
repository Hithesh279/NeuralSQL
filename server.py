"""
server.py: Production-Grade FastAPI Backend for the 100% Local Dual-Brain Text-to-SQL Engine.
Features:
- 100% Local offline inference (Brain #1 PyTorch AST + Brain #2 quantized Qwen-2.5-Coder-1.5B GGUF via Ollama; zero cloud APIs).
- Serves responsive Single-Page Application (SPA) on `GET /`.
- Thread-safe inference, physical `?mode=ro` read-only execution, 200-row UI cap, 1-click SQL refinement, and health checks.
"""

import io
import ipaddress
import os
import re
import time
import uuid
import tempfile
import threading
import warnings
from collections import deque
from typing import List, Dict, Any, Optional
from contextlib import asynccontextmanager

warnings.filterwarnings("ignore", category=UserWarning, module="torch")

import uvicorn
import pandas as pd
from fastapi import FastAPI, HTTPException, File, UploadFile, Form, Response, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from data_generator import SCHEMAS
from database import (
    CUSTOM_DBS_DIR, BUILTIN_DISPLAY_NAMES, PUBLIC_MAX_CSV_FILE_BYTES,
    PUBLIC_MAX_CSV_TOTAL_BYTES, PUBLIC_MAX_SQLITE_BYTES,
    strip_leading_sql_comments, is_public_mode, validate_session_id,
    get_session_dir, cleanup_expired_sessions,
    get_populated_database, execute_query, execute_interactive_query_capped, quote_ident, validate_db_id,
    introspect_sqlite_db, load_custom_schemas, save_custom_schemas,
    register_custom_sqlite_file, create_custom_database_from_sql,
    create_custom_database_from_csvs, delete_custom_database, get_all_schemas,
    init_builtin_database_file, customize_database_with_sql,
    add_csv_to_database, reset_builtin_database, get_database_ddl,
    save_custom_column_notes,
)
from preprocessor import TokenizerVocab
from inference import BeamSearchDecoder, detect_best_database, execute_dry_run, is_skip_torch, is_brain1_only
from qwen_helper import get_llm_helper_status, _check_and_register_ollama, refine_sql_with_feedback

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
CHECKPOINT_PATH = os.path.join(BASE_DIR, "checkpoints", "best_model.pt")
VOCAB_PATH = os.path.join(BASE_DIR, "checkpoints", "vocab.json")
MAX_SQLITE_UPLOAD_BYTES = 50 * 1024 * 1024
SQLITE_MAGIC_HEADER = b"SQLite format 3\x00"

_RATE_LIMIT_LOCK = threading.Lock()
_RATE_LIMIT_BUCKETS: Dict[str, deque] = {}
_RATE_LIMIT_MAX_KEYS = 5000

ENGINE: Dict[str, Any] = {
    "model": None,
    "vocab": None,
    "decoder": None,
    "weights_loaded": False,
    "started_at": None,
}


def load_model_and_vocab():
    """Initializes and loads the model weights (unless SKIP_TORCH=1) and vocabulary."""
    vocab = TokenizerVocab()
    if os.path.exists(VOCAB_PATH):
        vocab.load(VOCAB_PATH)
    else:
        corpus = [
            "select id name salary age dept_id budget title from employees departments where > < = order by asc desc",
            "insert into users values delete update set create table"
        ]
        vocab.build_vocab(corpus)

    if is_skip_torch():
        print("[Server] SKIP_TORCH=1 active: initializing Brain #1 Lite decoder without PyTorch.")
        decoder = BeamSearchDecoder(None, vocab, beam_size=5)
        return None, vocab, decoder, False

    from model import load_model_from_checkpoint
    model, loaded, info = load_model_from_checkpoint(
        vocab=vocab,
        checkpoint_path=CHECKPOINT_PATH,
        default_d_model=256,
        default_dim_feedforward=1024,
        map_location="cpu"
    )
    if loaded:
        print(f"[Server] {info}")
    elif info:
        print(f"[Server] Model initialized with random weights ({info})")

    model.eval()
    decoder = BeamSearchDecoder(model, vocab, beam_size=5)
    return model, vocab, decoder, loaded


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[Server] Initializing Neural AST Engine...")
    model, vocab, decoder, loaded = load_model_and_vocab()
    ENGINE["model"] = model
    ENGINE["vocab"] = vocab
    ENGINE["decoder"] = decoder
    ENGINE["weights_loaded"] = loaded
    ENGINE["started_at"] = time.time()
    if not is_brain1_only() and get_llm_helper_status().get("gguf_on_disk"):
        threading.Thread(target=_check_and_register_ollama, daemon=True).start()

    stop_cleanup = threading.Event()
    if is_public_mode():
        def _cleanup_loop():
            while not stop_cleanup.wait(300.0):
                try:
                    cleanup_expired_sessions(force=True)
                except Exception:
                    pass
        threading.Thread(target=_cleanup_loop, daemon=True).start()

    print("[Server] Neural AST Engine ready for inference.")
    yield
    stop_cleanup.set()
    ENGINE.clear()


app = FastAPI(
    title="From-Scratch Text-to-SQL Web Engine",
    description="Local Dual-Brain & Public Sandbox Text-to-SQL Engine with AST Grammar Decoder and SQLite Sandbox",
    version="2.0.0",
    lifespan=lifespan
)

cors_origins = os.environ.get("CORS_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in cors_origins if o.strip()],
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"]
)


_UPLOAD_CHUNK_BYTES = 65536
_PROXY_NETS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("100.64.0.0/10"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("0.0.0.0/8"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
    ipaddress.ip_network("::/128"),
)


def _is_proxy_ip(raw_ip: str) -> bool:
    try:
        addr = ipaddress.ip_address(raw_ip)
        return any(addr in net for net in _PROXY_NETS)
    except ValueError:
        return True


def _get_client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "").strip()
    if fwd:
        hops = [part.strip() for part in fwd.split(",") if part.strip()]
        for hop in reversed(hops):
            if not _is_proxy_ip(hop):
                return hop
    return request.client.host if request.client else "unknown"


def _enforce_rate_limit(request: Request) -> None:
    """Per-IP sliding-window rate limiter active when PUBLIC_MODE=1."""
    if not is_public_mode():
        return
    try:
        limit = int(os.environ.get("RATE_LIMIT_PER_MIN", "30"))
    except Exception:
        limit = 30
    if limit <= 0:
        return

    ip = _get_client_ip(request)
    now = time.monotonic()
    cutoff = now - 60.0
    with _RATE_LIMIT_LOCK:
        if len(_RATE_LIMIT_BUCKETS) > _RATE_LIMIT_MAX_KEYS:
            stale_ips = [k for k, dq in _RATE_LIMIT_BUCKETS.items() if not dq or dq[-1] < cutoff]
            for k in stale_ips:
                _RATE_LIMIT_BUCKETS.pop(k, None)
        bucket = _RATE_LIMIT_BUCKETS.setdefault(ip, deque())
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= limit:
            retry_after = max(1, int(60.0 - (now - bucket[0])) + 1)
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded ({limit} requests/min). Please wait and retry.",
                headers={"Retry-After": str(retry_after)},
            )
        bucket.append(now)


def _session_custom_dir(request: Request, create: bool = False) -> Optional[str]:
    """Returns isolated session folder when PUBLIC_MODE=1, else None (global local folder)."""
    if not is_public_mode():
        return None
    sid = getattr(request.state, "session_id", None)
    if not sid:
        sid = str(uuid.uuid4())
        request.state.session_id = sid
    return get_session_dir(sid, create=create)


@app.middleware("http")
async def public_session_middleware(request: Request, call_next):
    """Issues an invisible HttpOnly UUID4 `session_id` cookie in PUBLIC_MODE=1 and runs cleanup."""
    if not is_public_mode():
        request.state.session_id = None
        request.state.session_dir = None
        return await call_next(request)

    raw_sid = request.cookies.get("session_id")
    needs_cookie = False
    try:
        sid = validate_session_id(raw_sid)
    except ValueError:
        sid = str(uuid.uuid4())
        needs_cookie = True

    request.state.session_id = sid
    request.state.session_dir = get_session_dir(sid, create=False)
    try:
        cleanup_expired_sessions(active_session_id=sid, force=False)
    except Exception:
        pass

    response = await call_next(request)
    if needs_cookie:
        is_https = (
            request.headers.get("x-forwarded-proto", "").strip().lower() == "https"
            or request.url.scheme == "https"
        )
        response.set_cookie(
            key="session_id",
            value=sid,
            httponly=True,
            samesite="lax",
            path="/",
            secure=is_https,
            max_age=86400,
        )
    return response

os.makedirs(STATIC_DIR, exist_ok=True)


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return Response(status_code=204)


# ==============================================================================
# PYDANTIC SCHEMAS
# ==============================================================================

class QueryRequest(BaseModel):
    db: str = Field(default="hr", description="Database schema name or 'auto'")
    query: str = Field(..., min_length=1, max_length=2000, description="Natural language question")
    beam_size: int = Field(default=5, ge=1, le=10, description="Beam search width")
    use_eg: bool = Field(default=True, description="Enable Execution-Guided verification")


class CustomSqlRequest(BaseModel):
    db: str = Field(default="hr", description="Database schema name")
    sql: str = Field(..., min_length=1, description="Raw SQL command to execute")


class CreateSqlDbRequest(BaseModel):
    db_id: str = Field(..., description="Unique alphanumeric identifier for the database")
    display_name: Optional[str] = Field(default=None, description="Human-friendly display name")
    sql_script: str = Field(..., min_length=1, description="SQL DDL/DML script to execute")
    column_notes: Optional[List[str]] = Field(default=None, description="Optional 1-line column glossary notes")


class CustomizeDbSqlRequest(BaseModel):
    sql: str = Field(..., min_length=1, description="SQL DDL/DML script to execute on the database")


class ColumnNotesRequest(BaseModel):
    column_notes: List[str] = Field(default_factory=list, description="List of 1-line table/column notes")


class RefineSqlRequest(BaseModel):
    db: str = Field(default="hr", description="Database schema name")
    question: str = Field(..., min_length=1, max_length=2000)
    previous_sql: str = Field(..., min_length=1, max_length=4000)
    correction: str = Field(..., min_length=1, max_length=1000)


SAMPLE_QUESTIONS = {
    "hr": [
        "Find employees with salary > 50000 and salary < 80000",
        "Find employees whose salary is greater than the average salary",
        "Find the minimum, maximum, and average salary of employees",
        "Find employees whose department is not Engineering",
        "Find employees with salary > 60000 and age > 30",
        "Find employee name and their department dept_name",
        "Find all employees",
        "Average salary of employees"
    ],
    "ecommerce": [
        "Find products with price between 20 and 100",
        "Find products with price higher than the average product price",
        "Find customers whose name starts with Alice",
        "Find product_name and price of products with price > 100",
        "Find products with stock_qty < 50",
        "Find all products",
        "Count of products"
    ],
    "university": [
        "Find students with tot_credits < 30 or tot_credits > 100",
        "Top two highest-paid instructors in each department",
        "Total enrollments in each department",
        "Students enrolled in more than one course",
        "Find students with tot_credits > 100",
        "Find student name and course title"
    ],
    "banking": [
        "Find accounts with balance > 50000 and balance < 150000",
        "Find accounts with balance > 50000",
        "Find all customers",
        "Count of accounts",
        "Find customers with credit_score > 750"
    ],
    "healthcare": [
        "Find all patients with age > 30 and age < 65",
        "Find all patients with age > 30",
        "Find all doctors",
        "Count of appointments",
        "Find patients with age < 30"
    ],
    "airlines": [
        "Find all flights with ticket_price > 500",
        "Show each airline_name and total flights",
        "Find all active non-cancelled flights",
        "Find passengers who have never made a booking"
    ],
    "cinema": [
        "Find all movies released in 2023",
        "Find movies with rating > 8.0 ordered by box_office descending",
        "Show each director and average rating of their movies",
        "Find actors who have never been cast in any movie"
    ],
    "motorsport": [
        "Find drivers ordered by salary descending",
        "Show each team_name and total points",
        "Find race results where dnf_reason is not null"
    ],
    "enterprise_saas": [
        "Find each user and their manager name",
        "Find all active users",
        "Find organizations with unresolved support tickets"
    ]
}


# ==============================================================================
# API ENDPOINTS
# ==============================================================================

@app.get("/", response_class=HTMLResponse)
async def serve_index():
    """Serves the Single-Page Application."""
    index_file = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_file):
        with open(index_file, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse("<h2>index.html not found in /static directory</h2>", status_code=404)


@app.get("/api/health")
async def health_check(request: Request):
    """Returns engine health, mode, model status, and registered database count."""
    custom_dir = _session_custom_dir(request, create=False)
    all_schemas = get_all_schemas(custom_dir=custom_dir)
    started_at = ENGINE.get("started_at")
    lite_mode = is_brain1_only() or is_skip_torch()
    llm_status = (
        {"model": "Brain #1 Lite (Ollama disabled)", "ollama_tag": None, "gguf_on_disk": False, "size_mb": 0.0, "ready": False, "error": None}
        if is_brain1_only()
        else get_llm_helper_status(probe=True)
    )
    return JSONResponse({
        "status": "ok",
        "mode": "brain1_lite" if lite_mode else "dual_brain",
        "public_mode": is_public_mode(),
        "skip_torch": is_skip_torch(),
        "brain1_only": is_brain1_only(),
        "engine_ready": ENGINE.get("decoder") is not None,
        "weights_loaded": bool(ENGINE.get("weights_loaded", False)),
        "vocab_size": ENGINE["vocab"].vocab_size if ENGINE.get("vocab") else 0,
        "databases_count": len(all_schemas),
        "llm_helper": llm_status,
        "uptime_sec": round(time.time() - started_at, 2) if started_at else 0.0,
    })


@app.get("/api/schemas")
async def get_schemas(request: Request):
    """Returns metadata for all available databases (both built-in and session custom)."""
    custom_dir = _session_custom_dir(request, create=False)
    all_schemas = get_all_schemas(custom_dir=custom_dir)
    custom_registry = load_custom_schemas(custom_dir=custom_dir)
    result = {}

    for db_name, s_data in all_schemas.items():
        tables_meta = {}
        for t_name, t_info in s_data.get("tables", {}).items():
            tables_meta[t_name] = [
                {"name": c_name, "type": c_type}
                for c_name, c_type in t_info.get("columns", [])
            ]

        is_custom = custom_registry.get(db_name, {}).get("is_custom", False)
        is_customized_builtin = custom_registry.get(db_name, {}).get("is_customized_builtin", False)

        if is_custom:
            disp_name = f"⭐ {custom_registry[db_name].get('display_name', db_name)}"
            first_t = list(tables_meta.keys())[0] if tables_meta else "records"
            first_cols = tables_meta.get(first_t, [])
            custom_samples = [
                f"Find all {first_t}",
                f"Count of {first_t}"
            ]
            if len(first_cols) > 1:
                custom_samples.append(f"Find {first_cols[1]['name']} of {first_t}")
            samples = custom_samples
        else:
            base_disp = BUILTIN_DISPLAY_NAMES.get(db_name, db_name.upper())
            disp_name = f"{base_disp} (Customized)" if is_customized_builtin else base_disp
            samples = SAMPLE_QUESTIONS.get(db_name, [])

        result[db_name] = {
            "name": db_name,
            "display_name": disp_name,
            "is_custom": is_custom,
            "is_customized_builtin": is_customized_builtin,
            "tables": tables_meta,
            "column_notes": custom_registry.get(db_name, {}).get("column_notes", []),
            "sample_questions": samples
        }
    return JSONResponse(result)


@app.get("/api/sample-data/{db_name}")
async def get_sample_data(db_name: str, request: Request):
    """Returns top seed records for all tables in the specified database."""
    _enforce_rate_limit(request)
    custom_dir = _session_custom_dir(request, create=False)
    all_schemas = get_all_schemas(custom_dir=custom_dir)
    target_db = "university" if db_name == "auto" else db_name
    if target_db not in all_schemas:
        raise HTTPException(status_code=404, detail=f"Database '{db_name}' not found")

    schema_dict = all_schemas[target_db]
    conn = get_populated_database(target_db, schema_dict, read_only=True, custom_dir=custom_dir)
    try:
        data = {}
        for t_name in schema_dict.get("tables", {}):
            ok, cols, rows, _ = execute_query(conn, f"SELECT * FROM {quote_ident(t_name)} LIMIT 5", read_only=True)
            if ok:
                data[t_name] = {
                    "columns": cols,
                    "rows": [list(r) for r in rows]
                }
        return JSONResponse(data)
    finally:
        conn.close()


@app.post("/api/database/create-sql")
async def create_db_from_sql(req: CreateSqlDbRequest, request: Request):
    """Creates a new custom database from SQL DDL/DML script."""
    _enforce_rate_limit(request)
    custom_dir = _session_custom_dir(request, create=True)
    try:
        res = create_custom_database_from_sql(
            req.db_id, req.sql_script, req.display_name, column_notes=req.column_notes, custom_dir=custom_dir
        )
        return JSONResponse({"success": True, "database": res})
    except HTTPException:
        raise
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to create database: {str(e)}")


def _parse_notes_field(raw_notes: Optional[str]) -> Optional[List[str]]:
    if not raw_notes:
        return None
    raw_s = raw_notes.strip()
    if not raw_s:
        return None
    return [line.strip() for line in raw_s.splitlines() if line.strip()]


async def _read_upload_chunks(
    upload: UploadFile,
    max_file_bytes: Optional[int],
    file_limit_msg: str,
    remaining_total_bytes: Optional[int] = None,
    total_limit_msg: Optional[str] = None,
) -> bytes:
    """Streams an uploaded file in 64 KB chunks and aborts with HTTP 413 on size overflow."""
    chunks: List[bytes] = []
    file_bytes = 0
    while True:
        chunk = await upload.read(_UPLOAD_CHUNK_BYTES)
        if not chunk:
            break
        file_bytes += len(chunk)
        if max_file_bytes is not None and file_bytes > max_file_bytes:
            raise HTTPException(status_code=413, detail=file_limit_msg)
        if remaining_total_bytes is not None and file_bytes > remaining_total_bytes:
            raise HTTPException(status_code=413, detail=total_limit_msg or file_limit_msg)
        chunks.append(chunk)
    return b"".join(chunks)


@app.post("/api/database/upload-sqlite")
async def upload_sqlite_db(
    request: Request,
    file: UploadFile = File(...),
    db_id: str = Form(...),
    display_name: Optional[str] = Form(None),
    column_notes: Optional[str] = Form(None),
):
    """Uploads an existing .sqlite / .db file safely using a temporary file and introspects its schema."""
    _enforce_rate_limit(request)
    public = is_public_mode()
    custom_dir = _session_custom_dir(request, create=True)
    temp_path = None
    try:
        clean_id = validate_db_id(db_id)
        max_bytes = PUBLIC_MAX_SQLITE_BYTES if public else MAX_SQLITE_UPLOAD_BYTES
        limit_msg = (
            "Uploaded SQLite file exceeds 10 MB public sandbox limit."
            if public
            else "Uploaded SQLite file exceeds 50 MB limit."
        )
        content = await _read_upload_chunks(file, max_bytes, limit_msg)
        if not content:
            raise ValueError("Uploaded SQLite file is empty.")
        if not content.startswith(SQLITE_MAGIC_HEADER):
            raise ValueError("Invalid file format: expected a valid SQLite 3 database file.")
        tmp_dir = custom_dir or CUSTOM_DBS_DIR
        os.makedirs(tmp_dir, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=tmp_dir, prefix="upload_", suffix=".db", delete=False) as tmp:
            tmp.write(content)
            temp_path = tmp.name

        res = register_custom_sqlite_file(
            clean_id, temp_path, display_name, column_notes=_parse_notes_field(column_notes), custom_dir=custom_dir
        )
        return JSONResponse({"success": True, "database": res})
    except HTTPException:
        raise
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to upload SQLite database: {str(e)}")
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass


async def _read_uploaded_csvs(files: List[UploadFile], enforce_public_limits: bool = False) -> Dict[str, pd.DataFrame]:
    """Parses uploaded CSV files into sanitized unique `{table_name: DataFrame}` mappings."""
    if not files:
        raise ValueError("Please upload at least one CSV file.")
    csv_dict: Dict[str, pd.DataFrame] = {}
    total_bytes = 0
    for f in files:
        safe_base = os.path.basename(f.filename or "table.csv")
        max_file = PUBLIC_MAX_CSV_FILE_BYTES if enforce_public_limits else None
        rem_total = (PUBLIC_MAX_CSV_TOTAL_BYTES - total_bytes) if enforce_public_limits else None
        raw_bytes = await _read_upload_chunks(
            f,
            max_file,
            f"CSV file '{safe_base}' exceeds 5 MB public sandbox per-file limit.",
            remaining_total_bytes=rem_total,
            total_limit_msg="Total CSV upload size exceeds 10 MB public sandbox limit.",
        )
        total_bytes += len(raw_bytes)
        stem = os.path.splitext(safe_base)[0].lower()
        tbl_name = re.sub(r"[^a-z0-9_]+", "_", stem).strip("_") or "table"
        if tbl_name in csv_dict:
            idx = 2
            while f"{tbl_name}_{idx}" in csv_dict:
                idx += 1
            tbl_name = f"{tbl_name}_{idx}"
        df = pd.read_csv(io.BytesIO(raw_bytes))
        if df.empty and len(df.columns) == 0:
            raise ValueError(f"Uploaded CSV '{safe_base}' has no columns.")
        csv_dict[tbl_name] = df
    return csv_dict


@app.post("/api/database/upload-csv")
async def upload_csv_db(
    request: Request,
    files: List[UploadFile] = File(...),
    db_id: str = Form(...),
    display_name: Optional[str] = Form(None),
    column_notes: Optional[str] = Form(None),
):
    """Creates tables and populates a custom database from one or more uploaded CSV files."""
    _enforce_rate_limit(request)
    public = is_public_mode()
    custom_dir = _session_custom_dir(request, create=True)
    try:
        csv_dict = await _read_uploaded_csvs(files, enforce_public_limits=public)
        res = create_custom_database_from_csvs(
            db_id, csv_dict, display_name, column_notes=_parse_notes_field(column_notes), custom_dir=custom_dir
        )
        return JSONResponse({"success": True, "database": res})
    except HTTPException:
        raise
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to process CSV files: {str(e)}")


@app.delete("/api/database/{db_id}")
async def delete_db(db_id: str, request: Request):
    """Deletes a custom database."""
    try:
        clean_id = validate_db_id(db_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if is_public_mode() and (clean_id in SCHEMAS or clean_id == "auto"):
        raise HTTPException(status_code=403, detail=f"Built-in database '{clean_id}' cannot be deleted in public mode.")
    custom_dir = _session_custom_dir(request, create=False)
    try:
        ok = delete_custom_database(clean_id, custom_dir=custom_dir)
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if not ok:
        raise HTTPException(status_code=404, detail=f"Custom database '{db_id}' not found")
    return JSONResponse({"success": True, "message": f"Database '{db_id}' successfully removed."})


@app.post("/api/database/{db_id}/customize-sql")
async def customize_database_sql(db_id: str, req: CustomizeDbSqlRequest, request: Request):
    """Executes SQL DDL or DML against a database (custom only in PUBLIC_MODE=1) and re-introspects."""
    _enforce_rate_limit(request)
    try:
        clean_id = validate_db_id(db_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if is_public_mode() and (clean_id in SCHEMAS or clean_id == "auto"):
        raise HTTPException(status_code=403, detail=f"Built-in database '{clean_id}' is strictly read-only in public mode.")
    custom_dir = _session_custom_dir(request, create=True)
    try:
        res = customize_database_with_sql(clean_id, req.sql, custom_dir=custom_dir)
        return JSONResponse({"success": True, "database": res})
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to customize database: {str(e)}")


@app.post("/api/database/{db_id}/add-csv")
async def customize_database_csv(db_id: str, request: Request, files: List[UploadFile] = File(...)):
    """Uploads CSV file(s) to add new table(s) or replace tables in a database."""
    _enforce_rate_limit(request)
    try:
        clean_id = validate_db_id(db_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    public = is_public_mode()
    if public and (clean_id in SCHEMAS or clean_id == "auto"):
        raise HTTPException(status_code=403, detail=f"Built-in database '{clean_id}' is strictly read-only in public mode.")
    custom_dir = _session_custom_dir(request, create=True)
    try:
        csv_dict = await _read_uploaded_csvs(files, enforce_public_limits=public)
        res = add_csv_to_database(clean_id, csv_dict, custom_dir=custom_dir)
        return JSONResponse({"success": True, "database": res})
    except HTTPException:
        raise
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to add CSV table: {str(e)}")


@app.post("/api/database/{db_id}/reset")
async def reset_database(db_id: str, request: Request):
    """Resets a customized built-in database back to its factory default schema and seed data."""
    if is_public_mode():
        raise HTTPException(status_code=403, detail="Built-in databases are strictly read-only in public mode.")
    try:
        ok = reset_builtin_database(db_id)
        if not ok:
            return JSONResponse({"success": False, "message": f"Database '{db_id}' was already in its factory default state."})
        return JSONResponse({"success": True, "message": f"Built-in database '{db_id}' has been reset to factory defaults."})
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to reset database: {str(e)}")


@app.get("/api/database/{db_id}/ddl")
async def get_ddl(db_id: str, request: Request):
    """Returns the current full SQL DDL for all tables in the specified database."""
    custom_dir = _session_custom_dir(request, create=False)
    try:
        clean_id = validate_db_id(db_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    all_schemas = get_all_schemas(custom_dir=custom_dir)
    if clean_id not in all_schemas:
        raise HTTPException(status_code=404, detail=f"Database '{db_id}' not found")
    try:
        ddl_text = get_database_ddl(clean_id, custom_dir=custom_dir)
        return JSONResponse({"success": True, "ddl": ddl_text})
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to get DDL: {str(e)}")


@app.post("/api/database/{db_id}/notes")
async def update_db_notes(db_id: str, req: ColumnNotesRequest, request: Request):
    """Saves optional 1-line table/column glossary notes for the selected database."""
    _enforce_rate_limit(request)
    try:
        clean_id = validate_db_id(db_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if is_public_mode() and (clean_id in SCHEMAS or clean_id == "auto"):
        raise HTTPException(status_code=403, detail=f"Built-in database '{clean_id}' cannot be modified in public mode.")
    custom_dir = _session_custom_dir(request, create=True)
    try:
        res = save_custom_column_notes(clean_id, req.column_notes, custom_dir=custom_dir)
        return JSONResponse({"success": True, **res})
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to save column notes: {str(e)}")


@app.post("/api/query")
async def translate_and_query(req: QueryRequest, request: Request):
    """
    Translates a natural language question into exact SQL and executes it
    against the populated SQLite database with cross-schema smart auto-routing.
    """
    _enforce_rate_limit(request)
    custom_dir = _session_custom_dir(request, create=False)
    all_schemas = get_all_schemas(custom_dir=custom_dir)

    detected_db, confidence, scores = detect_best_database(req.query, all_schemas)
    final_db = req.db
    auto_switched = False
    switch_reason = None

    if req.db == "auto" or req.db not in all_schemas:
        final_db = detected_db
        auto_switched = True
        switch_reason = f"Auto-detected '{detected_db}' schema ({int(confidence * 100)}% match)."
    elif detected_db != req.db:
        active_score = scores.get(req.db, 0.0)
        detected_score = scores.get(detected_db, 0.0)
        if detected_score >= active_score + 4.0 or (active_score == 0.0 and detected_score > 0.0):
            final_db = detected_db
            auto_switched = True
            disp_target = BUILTIN_DISPLAY_NAMES.get(detected_db, detected_db.upper())
            switch_reason = f"Question references '{detected_db}' entities; automatically routed to {disp_target}."

    schema_dict = all_schemas[final_db]
    decoder = ENGINE.get("decoder")
    if not decoder:
        m, v, decoder, loaded = load_model_and_vocab()
        ENGINE["model"] = m
        ENGINE["vocab"] = v
        ENGINE["decoder"] = decoder
        ENGINE["weights_loaded"] = loaded

    t0 = time.time()
    try:
        infer_result = await run_in_threadpool(
            decoder.decode,
            req.query,
            schema_dict,
            use_execution_guidance=req.use_eg,
            beam_size=req.beam_size,
        )
        predicted_sql = infer_result["predicted_sql"]
        extracted_vals = infer_result.get("extracted_values", [])
        eg_passed = infer_result.get("execution_guided_passed", False)
        candidates = infer_result.get("candidates", [])
    except Exception as e:
        return JSONResponse({
            "success": False,
            "sql": "",
            "active_db": final_db,
            "detected_db": detected_db,
            "auto_switched": auto_switched,
            "switch_reason": switch_reason,
            "columns": [],
            "rows": [],
            "row_count": 0,
            "inference_time_ms": 0,
            "execution_time_ms": 0,
            "extracted_values": [],
            "execution_guided_passed": False,
            "used_qwen": False,
            "best_source": "error",
            "candidates": [],
            "error": f"Inference Error: {str(e)}"
        })

    inf_time_ms = round((time.time() - t0) * 1000, 2)

    conn = get_populated_database(final_db, schema_dict, read_only=True, custom_dir=custom_dir)
    try:
        t1 = time.time()
        ok, col_names, rows, exec_err, truncated, total_row_count = execute_interactive_query_capped(
            conn, predicted_sql, row_cap=200
        )
        exec_time_ms = round((time.time() - t1) * 1000, 2)
    finally:
        conn.close()

    serialized_rows = [list(r) for r in rows] if rows else []
    q_cands = [c for c in candidates if str(c.get("source", "")).startswith("qwen")]
    used_qwen = bool(q_cands)
    if q_cands and any(c.get("sql") == predicted_sql for c in q_cands):
        best_source = next(c.get("source", "qwen_sql_writer") for c in q_cands if c.get("sql") == predicted_sql)
    elif used_qwen:
        best_source = "brain1_over_qwen"
    else:
        best_source = "brain1"

    return JSONResponse({
        "success": ok,
        "sql": predicted_sql,
        "active_db": final_db,
        "detected_db": detected_db,
        "auto_switched": auto_switched,
        "switch_reason": switch_reason,
        "columns": col_names,
        "rows": serialized_rows,
        "row_count": len(serialized_rows),
        "total_row_count": total_row_count,
        "truncated": truncated,
        "inference_time_ms": inf_time_ms,
        "execution_time_ms": exec_time_ms,
        "extracted_values": extracted_vals,
        "execution_guided_passed": eg_passed,
        "confidence": infer_result.get("confidence", "verify"),
        "confidence_reason": infer_result.get("confidence_reason", ""),
        "used_qwen": used_qwen,
        "best_source": best_source,
        "candidates": candidates[:3],
        "error": exec_err
    })


@app.post("/api/refine")
async def refine_query(req: RefineSqlRequest, request: Request):
    """1-click follow-up refinement sending (question, previous_sql, correction) through `-- PLAN:` repair."""
    _enforce_rate_limit(request)
    custom_dir = _session_custom_dir(request, create=False)
    all_schemas = get_all_schemas(custom_dir=custom_dir)
    target_db = req.db
    if target_db == "auto" or target_db not in all_schemas:
        target_db, _, _ = detect_best_database(req.question, all_schemas)
    schema_dict = all_schemas[target_db]

    if is_brain1_only():
        decoder = ENGINE.get("decoder")
        if not decoder:
            m, v, decoder, loaded = load_model_and_vocab()
            ENGINE["model"] = m
            ENGINE["vocab"] = v
            ENGINE["decoder"] = decoder
            ENGINE["weights_loaded"] = loaded
        t0 = time.time()
        combined_q = f"{req.question}. {req.correction}"
        inf_res = await run_in_threadpool(
            decoder.decode, combined_q, schema_dict, use_execution_guidance=True
        )
        inf_ms = round((time.time() - t0) * 1000, 2)
        refined_sql = inf_res["predicted_sql"]
        ref_res = {
            "sql": refined_sql,
            "eg_passed": inf_res.get("execution_guided_passed", False),
            "confidence": inf_res.get("confidence", "verify"),
            "error": None,
        }
        used_qwen_flag = False
        best_src = "brain1_refine"
        conf_reason = "Refined deterministically via Brain #1 Lite."
    else:
        def _run_refine() -> Dict[str, Any]:
            conn_ro = get_populated_database(target_db, schema_dict, read_only=True, custom_dir=custom_dir)
            try:
                return refine_sql_with_feedback(
                    question=req.question,
                    previous_sql=req.previous_sql,
                    user_correction=req.correction,
                    schema_dict=schema_dict,
                    eg_conn=conn_ro,
                    dry_run_fn=execute_dry_run,
                )
            finally:
                conn_ro.close()

        t0 = time.time()
        ref_res = await run_in_threadpool(_run_refine)
        inf_ms = round((time.time() - t0) * 1000, 2)
        refined_sql = ref_res["sql"]
        used_qwen_flag = True
        best_src = "qwen_sql_writer_repaired"
        conf_reason = "Refined from user feedback via -- PLAN: SQL repair."

    conn = get_populated_database(target_db, schema_dict, read_only=True, custom_dir=custom_dir)
    try:
        t1 = time.time()
        ok, col_names, rows, exec_err, truncated, total_cnt = execute_interactive_query_capped(
            conn, refined_sql, row_cap=200
        )
        exec_ms = round((time.time() - t1) * 1000, 2)
    finally:
        conn.close()

    serialized_rows = [list(r) for r in rows] if rows else []
    return JSONResponse({
        "success": ok,
        "sql": refined_sql,
        "active_db": target_db,
        "detected_db": target_db,
        "auto_switched": False,
        "switch_reason": None,
        "columns": col_names,
        "rows": serialized_rows,
        "row_count": len(serialized_rows),
        "total_row_count": total_cnt,
        "truncated": truncated,
        "inference_time_ms": inf_ms,
        "execution_time_ms": exec_ms,
        "extracted_values": [],
        "execution_guided_passed": bool(ref_res.get("eg_passed")),
        "confidence": ref_res.get("confidence", "verify"),
        "confidence_reason": conf_reason,
        "used_qwen": used_qwen_flag,
        "best_source": best_src,
        "candidates": [],
        "error": exec_err or ref_res.get("error"),
    })


@app.post("/api/custom-sql")
async def execute_custom_sql(req: CustomSqlRequest, request: Request):
    """
    Executes an arbitrary SQL query directly on the SQLite database.
    In PUBLIC_MODE=1, built-in DBs are strictly read-only while custom session DBs support DDL/DML.
    """
    _enforce_rate_limit(request)
    custom_dir = _session_custom_dir(request, create=False)
    all_schemas = get_all_schemas(custom_dir=custom_dir)
    target_db = "university" if req.db == "auto" else req.db
    if target_db not in all_schemas:
        raise HTTPException(status_code=404, detail=f"Database '{req.db}' not found")

    sql_stripped = strip_leading_sql_comments(req.sql).upper()
    is_ddl = any(sql_stripped.startswith(kw) for kw in ("CREATE", "ALTER", "DROP"))
    is_dml = any(sql_stripped.startswith(kw) for kw in ("INSERT", "UPDATE", "DELETE", "REPLACE"))
    is_builtin = target_db in SCHEMAS
    public = is_public_mode()

    if public and is_builtin:
        if is_ddl or is_dml or not sql_stripped.startswith(("SELECT", "WITH", "EXPLAIN", "PRAGMA")):
            raise HTTPException(
                status_code=403,
                detail=f"Built-in database '{target_db}' is strictly read-only in public mode. Upload a custom database to run write queries.",
            )
        read_only_exec = True
    else:
        read_only_exec = False
        registry = load_custom_schemas(custom_dir=custom_dir)
        if not public and (is_ddl or is_dml) and is_builtin and target_db not in registry:
            init_builtin_database_file(target_db)

    conn = get_populated_database(target_db, read_only=read_only_exec, custom_dir=custom_dir)
    try:
        t0 = time.time()
        ok, cols, rows, err = execute_query(conn, req.sql, read_only=read_only_exec)
        exec_time_ms = round((time.time() - t0) * 1000, 2)
    finally:
        conn.close()

    if ok and is_ddl and not (public and is_builtin):
        registry = load_custom_schemas(custom_dir=custom_dir)
        if target_db in registry:
            db_path = registry[target_db].get("path")
            if db_path and os.path.exists(db_path):
                new_schema = introspect_sqlite_db(db_path)
                registry[target_db]["schema"] = new_schema
                save_custom_schemas(registry, custom_dir=custom_dir)

    serialized_rows = [list(r) for r in rows] if rows else []
    return JSONResponse({
        "success": ok,
        "columns": cols,
        "rows": serialized_rows,
        "row_count": len(serialized_rows),
        "execution_time_ms": exec_time_ms,
        "error": err
    })


@app.post("/api/model/reload")
async def reload_model():
    """Reloads the model weights and vocabulary from disk."""
    if is_public_mode():
        raise HTTPException(status_code=403, detail="Model reload is disabled in public mode.")
    try:
        model, vocab, decoder, loaded = load_model_and_vocab()
        ENGINE["model"] = model
        ENGINE["vocab"] = vocab
        ENGINE["decoder"] = decoder
        ENGINE["weights_loaded"] = loaded
        return JSONResponse({"success": True, "weights_loaded": loaded, "message": "Model weights and vocabulary reloaded successfully"})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def main():
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", 8000))
    print("=" * 80)
    print("  FROM-SCRATCH TEXT-TO-SQL FASTAPI SERVER v2.0")
    print(f"  Web Application UI available at: http://{host}:{port}")
    print(f"  Interactive Swagger API Docs at: http://{host}:{port}/docs")
    print("=" * 80)
    uvicorn.run("server:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
