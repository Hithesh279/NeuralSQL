"""
app.py: Production-Grade Interactive Text-to-SQL Web Application & Terminal CLI.
Supports:
1. Streamlit Interactive Web Application (Run: `streamlit run app.py` or `python app.py`)
2. Interactive Terminal REPL Console (Run: `python app.py --cli`)
"""

import sys
import os
import time
import argparse
import warnings
warnings.filterwarnings("ignore")

import pandas as pd

from database import (
    get_populated_database, execute_query, execute_interactive_query_capped, quote_ident, BUILTIN_DISPLAY_NAMES,
    get_all_schemas, register_custom_sqlite_file, load_custom_schemas, save_custom_column_notes
)
from preprocessor import TokenizerVocab
from model import load_model_from_checkpoint
from inference import BeamSearchDecoder, detect_best_database, execute_dry_run
from qwen_helper import refine_sql_with_feedback

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_PATH = os.path.join(BASE_DIR, "checkpoints", "best_model.pt")
VOCAB_PATH = os.path.join(BASE_DIR, "checkpoints", "vocab.json")


# ==============================================================================
# MODEL & VOCABULARY ENGINE CACHE
# ==============================================================================

def load_engine(checkpoint_path: str = CHECKPOINT_PATH, vocab_path: str = VOCAB_PATH):
    """Loads vocabulary and initialized/trained model weights."""
    vocab = TokenizerVocab()
    if os.path.exists(vocab_path):
        vocab.load(vocab_path)
    else:
        corpus = [
            "select id name salary age dept_id budget title from employees departments where > < = order by asc desc",
            "insert into users values delete update set create table"
        ]
        vocab.build_vocab(corpus)

    model, _, _ = load_model_from_checkpoint(
        vocab=vocab,
        checkpoint_path=checkpoint_path,
        default_d_model=256,
        default_dim_feedforward=1024,
        map_location="cpu",
    )
    model.eval()
    return model, vocab


# ==============================================================================
# TERMINAL REPL INTERACTIVE CONSOLE
# ==============================================================================

def run_cli_interactive():
    """Runs interactive Text-to-SQL console in the terminal."""
    print("=" * 80)
    print("  100% LOCAL DUAL-BRAIN TEXT-TO-SQL ENGINE - INTERACTIVE TERMINAL CONSOLE")
    print("  (Zero Cloud APIs | Neural AST + Offline Qwen-SQL-Writer + SQLite Sandbox)")
    print("=" * 80)

    model, vocab = load_engine()
    decoder = BeamSearchDecoder(model, vocab, beam_size=5)

    all_schemas = get_all_schemas()
    current_db = "hr"
    db_conn = get_populated_database(current_db, all_schemas[current_db])

    print(f"\nAvailable Databases: {', '.join(all_schemas.keys())} (or 'auto')")
    print(f"Current Active Database: [{current_db.upper()}]")
    print("Commands:")
    print("  - Type any plain English question to get exact SQL + execution results.")
    print("  - 'use <db>'        to switch database (e.g. 'use ecommerce' or 'use auto')")
    print("  - 'add <path> [id]' to register your own custom SQLite database file")
    print("  - 'dbs'             to list all registered databases")
    print("  - 'schema'          to view active tables and columns")
    print("  - 'sample'          to preview database seed records")
    print("  - 'exit'            to quit")
    print("-" * 80)

    try:
        while True:
            try:
                user_input = input(f"\n[{current_db.upper()}] Query > ").strip()
                if not user_input:
                    continue

                if user_input.lower() in ("exit", "quit", "q"):
                    print("Exiting Text-to-SQL console. Goodbye!")
                    break

                if user_input.lower() == "dbs":
                    all_schemas = get_all_schemas()
                    custom_dbs = load_custom_schemas()
                    print("\nRegistered Databases:")
                    for k in all_schemas:
                        tag = " (Custom)" if k in custom_dbs else " (Built-in)"
                        active_marker = " <-- ACTIVE" if k == current_db else ""
                        print(f"  * {k}{tag}{active_marker}")
                    continue

                if user_input.lower().startswith("add "):
                    parts = user_input.split()
                    if len(parts) < 2:
                        print("Usage: add <path_to_sqlite_file> [optional_db_id]")
                        continue
                    fpath = parts[1]
                    if not os.path.exists(fpath):
                        print(f"Error: File '{fpath}' not found.")
                        continue
                    db_id = parts[2].lower() if len(parts) > 2 else os.path.splitext(os.path.basename(fpath))[0].lower()
                    try:
                        reg = register_custom_sqlite_file(db_id, fpath)
                        all_schemas = get_all_schemas()
                        current_db = db_id
                        if db_conn is not None:
                            db_conn.close()
                        db_conn = get_populated_database(current_db, all_schemas[current_db])
                        print(f"Successfully registered and switched to custom database [{current_db.upper()}].")
                        print(f"Tables found: {list(reg['schema']['tables'].keys())}")
                    except Exception as e:
                        print(f"Failed to register database: {e}")
                    continue

                if user_input.lower().startswith("use "):
                    tokens = user_input.split(maxsplit=1)
                    if len(tokens) < 2:
                        print("Usage: use <db_name|auto>")
                        continue
                    target_db = tokens[1].strip().lower()
                    all_schemas = get_all_schemas()
                    if target_db == "auto":
                        current_db = "auto"
                        if db_conn is not None:
                            db_conn.close()
                            db_conn = None
                        print("Switched to [AUTO] cross-schema routing mode.")
                    elif target_db in all_schemas:
                        current_db = target_db
                        if db_conn is not None:
                            db_conn.close()
                        db_conn = get_populated_database(current_db, all_schemas[current_db])
                        print(f"Switched active database to [{current_db.upper()}].")
                    else:
                        print(f"Unknown database '{target_db}'. Valid options: {list(all_schemas.keys()) + ['auto']}")
                    continue

                if user_input.lower() == "schema":
                    all_schemas = get_all_schemas()
                    view_db = "university" if current_db == "auto" else current_db
                    schema_dict = all_schemas[view_db]
                    print(f"\n=== Schema for {view_db.upper()} ===")
                    for tbl, info in schema_dict["tables"].items():
                        col_str = ", ".join([f"{c} ({t})" for c, t in info["columns"]])
                        print(f"  * {tbl}: {col_str}")
                    continue

                if user_input.lower() == "sample":
                    all_schemas = get_all_schemas()
                    view_db = "university" if current_db == "auto" else current_db
                    schema_dict = all_schemas[view_db]
                    preview_conn = db_conn or get_populated_database(view_db, schema_dict)
                    try:
                        print(f"\n=== Sample Records for {view_db.upper()} ===")
                        for tbl in schema_dict["tables"]:
                            ok, cols, rows, _ = execute_query(preview_conn, f"SELECT * FROM {quote_ident(tbl)} LIMIT 3")
                            if ok:
                                df = pd.DataFrame(rows, columns=cols)
                                print(f"\nTable '{tbl}':")
                                print(df.to_string(index=False))
                    finally:
                        if db_conn is None:
                            preview_conn.close()
                    continue

                # Run inference (with auto-routing if current_db == 'auto')
                all_schemas = get_all_schemas()
                exec_db = current_db
                if current_db == "auto":
                    exec_db, conf, _ = detect_best_database(user_input, all_schemas)
                    print(f"  [Auto-Routed] -> {exec_db.upper()} ({int(conf * 100)}% match)")
                schema_dict = all_schemas[exec_db]

                t0 = time.time()
                res = decoder.decode(user_input, schema_dict, use_execution_guidance=True)
                sql = res["predicted_sql"]
                elapsed = (time.time() - t0) * 1000

                print(f"\n[Generated SQL] ({elapsed:.1f}ms):")
                print(f"  \033[92m{sql}\033[0m")
                if res["extracted_values"]:
                    print(f"  Extracted Literals: {res['extracted_values']}")

                exec_conn = db_conn if current_db != "auto" else get_populated_database(exec_db, schema_dict)
                try:
                    ok, cols, rows, err = execute_query(exec_conn, sql)
                    print("\n[Database Execution Result]:")
                    if ok:
                        if cols and rows:
                            df = pd.DataFrame(rows, columns=cols)
                            print(df.to_string(index=False))
                            print(f"\n  Found {len(rows)} record(s).")
                        elif cols and not rows:
                            print("  (Query executed successfully: 0 records returned)")
                        else:
                            print("  (Statement executed successfully)")
                    else:
                        print(f"  Execution Error: \033[91m{err}\033[0m")
                finally:
                    if current_db == "auto":
                        exec_conn.close()
                print("-" * 80)

            except KeyboardInterrupt:
                print("\nInterrupted. Exiting...")
                break
            except Exception as e:
                print(f"Error processing query: {e}")
    finally:
        if db_conn is not None:
            db_conn.close()


# ==============================================================================
# STREAMLIT INTERACTIVE WEB APPLICATION
# ==============================================================================

def _dedupe_columns(cols):
    """Makes SQL result column names unique so PyArrow/Streamlit DataFrames never raise on duplicates."""
    seen = {}
    out = []
    for c in cols:
        name = str(c)
        cnt = seen.get(name, 0) + 1
        seen[name] = cnt
        out.append(name if cnt == 1 else f"{name}_{cnt}")
    return out


def run_streamlit_app():
    """Renders the Streamlit Interactive Dashboard."""
    import streamlit as st

    st.set_page_config(
        page_title="From-Scratch Text-to-SQL Engine",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Custom Styling
    st.markdown("""
        <style>
        .main-header {
            font-size: 2.2rem;
            font-weight: 700;
            color: #1E293B;
            margin-bottom: 0.2rem;
        }
        .sub-header {
            font-size: 1.05rem;
            color: #64748B;
            margin-bottom: 1.5rem;
        }
        .sql-box {
            background-color: #0F172A;
            color: #38BDF8;
            padding: 1rem;
            border-radius: 8px;
            font-family: 'Consolas', 'Courier New', monospace;
            font-size: 1.1rem;
            border-left: 4px solid #38BDF8;
        }
        .badge {
            display: inline-block;
            padding: 0.25rem 0.6rem;
            border-radius: 9999px;
            font-size: 0.8rem;
            font-weight: 600;
            margin-right: 0.4rem;
        }
        .badge-green { background-color: #DCFCE7; color: #166534; }
        .badge-blue { background-color: #DBEAFE; color: #1E40AF; }
        .badge-purple { background-color: #F3E8FF; color: #6B21A8; }
        </style>
    """, unsafe_allow_html=True)

    # Header
    st.markdown('<div class="main-header">🧠 Dual-Brain Local Text-to-SQL Engine</div>', unsafe_allow_html=True)
    st.markdown("""
        <div class="sub-header">
            <span class="badge badge-green">100% Local & Offline</span>
            <span class="badge badge-blue">Neural AST + Offline Qwen-SQL-Writer</span>
            <span class="badge badge-purple">Execution-Guided SQLite Sandbox</span>
        </div>
    """, unsafe_allow_html=True)

    # Cache engine
    @st.cache_resource(show_spinner="Loading PyTorch AST Model & Vocab...")
    def get_cached_engine():
        return load_engine()

    model, vocab = get_cached_engine()

    # Sidebar: Database & Settings
    with st.sidebar:
        st.header("🗄️ Database Environment")
        all_schemas = get_all_schemas()
        db_keys = ["auto"] + list(all_schemas.keys())
        selected_db = st.selectbox(
            "Select Active Database:",
            options=db_keys,
            index=1 if len(db_keys) > 1 else 0,
            format_func=lambda k: "⚡ Auto-Detect (Cross-Schema)" if k == "auto" else BUILTIN_DISPLAY_NAMES.get(k, k.replace("_", " ").title())
        )

        view_db = "university" if selected_db == "auto" else selected_db
        schema_dict = all_schemas[view_db]

        # Engine Settings
        st.subheader("⚙️ Engine Parameters")
        beam_size = st.slider("Beam Search Width", min_value=1, max_value=8, value=5)
        use_eg = st.checkbox("Execution-Guided Sandbox (EG)", value=True, help="Validates candidate queries in in-memory SQLite sandbox before output.")

        # Database Schema Inspector + Optional Custom Glossary Notes
        with st.expander("📋 View Schema & Glossary Notes", expanded=False):
            st.markdown(f"**Database:** `{view_db.upper()}`")
            for t_name, t_info in schema_dict["tables"].items():
                st.markdown(f"**`{t_name}`**")
                cols = t_info["columns"]
                for c_name, c_type in cols:
                    st.caption(f"- `{c_name}` ({c_type})")
            if selected_db != "auto":
                existing_notes = "\n".join(schema_dict.get("column_notes", []))
                edited_notes = st.text_area(
                    "Custom Column Notes (1 per line):",
                    value=existing_notes,
                    height=80,
                    key=f"notes_{view_db}",
                    placeholder="table.col: unit/NULL meaning",
                )
                if st.button("Save Glossary Notes", key=f"save_notes_{view_db}"):
                    notes_arr = [ln.strip() for ln in edited_notes.splitlines() if ln.strip()]
                    save_custom_column_notes(view_db, notes_arr)
                    st.success("Glossary notes saved!")

        # Database Seed Data Viewer
        with st.expander("🔍 Preview Raw Database Records", expanded=False):
            st.caption("Live seed records currently in SQLite:")
            conn_preview = get_populated_database(view_db, schema_dict)
            try:
                for t_name in schema_dict["tables"]:
                    ok_p, cols_p, rows_p, _ = execute_query(conn_preview, f"SELECT * FROM {quote_ident(t_name)} LIMIT 3")
                    if ok_p and rows_p:
                        st.markdown(f"**Table `{t_name}`** (Top 3 rows):")
                        df_p = pd.DataFrame(rows_p, columns=_dedupe_columns(cols_p))
                        st.dataframe(df_p, width="stretch", hide_index=True)
            finally:
                conn_preview.close()

    # Pre-defined sample prompts per database
    sample_prompts = {
        "hr": [
            "Find the name and salary of employees with salary > 60000",
            "Find all employees",
            "Count of employees",
            "Average salary of employees",
            "Find employee name and their department dept_name",
            "Find employees with salary > 80000 order by salary desc"
        ],
        "ecommerce": [
            "Find product_name and price of products with price > 100",
            "Find all products",
            "Count of products",
            "Find all customers",
            "Find products with stock_qty < 50"
        ],
        "university": [
            "Find students with tot_credits > 100",
            "Find all instructors",
            "Count of courses",
            "Find student name and course title"
        ],
        "banking": [
            "Find accounts with balance > 50000",
            "Find all customers",
            "Count of accounts",
            "Find customers with credit_score > 750"
        ],
        "healthcare": [
            "Find all patients with age > 30",
            "Find all doctors",
            "Count of appointments",
            "Find patients with age < 30"
        ],
        "airlines": [
            "Find all flights with ticket_price > 500",
            "Show each airline_name and total flights",
            "Find passengers who have never made a booking"
        ],
        "cinema": [
            "Find all movies released in 2023",
            "Top 1 highest box_office movie in each genre",
            "Find actors who have never been cast in any movie"
        ],
        "motorsport": [
            "Find drivers ordered by salary descending",
            "Show each team_name and total points"
        ],
        "enterprise_saas": [
            "Find each user and their manager name",
            "Find organizations with unresolved support tickets"
        ],
    }

    # Main Area Tabs
    tab_query, tab_sandbox, tab_diagnostics = st.tabs(["💬 Ask Question & Get Answer", "🛠️ Custom SQL Console", "🔬 AST Diagnostics"])

    with tab_query:
        st.subheader(f"Ask a question in plain English ({selected_db.upper()} Database):")

        # Quick Prompt Buttons
        st.caption("💡 Quick Example Questions (Click to test):")
        cols_btn = st.columns(3)
        curr_samples = sample_prompts.get(view_db, [f"Find all {next(iter(schema_dict['tables']), 'records')}"])

        if "prompt_input" not in st.session_state:
            st.session_state["prompt_input"] = curr_samples[0]

        for i, s_prompt in enumerate(curr_samples[:6]):
            col_target = cols_btn[i % 3]
            if col_target.button(s_prompt, key=f"sample_{view_db}_{i}", width="stretch"):
                st.session_state["prompt_input"] = s_prompt

        # Input Box
        user_question = st.text_input(
            "Natural Language Prompt:",
            key="prompt_input",
            placeholder="e.g. Find name and salary of employees with salary > 50000"
        )

        col_exec, _ = st.columns([1, 4])
        run_btn = col_exec.button("🚀 Translate & Run Query", type="primary", width="stretch")

        result = None
        if (run_btn or user_question) and user_question.strip():
            target_db = selected_db
            if selected_db == "auto":
                target_db, _, _ = detect_best_database(user_question, all_schemas)
                st.info(f"⚡ Auto-Routed to `{target_db}` schema")
            target_schema = all_schemas[target_db]

            t_start = time.time()
            decoder = BeamSearchDecoder(model, vocab, beam_size=beam_size)
            result = decoder.decode(user_question, target_schema, use_execution_guidance=use_eg)
            pred_sql = result["predicted_sql"]
            inf_time = (time.time() - t_start) * 1000

            st.markdown("### 1. Generated SQL Command")
            conf_lvl = str(result.get("confidence", "verify")).lower()
            conf_labels = {
                "high": ("badge-green", "HIGH CONFIDENCE"),
                "medium": ("badge-blue", "MEDIUM CONFIDENCE"),
                "verify": ("badge-purple", "VERIFY QUERY"),
            }
            c_cls, c_txt = conf_labels.get(conf_lvl, ("badge-purple", "VERIFY QUERY"))
            st.markdown(
                f'<span class="badge {c_cls}">{c_txt}</span> '
                f'<span style="color:#64748B;font-size:0.85rem;">{result.get("confidence_reason", "")}</span>',
                unsafe_allow_html=True,
            )
            st.code(pred_sql, language="sql")

            # Follow-Up SQL Refinement
            with st.expander("✨ Refine this SQL", expanded=False):
                refine_corr = st.text_input(
                    "Follow-up correction:",
                    key="streamlit_refine_input",
                    placeholder="e.g. only include top 5, sort descending, join department name",
                )
                if st.button("Apply Refinement", key="btn_streamlit_refine") and refine_corr.strip():
                    conn_ref = get_populated_database(target_db, target_schema, read_only=True)
                    try:
                        ref_out = refine_sql_with_feedback(
                            user_question, pred_sql, refine_corr, target_schema,
                            eg_conn=conn_ref, dry_run_fn=execute_dry_run,
                        )
                    finally:
                        conn_ref.close()
                    pred_sql = ref_out["sql"]
                    st.code(pred_sql, language="sql")

            # Execution against populated database (read-only + 200-row UI cap)
            conn = get_populated_database(target_db, target_schema, read_only=True)
            try:
                t_sql = time.time()
                success, col_names, rows, error_msg, truncated, total_rows = execute_interactive_query_capped(
                    conn, pred_sql, row_cap=200
                )
                exec_time = (time.time() - t_sql) * 1000
            finally:
                conn.close()

            st.markdown("### 2. Query Result & Answers")
            if success:
                if col_names and rows:
                    df_res = pd.DataFrame(rows, columns=_dedupe_columns(col_names))
                    st.dataframe(df_res, width="stretch", hide_index=True)
                    if truncated:
                        st.warning(f"Showing first {len(rows)} of {total_rows} matching rows (interactive 200-row cap).")
                    st.success(f"✅ Found **{total_rows} record(s)** | Model Inference: {inf_time:.1f}ms | DB Execution: {exec_time:.1f}ms")
                    # Auto-chart 2+ row numeric outputs cleanly
                    if len(df_res) >= 2 and len(df_res.columns) >= 2:
                        num_cols = [
                            c for c in df_res.select_dtypes(include="number").columns
                            if str(c).lower() != "id" and not str(c).lower().endswith("_id")
                        ]
                        lbl_cols = [c for c in df_res.columns if c not in num_cols]
                        if num_cols and lbl_cols:
                            chart_df = df_res.set_index(lbl_cols[0])[[num_cols[0]]].head(20)
                            if any(k in str(lbl_cols[0]).lower() for k in ("date", "year", "month")):
                                st.line_chart(chart_df)
                            else:
                                st.bar_chart(chart_df)
                elif col_names and not rows:
                    st.info("ℹ️ Query executed successfully, but matched **0 records** in the database.")
                else:
                    st.success(f"✅ Statement executed successfully | Affected rows: {rows[0][0] if rows else 0}")
            else:
                st.error(f"❌ Execution Error: {error_msg}")

            # Literals and Metadata
            if result.get("extracted_values"):
                with st.expander("📌 Extracted Values & Entity Tokens"):
                    st.write(f"Delexicalized Literals: `{result['extracted_values']}`")
                    st.write(f"Execution-Guided Verification: `{'PASSED' if result.get('execution_guided_passed') else 'RAW AST'}`")

    with tab_sandbox:
        st.subheader("🛠️ Custom SQL Sandbox")
        st.caption(f"Run custom SQL commands directly against the seeded `{view_db.upper()}` SQLite database.")

        first_tbl = next(iter(schema_dict["tables"]), "employees")
        custom_sql = st.text_area(
            "SQL Query:",
            value=st.session_state.get("last_sql", f"SELECT * FROM {quote_ident(first_tbl)} LIMIT 5;"),
            height=120
        )
        if st.button("▶️ Execute Custom SQL", key="btn_custom_sql"):
            conn_custom = get_populated_database(view_db, schema_dict)
            try:
                s_ok, s_cols, s_rows, s_err = execute_query(conn_custom, custom_sql)
            finally:
                conn_custom.close()
            if s_ok:
                if s_cols and s_rows:
                    st.dataframe(pd.DataFrame(s_rows, columns=_dedupe_columns(s_cols)), width="stretch", hide_index=True)
                    st.success(f"Returned {len(s_rows)} row(s).")
                else:
                    st.success("Query executed successfully.")
            else:
                st.error(f"Error: {s_err}")

    with tab_diagnostics:
        st.subheader("🔬 Compiler & Neural AST Diagnostics")
        st.markdown("""
        The engine uses a **Relation-Aware AST Grammar Decoder with Schema/Value Pointer Networks** plus offline Qwen-SQL-Writer fallback:
        - Input is delexicalized to extract numbers, strings, and dates.
        - FastText-style Character 3-grams and Levenshtein distance compute fuzzy schema linking matrices.
        - The PyTorch Transformer generates AST grammar actions (`APPLY_RULE`, `PICK_SCHEMA`, `PICK_VALUE`).
        - The `sqlglot` AST Compiler reconstructs 100% syntactically valid SQL and auto-synthesizes foreign key JOINs via BFS.
        """)
        if result:
            st.markdown("#### Beam Search Candidates:")
            for idx, cand in enumerate(result.get("candidates", [])[:5], 1):
                st.markdown(f"**[{idx}] Score:** `{cand['score']:.2f}` | **Source:** `{cand.get('source', 'brain1')}`")
                st.code(cand["sql"], language="sql")


# ==============================================================================
# MAIN ENTRYPOINT
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description="From-Scratch Text-to-SQL Interactive App")
    parser.add_argument("--cli", action="store_true", help="Launch interactive Terminal REPL mode instead of Web UI")
    parser.add_argument("--port", type=int, default=8501, help="Port for Streamlit Web UI")
    args, unknown = parser.parse_known_args()

    if args.cli:
        run_cli_interactive()
    else:
        # Check if running under Streamlit runner (only wrap detection, NEVER run_streamlit_app!)
        ctx = None
        try:
            from streamlit.runtime.scriptrunner import get_script_run_ctx
            ctx = get_script_run_ctx()
        except Exception:
            try:
                from streamlit.runtime.scriptrunner_utils.script_run_context import get_script_run_ctx
                ctx = get_script_run_ctx()
            except Exception:
                ctx = None

        if ctx is not None:
            run_streamlit_app()
            return

        # If executed via 'python app.py' without streamlit, launch streamlit subprocess
        print(f"Starting Streamlit Web Application on http://localhost:{args.port} ...")
        print("Tip: You can also run 'python app.py --cli' for the interactive Terminal console.\n")
        import subprocess
        try:
            subprocess.run([sys.executable, "-m", "streamlit", "run", __file__, f"--server.port={args.port}"])
        except KeyboardInterrupt:
            print("\nShutting down application...")


if __name__ == "__main__":
    main()
