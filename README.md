# Local Dual-Brain Text-to-SQL Engine (v2.0)

A 100% local & offline Text-to-SQL engine built with **Python**, **PyTorch**, **sqlglot**, **FastAPI**, **Ollama (`qwen-sql-writer`)**, and **SQLite**.

- **Zero Cloud / External API Keys**: Runs completely offline on local CPU + Ollama (`127.0.0.1:11434`).
- **Dual-Brain Hybrid Architecture**:
  - **Brain #1**: From-scratch PyTorch Relation-Aware AST Encoder/Decoder (`checkpoints/best_model.pt`) paired with grammar masking and deterministic AST/template synthesizers.
  - **Brain #2**: Offline quantized `Qwen-2.5-Coder-1.5B-SQL-Writer` (`Q4_K_M` GGUF via Ollama) triggered via complexity/audit escalation and Candidate-#0 Consensus execution voting with Pass-2 `-- PLAN:` SQLite self-repair.
- **Modular Inference Pipeline**: Split cleanly into [router.py](router.py), [sandbox_audit.py](sandbox_audit.py), [synthesizers.py](synthesizers.py), and [inference.py](inference.py) with full backward-compatible re-exports.

---

## 1. Setup & Installation

```bash
pip install -r requirements.txt
```

Make sure Ollama is installed locally if you run Brain #2 (`qwen-sql-writer:latest`); `qwen_helper.py` automatically starts Ollama (`127.0.0.1:11434`) and registers `checkpoints/qwen_sql_writer/Qwen-2.5-Coder-1.5B-SQL-Writer.Q4_K_M.gguf` on demand.

*(Optional Hugging Face / Kaggle Stage 4 dependencies such as `datasets` and `tqdm` are noted in `requirements.txt`; an upload-ready bundle is packaged at `checkpoints/kaggle_stage4_bundle.zip`.)*

---

## 2. Running the Applications & Benchmarks

### FastAPI Web Application & REST API
Launch at `http://localhost:8000` (Swagger UI at `http://localhost:8000/docs`):
```bash
python server.py
```
Key endpoints:
- `GET /` — Interactive single-page web application (`static/index.html`)
- `GET /api/health` — Engine readiness, checkpoint status, vocab size, and uptime
- `GET /api/schemas` — Built-in (`hr`, `ecommerce`, `university`, `banking`, `healthcare`, `airlines`, `cinema`, `motorsport`, `enterprise_saas`) and custom SQLite schemas
- `POST /api/query` — Natural language to SQL translation, schema auto-routing, confidence scoring, and read-only execution (`row_cap=200`)
- `POST /api/refine` — 1-click follow-up natural-language SQL refinement via `refine_sql_with_feedback`
- `POST /api/database/{db_id}/notes` — Persist custom glossary / column descriptions per database
- `POST /api/custom-sql` — Direct SQL execution console (supports custom DDL/DML)

### Streamlit Web UI & Terminal CLI REPL
```bash
streamlit run app.py        # Interactive Streamlit web UI
python app.py --cli         # Interactive terminal console
python demo.py --db hr --prompt "Find the name and salary of employees with salary greater than 50000"
```

### Automated Test & Natural-English Benchmarks
```bash
python test_suite.py --quick                  # 500 gold checks + 29 unit/security tests + AST/core suites
python test_suite.py --fast                   # 500-testcase structured benchmark (150 Easy, 175 Medium, 175 Very Advanced)
python eval_250_natural_v2.py --require-qwen  # 250-sample disjoint Natural-English v2 suite (Strict + Relaxed-Proj EX)
python eval_250_natural.py --require-qwen     # 250-sample Natural-English v1 suite (Strict + Relaxed-Proj EX)
```

---

## 3. Verified Benchmark Progression (`Qwen2.5-Coder-1.5B` Q4_K_M + Brain #1)

| Suite / Metric | Original Baseline | Current Verified Result | Metric Type / Scope |
| :--- | :--- | :--- | :--- |
| `test_suite.py --quick` | 29/29 + 15 AST | **29/29 unit/security + 15/15 AST + core** | Post-refactor verified |
| `test_suite.py --fast` | 497/500 | **500/500 (100.0%)** | Post-refactor Structured Exact EX (`216.2s`) |
| `eval_250_natural_v2.py` | 117/250 (46.8%) Strict EX | **174/250 (69.6%) Strict EX** / **181/250 (72.4%) Relaxed-Proj EX** | Prior full sweep (`50/50` Easy, `78/100` Difficult, `46/100` Extreme, `29/29` Brain1-only) |
| `eval_250_natural.py` (v1) | 117/250 (46.8%) Strict EX | **150/250 (60.0%) Strict EX** / **179/250 (71.6%) Relaxed-Proj EX** | Prior full sweep; follow-up 6-ID routing check escalated `6/6` (`2/6` Strict / `4/6` Relaxed EX) |

*Note: The full 250-query v1 (`150/250` Strict / `179/250` Relaxed) and v2 (`174/250` Strict / `181/250` Relaxed) sweeps were recorded prior to the final 6-query routing guard, Candidate-#0 voting update, and modular refactor; `test_suite.py --quick`, `test_suite.py --fast` (`500/500`), the 6 targeted v1 cases, and FastAPI endpoint smoke tests were all verified post-refactor.*

---

## 4. Safety & UX Guarantees

- **Physical Read-Only SQLite Execution (`?mode=ro`)**: Persistent databases opened for `read_only=True` queries connect via SQLite URI `file:<uri>?mode=ro` (`database.py`), paired with path-traversal rejection and strict identifier quoting (`quote_ident`).
- **Interactive 200-Row Safety Cap**: `/api/query` executes with `row_cap=200` on interactive results so large scans stay responsive in the browser.
- **Consensus Confidence Badges**: Every response returns `confidence` (`high`, `medium`, or `verify`) and `confidence_reason` summarizing Dual-Brain agreement, SQLite sandbox status, and AST/audit checks.
- **Auto-Charting & CSV Export**: `static/index.html` automatically unlocks an interactive bar/comparison chart panel (`btn-toggle-chart`) for numeric label-value result sets alongside 1-click CSV export.
- **1-Click Follow-Up SQL Refinement (`/api/refine`)**: Users can iteratively refine generated SQL (sorting, limits, column changes, extra filters) directly from the result footer bar without re-typing the entire prompt.
- **Custom Database Column & Glossary Notes**: Users can annotate table/column meaning in the UI (`POST /api/database/{db_id}/notes` or Streamlit sidebar) to guide schema understanding on custom SQLite/CSV uploads.

---

## 5. Module File Map

| File | Purpose |
| :--- | :--- |
| `router.py` | `COMPLEX_NATURAL_PATTERNS`, `CONSTRUCT_GUARDS`, `should_force_qwen`, `needs_consensus_mode`, `detect_best_database`, and schema metadata/synonym helpers |
| `sandbox_audit.py` | `create_sqlite_sandbox`, `execute_dry_run` / `execute_dry_run_with_rows`, `_audit_brain1_sql`, `has_range_or_metric_mismatch`, `is_vacuous_range_predicate`, `brain1_token_coverage`, `_constraint_missing_count` |
| `synthesizers.py` | 7 specialized SQL generators (`generate_window_query`, `generate_self_join_query`, `generate_subquery`, `generate_anti_join_query`, `generate_dual_fk_route_query`, `generate_computed_query`, `generate_advanced_sql_query`) and `synthesize_exact_actions` |
| `inference.py` | `BeamHypothesis`, `get_grammar_mask`, `BeamSearchDecoder` orchestration, and backward-compatible re-exports from `router`, `sandbox_audit`, and `synthesizers` |
| `qwen_helper.py` | Offline quantized `Qwen-2.5-Coder-1.5B-SQL-Writer` helper via Ollama with schema/glossary prompting, AST checks, `-- PLAN:` Pass-2 repair, Candidate-#0 execution voting, and `/api/refine` |
| `schema_descriptions.json` | Semantic domain glossary stitched into `qwen_helper.py` prompts for the 9 built-in SQLite databases |
| `server.py` / `static/index.html` | FastAPI backend (`/api/health`, `/api/schemas`, `/api/query`, `/api/refine`, `/api/database/*`, `/api/custom-sql`) and interactive SPA frontend |
| `app.py` / `demo.py` | Streamlit interactive web UI, terminal REPL (`--cli`), and single-prompt CLI demo |
| `database.py` | Built-in 9 relational SQLite schemas + seed data, custom SQLite/CSV import, URI `?mode=ro` read-only runner, and `row_cap=200` interactive query cap |
| `preprocessor.py` | Positional delexicalization, numeric/unit idioms, `NATURAL_SYNONYM_STEMS`, fuzzy schema linking, and `TokenizerVocab` |
| `ast_grammar.py` / `model.py` | `sqlglot` AST compiler/decompiler, FK shortest-path BFS, Relation-Aware Transformer Encoder, and 4-Head AST Decoder |
| `data_generator.py` / `train*.py` | Synthetic data & multi-task training scripts (`train.py`, `train_datasets.py`, `train_sqale.py`, `train_qwen_qlora.py`, `Qwen_SQL_Writer_Kaggle_QLoRA.ipynb`) |
| `test_suite.py` / `eval_250_natural*.py` | 29 unit/security tests, 15 AST round-trip & core suites, 500-testcase structured benchmark, and 250-sample natural-English v1/v2 evaluators |

---

## 6. Repository & Offline Demo Notes

- **Large Checkpoints (`.gitignore`)**: `checkpoints/best_model.pt` (~110 MiB / `115,091,091` bytes) and `checkpoints/qwen_sql_writer/Qwen-2.5-Coder-1.5B-SQL-Writer.Q4_K_M.gguf` (~940 MiB / `986,048,160` bytes) exceed GitHub's 100 MB push limit and are excluded via `.gitignore` (`checkpoints/*.pt`, `checkpoints/**/*.gguf`); distribute them separately (e.g., Git LFS, GitHub Releases, or Hugging Face) when cloning to a fresh machine.
- **Strict Air-Gapped UI**: Dual-Brain inference, Ollama, and SQLite execution run 100% locally offline. [static/index.html](static/index.html) loads Tailwind CSS, Highlight.js, and Google Fonts from CDNs; in a completely disconnected environment without vendoring those assets locally, use `streamlit run app.py` or `python app.py --cli`.
