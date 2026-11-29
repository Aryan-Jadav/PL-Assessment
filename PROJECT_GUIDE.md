# Project Guide

A short map of every file in this repository: what it does, how it works, and what
you need to know to run or change it.

The project is a **Portfolio Analytics Agent**: you ask a question in plain English,
the agent picks a tool (SQL or a sector-exposure calculator), runs it against an
in-memory SQLite database built from `data/*.csv`, and returns a structured answer.
It is usable from the **Streamlit dashboard**, the **command line**, or the
**evaluator**.

---

## Quick start

Run everything from the project folder:

```bash
pip install -r requirements.txt
python -m streamlit run streamlit_app.py  # dashboard (recommended)
python agent.py "How many portfolios do we have in total?"   # CLI
python evaluate.py --no-llm               # ground-truth check
```

Use `python -m streamlit` rather than bare `streamlit`: it works even when the
`streamlit` executable is not on PATH, which is common on Windows after
`pip install --user`. `python streamlit_app.py` also works — the file detects that
it was started outside Streamlit and relaunches itself with `streamlit run`.

**Do not** run it as `python streamlit_app.py` on an old copy, and never open the
file with a plain Python invocation expecting a UI: scripts rendered outside
Streamlit cannot use `session_state` and print `missing ScriptRunContext` warnings.

No API key is required. Without `GEMINI_API_KEY` the agent uses a deterministic
fallback planner that covers the evaluation questions.

---

## File map

| File | Role |
| --- | --- |
| `streamlit_app.py` | Chat dashboard (UI only). |
| `agent.py` | The agent: planner, tool routing, cache, CLI. |
| `tools.py` | The two tools: SQL runner and exposure calculator. |
| `database.py` | Builds and queries the SQLite database; resolves portfolio names. |
| `evaluate.py` | Scores the agent against the ground truth. |
| `database_schema.sql` | Table definitions (DDL) and foreign keys. |
| `data/*.csv` | The sample dataset, one file per table. |
| `ground_truth_dataset.json` | 10 reference questions with expected results. |
| `requirements.txt` | Python dependencies (LLM SDK optional, Streamlit, pandas). |
| `.env.example` | Template for `GEMINI_API_KEY` / `GEMINI_MODEL`. |
| `README.md` | Assignment brief plus the solution write-up. |
| `PROJECT_GUIDE.md` | This file. |
| `.gitignore` | Keeps `.env`, caches, and build output out of git. |

---

## `streamlit_app.py` — the dashboard

The only file that imports Streamlit. It contains **no business logic**: every
answer comes from `PortfolioAgent`, so the UI and the CLI always agree.

How it works:

1. **Caching.** `@st.cache_resource` keeps one `PortfolioAgent` (and its SQLite
   connection) alive across reruns. `@st.cache_data` loads table counts once.
   Launch it with `python -m streamlit run streamlit_app.py`.
2. **Sidebar settings.** Toggle Gemini on/off, paste an API key (or leave blank to
   use `.env`), edit the model name, and see whether the agent is in LLM or offline
   mode. Also: dataset counts, clickable example questions, and Clear chat /
   Clear cache / Reload agent buttons.
3. **Chat flow.** `st.chat_input` → `ask()` appends the question to
   `st.session_state.messages` → `agent.answer_question()` → the structured
   response is stored and re-rendered on every rerun, so history survives
   interactions.
4. **Rendering by tool type** (`render_response`):
   - `sql_query` with one value → a metric card; several rows → a table.
   - `exposure_calculator` → a bar chart plus a table.
   - errors → a red error box, never a traceback.
   - a **Details** expander shows the tool, source (`Gemini`/`Fallback`), latency,
     the SQL that ran, and bond-inclusive raw weights.
5. **Defensive UI.** If the agent cannot start, the app stops with a readable
   message instead of crashing.

---

## `agent.py` — the agent and its CLI

`PortfolioAgent.answer_question(question)` is the single entry point used by the
dashboard, CLI, and evaluator. It returns a dict with `answer`, `tool`, `sql`,
`columns`, `rows`, `data`, `source`, `latency_ms`, `notes`, `error`.

Request flow:

```text
question
  → validate / normalize / answer cache lookup
  → Gemini planner (if enabled) ──fails──┐
  → deterministic fallback planner       │
  → tool execution                       │
  → structured response ←────────────────┘
```

- **Gemini planner.** Sends the schema, portfolio names, sector names, data notes,
  and few-shot examples, then asks for **one JSON object**:
  `{"tool": "sql_query", "sql": "..."}` or
  `{"tool": "exposure_calculator", "portfolio_name": "..."}`.
  The user's question is marked as untrusted data to reduce prompt injection.
- **Self-repair.** If the generated SQL fails, the error is sent back to Gemini once
  for a corrected query.
- **Fallback planner.** A small regex/intent router that handles the common question
  shapes: portfolio counts and lists, AUM (optionally by risk level), securities in a
  sector, top-N holdings by cost basis, average price by sector, sector share of
  portfolio value, diversification over N sectors, holdings/value for a named
  portfolio, and exposure questions. It is what makes the project runnable and
  testable offline.
- **Portfolio/sector/symbol detection.** Fuzzy matching (see `database.py`) lets
  "international equity" resolve to "International Equity Fund".
- **Caching.** Answers are cached per agent instance (case-insensitive question);
  `clear_cache()` empties it.
- **CLI.** `python agent.py "question"`, `--interactive`, `--no-llm`, `--model`,
  `--no-cache`, `--max-rows`, `--json`, `--verbose`. It also accepts piped
  questions, one per line, and exits non-zero on error.

---

## `tools.py` — the two tools

Both return the same `ToolResponse` dataclass, so the agent treats them uniformly.

### `SQLQueryTool`

- `validate_read_only_sql()` rejects empty input, multiple statements, comments,
  anything that does not start with `SELECT`/`WITH`, and write/DDL keywords
  (`INSERT`, `DROP`, `PRAGMA`, `ATTACH`, …).
- Adds an outer `LIMIT` (default 200) when the query has none.
- Returns columns + rows (for the evaluator) and a readable answer (for humans) via
  `format_result()`.

### `ExposureCalculatorTool`

- Keeps only **equity** holdings (`asset_type = 'Stock'`); bonds have no sector.
- Sums `holdings.current_weight` per sector, then divides by the total equity weight
  so exposures add up to **100% of the equity sleeve**.
- If weights are missing/zero it falls back to market value
  (`quantity * current_price`) and labels the result accordingly.
- Also returns `raw_portfolio_weights` (bonds included in the denominator), the
  equity/bond split, and per-sector holding counts.

---

## `database.py` — data layer

- `PortfolioDatabase()` opens SQLite (in memory by default), runs
  `database_schema.sql`, then loads each `data/<table>.csv` into its matching table.
  Tables are loaded in schema order so foreign keys resolve.
- Values are converted to the column type declared in the schema (int, float, text);
  empty/`NULL`/`NaN` cells become `NULL`.
- `PRAGMA foreign_keys = ON` during load, then `PRAGMA query_only = ON`, so even a
  bad query cannot modify data.
- `execute(sql, params)` → `(columns, rows)` and wraps `sqlite3` errors in
  `DatabaseError`.
- `fetch_portfolios()` returns portfolio metadata (cached).
- `find_portfolio()` / `find_portfolio_in_text()` resolve names in this order:
  exact → normalized exact → substring → token coverage, ignoring filler words
  ("fund", "portfolio", "the", …). This is what makes loose phrasing work.
- Pass `db_path="some.db"` for a persistent file database; an already-populated file
  is reused instead of reloaded.

---

## `evaluate.py` — evaluation

Runs every question in `ground_truth_dataset.json` through the same agent the app
uses, then compares **results, not SQL text**:

- `text2sql` questions: executes the ground-truth SQL and compares with the agent's
  output using the declared `expected_result_type`:
  - `single_value` — scalar match (numeric tolerance 0.02);
  - `list` — same values, order-independent;
  - `table` — same rows, matching shared column names so different projections
    still pass.
- `exposure_calculator` questions: recomputes the reference exposures directly from
  the database and compares (tolerance 0.11 percentage points).

It prints PASS/FAIL per question plus a summary, and exits non-zero if anything
fails. Flags: `--no-llm`, `--model`, `--json`, `--output`, `--verbose`,
`--ground-truth`. Current offline result: **10/10 passed**.

---

## Data and configuration

### `database_schema.sql` + `data/*.csv`

Nine tables: `portfolios`, `securities`, `sectors`, `holdings`, `transactions`,
`benchmarks`, `historical_prices`, `portfolio_performance`, `risk_metrics`.
Each CSV is named after its table and is loaded automatically — add a table by
adding both the DDL and the CSV.

Key relationships: `portfolios → holdings ← securities → sectors`, with
`securities.asset_type` being `Stock` or `Bond` and only stocks having a
`sector_id`. The shipped data covers 13 portfolios, 30 securities, 95 holdings, and
10 sectors.

### `ground_truth_dataset.json`

Ten questions with an `id`, `type` (`text2sql` or `exposure_calculator`),
`difficulty`, and `ground_truth` (`sql_query` + `expected_result_type`, or
`parameters.portfolio_name`). Extend it to test new behaviour.

### Environment

| Variable | Default | Purpose |
| --- | --- | --- |
| `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) | unset | Enables Gemini planning. Unset = offline fallback. |
| `GEMINI_MODEL` | `gemini-3.6-flash` | Gemini model for the planner. |

Copy `.env.example` to `.env` to configure; `python-dotenv` loads it automatically
if installed. You can also type a model name in the dashboard sidebar to switch
models without editing files.

---

## Common tasks

| I want to… | Do this |
| --- | --- |
| Ask a question | `python -m streamlit run streamlit_app.py`, then type in the chat box |
| Force offline mode | Sidebar toggle off, or `--no-llm` on the CLI |
| Use a different model | Sidebar **Model** field, or set `GEMINI_MODEL` |
| See the SQL behind an answer | Open the **Details** expander in the chat message |
| Re-score after changes | `python evaluate.py --no-llm` |
| Add data | Add a CSV to `data/` matching a table in the schema |
| Add a question type | Extend `_fallback_sql()` in `agent.py` (and/or the planner prompt) |

---

## Troubleshooting

- **`streamlit: command not found` / "is not recognized as an internal or external
  command"** — Streamlit is installed but its launcher isn't on PATH (typical with
  `pip install --user`, e.g. `%APPDATA%\Roaming\Python\Python314\Scripts`). Either
  run `python -m streamlit run streamlit_app.py`, or add that `Scripts` folder to
  your user PATH and open a new terminal.
- **Warnings like `missing ScriptRunContext!` and `Session state does not function
  when running a script without streamlit run`, and no browser tab opens** — you
  launched the file as a normal script. Use one of the two commands above; the file
  now relaunches itself so this case is handled automatically.
- **`Error: Invalid value: File does not exist: streamlit_app.py`** — you are in the
  wrong directory; `cd` to the folder containing `streamlit_app.py` first.
- **`ModuleNotFoundError: No module named 'streamlit'`** — the dependencies were
  installed for a different Python (e.g. a virtualenv, or `py` vs `python`). Install
  with the same interpreter you launch: `python -m pip install -r requirements.txt`.
- **Port already in use** — pick another port:
  `python -m streamlit run streamlit_app.py --server.port 8502`.
- **Browser does not open** — Streamlit prints a Local URL; open it manually.
- **"Gemini ready" never appears** — no key found, or `google-genai` is not
  installed. The agent still answers via the fallback planner; the sidebar explains
  which case applies.
- **Answers look like the offline planner even with a key** — the Gemini call
  failed (bad key, unknown model, quota/503). The **Details** expander lists the
  reason under notes, and the agent falls back instead of erroring.
- **Model not found (404)** — model names change over time; pick another from
  Google's model list in the sidebar or `GEMINI_MODEL`.
- **Portfolio not recognized** — name it more specifically; the sidebar and error
  message list the valid portfolios.
- **Database errors** — check that `data/` and `database_schema.sql` are present and
  that CSV headers match the table columns.
