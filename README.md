# AI Engineering Take-Home: Portfolio Analytics Agent

## Overview

Build a simple AI agent that can answer questions about portfolio data. The agent should be able to understand natural language questions and either query a database or calculate basic portfolio metrics.

> **Solution implemented:** see [Solution Implementation](#solution-implementation) at the bottom of this file for setup, architecture, usage examples, and evaluation results.

## What You'll Build

1. **SQL Query Tool**: Convert questions like "How many portfolios do we have?" into SQL queries.
2. **Exposure Calculator Tool**: Given a portfolio, calculate sector exposures. You will need to combine weights of each holding in a portfolio with the respective sector of that security, so that given a portfolio your calculator can output percentage exposures to each sector. Ignore bond holdings for this calculation, only consider the equities in the portfolio.
3. **Portfolio Agent**: A command-line agent that can choose one of the above tools to answer a user query.
4. **Agent Evaluator**: A command-line script that uses the given ground truth dataset, runs each question through the agent, and confirms whether the generated response matches the expected true answer.

## Provided Materials
✅ **Sample data** - CSV files with portfolio related information under `data/`  
✅ **Database schema** - See `database_schema.sql`  
✅ **Suggested libraries** - see `requirements.txt`   
✅ **Ground Truth Dataset** - see `ground_truth_dataset.json` 

## Getting Started

### Step 1: Environment Setup
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Get API key from Google AI Studio (https://ai.google.dev/gemini-api/docs)

# 3. Create a script to load your in-memory DB with the provided schema & data
```

### Step 2: Understand the Data
- Explore the CSV files in the `data/` folder
- Look at `database_schema.sql` to understand table relationships
- Run a few test queries on the database
- Understand the evaluation Q&A in the `ground_truth_dataset.json` file

### Step 3: Build Your Agent

**Start Simple:**
```python
# Basic structure - build on this
class PortfolioAgent:
    def __init__(self):
        self.db_connection = sqlite3.connect('portfolio_database.db')
    
    def answer_question(self, question):
        # Your logic here
        pass
```

**Key Implementation Tips:**
- Start with hardcoded SQL for a few questions to test your setup
- Add Gemini API integration once basic structure works
- Focus on getting a few questions working well before expanding
- Test frequently with the evaluation questions

### Step 4: Evaluation
Create a simple script to test your agent against the ground truth questions.

## Technical Hints

### Database Connection
```python
import sqlite3
db_path = 'portfolio_database.db'
conn = sqlite3.connect(db_path)
```

### Gemini API Usage
```python
import google.generativeai as genai
genai.configure(api_key=os.getenv('GEMINI_API_KEY'))
model = genai.GenerativeModel('gemini-pro')
```

## Common Pitfalls to Avoid

1. **Don't overthink the architecture** - Start simple and add complexity gradually
2. **Test early and often** - Verify each piece works before moving on
3. **Focus on accuracy first** - Get basic functionality working before optimizing
4. **Handle errors gracefully** - Add try/catch blocks around database operations
5. **Read the data first** - Understand the portfolio data structure before coding

## Optional Enhancements 

- Use parameterized queries to prevent SQL injection (SQL Safety)
- Validate queries before execution (SQL Safety)
- Handle database errors gracefully (SQL Safety)
- Add logging to track what your agent is doing
- Add basic input validation and error messages
- Implement caching for repeated queries
- Provide a graphical interface via Streamlit
- Leverage RAG or GraphRAG to find the right metadata related to the user question to be used in the context.
- Convert the agent to a production ready REST API
- Support concurrent query handling from multiple users
- Improve evaluation to favor queries that are more performant (e.g. ones that have lower logical i/o)
- Handle and evaluate hybrid questions that require both tools to be used together

## Deliverables

1. **Working agent** that can answer questions via command line
2. **Evaluation script** that tests against the ground truth questions
3. **Brief documentation** explaining how to run your solution (can include design diagrams)
4. **Clean code** with basic error handling


Don't worry about perfect accuracy - focus on building something that works and shows good engineering practices!

---

# Solution Implementation

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) configure Gemini
# Windows PowerShell:
$env:GEMINI_API_KEY = "your-key-from-google-ai-studio"
# macOS/Linux:
# export GEMINI_API_KEY="your-key-from-google-ai-studio"

# 3. Open the dashboard (run from the project folder)
python -m streamlit run streamlit_app.py

# 4. Ask a question from the CLI
python agent.py "How many portfolios do we have in total?"

# 5. Interactive mode
python agent.py --interactive

# 6. Run the ground-truth evaluation
python evaluate.py
```

> If `streamlit run streamlit_app.py` fails with "command not found" / "is not
> recognized", use `python -m streamlit run streamlit_app.py` instead. That happens
> when Streamlit is installed with `pip install --user`, which puts the
> `streamlit` executable in a Scripts folder that is not on your PATH. Running
> `python streamlit_app.py` also works: it relaunches itself through Streamlit.

The agent is fully usable **without an API key**: it falls back to a deterministic
intent planner that covers the ground-truth question patterns. With a key, Gemini
selects the tool and writes the SQL, and the agent automatically falls back if the
API or the generated SQL fails.

Supported environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `GEMINI_API_KEY` | unset | Google AI Studio key. `GOOGLE_API_KEY` is also accepted. |
| `GEMINI_MODEL` | `gemini-3.6-flash` | Gemini model used by the planner. |

A `.env` file next to `agent.py` is loaded automatically when `python-dotenv` is
installed.

## Files

| File | Purpose |
| --- | --- |
| `database.py` | Builds an in-memory SQLite database from `database_schema.sql` and `data/*.csv`, provides safe query helpers, and resolves portfolio names (including fuzzy names such as "international equity"). |
| `tools.py` | `SQLQueryTool` (SQL validation/execution/formatting) and `ExposureCalculatorTool` (equity-only sector exposures). |
| `agent.py` | `PortfolioAgent` (Gemini planner + deterministic fallback + caching) and the command-line interface. |
| `evaluate.py` | Runs all questions from `ground_truth_dataset.json`, compares structured results, and prints a pass/fail summary. |

Everything else is the provided assignment material (`data/`, `database_schema.sql`,
`ground_truth_dataset.json`, `requirements.txt`).

For a plain-language walkthrough of every file, the request flow, and
troubleshooting, see [PROJECT_GUIDE.md](PROJECT_GUIDE.md).

## Architecture

```text
data/*.csv + database_schema.sql
              |
              v
     PortfolioDatabase (SQLite, in-memory)
              |
     +--------+---------+
     |                  |
 SQLQueryTool    ExposureCalculatorTool
     |                  |
     +--------+---------+
              |
        PortfolioAgent
   (Gemini planner or deterministic fallback)
              |
      agent.py CLI / evaluate.py
```

The planner returns exactly one of:

```json
{"tool": "sql_query", "sql": "SELECT ..."}
```

```json
{"tool": "exposure_calculator", "portfolio_name": "Tech Innovation Fund"}
```

## How It Works

### 1. SQL Query Tool

- Gemini receives the schema, known portfolios/sectors, data notes, and few-shot examples.
- The generated SQL is validated before execution:
  - only a single `SELECT` or `WITH` statement;
  - comments, multiple statements, and write/DDL keywords are rejected;
  - the connection is opened with `PRAGMA query_only = ON` as a second line of defence;
  - an outer `LIMIT` is added when the query does not have one.
- If SQL execution fails, the error is sent back to Gemini once for a repair attempt.
- Database errors and invalid queries are returned as friendly agent errors rather
  than tracebacks.
- Results are returned as structured `columns` + `rows` (used by the evaluator) and
  as a readable table/value for the CLI.

### 2. Exposure Calculator Tool

The calculator combines each equity holding's `current_weight` with its security's
sector, then normalizes the result to the portfolio's equity sleeve:

```text
sector exposure % = sum(weights of equity holdings in sector)
                    ---------------------------------------- x 100
                    sum(weights of all equity holdings)
```

- Bond holdings are excluded from both the numerator and the denominator.
- Percentages therefore add up to 100% for the equity portion of the portfolio.
- Raw portfolio weights (with bonds included in the denominator) are also returned
  in the structured result and shown with `--verbose`.
- If `current_weight` is missing for a dataset, the tool falls back to market value
  (`quantity * current_price`) and labels the result accordingly.
- Portfolio names are resolved case-insensitively and fuzzily, so "international
  equity" resolves to "International Equity Fund".

Example for the International Equity Fund:

```text
Energy: 38.00%
Technology: 36.00%
Automotive: 15.00%
Consumer Staples: 11.00%
```

### 3. Deterministic Fallback Planner

When Gemini is unavailable (or `--no-llm` is used), a small intent router handles
the common question shapes in the dataset and several nearby variations:

- portfolio counts, active/passive portfolio lists;
- securities in a sector;
- AUM totals and AUM by risk level;
- top-N holdings by cost basis;
- average prices by sector;
- sector value as a percentage of portfolio value;
- portfolios with more than N sectors and their diversification ratios;
- holdings/value/holdings-list questions for a named portfolio;
- sector exposures for a named portfolio.

This keeps the solution testable offline and makes the evaluator reproducible.

### 4. Evaluator

For each ground-truth question the evaluator:

1. Runs the question through the same `PortfolioAgent` used by the CLI.
2. For `text2sql` questions, executes the ground-truth SQL and compares the
   agent's **structured result** (not the SQL text) to the expected result:
   - `single_value`: scalar comparison;
   - `list`: unordered value-set comparison;
   - `table`: row-set comparison, matching shared column names where projections
     differ, with numeric tolerance for rounded values.
3. For exposure questions, independently calculates the expected equity-only
   sector exposures from the database and compares them to the agent's breakdown
   (tolerance: 0.11 percentage points).
4. Prints per-question PASS/FAIL details and a summary; exits non-zero if any
   question fails.

Because the ground-truth dataset does not include numeric exposure values, the
evaluator computes the reference breakdown directly from `holdings.current_weight`
using a separate SQL query.

## Usage Examples

```bash
# Text-to-SQL
python agent.py "How many portfolios do we have in total?"
python agent.py "What are the names of all active portfolios?"
python agent.py "Show me the top 5 holdings by cost basis in the Growth Equity Fund"
python agent.py "Find portfolios that have holdings in more than 5 different sectors"

# Exposure calculator
python agent.py "What are the sector exposures for the Tech Innovation Fund?"
python agent.py "Calculate the sector exposure breakdown for international equity"

# Useful flags
python agent.py --no-llm "How many portfolios do we have in total?"   # force fallback
python agent.py --json "How many portfolios do we have in total?"     # structured JSON
python agent.py --verbose "What are the sector exposures for the Balanced Portfolio?"
python agent.py --interactive                                          # chat loop
```

## Evaluation

```bash
# Uses Gemini when GEMINI_API_KEY is set; otherwise uses the fallback planner
python evaluate.py

# Force the deterministic planner (no API calls)
python evaluate.py --no-llm

# Machine-readable output
python evaluate.py --json --output eval_results.json

# Include SQL and agent notes
python evaluate.py --verbose
```

Offline result on the provided dataset:

```text
Planner: deterministic fallback
...
Summary: 10/10 passed (100.0% accuracy), 0 failed.
```

All ten questions pass with `--no-llm`; with a key configured the same evaluator
runs the Gemini path and falls back per-question if needed.

## Design Decisions

- **In-memory database by default.** No setup or generated database file is needed;
  the schema and CSVs are loaded on each run. `PortfolioDatabase(db_path=...)`
  supports a file path if persistence is desired.
- **LLM optional, not required.** The assignment's core behaviour is deterministic
  and testable offline; Gemini adds open-ended natural-language coverage.
- **Result-based evaluation.** Comparing structured results instead of SQL strings
  allows different but equivalent queries to pass.
- **Safety first.** Read-only validation, forbidden-keyword checks, a query-only
  SQLite connection, row limits, and graceful error handling are built into the
  SQL tool.
- **Fuzzy portfolio resolution.** Questions often omit "Fund" or use lowercase;
  exact, normalized, substring, and token-coverage matching are tried in order.
- **Small footprint.** Four Python modules, standard-library SQLite, and optional
  `google-genai`/`python-dotenv` dependencies. No framework or build step.

## Limitations / Possible Extensions

- The fallback planner handles common intents, not arbitrary natural language;
  Gemini is needed for fully open-ended questions.
- Sector exposures use the stored `holdings.current_weight`. If those weights are
  stale, the exposure reflects the stored data rather than live market values.
- Each question uses one tool. Hybrid questions that require SQL plus the exposure
  calculator together are left as a possible extension (as suggested in the
  assignment's optional enhancements).
- Optional Streamlit/REST/RAG extensions were intentionally not added to keep the
  solution small and focused on the required deliverables.