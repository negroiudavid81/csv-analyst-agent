# CSV Analyst Agent

An interactive command-line agent that lets you ask natural-language questions about any CSV file. It uses **Gemini** (via the `google-genai` SDK) with a manual tool-calling loop, executing Pandas/NumPy code against your data to produce answers.

---

## Project Structure

```
csv-analyst-agent/
├── .env.example   # API key template  (copy → .env)
├── .gitignore
├── agent.py       # Main entry point – runs the interactive chat loop
├── tools.py       # Sandboxed run_pandas_code() tool
├── sample.csv     # Demo CSV (Titanic excerpt)
└── README.md
```

---

## Prerequisites

- Python 3.11 or newer
- A [Google AI Studio](https://aistudio.google.com/) API key with access to Gemini

---

## Installation

### 1 · Clone / enter the project directory

```bash
cd csv-analyst-agent
```

### 2 · Create and activate a virtual environment

```bash
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# macOS / Linux
python -m venv .venv
source .venv/bin/activate
```

### 3 · Install dependencies

```bash
pip install google-genai pandas numpy python-dotenv
```

### 4 · Configure your API key

```bash
# Copy the template
copy .env.example .env        # Windows
cp  .env.example .env         # macOS / Linux
```

Then open `.env` and replace `your_api_key_here` with your real Gemini API key:

```
GEMINI_API_KEY=AIza...
```

---

## Running the Agent

### Default (uses `sample.csv`)

```bash
python agent.py
```

### With a custom CSV file

```bash
python agent.py path/to/your/data.csv
```

---

## Example Session

```
Loading CSV: sample.csv …
Loaded 10 rows × 12 columns.

──────────────────────── CSV Analyst Agent ────────────────────────
Type your question and press Enter.  Type 'quit' or 'exit' to stop.

You: What is the survival rate by passenger class?

──────────────────────────── Step 1 ───────────────────────────────
[Tool call] run_pandas_code()
Code:
  │ print(df.groupby("Pclass")["Survived"].mean().round(3))

────────────────────────── Tool output ────────────────────────────
Pclass
1    1.000
2    1.000
3    0.333
Name: Survived, dtype: float64

─────────────────────────── Agent ─────────────────────────────────
In this sample the survival rate is 100 % for 1st and 2nd class
passengers and around 33 % for 3rd class — consistent with the
well-known Titanic pattern of wealthier passengers having greater
access to lifeboats.
```

---

## How it Works

| Component | Role |
|-----------|------|
| `agent.py` | Loads the CSV, builds a system prompt containing `df.shape`, `df.dtypes`, and `df.head(3)`, then runs a **manual** tool-calling loop (≤ 6 steps) |
| `tools.py` | Exposes `run_pandas_code(code)` — executes code in a restricted `{"df", "pd", "np"}` environment, captures stdout, and truncates output to 2 500 chars |
| Gemini model | Decides when to call the tool and synthesises a final natural-language answer |

> **Safety note:** `run_pandas_code` restricts available names to `df`, `pd`, and `np`. No network access or file I/O is available inside tool-executed code.

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `GEMINI_API_KEY not found` | Make sure `.env` exists and contains the key |
| `CSV file not found` | Pass the correct path: `python agent.py data/myfile.csv` |
| `ModuleNotFoundError` | Ensure you activated the venv and ran `pip install …` |
