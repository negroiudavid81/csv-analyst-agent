"""
agent.py – CSV Data Analyst Agent powered by Gemini.

Usage:
    python agent.py [path/to/file.csv]

If no CSV path is provided, defaults to sample.csv in the working directory.
"""

import os
import sys
import textwrap

import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types

import tools

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL = "gemini-3.5-flash-lite"  # Fastest & best for free-tier rate limits
MAX_STEPS = 6  # Maximum turns in the tool-calling loop

# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------
# Load environment variables from .env (if present) before reading the API key.
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    sys.exit(
        "ERROR: GEMINI_API_KEY not found.\n"
        "Copy .env.example → .env and add your key."
    )

client = genai.Client(
    api_key=api_key,
    http_options={"timeout": 30_000},  # Fail cleanly after 30 seconds instead of hanging
)


def load_csv(path: str) -> pd.DataFrame:
    """Load a CSV file from disk and register it with the tools module.

    Exits the process if the file does not exist. The loaded DataFrame is
    stored in `tools` so `run_pandas_code` can reference it as `df`.
    """
    if not os.path.exists(path):
        sys.exit(f"ERROR: CSV file not found: {path!r}")
    df = pd.read_csv(path)
    tools.set_dataframe(df)
    return df


def build_system_prompt(df: pd.DataFrame, csv_path: str) -> str:
    """Construct the system prompt with dataset metadata and execution rules.

    Embeds shape, column dtypes, and the first 3 rows so the model can write
    accurate Pandas expressions without needing an initial inspection call.
    """
    shape_info = f"{df.shape[0]} rows × {df.shape[1]} columns"
    dtypes_str = df.dtypes.to_string()
    head_str = df.head(3).to_string()

    return textwrap.dedent(f"""
        You are an expert data analyst.  The user has loaded a CSV file.

        File   : {csv_path}
        Shape  : {shape_info}

        Column dtypes:
        {dtypes_str}

        First 3 rows:
        {head_str}

        You have access to the `run_pandas_code` tool.  Use it to run Python /
        Pandas code against the DataFrame `df`.  Always use print() to surface
        results.  Explain your findings clearly after each tool call.

        Rules:
        - Only use `df`, `pd`, and `np` inside code snippets.
        - Never import additional libraries.
        - Provide concise, insightful analysis.
    """).strip()


def build_tool_config() -> tuple[list, types.GenerateContentConfig]:
    """Build a GenerateContentConfig with automatic function calling disabled.

    Disabling AFC lets `run_agent` intercept tool calls, display the generated
    code, and execute `run_pandas_code` explicitly on each step.
    """
    tool_config = types.GenerateContentConfig(
        tools=[tools.run_pandas_code],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(
            disable=True
        ),
    )
    return tool_config


def print_separator(label: str = "") -> None:
    """Print a 70-character horizontal divider, optionally centered on `label`."""
    width = 70
    if label:
        side = (width - len(label) - 2) // 2
        print(f"\n{'─' * side} {label} {'─' * side}")
    else:
        print(f"\n{'─' * width}")


def run_agent(system_prompt: str) -> None:
    """Run the interactive REPL and bounded multi-step tool-calling loop.

    Each user question starts a fresh conversation history and allows up to
    `MAX_STEPS` model/tool round-trips before returning to the prompt.
    """
    tool_config = build_tool_config()

    print_separator("CSV Analyst Agent")
    print("Type your question and press Enter.  Type 'quit' or 'exit' to stop.\n")

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit", "q"}:
            print("bye")
            break

        # Start a fresh conversation history for each top-level user question.
        contents: list[types.ContentUnion] = [
            types.Content(
                role="user",
                parts=[types.Part(text=user_input)],
            )
        ]

        print()

        for step in range(1, MAX_STEPS + 1):
            print_separator(f"Step {step}")

            # Disable automatic function calling so we can log and run tools manually.
            response = client.models.generate_content(
                model=MODEL,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    tools=[tools.run_pandas_code],
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(
                        disable=True
                    ),
                ),
            )

            # Append the model's turn (including any function call parts) to history.
            contents.append(response.candidates[0].content)

            if response.function_calls:
                for fc in response.function_calls:
                    code_snippet = fc.args.get("code", "")
                    print(f"[Tool call] run_pandas_code()")
                    print("Code:")
                    print(textwrap.indent(code_snippet, "  │ "))

                    tool_result = tools.run_pandas_code(code_snippet)

                    print_separator("Tool output")
                    print(tool_result)

                    # Return tool output as a user turn so the model sees it on the next step.
                    contents.append(
                        types.Content(
                            role="user",
                            parts=[
                                types.Part.from_function_response(
                                    name=fc.name,
                                    response={"result": tool_result},
                                )
                            ],
                        )
                    )

            if response.text:
                print_separator("Agent")
                print(response.text)

            # Stop the step loop once the model answers without requesting more tools.
            if not response.function_calls:
                break

        else:
            # Runs only when the loop exhausts MAX_STEPS without breaking.
            print_separator("Note")
            print(f"Reached maximum steps ({MAX_STEPS}).  Stopping loop.")

        print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    """Parse CLI arguments, load the target CSV, and start the agent loop."""
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "sample.csv"

    print(f"Loading CSV: {csv_path} …")
    df = load_csv(csv_path)
    print(f"Loaded {df.shape[0]} rows × {df.shape[1]} columns.\n")

    system_prompt = build_system_prompt(df, csv_path)
    run_agent(system_prompt)


if __name__ == "__main__":
    main()
