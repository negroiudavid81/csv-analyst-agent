"""
tools.py – Sandboxed Pandas code execution tool for the CSV Analyst Agent.

The run_pandas_code function is exposed to the Gemini model as a callable tool.
It executes arbitrary Python/Pandas code against the already-loaded DataFrame `df`
in a restricted environment and returns the captured stdout (or a traceback on error).
"""

import contextlib
import io
import traceback

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Module-level DataFrame storage – populated by agent.py at startup.
# ---------------------------------------------------------------------------
_df: pd.DataFrame | None = None


def set_dataframe(df: pd.DataFrame) -> None:
    """Store the DataFrame that run_pandas_code will operate on."""
    global _df
    _df = df


def run_pandas_code(code: str) -> str:
    """Execute Python / Pandas code against the loaded CSV DataFrame.

    The execution environment exposes:
      - ``df``  – the loaded pandas DataFrame
      - ``pd``  – the pandas module
      - ``np``  – the numpy module

    Args:
        code: A string of valid Python code.  Use ``print()`` to produce output.

    Returns:
        Captured stdout (truncated to 2 500 characters), or a traceback string
        if the code raises an exception.
    """
    if _df is None:
        return "ERROR: No DataFrame loaded. Call set_dataframe() before running code."

    local_env: dict = {
        "df": _df,
        "pd": pd,
        "np": np,
    }

    stdout_buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(stdout_buf):
            exec(code, {"__builtins__": __builtins__}, local_env)  # noqa: S102
        output = stdout_buf.getvalue()
    except Exception:  # noqa: BLE001
        output = traceback.format_exc()

    # Truncate to 2 500 characters to stay comfortably within context limits.
    max_chars = 2_500
    if len(output) > max_chars:
        output = output[:max_chars] + f"\n... [output truncated at {max_chars} chars]"

    return output or "(no output produced)"
