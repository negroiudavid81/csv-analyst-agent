"""
test_agent.py – Automated unit and integration tests for the CSV Analyst Agent.

Usage:
    python test_agent.py
"""

import os
import textwrap
import unittest

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types

import agent
import tools


class TestToolsExecution(unittest.TestCase):
    """Fast local unit tests for tools.run_pandas_code (0 API calls)."""

    def setUp(self) -> None:
        self.df = pd.DataFrame(
            {
                "Name": ["Alice", "Bob", "Charlie", "Diana"],
                "Age": [24, 31, np.nan, 42],
                "Fare": [10.5, 50.0, 25.0, 100.0],
                "Survived": [1, 0, 1, 1],
            }
        )
        tools.set_dataframe(self.df)

    def test_basic_calculation_and_stdout_capture(self) -> None:
        code = "print('Mean Fare:', df['Fare'].mean())"
        result = tools.run_pandas_code(code)
        self.assertIn("Mean Fare: 46.375", result)

    def test_missing_value_inspection(self) -> None:
        code = "print(df['Age'].isnull().sum())"
        result = tools.run_pandas_code(code)
        self.assertEqual(result.strip(), "1")

    def test_error_traceback_returned_cleanly(self) -> None:
        code = "print(df['NonExistentColumn'].mean())"
        result = tools.run_pandas_code(code)
        self.assertIn("KeyError", result)
        self.assertIn("NonExistentColumn", result)

    def test_output_truncation_limit(self) -> None:
        code = "print('A' * 5000)"
        result = tools.run_pandas_code(code)
        self.assertLessEqual(len(result), 2600)


class TestEndToEndAgent(unittest.TestCase):
    """Integration tests running real multi-turn loops against sample.csv."""

    @classmethod
    def setUpClass(cls) -> None:
        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key or not os.path.exists("sample.csv"):
            raise unittest.SkipTest("Requires GEMINI_API_KEY in .env and sample.csv")

        cls.client = genai.Client(api_key=api_key)
        cls.df = agent.load_csv("sample.csv")
        cls.system_prompt = agent.build_system_prompt(cls.df, "sample.csv")
        cls.model = agent.MODEL

    def ask_agent(self, question: str, max_steps: int = 6) -> tuple[str, int, bool]:
        """Run a single question through the ReAct loop and return (answer, steps, saw_error)."""
        contents: list[types.ContentUnion] = [
            types.Content(role="user", parts=[types.Part(text=question)])
        ]
        saw_error = False

        for step in range(1, max_steps + 1):
            response = self.client.models.generate_content(
                model=self.model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=self.system_prompt,
                    tools=[tools.run_pandas_code],
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(
                        disable=True
                    ),
                ),
            )
            contents.append(response.candidates[0].content)

            if response.function_calls:
                for fc in response.function_calls:
                    tool_result = tools.run_pandas_code(fc.args.get("code", ""))
                    if "Error" in tool_result or "Traceback" in tool_result:
                        saw_error = True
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
            else:
                return (response.text or "", step, saw_error)

        return ("MAX_STEPS_REACHED", max_steps, saw_error)

    def test_ground_truth_survival_rate(self) -> None:
        expected_rate = f"{self.df['Survived'].mean() * 100:.1f}"
        answer, steps, _ = self.ask_agent(
            "What percentage of passengers survived? Round to 1 decimal place."
        )
        self.assertGreaterEqual(steps, 2)
        self.assertIn(expected_rate, answer)

    def test_self_correction_on_missing_column(self) -> None:
        answer, steps, _ = self.ask_agent(
            "Calculate the mean of the column 'Annual_Salary'."
        )
        self.assertNotEqual(answer, "MAX_STEPS_REACHED")
        self.assertTrue(
            any(word in answer.lower() for word in ["not", "exist", "found", "available"])
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)