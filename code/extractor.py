"""
GenAI Interview Task: Key Information Extractor

Candidate task:
This script uses an LLM to extract structured information from unstructured text.

Your task is to add suitable evaluation metrics where indicated.
For example, you may want to evaluate:
- valid JSON rate
- schema validity
- field-level accuracy
- partial credit / weighted field score
- missing value handling

This starter version intentionally does NOT include evaluation metrics.
"""

import os
import re
import json
from collections import Counter
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from groq import Groq

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

MODEL_NAME = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
DATA_FILE = Path("data") / "Test_Data.csv"
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

# This is set to 1 by default to keep the task quick and cheap.
# Candidates may choose to increase this if they want to evaluate consistency.
CONSISTENCY_RUNS = int(os.getenv("CONSISTENCY_RUNS", "1"))

REQUIRED_FIELDS = ["person", "date", "action"]


# ---------------------------------------------------------------------
# Client setup
# ---------------------------------------------------------------------

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError(
        "GROQ_API_KEY is not set. Please set it as an environment variable before running this script."
    )

client = Groq(api_key=api_key)


# ---------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------

# Expected input file: data/Test_Data.csv
# Expected columns:
# - text
# - expected_person
# - expected_date
# - expected_action

df = pd.read_csv(DATA_FILE)


# ---------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------

def clean_json_output(output: str) -> str:
    """
    Cleans common LLM formatting issues.

    Even when asked for JSON only, models sometimes return markdown fences
    like ```json ... ```. This function removes those if present.
    """

    output = str(output).strip()
    output = re.sub(r"^```(?:json)?", "", output).strip()
    output = re.sub(r"```$", "", output).strip()
    return output


def parse_json_object(output: str) -> tuple[dict, bool]:
    """
    Attempts to parse a JSON object from an LLM output.

    Returns:
    - parsed object as a dictionary
    - True/False flag indicating whether parsing was successful
    """

    cleaned = clean_json_output(output)

    try:
        return json.loads(cleaned), True
    except json.JSONDecodeError:
        # Fallback: try to extract the first JSON-looking object
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)

        if match:
            try:
                return json.loads(match.group(0)), True
            except json.JSONDecodeError:
                pass

    return {}, False




# ---------------------------------------------------------------------
# Extraction function
# ---------------------------------------------------------------------

def extract_information(text: str) -> dict:
    """
    Asks the LLM to extract structured fields from text.

    The model is asked to return JSON. This is common in production GenAI
    pipelines because downstream systems often need structured outputs.
    """

    system_prompt = """
You are a precise information extraction assistant.

You extract structured information from short unstructured notes, updates,
messages, or meeting snippets.

Extract exactly these fields:
- person: the person responsible for the action, or the main person mentioned
- date: the date, deadline, time, or time period associated with the action
- action: the specific action, task, decision, or event described

Rules:
- Return ONLY valid JSON.
- Do not include markdown.
- Do not include any text before or after the JSON.
- Preserve the wording of dates/times as written where possible.
- Preserve enough detail in the action to make it useful.
- If a field is missing, return null.
- Do not infer information that is not present.
- If multiple people are mentioned, choose the person most directly responsible for the action.
- If multiple dates are mentioned, choose the date most directly linked to the action.
- Generate a confidence value between 0-1 to show any uncertainty about the extracted values
- Generate a rationale to justify the extracted valules, in the case of choosing between multiple options
  such as multiple names or dates, justify the chosen information.

Return this exact structure:
{
  "person": "...",
  "date": "...",
  "action": "..."
  "confidence": "...",
  "rationale": "..."
}
"""

    user_prompt = f"""
Text:
{text}
"""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
    )

    raw_output = response.choices[0].message.content.strip()
    parsed_output, valid_json = parse_json_object(raw_output)

    return {
        "raw_output": raw_output,
        "parsed_output": parsed_output,
        "valid_json": valid_json,
        "person": parsed_output.get("person"),
        "date": parsed_output.get("date"),
        "action": parsed_output.get("action"),
    }


# ---------------------------------------------------------------------
# Run pipeline
# ---------------------------------------------------------------------

rows = []

for _, row in df.iterrows():
    # Run once by default.
    # Candidates may choose to increase CONSISTENCY_RUNS to evaluate stability.
    runs = [extract_information(row["text"]) for _ in range(CONSISTENCY_RUNS)]

    primary_run = runs[0]

    people = [str(run.get("person")) for run in runs]

    print("\n---")
    print("TEXT:", row["text"])
    print("EXPECTED PERSON:", row["expected_person"])
    print("EXPECTED DATE:", row["expected_date"])
    print("EXPECTED ACTION:", row["expected_action"])
    print("RAW LLM OUTPUT:", primary_run["raw_output"])
    print("PARSED OUTPUT:", primary_run["parsed_output"])

    rows.append(
        {
            "raw_llm_output": primary_run["raw_output"],
            "parsed_output": json.dumps(primary_run["parsed_output"]),
            "valid_json": primary_run["valid_json"],
            "person": primary_run["person"],
            "date": primary_run["date"],
            "action": primary_run["action"],
        }
    )


df = pd.concat([df, pd.DataFrame(rows)], axis=1)


# ---------------------------------------------------------------------
# Evaluation metrics
# ---------------------------------------------------------------------
#
# Four metrics implemented:
#
#   1. Schema completeness  — are all required fields (person, date, action)
#                             present and non-null in the LLM output?
#                             Catches cases where the model silently drops a field.
#
#   2. Exact match          — case-insensitive string equality between the
#                             extracted value and the expected value.
#                             Simple and fully explainable to a non-technical
#                             audience. Used for all three fields.
#
#   3. Fuzzy match (action) — token-sort ratio from rapidfuzz.
#                             Action text is free-form; the LLM may rephrase
#                             slightly ("send the report" vs "send the final
#                             report"). Exact match would unfairly penalise
#                             semantically correct extractions, so fuzzy match
#                             gives partial credit. Threshold ≥ 80 = pass.
#                             Person and date are short/atomic — exact match
#                             is appropriate there; fuzzy adds noise.
#
#   4. Failure type         — a single categorical label per row that
#                             prioritises the most severe failure:
#                               invalid_json      → could not parse LLM output
#                               schema_error      → parsed but missing fields
#                               partial_extraction→ fields present but ≥1 wrong
#                               none              → all fields correct
#                             Useful for diagnosing where the pipeline breaks.

from rapidfuzz import fuzz


def normalise(value) -> str:
    """Lowercase and strip a field value; treat None / NaN / 'null' as empty."""
    if value is None:
        return ""
    s = str(value).strip().lower()
    return "" if s in ("none", "nan", "null") else s


def exact_match(extracted, expected) -> bool:
    """Case-insensitive exact match. Both empty counts as a match."""
    return normalise(extracted) == normalise(expected)


def fuzzy_match(extracted, expected, threshold: int = 80) -> tuple[float, bool]:
    """
    Token-sort ratio (0–100). Insensitive to word order and minor additions.
    Returns (score, passed_threshold).
    """
    score = fuzz.token_sort_ratio(normalise(extracted), normalise(expected))
    return score, score >= threshold


def schema_complete(row) -> bool:
    """True if all three required fields are present and non-null."""
    return all(normalise(row.get(f)) != "" for f in REQUIRED_FIELDS)


def classify_failure(row) -> str:
    """Return the most severe failure label for a row."""
    if not row["valid_json"]:
        return "invalid_json"
    if not row["schema_complete"]:
        return "schema_error"
    # All fields present — check correctness
    all_correct = (
        row["person_exact_match"]
        and row["date_exact_match"]
        and row["action_fuzzy_pass"]
    )
    return "none" if all_correct else "partial_extraction"


# --- Apply metrics row-by-row ---

df["schema_complete"] = df.apply(schema_complete, axis=1)

df["person_exact_match"] = df.apply(
    lambda r: exact_match(r["person"], r["expected_person"]), axis=1
)

df["date_exact_match"] = df.apply(
    lambda r: exact_match(r["date"], r["expected_date"]), axis=1
)

df[["action_fuzzy_score", "action_fuzzy_pass"]] = df.apply(
    lambda r: pd.Series(fuzzy_match(r["action"], r["expected_action"])), axis=1
)

df["failure_type"] = df.apply(classify_failure, axis=1)

# --- Aggregate summary ---

n = len(df)

summary = {
    "total_rows": n,
    "valid_json_rate":       round(df["valid_json"].sum() / n, 3),
    "schema_complete_rate":  round(df["schema_complete"].sum() / n, 3),
    "person_exact_accuracy": round(df["person_exact_match"].sum() / n, 3),
    "date_exact_accuracy":   round(df["date_exact_match"].sum() / n, 3),
    "action_fuzzy_pass_rate":round(df["action_fuzzy_pass"].sum() / n, 3),
    "action_fuzzy_avg_score":round(df["action_fuzzy_score"].mean(), 1),
    "failure_type_counts":   df["failure_type"].value_counts().to_dict(),
}

print("\n===== EVALUATION SUMMARY =====")
for k, v in summary.items():
    print(f"  {k}: {v}")
print("==============================\n")

# --- Save outputs ---

import json as _json

df.to_csv(RESULTS_DIR / "key_information_extractor_outputs.csv", index=False)

with open(RESULTS_DIR / "eval_summary.json", "w") as f:
    _json.dump(summary, f, indent=2)

print("Pipeline complete.")
print("Outputs saved to results/key_information_extractor_outputs.csv")
print("Evaluation summary saved to results/eval_summary.json")