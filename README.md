# Blend_All_Star_Eval

**Blend360 All-Star Graduate Programme | Interview Task**  
**Candidate:** Sanskruti Kakade  
**Model:** `llama-3.1-8b-instant` via Groq  
**Dataset:** 85 business text samples  

---

## Overview

This project extends an existing LLM pipeline that extracts structured information from unstructured business text. The pipeline reads short sentences, sends them to an LLM, and extracts three fields:

- **person** — the individual responsible for the action
- **date** — the deadline or time reference
- **action** — the specific task or event described

The original pipeline had no way to measure accuracy. This submission adds a full evaluation layer, runs it against 85 labelled test samples, and presents findings.

---

## Repository Structure

```
Blend_All_Star_Eval/
│
├── data/
│   └── Test_Data.csv               # 85 labelled business text samples
│
├── results/
│   ├── key_information_extractor_outputs.csv   # Per-row extraction + eval scores
│   └── eval_summary.json                       # Aggregate metrics summary
│
├── key_info_extractor.py           # Main pipeline + evaluation implementation
├── requirements.txt                # Python dependencies
├── .gitignore                      # Excludes .env, results/, venv/, etc.
└── README.md                       # This file
```

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/Sans532/Blend_All_Star_Eval.git
cd Blend_All_Star_Eval
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set your Groq API key

Create a `.env` file in the project root (never commit this):

```
GROQ_API_KEY=your_groq_api_key_here
```

Get a free key at [console.groq.com](https://console.groq.com).

### 5. Run the pipeline

```bash
python key_info_extractor.py
```

Results are saved to the `results/` folder automatically.

---

## Dependencies

| Package | Version | Purpose |
|---|---|---|
| `groq` | 1.2.0 | Groq API client for LLM calls |
| `pandas` | 3.0.2 | Data loading, transformation, CSV output |
| `rapidfuzz` | 3.14.5 | Fuzzy string matching for action field evaluation |

---

## Evaluation Metrics

Four metrics were implemented, each chosen to measure a different failure dimension.

### 1. Schema Completeness
Checks whether all three required fields (`person`, `date`, `action`) are present and non-null in the LLM output. This is the foundation check — if fields are missing, accuracy scores are meaningless. Implemented before exact match so failures are categorised correctly.

### 2. Exact Match — Person & Date
Case-insensitive string equality between the extracted value and the expected value. Person names and dates are atomic values — either right or wrong — so exact match is the appropriate bar. A `normalise()` function handles edge cases: strips whitespace, lowercases, and treats `None`, `NaN`, and the string `"null"` as empty.

### 3. Fuzzy Match — Action
Uses `token_sort_ratio` from `rapidfuzz` with a pass threshold of ≥ 80 / 100. Action descriptions are free-form text and the LLM will naturally rephrase slightly. Exact match would unfairly penalise semantically correct extractions. Token-sort ratio sorts both strings alphabetically by word before scoring, so word order differences do not affect the result.

### 4. Failure Type Label
Assigns a single diagnostic category to each row in priority order:

| Label | Meaning |
|---|---|
| `invalid_json` | LLM output could not be parsed as JSON |
| `schema_error` | JSON parsed but at least one required field is null |
| `partial_extraction` | All fields present but at least one value is incorrect |
| `none` | All fields correct — no failure |

---

## Results

```
Total rows evaluated:       85
Valid JSON rate:             100.0%
Schema completeness rate:    92.9%
Person exact accuracy:       77.6%
Date exact accuracy:         57.6%
Action fuzzy pass rate:      71.8%
Action fuzzy mean score:     84.9 / 100
```

**Failure breakdown:**

| Type | Count | % |
|---|---|---|
| `none` (fully correct) | 29 | 34.1% |
| `partial_extraction` | 50 | 58.8% |
| `schema_error` | 6 | 7.1% |
| `invalid_json` | 0 | 0.0% |

---

## Key Finding — Date Accuracy

Date exact match scored 57.6%, the lowest of all fields. Manual inspection reveals this is **not a model failure** — it is a format mismatch between the expected values and the LLM output.

**Example:**

| Expected | LLM Extracted | Match |
|---|---|---|
| `18-Jul` | `18 July` | ❌ |
| `12-Jun` | `12 June` | ❌ |
| `05-May` | `by 5 May` | ❌ |
| `tomorrow` | `tomorrow` | ✅ |

The expected values use abbreviated formats (`18-Jul`). The LLM writes full formats (`18 July`). These are factually identical dates. The majority of `partial_extraction` failures are caused by this format inconsistency, not incorrect model behaviour.

**Proposed fix (v2):** Normalise both values through a date parser (e.g. `python-dateutil`) before comparison, converting to ISO-8601 format. This would significantly increase reported date accuracy and reduce the `partial_extraction` count.

---

## Configuration

| Environment Variable | Default | Description |
|---|---|---|
| `GROQ_API_KEY` | — | Required. Your Groq API key. |
| `GROQ_MODEL` | `llama-3.1-8b-instant` | Model to use for extraction. |
| `CONSISTENCY_RUNS` | `1` | Number of times to run each row. Increase to test output stability. |

---

## Limitations

- **Date format sensitivity** — exact match penalises format variation despite correct underlying values. Addressed above.
- **Fixed fuzzy threshold** — the 80-point threshold for action matching was set by judgement. A labelled sample could calibrate this more precisely.
- **No consistency testing** — `CONSISTENCY_RUNS=1` means output stability across repeated runs is not measured. Setting to 3 would reveal whether the LLM produces consistent answers for the same input.
- **No semantic similarity** — fuzzy match scores character-level similarity, not meaning. "Send email" and "dispatch message" score low but mean the same thing. A sentence-transformer model would capture this.

---

## Potential Improvements

- Normalise dates to ISO-8601 before comparison using `python-dateutil`
- Add consistency scoring with `CONSISTENCY_RUNS=3`
- Add semantic similarity tier for action field using sentence transformers
- Separate null hallucination from missing value handling — track cases where the model invents a value vs correctly returns null
- Add confidence calibration — check whether the LLM's self-reported confidence correlates with actual accuracy

---

## Output Files

**`results/key_information_extractor_outputs.csv`**  
One row per input sample. Contains original columns plus:
`raw_llm_output`, `parsed_output`, `valid_json`, `person`, `date`, `action`, `schema_completeness`, `person_exact_match`, `date_exact_match`, `action_fuzzy_score`, `action_fuzzy_match`, `failure_type`

**`results/eval_summary.json`**  
Aggregate metrics across all 85 rows. Used as the data source for the presentation.