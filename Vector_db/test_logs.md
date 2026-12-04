# Diabetes RAG Retrieval Test Logs

- **Generated:** `2026-12-04T22:38:22`
- **Result:** `17/17` tests passed

## 1. Core Diabetes Queries

| ID | Status | Top Score | Top Source & Page | Passed |
|---|---|---:|---|---|
| `Q1_diagnostic_thresholds` | `ok` | 0.7386 | final-version-eda-diabetes-guide-to-good-pharmacy_copy.pdf (p.35) | PASS |
| `Q2_lifestyle_prevention` | `ok` | 0.8109 | Prevention or Delay of Type 2 Diabetes Mellitus.pdf (p.9) | PASS |
| `Q3_metformin_eligibility` | `ok` | 0.7717 | Prevention or Delay of Type 2 Diabetes Mellitus.pdf (p.11) | PASS |
| `Q4_diabetes_symptoms` | `ok` | 0.6663 | WHO_Diabetes_RAG_Reference.pdf (p.1) | PASS |
| `Q5_eating_patterns` | `ok` | 0.7952 | Prevention or Delay of Type 2 Diabetes Mellitus.pdf (p.4) | PASS |
| `Q6_gdm_screening` | `ok` | 0.6963 | WHO_Diabetes_RAG_Reference.pdf (p.1) | PASS |
| `Q7_routine_monitoring` | `ok` | 0.6778 | WHO_Diabetes_RAG_Reference.pdf (p.2) | PASS |
| `Q8_hypoglycemia_levels` | `ok` | 0.6812 | final-version-eda-diabetes-guide-to-good-pharmacy_copy.pdf (p.77) | PASS |

## 2. Bad Inputs & Off-Topic Filtering

| Case / Query | Status | Detail / Max Sim | Passed |
|---|---|---|---|
| `empty_query` | `invalid_input` | Query must contain at least 2 alphabetic characters. | PASS |
| `whitespace_query` | `invalid_input` | Query must contain at least 2 alphabetic characters. | PASS |
| `punctuation_query` | `invalid_input` | Query must contain at least 2 alphabetic characters. | PASS |
| `numeric_string` | `invalid_input` | Query must contain at least 2 alphabetic characters. | PASS |
| `none_query` | `invalid_input` | Query must contain at least 2 alphabetic characters. | PASS |
| `invalid_top_k` | `invalid_input` | top_k must be a positive integer. | PASS |
| How do I configure a BGP router in Cisco IOS? | `no_relevant_results` | 0.2613 | PASS |
| Best chocolate chip cookie baking temperature and time | `no_relevant_results` | 0.2818 | PASS |

## 3. LangGraph `@tool`

- `search_diabetes_guidelines`: `ok` (3 results) — `PASS`
