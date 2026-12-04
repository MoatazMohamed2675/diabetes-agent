from __future__ import annotations

import datetime as dt
import json
from typing import Any

import pytest

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diabetes_agent.tools.vector_tool import (
    BASE_DIR,
    DEFAULT_TOP_K,
    retrieve_diabetes_info,
    search_diabetes_guidelines,
)

CHUNKS_PATH = BASE_DIR / "data" / "chunks.json"
LOG_JSON_PATH = BASE_DIR / "docs" / "vector_test_logs.json"
LOG_MD_PATH = BASE_DIR / "docs" / "vector_test_logs.md"

CORE_QUERIES: list[tuple[str, str, list[str]]] = [
    ("Q1_diagnostic_thresholds", "What are the diagnostic thresholds for diabetes and prediabetes using HbA1c, fasting glucose, and OGTT?", ["6.5%", "5.7", "126", "100"]),
    ("Q2_lifestyle_prevention", "How much weight loss and weekly physical activity are recommended to prevent type 2 diabetes?", ["7%", "150"]),
    ("Q3_metformin_eligibility", "Which patients with prediabetes should be considered for metformin prevention therapy?", ["metformin", "35", "gdm"]),
    ("Q4_diabetes_symptoms", "What are the common symptoms of diabetes and why can type 2 diabetes go unnoticed?", ["thirsty", "blurred vision", "weight loss"]),
    ("Q5_eating_patterns", "Which eating patterns and diets help prevent type 2 diabetes?", ["mediterranean", "dash", "low"]),
    ("Q6_gdm_screening", "How is gestational diabetes screened and diagnosed during pregnancy?", ["gestational diabetes", "pregnancy", "plasma glucose"]),
    ("Q7_routine_monitoring", "What routine monitoring checkups and tests should a person with diabetes have and how often?", ["annually", "eye", "every 3 months"]),
    ("Q8_hypoglycemia_levels", "What are the classification levels and symptoms of hypoglycemia?", ["70", "54", "tremor"]),
]

IRRELEVANT_QUERIES = [
    "How do I configure a BGP router in Cisco IOS?",
    "Best chocolate chip cookie baking temperature and time",
]


def _eval_core(query: str, expected_terms: list[str]) -> tuple[bool, dict[str, Any], list[str]]:
    res = retrieve_diabetes_info(query, top_k=DEFAULT_TOP_K)
    combined = "\n".join(r["content"] for r in res.get("results", [])).lower()
    missing = [t for t in expected_terms if t.lower() not in combined]
    return (res["status"] == "ok" and not missing), res, missing


# ---- Pytest Suite ----

def test_chunks_json_quality() -> None:
    records = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    assert isinstance(records, list) and len(records) >= 50
    for rec in records:
        assert rec["id"] and rec["text"].strip() and rec["source"] and rec["page"] >= 1


@pytest.mark.parametrize("qid,query,expected", CORE_QUERIES, ids=[c[0] for c in CORE_QUERIES])
def test_core_diabetes_retrieval(qid: str, query: str, expected: list[str]) -> None:
    ok, res, missing = _eval_core(query, expected)
    assert ok, f"{qid} failed: status={res['status']}, missing={missing}"


@pytest.mark.parametrize("bad_query", ["", "   ", "a", "???", "12345", None, 12345])
def test_bad_query_inputs(bad_query: Any) -> None:
    res = retrieve_diabetes_info(bad_query)
    assert res["status"] == "invalid_input" and res["result_count"] == 0


@pytest.mark.parametrize("bad_k", [0, -1, "five", True])
def test_invalid_top_k(bad_k: Any) -> None:
    res = retrieve_diabetes_info("diabetes symptoms", top_k=bad_k)
    assert res["status"] == "invalid_input" and res["result_count"] == 0


@pytest.mark.parametrize("off_topic", IRRELEVANT_QUERIES)
def test_irrelevant_queries_rejected(off_topic: str) -> None:
    res = retrieve_diabetes_info(off_topic, top_k=DEFAULT_TOP_K)
    assert res["status"] == "no_relevant_results" and res["result_count"] == 0


def test_langgraph_tool_wrapper() -> None:
    parsed = json.loads(search_diabetes_guidelines.invoke({"query": "risk factors for type 2 diabetes", "top_k": 3}))
    assert parsed["status"] == "ok" and parsed["result_count"] >= 1 and parsed["results"][0]["source_name"]


# ---- Standalone Log Generator ----

def run_and_save_logs() -> None:
    ts = dt.datetime.now().isoformat(timespec="seconds")
    report: dict[str, Any] = {"generated_at": ts, "core_queries": [], "edge_case_tests": [], "irrelevant_query_tests": []}
    passed = total = 0

    for qid, query, expected in CORE_QUERIES:
        total += 1
        ok, res, missing = _eval_core(query, expected)
        passed += int(ok)
        report["core_queries"].append({
            "id": qid, "query": query, "passed": ok, "status": res["status"],
            "result_count": res["result_count"], "missing_expected_terms": missing,
            "top_matches": [{k: r[k] for k in ("chunk_id", "similarity_score", "source_name", "pages")} for r in res.get("results", [])],
        })

    for label, kw in [
        ("empty_query", {"query": ""}),
        ("whitespace_query", {"query": "   "}),
        ("punctuation_query", {"query": "???"}),
        ("numeric_string", {"query": "12345"}),
        ("none_query", {"query": None}),
        ("invalid_top_k", {"query": "diabetes symptoms", "top_k": 0}),
    ]:
        total += 1
        res = retrieve_diabetes_info(**kw)
        ok = res["status"] == "invalid_input" and res["result_count"] == 0
        passed += int(ok)
        report["edge_case_tests"].append({"case": label, "passed": ok, "status": res["status"], "error": res.get("error", "")})

    for q in IRRELEVANT_QUERIES:
        total += 1
        res = retrieve_diabetes_info(q, top_k=DEFAULT_TOP_K)
        ok = res["status"] == "no_relevant_results" and res["result_count"] == 0
        passed += int(ok)
        report["irrelevant_query_tests"].append({"query": q, "passed": ok, "status": res["status"], "highest_similarity": res.get("highest_similarity")})

    total += 1
    tp = json.loads(search_diabetes_guidelines.invoke({"query": "risk factors for type 2 diabetes", "top_k": 3}))
    t_ok = tp["status"] == "ok" and tp["result_count"] >= 1
    passed += int(t_ok)
    report["langgraph_tool_test"] = {"tool_name": search_diabetes_guidelines.name, "passed": t_ok, "status": tp["status"], "result_count": tp["result_count"]}
    report["summary"] = {"passed": passed, "total": total, "all_passed": passed == total}

    LOG_JSON_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# Diabetes RAG Retrieval Test Logs\n",
        f"- **Generated:** `{ts}`",
        f"- **Result:** `{passed}/{total}` tests passed\n",
        "## 1. Core Diabetes Queries\n",
        "| ID | Status | Top Score | Top Source & Page | Passed |",
        "|---|---|---:|---|---|",
    ]
    for it in report["core_queries"]:
        top = it["top_matches"][0] if it["top_matches"] else {}
        md.append(f"| `{it['id']}` | `{it['status']}` | {top.get('similarity_score', 0):.4f} | {top.get('source_name', '-')} (p.{top.get('pages', '-')}) | {'PASS' if it['passed'] else 'FAIL'} |")
    md += ["\n## 2. Bad Inputs & Off-Topic Filtering\n", "| Case / Query | Status | Detail / Max Sim | Passed |", "|---|---|---|---|"]
    for it in report["edge_case_tests"]:
        md.append(f"| `{it['case']}` | `{it['status']}` | {it['error']} | {'PASS' if it['passed'] else 'FAIL'} |")
    for it in report["irrelevant_query_tests"]:
        hs = it.get("highest_similarity")
        hs_str = f"{hs:.4f}" if isinstance(hs, (int, float)) else "-"
        md.append(f"| {it['query']} | `{it['status']}` | {hs_str} | {'PASS' if it['passed'] else 'FAIL'} |")
    md += [f"\n## 3. LangGraph `@tool`\n", f"- `{search_diabetes_guidelines.name}`: `{tp['status']}` ({tp['result_count']} results) — `{'PASS' if t_ok else 'FAIL'}`\n"]
    LOG_MD_PATH.write_text("\n".join(md), encoding="utf-8")

    print(f"Test run complete: {passed}/{total} passed. Saved {LOG_JSON_PATH.name} and {LOG_MD_PATH.name}")
    if passed != total:
        raise SystemExit(1)


if __name__ == "__main__":
    run_and_save_logs()
