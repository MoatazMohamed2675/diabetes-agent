import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "neo4j"))

from diabetes_agent.tools import graph_tool as gt  # noqa: E402


def test_invalid_query_type():
    out = json.loads(gt.query_diabetes_graph("drop_database", "Prediabetes"))
    assert out["status"] == "error" and out["error_type"] == "invalid_query_type"


@pytest.mark.parametrize("bad", ["", "   ", None, 123])
def test_invalid_name(bad):
    out = json.loads(gt.query_diabetes_graph("describe", bad))
    assert out["status"] == "error" and out["error_type"] == "invalid_input"


def test_neo4j_failure_does_not_crash(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("connection refused")
    monkeypatch.setattr(gt, "_run", boom)
    out = json.loads(gt.query_diabetes_graph("describe", "Prediabetes"))
    assert out["status"] == "error" and out["error_type"] == "neo4j_error"


def test_ok_and_no_results(monkeypatch):
    monkeypatch.setattr(gt, "_run", lambda *a, **k: [{"intervention": "Metformin"}])
    assert json.loads(gt.query_diabetes_graph("interventions_for", "Prediabetes"))["status"] == "ok"
    monkeypatch.setattr(gt, "_run", lambda *a, **k: [])
    assert json.loads(gt.query_diabetes_graph("interventions_for", "xyz"))["status"] == "no_results"


def test_cypher_file_parses_into_statements():
    import load_graph
    stmts = load_graph.read_statements()
    assert len(stmts) > 20
    assert all(not s.startswith("//") for s in stmts)


# ---- live tests: only run when Neo4j is reachable and the graph is loaded ----
live = pytest.mark.skipif(not os.getenv("NEO4J_PASSWORD"), reason="NEO4J_PASSWORD not set")


@live
def test_live_interventions_for_prediabetes():
    out = json.loads(gt.query_diabetes_graph("interventions_for", "Prediabetes"))
    if out["status"] == "error":
        pytest.skip(out["message"])
    names = [r["intervention"] for r in out["results"]]
    assert "Metformin" in names and "Intensive Lifestyle Program" in names
