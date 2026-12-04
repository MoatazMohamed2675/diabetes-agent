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


# ---- offline checks of the Cypher file (no Neo4j needed) ----

def _parse_graph():
    """Tiny interpreter for the patterns used in load_graph.cypher.

    Returns (nodes, rels): nodes = {name: labels}, rels = set of (from, type, to).
    """
    import ast
    import re
    import load_graph

    nodes, rels = {}, set()
    for stmt in load_graph.read_statements():
        if "CREATE CONSTRAINT" in stmt or "DELETE" in stmt:
            continue
        items, var = [None], None
        m = re.match(r"UNWIND\s+(\[.*?\])\s+AS\s+(\w+)\s", stmt, re.S)
        if m:
            items, var = ast.literal_eval(m.group(1)), m.group(2)

        def resolve(arg, item):
            arg = arg.strip()
            if arg.startswith("'"):
                return arg.strip("'")
            if arg == var:
                return item
            idx = re.fullmatch(rf"{var}\[(\d)\]", arg)
            assert idx, f"cannot resolve {arg!r}"
            return item[int(idx.group(1))]

        if "-[" in stmt:  # relationship statement
            match_part = stmt[stmt.index("MATCH"):stmt.index("MERGE")]
            matches = re.findall(r"\(\w+(?::[\w:]+)?\s*\{name:\s*([^}]+?)\}\)", match_part)
            merge = re.search(r"MERGE\s*\(\w+\)-\[\w*:(\w+)\]->\(\w+\)", stmt)
            assert len(matches) == 2 and merge, f"unparsed relationship statement: {stmt[:80]}"
            for item in items:
                rels.add((resolve(matches[0], item), merge.group(1), resolve(matches[1], item)))
        else:  # node statement
            for labels, name in re.findall(r"MERGE\s*\(\w+:([\w:]+)\s*\{name:\s*([^}]+?)\}\)", stmt):
                for item in items:
                    nodes[resolve(name, item)] = labels.split(":")
    return nodes, rels


def test_cypher_graph_size():
    nodes, rels = _parse_graph()
    assert len(nodes) == 41
    assert len(rels) == 59


def test_cypher_relationships_reference_existing_nodes():
    nodes, rels = _parse_graph()
    missing = {n for a, _, b in rels for n in (a, b) if n not in nodes}
    assert not missing, f"relationships point to unknown nodes: {missing}"


def test_cypher_has_no_orphan_nodes():
    nodes, rels = _parse_graph()
    connected = {n for a, _, b in rels for n in (a, b)}
    assert set(nodes) - connected == set()


def test_queries_only_use_relationship_types_that_exist():
    import re
    _, rels = _parse_graph()
    existing = {t for _, t, _ in rels}
    for qt, cypher in gt.QUERIES.items():
        for group in re.findall(r"\[\w*:([A-Z_|]+)\]", cypher):
            unknown = set(group.split("|")) - existing
            assert not unknown, f"{qt} uses unknown relationship types: {unknown}"


# ---- tool behaviour (mocked) ----

def test_interventions_include_population_cautions(monkeypatch):
    def fake_run(cypher, **params):
        if "Caution" in cypher:
            return [{"caution": "Not for children/adolescents", "note": "n"}]
        return [{"intervention": "Metformin"}]
    monkeypatch.setattr(gt, "_run", fake_run)
    out = json.loads(gt.query_diabetes_graph("interventions_for", "Prediabetes"))
    assert out["status"] == "ok"
    assert out["important_cautions"][0]["caution"] == "Not for children/adolescents"


def test_caution_lookup_failure_does_not_break_interventions(monkeypatch):
    def fake_run(cypher, **params):
        if "Caution" in cypher:
            raise RuntimeError("boom")
        return [{"intervention": "Metformin"}]
    monkeypatch.setattr(gt, "_run", fake_run)
    out = json.loads(gt.query_diabetes_graph("interventions_for", "Prediabetes"))
    assert out["status"] == "ok" and out["important_cautions"] == []


def test_no_results_carries_scope_note(monkeypatch):
    monkeypatch.setattr(gt, "_run", lambda *a, **k: [])
    out = json.loads(gt.query_diabetes_graph("interventions_for", "Type 2 Diabetes"))
    assert out["status"] == "no_results" and "prevention" in out["scope_note"]


# ---- live tests: only run when Neo4j is reachable and the graph is loaded ----
live = pytest.mark.skipif(not os.getenv("NEO4J_PASSWORD"), reason="NEO4J_PASSWORD not set")


@live
def test_live_interventions_for_prediabetes():
    out = json.loads(gt.query_diabetes_graph("interventions_for", "Prediabetes"))
    if out["status"] == "error":
        pytest.skip(out["message"])
    names = [r["intervention"] for r in out["results"]]
    assert "Metformin" in names and "Intensive Lifestyle Program" in names


@live
def test_live_risk_factors_of_prediabetes():
    out = json.loads(gt.query_diabetes_graph("risk_factors_of", "Prediabetes"))
    if out["status"] == "error":
        pytest.skip(out["message"])
    names = [r["risk_factor"] for r in out["results"]]
    assert "Elevated HbA1c" in names and "BMI >= 35" in names


@live
def test_live_cautions_for_metformin_and_pioglitazone():
    for drug in ("Metformin", "Pioglitazone"):
        out = json.loads(gt.query_diabetes_graph("cautions_for", drug))
        if out["status"] == "error":
            pytest.skip(out["message"])
        assert any(r["relation"] == "HAS_ADVERSE_EFFECTS" for r in out["results"])
