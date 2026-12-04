"""Neo4j graph tool for the Diabetes Risk Assessment agent.

The LLM only chooses a query_type and an entity name. The Cypher itself is
fixed and parameterized (no LLM-written Cypher, so no injection risk).
Always returns a JSON string and never raises, so the agent loop cannot crash.
"""
import json
import os

from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()

_driver = None

QUERIES = {
    "describe": """
        MATCH (n:Entity) WHERE toLower(n.name) CONTAINS toLower($name)
        RETURN n.name AS name, labels(n) AS labels, properties(n) AS properties
        ORDER BY (toLower(n.name) = toLower($name)) DESC, n.name LIMIT 5""",
    "neighbors": """
        MATCH (n:Entity)-[r]-(m:Entity) WHERE toLower(n.name) CONTAINS toLower($name)
        RETURN n.name AS entity, type(r) AS relation,
               CASE WHEN startNode(r) = n THEN 'outgoing' ELSE 'incoming' END AS direction,
               m.name AS other, coalesce(m.detail, m.note) AS detail, r.note AS relation_note
        ORDER BY (toLower(n.name) = toLower($name)) DESC, n.name LIMIT 25""",
    "interventions_for": """
        MATCH (i:Intervention)-[:RECOMMENDED_FOR|PARTICULARLY_EFFECTIVE_FOR|SHOULD_CONSIDER]->(t:Entity)
        WHERE toLower(t.name) CONTAINS toLower($name)
        RETURN DISTINCT i.name AS intervention, i.detail AS detail, i.evidence AS evidence,
               i.note AS note, i.ref AS ref, t.name AS target""",
    # Works for a condition and also for the condition it progresses to:
    # asking about Prediabetes returns the glucose markers that indicate it
    # plus the factors that raise the risk of progressing to Type 2 Diabetes.
    "risk_factors_of": """
        MATCH (c:Entity) WHERE toLower(c.name) CONTAINS toLower($name)
        MATCH (r:RiskFactor)-[rel:RISK_FACTOR_FOR|INDICATES]->(t:Entity)
        WHERE t = c OR (c)-[:PROGRESSES_TO]->(t)
        RETURN DISTINCT r.name AS risk_factor, r.threshold AS threshold,
               r.highest_risk_threshold AS highest_risk_threshold, r.note AS note,
               r.ref AS ref, type(rel) AS relation, t.name AS for_condition""",
    "screening_for": """
        MATCH (t:ScreeningTest)-[:SCREENS_FOR|DETECTS]->(x:Entity) WHERE toLower(x.name) CONTAINS toLower($name)
        RETURN DISTINCT t.name AS test, t.range_prediabetes AS prediabetes_range, t.note AS note""",
    "symptoms_of": """
        MATCH (s:Symptom)-[:SYMPTOM_OF]->(c:Entity) WHERE toLower(c.name) CONTAINS toLower($name)
        RETURN s.name AS symptom, s.source AS source""",
    "cautions_for": """
        MATCH (x:Entity)-[r:MAY_INCREASE_RISK_OF|REQUIRES_MONITORING|APPLIES_TO|HAS_ADVERSE_EFFECTS]->(y:Entity)
        WHERE toLower(x.name) CONTAINS toLower($name) OR toLower(y.name) CONTAINS toLower($name)
        RETURN x.name AS entity, type(r) AS relation, y.name AS other, x.note AS note, y.note AS other_note""",
}

# Population cautions that must accompany any list of interventions.
CAUTION_QUERY = """
    MATCH (c:Caution)-[:APPLIES_TO]->(:Entity {name: 'Prediabetes'})
    RETURN c.name AS caution, c.note AS note"""

SCOPE_NOTE = (
    "The graph covers prevention or delay of type 2 diabetes in adults with prediabetes "
    "(Egypt CPG 2024). It does not cover treatment of established diabetes."
)


def _run(cypher: str, **params) -> list:
    global _driver
    if _driver is None:
        _driver = GraphDatabase.driver(
            os.getenv("NEO4J_URI", "bolt://localhost:7687"),
            auth=(os.getenv("NEO4J_USERNAME", "neo4j"), os.getenv("NEO4J_PASSWORD", "")),
        )
    with _driver.session(database=os.getenv("NEO4J_DATABASE", "neo4j")) as session:
        return [record.data() for record in session.run(cypher, **params)]


def query_diabetes_graph(query_type: str, name: str) -> str:
    """
    Queries the diabetes knowledge graph (Neo4j) about entities and relationships.

    Args:
        query_type (str): One of: describe, neighbors, interventions_for,
            risk_factors_of, screening_for, symptoms_of, cautions_for.
        name (str): Entity to look up, e.g. 'Prediabetes', 'Type 2 Diabetes',
            'Metformin', 'BMI', 'History of GDM'. Partial, case-insensitive match.

    Returns:
        str: JSON string with status ('ok', 'no_results' or 'error'), the query used,
             and the results (or an error message).
    """
    if query_type not in QUERIES:
        return json.dumps({
            "status": "error", "error_type": "invalid_query_type",
            "message": f"query_type must be one of {list(QUERIES)}",
        }, indent=2)
    if not isinstance(name, str) or not name.strip():
        return json.dumps({
            "status": "error", "error_type": "invalid_input",
            "message": "name must be a non-empty string",
        }, indent=2)
    try:
        rows = _run(QUERIES[query_type], name=name.strip())
    except Exception as e:
        return json.dumps({
            "status": "error", "error_type": "neo4j_error",
            "message": f"Graph query failed: {e}",
        }, indent=2)

    result = {
        "status": "ok" if rows else "no_results",
        "query_type": query_type, "name": name.strip(), "results": rows,
    }
    if not rows:
        result["scope_note"] = SCOPE_NOTE
    elif query_type == "interventions_for":
        # Never list interventions without the population cautions (best effort).
        try:
            result["important_cautions"] = _run(CAUTION_QUERY)
        except Exception:
            result["important_cautions"] = []
    return json.dumps(result, indent=2, default=str)


# Optional LangChain wrapper for the LangGraph ToolNode.
try:
    from langchain_core.tools import tool

    @tool
    def graph_query_tool(query_type: str, name: str) -> str:
        """Query the diabetes knowledge graph (Neo4j) about conditions, risk factors,
        screening tests, symptoms, interventions and cautions.
        query_type: describe | neighbors | interventions_for | risk_factors_of | screening_for | symptoms_of | cautions_for
        name: entity such as 'Prediabetes', 'Metformin', 'BMI', 'History of GDM'."""
        return query_diabetes_graph(query_type, name)
except ImportError:
    pass


if __name__ == "__main__":
    for qt, n in [("interventions_for", "Prediabetes"), ("risk_factors_of", "Type 2"),
                  ("screening_for", "Prediabetes"), ("cautions_for", "Metformin")]:
        print(f"--- {qt}({n})\n{query_diabetes_graph(qt, n)}\n")
