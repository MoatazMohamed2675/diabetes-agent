import sys, json
sys.path.insert(0, "src")
from diabetes_agent.tools.graph_tool import query_diabetes_graph as q

tests = [
    ("risk_factors_of", "Prediabetes"),
    ("interventions_for", "Prediabetes"),
    ("cautions_for", "Metformin"),
    ("cautions_for", "Pioglitazone"),
    ("describe", "High-Risk"),
    ("interventions_for", "Type 2 Diabetes"),
]
for qt, name in tests:
    out = json.loads(q(qt, name))
    print(f"--- {qt}({name}) -> {out['status']}, {len(out.get('results', []))} rows")
    print(json.dumps(out, indent=1)[:1500])