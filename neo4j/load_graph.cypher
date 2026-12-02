// Diabetes knowledge graph. Source: Egypt CPG "Prevention or Delay of Type 2 Diabetes Mellitus" (2024).
// Safe to re-run (MERGE). Run with:  python neo4j/load_graph.py
// Each statement ends with a semicolon and is self-contained.

CREATE CONSTRAINT entity_name IF NOT EXISTS FOR (n:Entity) REQUIRE n.name IS UNIQUE;

// ---------------- NODES: conditions ----------------
MERGE (a:Entity:Condition {name:'Prediabetes'}) SET a.description='Blood sugar higher than normal but not yet diagnostic of type 2 diabetes', a.source='guideline'
MERGE (b:Entity:Condition {name:'Type 2 Diabetes'}) SET b.description='Metabolic disease with hyperglycemia from defective insulin secretion and/or action', b.source='guideline'
MERGE (c:Entity:Condition {name:'Gestational Diabetes (history)'}) SET c.source='guideline'
MERGE (d:Entity:Condition {name:'Cardiovascular Disease'}) SET d.source='guideline'
MERGE (e:Entity:Condition {name:'Microvascular Complications'}) SET e.source='guideline';

// ---------------- NODES: risk factors ----------------
MERGE (a:Entity:RiskFactor {name:'BMI >= 35'}) SET a.threshold='BMI >= 35 kg/m2', a.source='guideline'
MERGE (b:Entity:RiskFactor {name:'Overweight/Obesity'}) SET b.source='guideline'
MERGE (c:Entity:RiskFactor {name:'Elevated Fasting Plasma Glucose'}) SET c.threshold='100-125 mg/dL', c.source='guideline'
MERGE (d:Entity:RiskFactor {name:'Elevated 2-h Postprandial Glucose'}) SET d.threshold='140-199 mg/dL', d.source='guideline'
MERGE (e:Entity:RiskFactor {name:'Elevated HbA1c'}) SET e.threshold='5.7-6.4%', e.source='guideline'
MERGE (f:Entity:RiskFactor {name:'History of GDM'}) SET f.source='guideline'
MERGE (g:Entity:RiskFactor {name:'Age'}) SET g.note='Metformin guidance targets ages 25-59', g.source='guideline'
MERGE (h:Entity:RiskFactor {name:'Hypertension'}) SET h.source='guideline'
MERGE (i:Entity:RiskFactor {name:'Dyslipidemia'}) SET i.source='guideline'
MERGE (j:Entity:RiskFactor {name:'Tobacco Use'}) SET j.source='guideline'
MERGE (k:Entity:RiskFactor {name:'Physical Inactivity'}) SET k.source='guideline';

// ---------------- NODES: symptoms (general medical knowledge, NOT from the guideline) ----------------
UNWIND ['Increased thirst','Frequent urination','Fatigue','Blurred vision'] AS s
MERGE (n:Entity:Symptom {name:s}) SET n.source='general';

// ---------------- NODES: screening tests ----------------
MERGE (a:Entity:ScreeningTest {name:'Fasting Plasma Glucose (FPG)'}) SET a.range_prediabetes='100-125 mg/dL', a.source='guideline'
MERGE (b:Entity:ScreeningTest {name:'2-h Plasma Glucose (OGTT)'}) SET b.range_prediabetes='140-199 mg/dL', b.source='guideline'
MERGE (c:Entity:ScreeningTest {name:'HbA1c'}) SET c.range_prediabetes='5.7-6.4%', c.note='Reflects mean glucose over the previous 8-12 weeks', c.source='guideline'
MERGE (d:Entity:ScreeningTest {name:'Vitamin B12 level'}) SET d.note='Periodic monitoring for people on long-term metformin', d.source='guideline';

// ---------------- NODES: interventions ----------------
MERGE (a:Entity:Intervention {name:'Intensive Lifestyle Program'}) SET a.detail='At least 7% weight loss plus at least 150 min/week moderate activity', a.evidence='Strong recommendation, high certainty', a.effect='DPP trial: 58% risk reduction over 3 years', a.source='guideline'
MERGE (b:Entity:Intervention {name:'Physical Activity 150 min/week'}) SET b.detail='Moderate intensity such as brisk walking; at least 3 sessions/week, at least 10 min each', b.effect='44% risk reduction even without the weight-loss goal (DPP)', b.source='guideline'
MERGE (c:Entity:Intervention {name:'7% Weight Loss'}) SET c.detail='Of initial body weight; maximal prevention at 7-10%', c.source='guideline'
MERGE (d:Entity:Intervention {name:'Metformin'}) SET d.detail='Considered if lifestyle intervention is unavailable or unsuccessful; side effects: diarrhea, bloating, B12 deficiency', d.evidence='Strong recommendation, high certainty', d.source='guideline'
MERGE (e:Entity:Intervention {name:'Pharmacotherapy for Weight Loss'}) SET e.evidence='Strong recommendation, moderate certainty', e.source='guideline'
MERGE (f:Entity:Intervention {name:'CVD Risk Factor Screening and Treatment'}) SET f.evidence='Strong recommendation, moderate certainty', f.source='guideline'
MERGE (g:Entity:Intervention {name:'Tobacco Cessation'}) SET g.source='guideline';

// ---------------- NODES: diets ----------------
UNWIND ['Mediterranean Diet','Low-Carbohydrate Plan','Low-Fat Diet','DASH Diet'] AS d
MERGE (n:Entity:Diet:Intervention {name:d}) SET n.evidence='Strong recommendation, moderate certainty', n.source='guideline';

// ---------------- NODES: groups, medications, cautions ----------------
MERGE (a:Entity:RiskGroup {name:'High-Risk Group'}) SET a.note='More intensive preventive approaches advised', a.source='guideline'
MERGE (b:Entity:Medication {name:'Statins'}) SET b.note='Modestly increase diabetes risk, but cardiovascular benefit exceeds this risk in primary prevention', b.source='guideline'
MERGE (c:Entity:Medication {name:'Pioglitazone'}) SET c.note='May be considered with prior stroke plus insulin resistance; risks: weight gain, edema, fracture', c.source='guideline'
MERGE (d:Entity:Caution {name:'Not for children/adolescents'}) SET d.note='These prediabetes interventions are not intended for children and adolescents', d.source='guideline';

// ---------------- RELATIONSHIPS ----------------
MATCH (a:Entity {name:'Prediabetes'}), (b:Entity {name:'Type 2 Diabetes'})
MERGE (a)-[r:PROGRESSES_TO]->(b) SET r.note='DPP placebo arm: 28.9% cumulative 3-year incidence';

MATCH (a:Entity {name:'Prediabetes'}), (b:Entity {name:'Cardiovascular Disease'})
MERGE (a)-[:INCREASES_RISK_OF]->(b);

MATCH (a:Entity {name:'Type 2 Diabetes'}), (b:Entity {name:'Microvascular Complications'})
MERGE (a)-[:CAUSES]->(b);

UNWIND ['BMI >= 35','Overweight/Obesity','Elevated Fasting Plasma Glucose','Elevated 2-h Postprandial Glucose','Elevated HbA1c','History of GDM','Age','Physical Inactivity'] AS n
MATCH (a:Entity {name:n}), (b:Entity {name:'Type 2 Diabetes'})
MERGE (a)-[:RISK_FACTOR_FOR]->(b);

UNWIND ['Hypertension','Dyslipidemia','Tobacco Use'] AS n
MATCH (a:Entity {name:n}), (b:Entity {name:'Cardiovascular Disease'})
MERGE (a)-[:RISK_FACTOR_FOR]->(b);

UNWIND ['Elevated Fasting Plasma Glucose','Elevated 2-h Postprandial Glucose','Elevated HbA1c'] AS n
MATCH (a:Entity {name:n}), (b:Entity {name:'Prediabetes'})
MERGE (a)-[:INDICATES]->(b);

MATCH (a:Entity {name:'History of GDM'}), (b:Entity {name:'Gestational Diabetes (history)'})
MERGE (a)-[:LINKED_TO]->(b);

MATCH (a:Entity {name:'BMI >= 35'}), (b:Entity {name:'Overweight/Obesity'})
MERGE (a)-[:SPECIAL_CASE_OF]->(b);

MATCH (a:Symptom), (b:Entity {name:'Type 2 Diabetes'})
MERGE (a)-[:SYMPTOM_OF]->(b);

UNWIND [['Fasting Plasma Glucose (FPG)','Elevated Fasting Plasma Glucose'],['2-h Plasma Glucose (OGTT)','Elevated 2-h Postprandial Glucose'],['HbA1c','Elevated HbA1c']] AS p
MATCH (a:Entity {name:p[0]}), (b:Entity {name:p[1]})
MERGE (a)-[:DETECTS]->(b);

UNWIND ['Fasting Plasma Glucose (FPG)','2-h Plasma Glucose (OGTT)','HbA1c'] AS n
MATCH (a:Entity {name:n}), (b:Entity {name:'Prediabetes'})
MERGE (a)-[:SCREENS_FOR]->(b);

UNWIND ['Physical Activity 150 min/week','7% Weight Loss'] AS n
MATCH (a:Entity {name:'Intensive Lifestyle Program'}), (b:Entity {name:n})
MERGE (a)-[:INCLUDES]->(b);

UNWIND [['Intensive Lifestyle Program','Prediabetes'],['Intensive Lifestyle Program','Overweight/Obesity'],['Metformin','Prediabetes'],['Pharmacotherapy for Weight Loss','Overweight/Obesity'],['CVD Risk Factor Screening and Treatment','Prediabetes'],['Tobacco Cessation','Tobacco Use'],['Mediterranean Diet','Prediabetes'],['Low-Carbohydrate Plan','Prediabetes'],['Low-Fat Diet','Prediabetes'],['DASH Diet','Prediabetes']] AS p
MATCH (a:Entity {name:p[0]}), (b:Entity {name:p[1]})
MERGE (a)-[:RECOMMENDED_FOR]->(b);

UNWIND ['BMI >= 35','History of GDM','Elevated Fasting Plasma Glucose','Elevated HbA1c','Age'] AS n
MATCH (a:Entity {name:'Metformin'}), (b:Entity {name:n})
MERGE (a)-[:PARTICULARLY_EFFECTIVE_FOR]->(b);

MATCH (a:Entity {name:'Metformin'}), (b:Entity {name:'Vitamin B12 level'})
MERGE (a)-[:REQUIRES_MONITORING]->(b);

UNWIND ['BMI >= 35','Elevated Fasting Plasma Glucose','Elevated 2-h Postprandial Glucose','Elevated HbA1c','History of GDM'] AS n
MATCH (a:Entity {name:n}), (b:Entity {name:'High-Risk Group'})
MERGE (a)-[:DEFINES]->(b);

UNWIND ['Intensive Lifestyle Program','Metformin'] AS n
MATCH (a:Entity {name:'High-Risk Group'}), (b:Entity {name:n})
MERGE (a)-[:NEEDS]->(b);

MATCH (a:Entity {name:'Statins'}), (b:Entity {name:'Type 2 Diabetes'})
MERGE (a)-[:MAY_INCREASE_RISK_OF]->(b);

MATCH (a:Entity {name:'Not for children/adolescents'}), (b:Entity {name:'Prediabetes'})
MERGE (a)-[:APPLIES_TO]->(b);
