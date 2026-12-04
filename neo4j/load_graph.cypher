// Diabetes knowledge graph. Source: Egypt CPG "Prevention or Delay of Type 2 Diabetes Mellitus" (2024).
// Safe to re-run (MERGE). Run with:  python neo4j/load_graph.py
// Each statement ends with a semicolon and is self-contained.
// "ref" properties use the PRINTED page numbers of the guideline PDF (not the PDF viewer index).

CREATE CONSTRAINT entity_name IF NOT EXISTS FOR (n:Entity) REQUIRE n.name IS UNIQUE;

// ---------------- NODES: conditions ----------------
MERGE (a:Entity:Condition {name:'Prediabetes'}) SET a.description='Blood sugar higher than normal but not yet diagnostic of type 2 diabetes', a.source='guideline', a.ref='Glossary, p.2'
MERGE (b:Entity:Condition {name:'Type 2 Diabetes'}) SET b.description='Metabolic disease with hyperglycemia from defective insulin secretion and/or action', b.source='guideline', b.ref='Glossary, p.2'
MERGE (c:Entity:Condition {name:'Gestational Diabetes (history)'}) SET c.source='guideline', c.ref='Rec. e, p.11'
MERGE (d:Entity:Condition {name:'Cardiovascular Disease'}) SET d.source='guideline', d.ref='Rec. d, p.10-11'
MERGE (e:Entity:Condition {name:'Microvascular Complications'}) SET e.source='guideline', e.ref='Glossary, p.2; p.11';

// ---------------- NODES: risk factors ----------------
// threshold = range used in the recommendations; highest_risk_threshold = narrower subgroup from the evidence summary (p.12)
MERGE (a:Entity:RiskFactor {name:'BMI >= 35'}) SET a.threshold='BMI >= 35 kg/m2', a.source='guideline', a.ref='Rec. e, p.11'
MERGE (b:Entity:RiskFactor {name:'Overweight/Obesity'}) SET b.source='guideline', b.ref='Rec. a, p.7; p.13'
MERGE (c:Entity:RiskFactor {name:'Elevated Fasting Plasma Glucose'}) SET c.threshold='100-125 mg/dL', c.highest_risk_threshold='110-125 mg/dL', c.source='guideline', c.ref='Rec. e, p.11; p.12'
MERGE (d:Entity:RiskFactor {name:'Elevated 2-h Postprandial Glucose'}) SET d.threshold='140-199 mg/dL', d.highest_risk_threshold='173-199 mg/dL', d.source='guideline', d.ref='Rec. e, p.11; p.12'
MERGE (e:Entity:RiskFactor {name:'Elevated HbA1c'}) SET e.threshold='5.7-6.4%', e.highest_risk_threshold='>= 6.0%', e.source='guideline', e.ref='Rec. e, p.11; p.12'
MERGE (f:Entity:RiskFactor {name:'History of GDM'}) SET f.source='guideline', f.ref='Rec. e, p.11; p.12'
MERGE (g:Entity:RiskFactor {name:'Age'}) SET g.note='Metformin guidance targets ages 25-59; age is one of several factors that influence progression to diabetes', g.source='guideline', g.ref='Rec. c, p.9; p.12'
MERGE (h:Entity:RiskFactor {name:'Hypertension'}) SET h.note='Common cardiovascular risk factor in people with prediabetes', h.source='guideline', h.ref='p.11'
MERGE (i:Entity:RiskFactor {name:'Dyslipidemia'}) SET i.note='Common cardiovascular risk factor in people with prediabetes', i.source='guideline', i.ref='p.11'
MERGE (j:Entity:RiskFactor {name:'Tobacco Use'}) SET j.note='Evaluation for tobacco use and cessation referral should be part of routine care', j.source='guideline', j.ref='p.11'
MERGE (k:Entity:RiskFactor {name:'Physical Inactivity'}) SET k.note='Not stated as a risk factor in the guideline; inferred from the benefit of physical activity', k.source='guideline-inferred', k.ref='p.8';

// ---------------- NODES: symptoms (general medical knowledge, NOT from the guideline) ----------------
UNWIND ['Increased thirst','Frequent urination','Fatigue','Blurred vision'] AS s
MERGE (n:Entity:Symptom {name:s}) SET n.source='general';

// ---------------- NODES: screening tests ----------------
MERGE (a:Entity:ScreeningTest {name:'Fasting Plasma Glucose (FPG)'}) SET a.range_prediabetes='100-125 mg/dL', a.source='guideline', a.ref='p.19-20'
MERGE (b:Entity:ScreeningTest {name:'2-h Plasma Glucose (OGTT)'}) SET b.range_prediabetes='140-199 mg/dL', b.source='guideline', b.ref='p.19-20'
MERGE (c:Entity:ScreeningTest {name:'HbA1c'}) SET c.range_prediabetes='5.7-6.4%', c.note='Reflects mean glucose over the previous 8-12 weeks', c.source='guideline', c.ref='Glossary, p.2; p.19-20'
MERGE (d:Entity:ScreeningTest {name:'Vitamin B12 level'}) SET d.note='Periodic monitoring for people on long-term metformin', d.source='guideline', d.ref='p.10';

// ---------------- NODES: interventions ----------------
MERGE (a:Entity:Intervention {name:'Intensive Lifestyle Program'}) SET a.detail='At least 7% weight loss plus at least 150 min/week moderate activity', a.evidence='Strong recommendation, high certainty', a.effect='DPP trial: 58% risk reduction over 3 years', a.source='guideline', a.ref='Rec. a, p.7-8'
MERGE (b:Entity:Intervention {name:'Physical Activity 150 min/week'}) SET b.detail='Moderate intensity such as brisk walking; at least 3 sessions/week, at least 10 min each', b.effect='44% risk reduction even without the weight-loss goal (DPP)', b.source='guideline', b.ref='Rec. a, p.8'
MERGE (c:Entity:Intervention {name:'7% Weight Loss'}) SET c.detail='Of initial body weight; maximal prevention at 7-10%', c.note='The flowchart on p.20 states a 5-7% goal, while Recommendation a and the DPP rationale state at least 7%', c.source='guideline', c.ref='Rec. a, p.7-8; flowchart p.20'
MERGE (d:Entity:Intervention {name:'Metformin'}) SET d.detail='Recommended for adults with prediabetes aged 25-59 (Rec. c); the flowchart on p.20 positions it when lifestyle intervention is unavailable or unsuccessful', d.evidence='Strong recommendation, high certainty', d.source='guideline', d.ref='Rec. c, p.9-10; flowchart p.20'
MERGE (e:Entity:Intervention {name:'Pharmacotherapy for Weight Loss'}) SET e.evidence='Strong recommendation, moderate certainty', e.source='guideline', e.ref='Rec. f, p.11'
MERGE (f:Entity:Intervention {name:'CVD Risk Factor Screening and Treatment'}) SET f.evidence='Strong recommendation, moderate certainty', f.source='guideline', f.ref='Rec. d, p.10-11'
MERGE (g:Entity:Intervention {name:'Tobacco Cessation'}) SET g.source='guideline', g.ref='p.11';

// ---------------- NODES: diets ----------------
UNWIND ['Mediterranean Diet','Low-Carbohydrate Plan','Low-Fat Diet','DASH Diet'] AS d
MERGE (n:Entity:Diet:Intervention {name:d}) SET n.evidence='Strong recommendation, moderate certainty', n.source='guideline', n.ref='Rec. b, p.9';

// ---------------- NODES: groups, medications, cautions ----------------
MERGE (a:Entity:RiskGroup {name:'High-Risk Group'}) SET a.note='More intensive preventive approaches advised (Rec. e). Rec. e lists the full prediabetes ranges; the evidence summary on p.12 narrows the highest-risk subgroup to FPG 110-125 mg/dL, 2-h glucose 173-199 mg/dL, HbA1c >= 6.0%, BMI >= 35 or history of GDM', a.source='guideline', a.ref='Rec. e, p.11; p.12'
MERGE (b:Entity:Medication {name:'Statins'}) SET b.note='Modestly increase diabetes risk, but cardiovascular benefit exceeds this risk in primary prevention', b.source='guideline', b.ref='p.11'
MERGE (c:Entity:Medication {name:'Pioglitazone'}) SET c.note='May be considered in people with prior stroke plus insulin resistance and prediabetes, to lower the risk of stroke or myocardial infarction', c.source='guideline', c.ref='Rec. d remarks, p.10-11'
MERGE (d:Entity:Caution {name:'Not for children/adolescents'}) SET d.note='These prediabetes interventions are not intended for children and adolescents', d.source='guideline', d.ref='Flowchart, p.20'
MERGE (e:Entity:Caution {name:'Metformin Adverse Effects'}) SET e.note='Diarrhea, bloating and vitamin B12 deficiency; consider periodic B12 monitoring with chronic use', e.source='guideline', e.ref='p.10; flowchart p.20'
MERGE (f:Entity:Caution {name:'Pioglitazone Adverse Effects'}) SET f.note='Weight gain, edema and fracture risk; a lower dose may mitigate adverse effects', f.source='guideline', f.ref='p.10-11';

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

UNWIND ['Increased thirst','Frequent urination','Fatigue','Blurred vision'] AS n
MATCH (a:Entity {name:n}), (b:Entity {name:'Type 2 Diabetes'})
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

// Metformin: particularly effective for the subgroups below (notes record where the guideline text conflicts)
UNWIND ['BMI >= 35','History of GDM'] AS n
MATCH (a:Entity {name:'Metformin'}), (b:Entity {name:n})
MERGE (a)-[r:PARTICULARLY_EFFECTIVE_FOR]->(b) SET r.note='DPP: as effective as lifestyle in BMI >= 35; about 50% risk reduction after GDM (p.10)';

MATCH (a:Entity {name:'Metformin'}), (b:Entity {name:'Elevated Fasting Plasma Glucose'})
MERGE (a)-[r:PARTICULARLY_EFFECTIVE_FOR]->(b) SET r.note='Guideline text conflicts: p.10 reports greater benefit with higher baseline FPG (>= 110 mg/dL), while the flowchart on p.20 lists FPG <= 110 mg/dL', r.source_conflict=true;

MATCH (a:Entity {name:'Metformin'}), (b:Entity {name:'Elevated HbA1c'})
MERGE (a)-[r:PARTICULARLY_EFFECTIVE_FOR]->(b) SET r.note='DPPOS 15-year analysis: greater risk reduction with HbA1c 6.0-6.4% than below 6.0% (p.10)';

MATCH (a:Entity {name:'Metformin'}), (b:Entity {name:'Age'})
MERGE (a)-[r:PARTICULARLY_EFFECTIVE_FOR]->(b) SET r.note='DPP: as effective as lifestyle at ages 25-44; recommendation targets ages 25-59 (p.9-10)';

MATCH (a:Entity {name:'Metformin'}), (b:Entity {name:'Vitamin B12 level'})
MERGE (a)-[:REQUIRES_MONITORING]->(b);

UNWIND [['Metformin','Metformin Adverse Effects'],['Pioglitazone','Pioglitazone Adverse Effects']] AS p
MATCH (a:Entity {name:p[0]}), (b:Entity {name:p[1]})
MERGE (a)-[:HAS_ADVERSE_EFFECTS]->(b);

MATCH (a:Entity {name:'Pioglitazone'}), (b:Entity {name:'Cardiovascular Disease'})
MERGE (a)-[r:CONSIDERED_FOR]->(b) SET r.note='Only in people with prior stroke, insulin resistance and prediabetes, to lower the risk of stroke or myocardial infarction; benefit must be balanced against adverse effects';

UNWIND ['BMI >= 35','History of GDM'] AS n
MATCH (a:Entity {name:n}), (b:Entity {name:'High-Risk Group'})
MERGE (a)-[r:DEFINES]->(b) SET r.basis='Rec. e and the p.12 evidence summary';

UNWIND ['Elevated Fasting Plasma Glucose','Elevated 2-h Postprandial Glucose','Elevated HbA1c'] AS n
MATCH (a:Entity {name:n}), (b:Entity {name:'High-Risk Group'})
MERGE (a)-[r:DEFINES]->(b) SET r.basis='Rec. e uses the full prediabetes range; the p.12 evidence summary narrows it (see highest_risk_threshold)';

// Cleanup for databases loaded with the earlier version of this file (NEEDS was replaced by SHOULD_CONSIDER)
MATCH (:Entity {name:'High-Risk Group'})-[r:NEEDS]->(:Entity) DELETE r;

UNWIND ['Intensive Lifestyle Program','Metformin'] AS n
MATCH (a:Entity {name:'High-Risk Group'}), (b:Entity {name:n})
MERGE (a)-[r:SHOULD_CONSIDER]->(b) SET r.note='Rec. e: more intensive preventive approaches should be considered; metformin is an option for high-risk individuals (p.10)';

MATCH (a:Entity {name:'Statins'}), (b:Entity {name:'Type 2 Diabetes'})
MERGE (a)-[:MAY_INCREASE_RISK_OF]->(b);

MATCH (a:Entity {name:'Not for children/adolescents'}), (b:Entity {name:'Prediabetes'})
MERGE (a)-[:APPLIES_TO]->(b);
