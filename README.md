# 🩺 Diabetes Risk Assessment Assistant

An AI-powered assistant that combines Machine Learning, Retrieval-Augmented Generation (RAG), Graph Databases, and Agentic AI to provide educational diabetes risk assessments and relevant health information.

The project uses **LangGraph** to orchestrate an intelligent agent capable of selecting and interacting with three specialized tools: a Machine Learning classification model, a ChromaDB-based knowledge retrieval system, and a Neo4j graph database.

> **Disclaimer:** This project is intended for educational and informational purposes only. It does not provide medical diagnoses, treatment recommendations, or replace professional medical advice.

---

## 📌 Project Overview

The Diabetes Risk Assessment Assistant aims to provide users with an interactive way to explore diabetes-related risk factors and educational information.

Instead of relying on a single AI model, the system integrates three specialized tools:

1. **Machine Learning:** Estimates diabetes-related risk based on user-provided medical measurements.
2. **ChromaDB (RAG):** Retrieves relevant information from a collection of diabetes-related educational documents.
3. **Neo4j:** Explores relationships between diabetes, symptoms, risk factors, medical conditions, and screening tests.

An LLM-powered agent coordinates these tools through LangGraph and generates a response based on the available results.

---

## 🎯 Project Objectives

- Develop an ML classification model for diabetes-related risk assessment.
- Build a knowledge retrieval system using ChromaDB.
- Represent diabetes-related medical concepts and their relationships using Neo4j.
- Integrate the three tools into an agentic workflow using LangGraph.
- Enable the agent to dynamically select the appropriate tools depending on the user's query.
- Generate clear, informative responses grounded in retrieved information and actual tool outputs.

---

## 🏗️ System Architecture

The system follows an agent-based architecture:

```text
                User
                  |
                  v
             LangGraph Agent
                  |
                  v
              LLM Node
                  |
          Tool Selection
                  |
       +----------+----------+
       |          |          |
       v          v          v
   ML Tool    ChromaDB     Neo4j
       |        Tool        Tool
       |          |          |
       v          v          v
   Risk       Retrieved   Graph
 Prediction   Documents   Results
       |          |          |
       +----------+----------+
                  |
                  v
             LLM Node
                  |
                  v
            Final Response
                  |
                  v
                 User
```

The agent can decide whether to call one tool, multiple tools, ask the user for missing information, or generate a final response.

The workflow has a maximum of five iterations to prevent unnecessary tool execution.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| LangGraph | Agent workflow orchestration |
| LangChain | LLM and tool integration |
| Google_GEMINI | Large Language Model |
| Scikit-learn | Machine Learning |
| Pandas & NumPy | Data preprocessing and analysis |
| ChromaDB | Vector database |
| Sentence Transformers | Text embeddings |
| Neo4j | Graph database |
| Streamlit | User interface |
| Joblib | Saving and loading ML models |
| PyPDF | PDF document processing |

---

## 🔧 Core Components

### 1. Machine Learning Tool

The ML component is responsible for estimating diabetes-related risk based on relevant input measurements.

Main tasks:
- Dataset collection and exploration.
- Data preprocessing and feature engineering.
- Model training and evaluation.
- Model selection and optimization.
- Saving the trained model.
- Exposing a prediction function for the agent.

**Output:** A structured prediction result that the agent can interpret.

### 2. ChromaDB — Knowledge Retrieval Tool

The retrieval component provides educational information from a collection of diabetes-related documents.

Main tasks:
- Collect reliable educational documents.
- Extract and clean document content.
- Split documents into smaller chunks.
- Generate text embeddings.
- Store embeddings and metadata in ChromaDB.
- Retrieve relevant information using semantic similarity.

**Knowledge areas include:**
- Diabetes overview.
- Risk factors.
- Symptoms.
- Prevention.
- Screening tests.
- General educational information.

**Output:** Relevant document chunks and their associated metadata.

### ChromaDB Setup

Follow these steps to set up the ChromaDB vector database:

**Step 1: Install the required dependencies**

```bash
pip install chromadb sentence-transformers
```

**Step 2: Configure environment variables**

Add the following variables to the project's root `.env` file:

```env
CHROMA_PERSIST_DIRECTORY=./chroma_db
COLLECTION_NAME=diabetes_knowledge
```

**Step 3: Prepare the knowledge data**

Run the data preparation script from the project root:

```bash
python Vector_db/prepare_data.py
```

This script processes the source data and generates the knowledge chunks required for the vector database.

**Step 4: Build the vector database**

Run:

```bash
python Vector_db/build_db.py
```

This script:
- Loads the processed chunks from `data/chunks.json`.
- Generates embeddings using the `all-MiniLM-L6-v2` model.
- Creates the `diabetes_knowledge` collection.
- Saves the database locally in the `chroma_db/` directory.

**Step 5: Verify the setup**

After successful execution, make sure the `chroma_db/` directory has been created in the project root.

The vector database is now ready to be used by the RAG component.

**Note:** The first execution may take longer because the embedding model needs to be downloaded. If you update the knowledge data, repeat Steps 3 and 4 to rebuild the database. Rebuilding deletes the existing collection before creating a new one.

### 3. Neo4j — Graph Database Tool

The graph stores diabetes-related concepts and how they relate to each other. It is built from the Egyptian *Clinical Practice Guidelines: Prevention or Delay of Type 2 Diabetes Mellitus (2024)*. The four symptom nodes are the only exception: they come from general medical knowledge and are tagged `source='general'`.

**Entities (node labels)**

| Label | Examples |
|---|---|
| `Condition` | Prediabetes, Type 2 Diabetes, Cardiovascular Disease |
| `RiskFactor` | BMI >= 35, Elevated HbA1c, History of GDM, Hypertension |
| `Symptom` | Increased thirst, Frequent urination, Fatigue, Blurred vision |
| `ScreeningTest` | FPG, 2-h OGTT, HbA1c, Vitamin B12 level |
| `Intervention` / `Diet` | Intensive Lifestyle Program, Metformin, Mediterranean Diet, DASH Diet |
| `Medication`, `Caution`, `RiskGroup` | Statins, Pioglitazone, Not for children/adolescents, High-Risk Group |

**Main relationships:** `RISK_FACTOR_FOR`, `INDICATES`, `PROGRESSES_TO`, `SYMPTOM_OF`, `DETECTS`, `SCREENS_FOR`, `RECOMMENDED_FOR`, `PARTICULARLY_EFFECTIVE_FOR`, `SHOULD_CONSIDER`, `CONSIDERED_FOR`, `INCLUDES`, `DEFINES`, `REQUIRES_MONITORING`, `HAS_ADVERSE_EFFECTS`, `MAY_INCREASE_RISK_OF`, `APPLIES_TO`.

Size: 41 nodes and 59 relationships.

**Provenance and notes.** Every guideline node has a `ref` property with the printed page number of the guideline PDF (and the recommendation letter where it applies). Where the guideline text is inconsistent, the graph keeps both values instead of picking one:

| Topic | What the guideline says |
|---|---|
| Metformin and FPG | p.10: greater benefit with higher baseline FPG (>= 110 mg/dL). Flowchart p.20: FPG <= 110 mg/dL. The edge carries `source_conflict=true` and a note. |
| High-risk group | Rec. e (p.11) lists the full prediabetes ranges. The evidence summary (p.12) narrows the highest-risk subgroup (FPG 110-125, 2-h glucose 173-199, HbA1c >= 6.0%). Both are stored (`threshold` and `highest_risk_threshold`). |
| Weight-loss goal | Flowchart p.20 gives 5-7%; Recommendation a gives at least 7%. Noted on the `7% Weight Loss` node. |
| Physical inactivity | Not stated as a risk factor in the guideline; tagged `source='guideline-inferred'`. |

Metformin dosing from the flowchart (p.20) is deliberately not stored: the assistant is educational and does not give doses.

**Agent tool:** `query_diabetes_graph(query_type, name)` in `src/diabetes_agent/tools/graph_tool.py`
(LangChain wrapper: `graph_query_tool`).

The LLM only picks a `query_type` and an entity `name`. The Cypher queries are fixed and parameterized, so the model never writes Cypher.

| `query_type` | Returns |
|---|---|
| `describe` | Details about an entity |
| `neighbors` | Everything directly connected to an entity |
| `interventions_for` | Preventive measures for a condition or risk factor, always with `important_cautions` (for example: not for children and adolescents) |
| `risk_factors_of` | Risk factors (with thresholds) for a condition; for Prediabetes it also returns the factors that raise the risk of progression to diabetes |
| `screening_for` | Screening tests and their ranges |
| `symptoms_of` | Symptoms of a condition |
| `cautions_for` | Cautions, adverse effects and monitoring linked to an entity |

The tool always returns JSON with `status` (`ok`, `no_results` or `error`). A `no_results` answer includes a `scope_note`: the graph covers prevention of type 2 diabetes, not treatment. Invalid inputs and Neo4j failures return an error JSON instead of raising, so the agent loop never crashes.

#### Neo4j setup

1. Create a free **AuraDB** instance at https://console.neo4j.io and download the credentials file (the password is shown only once).
2. Copy `.env.example` to `.env` and fill in `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD` and `NEO4J_DATABASE` from that file. Never commit `.env`.
3. Load the graph (safe to re-run):
   ```bash
   python neo4j/load_graph.py
   ```
   Expected output: `Done. 34 statements ran. Graph has 41 nodes and 59 relationships.`
4. Test the tool on its own:
   ```bash
   python src/diabetes_agent/tools/graph_tool.py
   pytest tests/test_graph_tool.py
   ```
5. To inspect the graph, open the instance in Aura, go to **Query**, and run:
   ```cypher
   MATCH (n)-[r]->(m) RETURN n, r, m
   ```
![Graph schema](docs/graph_schema.svg) 
## 🤖 Agent Workflow

The LangGraph agent coordinates the three tools.

The workflow follows these steps:

1. Receive a user query.
2. Analyze the query using the LLM.
3. Determine which tool or tools are needed.
4. Execute the selected tool.
5. Receive and interpret the tool results.
6. Decide whether another tool call is necessary.
7. Generate the final response.

The agent supports dynamic tool selection and has a maximum of five iterations.

Every iteration should be logged, including:
- Iteration number.
- Selected action or tool.
- Tool input.
- Tool output.
![Agent Graph](src/diabetes_agent/agent/agent_graph.png)
---

## 📁 Project Structure

```text
diabetes-agent/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   └── model_training.ipynb
│
├── src/
│   └── diabetes_agent/
│       ├── tools/
│       │   ├── ml_tool.py
│       │   ├── vector_tool.py
│       │   └── graph_tool.py
│       │
│       ├── agent/
│       │   ├── agent.py
│       │   └── state.py
│       │
│       ├── config/
│       │   └── settings.py
│       │
│       ├── app.py
│       └── logger.py
│
├── models/
├── chroma_db/
├── neo4j/
├── logs/
├── docs/
├── tests/
|── Vector_db/
|
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation and Setup

### Prerequisites

Make sure you have the following installed:

- Python 3.11
- Git
- Neo4j Desktop or a Neo4j server
- An GOOGLE_GEMINI API key

### 1. Clone the Repository

```bash
git clone <repository-url>
cd diabetes-agent
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root based on `.env.example`.

Configure the required values:

```env
GOOGLE_API_KEY=your_api_key
GEMINI_MODEL=gemini-3.5-flash-lite

NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_password
NEO4J_DATABASE=neo4j

CHROMA_PERSIST_DIRECTORY=./chroma_db
COLLECTION_NAME=diabetes_knowledge

MODEL_PATH=./models/diabetes_model.joblib

MAX_ITERATIONS=5
```

Never commit your actual `.env` file or API keys to GitHub.

### 5. Run the Application

Once the components and application entry point are implemented, start the application using:

```bash
streamlit run src/diabetes_agent/app.py
```

---

## 🧪 Testing

Each component should be tested independently before integration.

```bash
pytest tests/
```

Testing will cover:

- ML model predictions.
- ChromaDB document retrieval.
- Neo4j graph queries.
- LangGraph tool selection.
- Agent iteration limits.
- Error handling.
- End-to-end agent responses.

---

## 📊 Expected Outcomes

The completed system is expected to:

- Estimate diabetes-related risk using a trained ML classifier.
- Retrieve relevant educational information from a vector database.
- Explore relationships between medical concepts through a graph database.
- Dynamically coordinate all three tools using LangGraph.
- Provide understandable responses grounded in actual tool outputs.

---

## 👥 Team

Developed as a university project by a team of six AI students.

**Course:** Introduction to Data Science

**Project:** Diabetes Risk Assessment Assistant

---

## ⚠️ Disclaimer

This system is an academic prototype designed for educational and research purposes. Its predictions should not be interpreted as medical diagnoses. Users should consult qualified healthcare professionals for medical evaluation and decisions.
