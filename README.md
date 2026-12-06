# 🩺 Diabetes Risk Assessment Assistant

An AI-powered Diabetes Risk Assessment Assistant that integrates **Machine Learning, Retrieval-Augmented Generation (RAG), Graph Databases, and Agentic AI** to provide educational diabetes risk assessments and relevant health information.

The project uses **LangGraph** to orchestrate an intelligent agent capable of dynamically selecting and interacting with three specialized tools:

1. A Machine Learning classification model for diabetes risk prediction.
2. A ChromaDB-based knowledge retrieval system.
3. A Neo4j graph database for exploring relationships between diabetes-related medical concepts.

The application provides an interactive chat interface built with Streamlit and uses Google Gemini as its Large Language Model (LLM).

> **Disclaimer:** This project is intended for educational and informational purposes only. It does not provide medical diagnoses or replace professional medical advice. Predictions and retrieved information should not be used as a substitute for clinical evaluation.

---

## 📌 Project Overview

The Diabetes Risk Assessment Assistant aims to provide users with an interactive way to explore diabetes-related risk factors, understand relevant medical information, and receive an ML-based risk estimation.

Instead of relying on a single AI model, the system integrates three specialized tools:

- **Machine Learning:** Estimates diabetes-related risk based on user-provided medical measurements.
- **ChromaDB (RAG):** Retrieves relevant information from diabetes-related educational documents and clinical guidelines.
- **Neo4j:** Explores relationships between diabetes, symptoms, risk factors, medical conditions, screening tests, and preventive interventions.

An LLM-powered agent coordinates these tools through LangGraph. It determines which tools are relevant to a user's question, executes them when necessary, interprets their outputs, and generates a response grounded in the available information.

---

## 🎯 Project Objectives

- Develop a Machine Learning classification model for diabetes-related risk assessment.
- Prepare and preprocess a diabetes dataset for model training.
- Build a knowledge retrieval system using ChromaDB and text embeddings.
- Represent diabetes-related medical concepts and their relationships using Neo4j.
- Integrate the three specialized tools into an agentic workflow using LangGraph.
- Enable dynamic tool selection depending on the user's query.
- Maintain conversation context and collect missing user measurements.
- Implement iteration limits and error handling to control agent execution.
- Generate clear, informative responses grounded in actual tool outputs.

---

## 🏗️ System Architecture

The system follows an agent-based architecture in which the LLM decides whether to answer directly, request missing information, or execute one or more specialized tools.

```text
                    User
                      |
                      v
              Streamlit Application
                      |
                      v
                LangGraph Agent
                      |
                      v
                  LLM Node
                      |
                Tool Selection
                      |
          +-----------+-----------+
          |           |           |
          v           v           v
       ML Tool    ChromaDB Tool  Neo4j Tool
          |           |           |
          v           v           v
      Prediction   Retrieved    Graph Query
       Results     Documents      Results
          |           |           |
          +-----------+-----------+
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

The agent can:

- Select an appropriate tool based on the user's request.
- Execute multiple tools when additional information is required.
- Ask users for missing or invalid measurements.
- Retain relevant conversation context.
- Generate a final response based on tool outputs.
- Stop execution when the maximum iteration limit is reached.

The workflow uses a maximum of **five tool execution rounds** to prevent unnecessary tool calls.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| LangGraph | Agent workflow orchestration |
| LangChain | LLM and tool integration |
| Google Gemini | Large Language Model |
| Scikit-learn | Machine Learning |
| Pandas & NumPy | Data preprocessing and analysis |
| Joblib | Saving and loading the trained model |
| ChromaDB | Vector database |
| Sentence Transformers | Text embeddings |
| Neo4j | Graph database |
| Streamlit | Interactive user interface |
| PyPDF | PDF document processing |
| Pytest | Automated testing |

---

## 🔧 Core Components

### 1. Machine Learning Tool

The ML component estimates diabetes-related risk based on medical measurements provided by the user.

#### Dataset

**Pima Indians Diabetes Dataset**

- Source: [Kaggle – Pima Indians Diabetes Dataset](https://www.kaggle.com/datasets/kumargh/pimaindiansdiabetescsv)
- Number of records: 768
- Number of input features: 8
- Target variable: `Outcome`
- Problem type: Binary classification

The dataset contains the following attributes:

| Feature | Description |
|---|---|
| `Pregnancies` | Number of times pregnant |
| `Glucose` | Plasma glucose concentration |
| `BloodPressure` | Diastolic blood pressure |
| `SkinThickness` | Triceps skin fold thickness |
| `Insulin` | 2-hour serum insulin |
| `BMI` | Body Mass Index |
| `DiabetesPedigreeFunction` | Diabetes pedigree function |
| `Age` | Patient age |
| `Outcome` | Target: 0 = No diabetes, 1 = Diabetes |

#### Main Tasks

- Dataset collection and exploration.
- Data preprocessing and cleaning.
- Handling invalid or missing measurements.
- Feature preparation.
- Model training and evaluation.
- Saving the trained model using Joblib.
- Loading the saved model for predictions.
- Exposing a prediction function for the LangGraph agent.

#### Prediction Tool

The ML prediction function is:

`predict_diabetes_risk(glucose, blood_pressure, bmi, age)`

It receives four measurements:

- Glucose
- Blood pressure
- BMI
- Age

The model generates a diabetes-related risk probability, which is mapped to a risk category.

| Probability | Risk Category |
|---|---|
| Below 35% | Low |
| 35% to below 65% | Moderate |
| 65% or above | High |

The tool validates user inputs and returns structured results containing the prediction status, risk category, probability, input measurements, and an educational disclaimer.

The trained model is stored at:

`models/diabetes_model.joblib`

**Note:** The original dataset contains eight input features. The current prediction interface accepts four measurements. The training notebook and saved model must use a consistent feature configuration.

---

### 2. ChromaDB — Knowledge Retrieval Tool

The retrieval component provides educational information from a collection of diabetes-related documents.

#### Main Tasks

- Collect diabetes-related educational documents and clinical guidelines.
- Extract text from PDF documents.
- Clean extracted content.
- Split documents into smaller chunks with overlap.
- Generate text embeddings using Sentence Transformers.
- Store embeddings and metadata in ChromaDB.
- Retrieve relevant information using semantic similarity.

#### Embedding Model

`all-MiniLM-L6-v2`

#### Knowledge Areas

The knowledge base includes information about:

- Diabetes overview.
- Risk factors.
- Symptoms.
- Prevention.
- Screening tests.
- Lifestyle interventions.
- Relevant clinical recommendations.

#### Storage

The vector database uses a persistent ChromaDB collection:

`diabetes_knowledge`

The database is stored locally in:

`chroma_db/`

#### ChromaDB Setup

Follow these steps to prepare and build the vector database.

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

Run the preparation script from the project root:

```bash
python Vector_db/prepare_data.py
```

This script extracts and processes the source documents and generates the knowledge chunks stored in:

`data/chunks.json`

**Step 4: Build the vector database**

```bash
python Vector_db/build_db.py
```

This script:

- Loads the processed chunks.
- Generates embeddings using `all-MiniLM-L6-v2`.
- Creates the `diabetes_knowledge` collection.
- Stores embeddings and metadata.
- Persists the database locally in `chroma_db/`.
- Verifies the collection and performs a sample retrieval.

**Step 5: Verify the setup**

After successful execution, make sure the `chroma_db/` directory has been created and contains the persisted database.

The vector database is now ready to be used by the RAG component.

**Note:** The first execution may take longer because the embedding model needs to be downloaded. If the knowledge documents are updated, repeat the preparation and build steps.

The current build script's reset option deletes all collections in the configured ChromaDB database before rebuilding. Back up other collections if they are stored in the same database.

#### Agent Tool

The retrieval functionality is exposed through:

`search_diabetes_guidelines`

The tool accepts a user query, retrieves semantically relevant document chunks, and returns structured results containing document content and metadata such as source and page information.

It also handles invalid queries, retrieval errors, and cases where no relevant results are found.

---

### 3. Neo4j — Graph Database Tool

The graph database represents diabetes-related medical concepts and their relationships.

The graph is built primarily from:

**Egyptian Clinical Practice Guidelines: Prevention or Delay of Type 2 Diabetes Mellitus (2024).**

The four symptom nodes are the only exception. They come from general medical knowledge and are tagged with `source='general'`.

#### Entities (Node Labels)

| Label | Examples |
|---|---|
| `Condition` | Prediabetes, Type 2 Diabetes, Cardiovascular Disease |
| `RiskFactor` | BMI >= 35, Elevated HbA1c, History of GDM, Hypertension |
| `Symptom` | Increased thirst, Frequent urination, Fatigue, Blurred vision |
| `ScreeningTest` | FPG, 2-h OGTT, HbA1c, Vitamin B12 level |
| `Intervention` | Intensive Lifestyle Program, Metformin |
| `Diet` | Mediterranean Diet, DASH Diet |
| `Medication` | Statins, Pioglitazone |
| `Caution` | Medication-related cautions |
| `RiskGroup` | High-Risk Group |

#### Main Relationships

The graph contains relationships such as:

- `RISK_FACTOR_FOR`
- `INDICATES`
- `PROGRESSES_TO`
- `SYMPTOM_OF`
- `DETECTS`
- `SCREENS_FOR`
- `RECOMMENDED_FOR`
- `PARTICULARLY_EFFECTIVE_FOR`
- `SHOULD_CONSIDER`
- `CONSIDERED_FOR`
- `INCLUDES`
- `DEFINES`
- `REQUIRES_MONITORING`
- `HAS_ADVERSE_EFFECTS`
- `MAY_INCREASE_RISK_OF`
- `APPLIES_TO`

**Graph size:**

- 41 nodes.
- 59 relationships.

#### Provenance and Clinical Notes

Guideline-based graph nodes include a `ref` property containing the printed page number of the guideline PDF and the recommendation letter where applicable.

Where guideline statements are inconsistent, the graph preserves both values rather than selecting one without justification.

| Topic | Stored information |
|---|---|
| Metformin and FPG | Page 10 describes greater benefit with higher baseline FPG (>= 110 mg/dL). The flowchart on page 20 gives FPG <= 110 mg/dL. The edge records `source_conflict=true` and a note. |
| High-risk group | Recommendation e (page 11) lists the prediabetes ranges. The evidence summary (page 12) identifies a narrower highest-risk subgroup. Both are stored. |
| Weight-loss goal | The flowchart on page 20 gives 5–7%, while Recommendation a gives at least 7%. This difference is documented. |
| Physical inactivity | Not explicitly stated as a risk factor in the guideline; tagged as `source='guideline-inferred'`. |

Metformin dosing from the flowchart is deliberately not stored because the assistant is designed for educational information rather than medication dosing.

#### Graph Query Tool

The graph functionality is exposed through:

`query_diabetes_graph(query_type, name)`

The LangChain tool wrapper is:

`graph_query_tool`

The LLM selects a query type and an entity name. Cypher queries are fixed and parameterized, so the model does not generate arbitrary Cypher queries.

| Query Type | Purpose |
|---|---|
| `describe` | Returns details about an entity |
| `neighbors` | Returns entities directly connected to an entity |
| `interventions_for` | Retrieves preventive measures and important cautions |
| `risk_factors_of` | Retrieves risk factors and associated thresholds |
| `screening_for` | Retrieves screening tests and their ranges |
| `symptoms_of` | Retrieves symptoms associated with a condition |
| `cautions_for` | Retrieves cautions, adverse effects, and monitoring information |

The tool returns structured JSON with a status:

- `ok`
- `no_results`
- `error`

Invalid inputs and Neo4j failures are handled without crashing the agent workflow.

#### Neo4j Setup

1. Create a free Neo4j AuraDB instance at [Neo4j Aura Console](https://console.neo4j.io/).

2. Download the credentials and configure the following variables in your root `.env` file:

```env
NEO4J_URI=your_neo4j_uri
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_password
NEO4J_DATABASE=neo4j
```

3. Load the graph from the project root:

```bash
python neo4j/load_graph.py
```

The expected graph size is 41 nodes and 59 relationships.

4. Test the graph tool:

```bash
python src/diabetes_agent/tools/graph_tool.py
pytest tests/test_graph_tool.py
```

5. To inspect the graph, open your Neo4j Aura instance, go to Query, and execute:

```cypher
MATCH (n)-[r]->(m)
RETURN n, r, m
```

#### Graph Schema

![Graph Schema](docs/graph_schema.svg)

---

## 🤖 Agent Workflow — LangGraph

The LangGraph agent coordinates the three specialized tools using Google Gemini.

#### Workflow Steps

1. Receive a user query.
2. Analyze the request using the LLM.
3. Determine whether a tool is required.
4. Select one or more appropriate tools.
5. Execute the selected tools.
6. Receive and interpret the tool results.
7. Decide whether another tool execution round is necessary.
8. Generate the final response.

#### Available Tools

| Tool | Responsibility |
|---|---|
| `diabetes_prediction_tool` | Predicts diabetes-related risk using the trained ML model |
| `graph_query_tool` | Retrieves structured relationships from Neo4j |
| `search_diabetes_guidelines` | Retrieves relevant educational information from ChromaDB |

#### Agent State

The agent maintains a state containing:

- Conversation messages.
- Tool execution results.
- Iteration count.

Conversation history allows the assistant to retain relevant measurements and context across messages.

#### Conditional Routing

The workflow uses conditional routing to decide whether to:

- Execute selected tools.
- Generate a final response.
- Stop tool execution after reaching the iteration limit.

#### Iteration Limit

The agent has a configurable maximum of five tool execution rounds.

This prevents an endless tool-calling loop and ensures the agent eventually produces a final response.

#### Logging

Agent activity is recorded in:

`logs/agent.log`

The logs include:

- Iteration number.
- Selected action or tool.
- Tool inputs.
- Tool outputs.
- Final response.
- Total tool execution rounds.
- Tools used.

#### Agent Workflow Diagram

![Agent Graph](src/diabetes_agent/agent/agent_graph.png)

---

## 📁 Project Structure

```text
diabetes-agent/
│
├── data/
│   ├── raw/
│   └── chunks.json
│
├── models/
│   └── diabetes_model.joblib
│
├── chroma_db/
│
├── neo4j/
│   ├── load_graph.py
│   └── load_graph.cypher
│
├── Vector_db/
│   ├── prepare_data.py
│   ├── build_db.py
│   ├── test_logs.json
│   └── test_logs.md
│
├── notebooks/
│   └── model_training.ipynb
│
├── docs/
│   └── graph_schema.svg
│
├── src/
│   └── diabetes_agent/
│       ├── agent/
│       │   ├── agent.py
│       │   └── state.py
│       │
│       ├── config/
│       │   └── settings.py
│       │
│       ├── tools/
│       │   ├── ml_tool.py
│       │   ├── vector_tool.py
│       │   └── graph_tool.py
│       │
│       ├── app.py
│       └── logger.py
│
├── tests/
│
├── logs/
│   └── agent.log
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation and Setup

### Prerequisites

Make sure the following are installed:

- Python 3.13.5 (project development and testing environment).
- Git.
- Neo4j AuraDB account or a compatible Neo4j server.
- Google Gemini API key.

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

Configure the required variables:

```env
GOOGLE_API_KEY=your_api_key
GEMINI_MODEL=gemini-3.5-flash-lite

NEO4J_URI=your_neo4j_uri
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_password
NEO4J_DATABASE=neo4j

CHROMA_PERSIST_DIRECTORY=./chroma_db
COLLECTION_NAME=diabetes_knowledge

MODEL_PATH=./models/diabetes_model.joblib

MAX_ITERATIONS=5
```

Use the appropriate Neo4j connection details for your deployment.

**Security:** Never commit your actual `.env` file, passwords, or API keys to GitHub. Only commit `.env.example` with placeholder values.

### 5. Prepare the Vector Database

If the ChromaDB artifacts are not already available, follow the ChromaDB setup instructions above:

```bash
python Vector_db/prepare_data.py
python Vector_db/build_db.py
```

### 6. Load the Neo4j Graph

```bash
python neo4j/load_graph.py
```

### 7. Run the Application

Start the Streamlit application:

```bash
streamlit run src/diabetes_agent/app.py
```

The application will open in your browser.

---

## 🧪 Testing

The project uses **Pytest** to test individual components and integrated agent behavior.

Run the complete test suite from the project root:

```bash
pytest tests/ -v
```

### Testing Coverage

The tests cover:

**Machine Learning**
- Valid prediction inputs.
- Probability range.
- Risk category generation.
- Missing and invalid inputs.
- Structured prediction results.

**ChromaDB**
- Document chunk preparation.
- Embedding and storage.
- Semantic retrieval.
- Invalid and irrelevant queries.
- Retrieval error handling.

**Neo4j**
- Graph query types.
- Node and relationship integrity.
- Invalid query handling.
- No-results behavior.
- Database error handling.

**LangGraph and Agent**
- Tool registration.
- Dynamic tool selection.
- ML, graph, and RAG tool execution.
- Conversation history.
- Conditional routing.
- Error handling.
- Maximum iteration limit.

### Iteration Limit Test

A dedicated integration test verifies that the LangGraph workflow stops after five tool execution rounds.

Run:

```bash
pytest tests/test_iteration_limit.py -v -s
```

Expected result:

```text
========== ITERATION LIMIT TEST ==========
Tool execution rounds: 5
Model calls: 6
Final response calls: 1
Final iteration count: 5
Result: MAXIMUM ITERATION LIMIT WORKS

1 passed
```

### Test Results

The project test suite was executed with the following results:

| Test Result | Count |
|---|---:|
| Total tests collected | 85 |
| Passed | 81 |
| Failed | 4 |

The four failures were in Streamlit UI tests involving expected titles, welcome-message text, prediction display, and new-chat wording. These were identified as mismatches between test expectations and the current UI implementation.

The dedicated maximum iteration limit test also passed independently.

---

## 📊 Expected Outcomes

The completed system aims to:

- Estimate diabetes-related risk using a trained ML classifier.
- Retrieve relevant educational information from a vector database.
- Explore relationships between medical concepts through a graph database.
- Dynamically coordinate specialized tools using LangGraph.
- Maintain conversation context across user interactions.
- Handle missing information and invalid inputs.
- Limit unnecessary tool execution.
- Provide understandable responses grounded in actual tool outputs.

---

## 👥 Team

Developed as a university project by a team of six AI students.

**Course:** Introduction to Data Science

**Project:** Diabetes Risk Assessment Assistant

---

## ⚠️ Disclaimer

This system is an academic prototype designed for educational and research purposes. Its predictions are not medical diagnoses and should not be used to make medical decisions.

The Pima Indians Diabetes Dataset has specific population characteristics and limitations. Its predictions may not generalize to other populations.

Users should consult qualified healthcare professionals for medical evaluation, diagnosis, and treatment decisions.
