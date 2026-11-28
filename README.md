# Blog Writing Agent

> A multi-agent LangGraph system that researches, plans, and writes complete technical blog posts in parallel — from a single topic prompt to a fully-formatted Markdown file.

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.3+-1a1a2e?style=flat-square&logo=chainlink&logoColor=white)](https://github.com/langchain-ai/langgraph)
[![LangChain](https://img.shields.io/badge/LangChain-0.3+-2d3436?style=flat-square&logo=chainlink&logoColor=white)](https://www.langchain.com/)
[![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4.1--mini-412991?style=flat-square&logo=openai&logoColor=white)](https://platform.openai.com/)
[![Groq](https://img.shields.io/badge/Groq-API-F55036?style=flat-square&logo=groq&logoColor=white)](https://console.groq.com/)
[![Tavily](https://img.shields.io/badge/Tavily-Search-0057FF?style=flat-square&logo=searxng&logoColor=white)](https://tavily.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40+-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063?style=flat-square&logo=pydantic&logoColor=white)](https://docs.pydantic.dev/)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Problem Statement](#problem-statement)
3. [Project Motivation](#project-motivation)
4. [Key Features](#key-features)
5. [Technology Stack](#technology-stack)
6. [Architecture Overview](#architecture-overview)
7. [LangGraph Workflow](#langgraph-workflow)
8. [Orchestrator–Worker Architecture](#orchestratorworker-architecture)
9. [LangGraph State Management](#langgraph-state-management)
10. [Parallel Execution and Fan-Out](#parallel-execution-and-fan-out)
11. [Pydantic Structured Output](#pydantic-structured-output)
12. [Reducer and Result Aggregation](#reducer-and-result-aggregation)
13. [Markdown File Generation](#markdown-file-generation)
14. [Project Folder Structure](#project-folder-structure)
15. [Installation Instructions](#installation-instructions)
16. [Environment Variables Setup](#environment-variables-setup)
17. [How to Run the Project](#how-to-run-the-project)
18. [Example Input and Output](#example-input-and-output)
19. [Notebook Learning Progression](#notebook-learning-progression)
20. [Screenshots](#screenshots)
21. [Future Improvements](#future-improvements)
22. [Learning Outcomes](#learning-outcomes)
23. [Challenges and Solutions](#challenges-and-solutions)
24. [Author Information](#author-information)
25. [License](#license)

---

## Project Overview

**Blog Writing Agent** is a production-grade, multi-agent AI system built with **LangGraph** and **LangChain** that autonomously generates long-form, structured technical blog posts from a single topic prompt.

The agent employs an **Orchestrator–Worker architecture** combined with **parallel fan-out execution** via LangGraph's `Send` API. A router first determines whether the topic requires live web research (using Tavily Search), then an orchestrator decomposes the topic into 5–9 structured writing tasks. Each task is dispatched to a **parallel worker agent** that writes one complete section. The results are aggregated by a **reducer subgraph** that:

1. Merges sections in deterministic order
2. Optionally injects AI-generated images via Gemini
3. Saves the final blog as a `.md` file

A **Streamlit frontend** provides a real-time UI for topic input, progress monitoring, evidence inspection, blog preview with local image rendering, and one-click Markdown/ZIP download.

---

## Problem Statement

Writing a high-quality, well-researched technical blog post is time-consuming and sequential by nature: research first, outline next, then write section by section. This process cannot take advantage of modern LLMs' capability to work on multiple independent tasks simultaneously.

Existing prompt-based approaches either:
- Write the whole blog in one monolithic LLM call (losing quality, coherence, and depth)
- Run sections sequentially (slow)
- Lack grounding against real-world facts (hallucination risk)

This project solves all three problems using LangGraph's stateful, parallel multi-agent execution.

---

## Project Motivation

This project was built to explore and demonstrate:

- **LangGraph's parallel execution model** using `Send` for fan-out and `operator.add` as a reducer
- **Orchestrator–Worker multi-agent pattern** where a planning agent decomposes a task and multiple execution agents work concurrently
- **Pydantic-validated structured LLM output** to enforce schema-safe planning and routing decisions
- **Conditional routing** based on LLM-determined research requirements (`closed_book`, `hybrid`, `open_book`)
- **Tool-augmented agents** using Tavily for real-time web search and evidence synthesis
- **Stateful reducer subgraph** that sorts, assembles, and optionally enriches sections with AI-generated images
- **Streamlit-based observability UI** that streams graph execution events in real time

The project is structured as a learning progression across five notebooks, evolving from a minimal Groq-powered agent to a full multi-modal pipeline with image generation.

---

## Key Features

| Feature | Description |
|---|---|
| Intelligent Router | LLM-driven routing determines if web research is needed before planning |
| Tavily Web Research | Fetches and synthesizes live evidence with recency filtering |
| Pydantic Structured Planning | Schema-enforced `Plan` and `Task` objects with per-section directives |
| Parallel Fan-Out | All sections written simultaneously using LangGraph `Send` |
| Deterministic Ordering | Sections sorted by `task_id` before assembly |
| Reducer Subgraph | 3-node merger pipeline: merge → decide images → generate/place images |
| AI Image Generation | Optional Gemini-powered technical diagrams inline in the blog |
| Markdown Output | Clean, publication-ready `.md` file with sanitized filename |
| Streamlit Frontend | Real-time progress, evidence viewer, preview, and download |
| Past Blog Loader | Browse and reload any previously generated `.md` blog in the UI |
| Graceful Fallbacks | Missing API keys degrade gracefully (research skipped, images replaced with error blocks) |
| Blog Kind Classification | Supports `explainer`, `tutorial`, `news_roundup`, `comparison`, `system_design` formats |

---

## Technology Stack

| Component | Technology | Purpose |
|---|---|---|
| Agent Orchestration | [LangGraph](https://github.com/langchain-ai/langgraph) `>=0.3` | Stateful graph, fan-out, reducer subgraph |
| LLM Framework | [LangChain](https://www.langchain.com/) `>=0.3` | Message templates, structured output |
| Production LLM | [OpenAI GPT-4.1-mini](https://platform.openai.com/) via `langchain-openai` | All nodes in `bwa_backend.py` |
| Beginner Notebook LLM | [Groq API](https://console.groq.com/) via `langchain-groq` | `1_bwa_basic.ipynb` (ChatGroq) |
| Structured Output | [Pydantic v2](https://docs.pydantic.dev/) | `Plan`, `Task`, `RouterDecision`, `EvidenceItem`, `ImageSpec` schemas |
| Web Research | [Tavily Search](https://tavily.com/) via `langchain-community` | Research node, evidence synthesis |
| Image Generation | [Google Gemini](https://deepmind.google/technologies/gemini/) (`gemini-2.5-flash-image`) | AI-generated technical diagrams |
| Frontend UI | [Streamlit](https://streamlit.io/) `>=1.40` | Interactive blog generation UI |
| Data Display | [Pandas](https://pandas.pydata.org/) | Plan/evidence tables in UI |
| Environment | [python-dotenv](https://github.com/theskumar/python-dotenv) | API key management |

---

## Architecture Overview

The system is composed of two layers:

**Layer 1 — LangGraph Graph (`bwa_backend.py`)**
A compiled `StateGraph` with seven nodes: `router`, `research`, `orchestrator`, `worker` (invoked in parallel N times), and a reducer subgraph of three nodes (`merge_content`, `decide_images`, `generate_and_place_images`).

**Layer 2 — Streamlit UI (`bwa_frontend.py`)**
A stateful web application that imports and streams the compiled LangGraph `app`, rendering live execution events into five tabs.

### Diagram A — Overall System Architecture

```mermaid
flowchart TD
    UI["🖥️ Streamlit Frontend\nbwa_frontend.py"]
    API["🔗 LangGraph App\nbwa_backend.py"]

    UI -->|"topic + as_of"| API
    API -->|"streaming events"| UI

    subgraph backend["Backend: LangGraph Graph"]
        R["🔀 Router Node\n(RouterDecision)"]
        RS["🔎 Research Node\n(TavilySearch + EvidencePack)"]
        O["🧠 Orchestrator Node\n(Plan + Tasks)"]
        FO["⚡ Fan-Out\n(Send × N tasks)"]
        W1["✍️ Worker 1"] 
        W2["✍️ Worker 2"]
        WN["✍️ Worker N"]
        RG["📦 Reducer Subgraph"]
        MC["🔗 merge_content"]
        DI["🖼️ decide_images"]
        GI["🤖 generate_and_place_images"]

        R -->|"needs_research=true"| RS
        R -->|"needs_research=false"| O
        RS --> O
        O --> FO
        FO --> W1 & W2 & WN
        W1 & W2 & WN -->|"sections[ ]"| RG
        RG --> MC --> DI --> GI
    end

    subgraph apis["External APIs"]
        OAI["OpenAI\nGPT-4.1-mini"]
        TAV["Tavily\nSearch API"]
        GEM["Google Gemini\nImage API"]
    end

    R & RS & O & W1 & W2 & WN & DI -->|"LLM calls"| OAI
    RS -->|"search queries"| TAV
    GI -->|"image prompts"| GEM
```

---

## LangGraph Workflow

### Diagram B — LangGraph Node Execution Flow

```mermaid
flowchart LR
    START(["▶ START"]) --> router["router\nRouterDecision"]
    router -->|"needs_research = true"| research["research\nTavily + EvidencePack"]
    router -->|"needs_research = false"| orchestrator["orchestrator\nPlan + Tasks"]
    research --> orchestrator
    orchestrator -->|"fanout: Send × N"| worker["worker\n× N parallel"]
    worker -->|"operator.add → sections"| merge["merge_content\nSort + Assemble"]
    merge --> decide["decide_images\nGlobalImagePlan"]
    decide --> gen["generate_and_place_images\nGemini + Write .md"]
    gen --> END(["⏹ END"])

    style START fill:#27ae60,color:#fff
    style END fill:#e74c3c,color:#fff
    style worker fill:#2980b9,color:#fff
    style merge fill:#8e44ad,color:#fff
    style decide fill:#8e44ad,color:#fff
    style gen fill:#8e44ad,color:#fff
```

The three purple nodes (`merge_content`, `decide_images`, `generate_and_place_images`) are compiled as a **reducer subgraph** — a nested `StateGraph` that is added as a single node (`reducer`) in the main graph.

---

## Orchestrator–Worker Architecture

### Diagram C — Orchestrator–Worker Detail

```mermaid
flowchart TD
    O["🧠 Orchestrator\nllm.with_structured_output(Plan)"]

    O --> P["Plan\nblog_title, audience, tone,\nblog_kind, constraints"]
    P --> T1["Task 1\nid=1, title, goal,\nbullets, target_words\nrequires_research / citations / code"]
    P --> T2["Task 2\n..."]
    P --> TN["Task N\n(5–9 tasks total)"]

    T1 --> FO1["Send('worker', payload_1)"]
    T2 --> FO2["Send('worker', payload_2)"]
    TN --> FON["Send('worker', payload_N)"]

    FO1 --> W1["Worker 1\nSectionResult: id=1, md"]
    FO2 --> W2["Worker 2\nSectionResult: id=2, md"]
    FON --> WN["Worker N\nSectionResult: id=N, md"]

    W1 & W2 & WN --> R["sections: Annotated[List[tuple[int,str]], operator.add]"]
    R --> MC["merge_content\nSort by task_id → assembled blog"]
```

**Key design decisions:**
- The orchestrator uses `llm.with_structured_output(Plan)` — the LLM **never** returns free-form text; it returns a validated `Plan` object.
- Each `Task` carries `requires_research`, `requires_citations`, and `requires_code` flags that the worker uses to decide how deeply to cite evidence or include code snippets.
- The `fanout()` function converts each task into a `Send("worker", payload)` call — LangGraph executes all of these **in parallel** as separate worker node invocations.

---

## LangGraph State Management

### Diagram D — State Flow Through the Graph

```mermaid
flowchart LR
    subgraph state["GraphState (TypedDict)"]
        direction TB
        s_topic["topic: str"]
        s_mode["mode: str\n'closed_book' | 'hybrid' | 'open_book'"]
        s_needs["needs_research: bool"]
        s_queries["queries: List[str]"]
        s_evidence["evidence: List[EvidenceItem]"]
        s_plan["plan: Optional[Plan]"]
        s_asof["as_of: str (ISO date)"]
        s_recency["recency_days: int"]
        s_sections["sections: Annotated[List[tuple[int,str]], operator.add]\n⬆ REDUCER FIELD"]
        s_merged["merged_md: str"]
        s_placeholders["md_with_placeholders: str"]
        s_specs["image_specs: List[dict]"]
        s_final["final: str"]
    end

    router_node -->|"writes mode, needs_research,\nqueries, recency_days"| s_mode & s_needs & s_queries & s_recency
    research_node -->|"writes evidence"| s_evidence
    orchestrator_node -->|"writes plan"| s_plan
    worker_node -->|"appends (task_id, section_md)\nvia operator.add"| s_sections
    merge_content -->|"writes merged_md"| s_merged
    decide_images -->|"writes md_with_placeholders\nimage_specs"| s_placeholders & s_specs
    gen_node["generate_and_place_images"] -->|"writes final"| s_final
```

The `sections` field is the core parallel-aggregation mechanism. Its type annotation `Annotated[List[tuple[int, str]], operator.add]` tells LangGraph to **concatenate** (not overwrite) all worker return values. After fan-out, `sections` contains one `(task_id, section_md)` tuple from each worker.

---

## Parallel Execution and Fan-Out

LangGraph's `Send` API enables true parallel agent execution. The `fanout` function acts as a **conditional edge** that returns a list of `Send` objects rather than a single node name:

```python
from langgraph.types import Send

def fanout(state: State):
    return [
        Send(
            "worker",           # target node name
            {                   # independent payload for each worker
                "task": task.model_dump(),
                "topic": state["topic"],
                "mode": state["mode"],
                "as_of": state["as_of"],
                "recency_days": state["recency_days"],
                "plan": state["plan"].model_dump(),
                "evidence": [e.model_dump() for e in state.get("evidence", [])],
            },
        )
        for task in state["plan"].tasks
    ]
```

LangGraph resolves all `Send` objects in parallel, calling the `worker` node once for each task with its own isolated payload. Each worker returns `{"sections": [(task.id, section_md)]}` which is accumulated into the global state via `operator.add`.

---

## Pydantic Structured Output

All LLM outputs that drive agent behavior use Pydantic schemas via `llm.with_structured_output(Schema)`. This prevents hallucinated or malformed plans from propagating through the graph.

```python
class Task(BaseModel):
    id: int
    title: str
    goal: str = Field(..., description="One sentence: what the reader should understand.")
    bullets: List[str] = Field(..., min_length=3, max_length=6)
    target_words: int = Field(..., description="Target words (120–550).")
    tags: List[str] = Field(default_factory=list)
    requires_research: bool = False
    requires_citations: bool = False
    requires_code: bool = False

class Plan(BaseModel):
    blog_title: str
    audience: str
    tone: str
    blog_kind: Literal["explainer", "tutorial", "news_roundup", "comparison", "system_design"]
    constraints: List[str] = Field(default_factory=list)
    tasks: List[Task]

class RouterDecision(BaseModel):
    needs_research: bool
    mode: Literal["closed_book", "hybrid", "open_book"]
    reason: str
    queries: List[str] = Field(default_factory=list)
    max_results_per_query: int = Field(5)
```

**Benefits:**
- The orchestrator can **never** return a plan without valid tasks
- The router can **never** return an ambiguous routing decision
- Worker payloads are always type-safe Pydantic objects deserialized from `task.model_dump()`

---

## Reducer and Result Aggregation

After all workers complete, the `reducer` subgraph assembles the final blog in three pipeline steps:

### Step 1 — `merge_content`
Sorts the accumulated `(task_id, section_md)` tuples by `task_id` to guarantee deterministic section order regardless of which worker finished first. Prepends the blog title as an H1 heading.

```python
def merge_content(state: State) -> dict:
    ordered_sections = [md for _, md in sorted(state["sections"], key=lambda x: x[0])]
    body = "\n\n".join(ordered_sections).strip()
    merged_md = f"# {plan.blog_title}\n\n{body}\n"
    return {"merged_md": merged_md}
```

### Step 2 — `decide_images`
Calls the LLM with `llm.with_structured_output(GlobalImagePlan)` to decide if technical diagrams (max 3) would materially improve the blog. Inserts `[[IMAGE_1]]`, `[[IMAGE_2]]`, `[[IMAGE_3]]` placeholders at appropriate positions in the Markdown.

### Step 3 — `generate_and_place_images`
For each `ImageSpec`, calls the **Google Gemini `gemini-2.5-flash-image`** model to generate image bytes, saves them to `images/<filename>.png`, and replaces each placeholder with an inline Markdown image reference. If Gemini is unavailable (no `GOOGLE_API_KEY` or quota error), the placeholder is replaced with a Markdown blockquote describing the intended image — the blog remains usable.

### Diagram E — Sequence Diagram: Fan-Out to Final Assembly

```mermaid
sequenceDiagram
    participant G as Graph Runtime
    participant O as Orchestrator
    participant FO as fanout()
    participant W1 as Worker 1
    participant W2 as Worker 2
    participant WN as Worker N
    participant MC as merge_content
    participant DI as decide_images
    participant GI as generate_and_place_images

    G->>O: invoke orchestrator_node(state)
    O-->>G: Plan {blog_title, tasks[1..N]}
    G->>FO: evaluate conditional edge
    FO-->>G: [Send("worker", p1), Send("worker", p2), ..., Send("worker", pN)]
    
    par Parallel Execution
        G->>W1: worker_node(payload_1)
        G->>W2: worker_node(payload_2)
        G->>WN: worker_node(payload_N)
    end
    
    W1-->>G: {sections: [(1, "## Intro...")]}
    W2-->>G: {sections: [(2, "## Background...")]}
    WN-->>G: {sections: [(N, "## Conclusion...")]}

    Note over G: operator.add accumulates all (id, md) tuples
    
    G->>MC: merge_content(state)
    Note over MC: Sort by task_id → deterministic order
    MC-->>G: {merged_md: "# Title\n\n## Intro...\n\n## Background..."}
    
    G->>DI: decide_images(state)
    DI-->>G: {md_with_placeholders, image_specs}
    
    G->>GI: generate_and_place_images(state)
    GI-->>G: {final: "# Title\n\n![...](images/...)\n..."}
    Note over GI: Writes <slug>.md to disk
```

---

## Markdown File Generation

The final blog is saved to disk with a Windows-safe, URL-friendly filename:

```python
def _safe_slug(title: str) -> str:
    s = title.strip().lower()
    s = re.sub(r"[^a-z0-9 _-]+", "", s)   # remove all special characters
    s = re.sub(r"\s+", "_", s).strip("_")  # spaces → underscores
    return s or "blog"
```

Image filenames from the LLM are additionally sanitized to prevent path traversal:

```python
def _safe_image_filename(raw: str) -> str:
    name = Path(raw).name                           # strip any path prefix
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name)  # remove Windows-invalid chars
    return name.strip(". ") or "image.png"
```

**Output:** `{project_root}/{safe_slug}.md` + `images/*.png`

---

## Project Folder Structure

```
blog-writing-agent-main/
├── bwa_backend.py              # LangGraph compiled graph (all agents + reducer subgraph)
├── bwa_frontend.py             # Streamlit UI (import app from bwa_backend)
│
├── 1_bwa_basic.ipynb           # Notebook 1: Minimal agent (ChatGroq, no research)
├── 2_bwa_improved_prompting.ipynb  # Notebook 2: Better prompts, blog_kind, constraints
├── 3_bwa_research.ipynb        # Notebook 3: Router + Tavily research node added
├── 4_bwa_research_fine_tuned.ipynb # Notebook 4: Recency filtering, as_of date logic
├── 5_bwa_image.ipynb           # Notebook 5: Gemini image generation + reducer subgraph
├── tavily_test.ipynb           # Utility: Tavily API connectivity test
│
├── requirements.txt            # Python dependencies
├── .env.example                # Template for environment variables (never commit .env)
├── .gitignore                  # Excludes secrets, generated files, caches
└── README.md                   # This file
```

---

## Installation Instructions

### Prerequisites

- Python 3.11 or higher
- At minimum an **OpenAI API key** (for the production backend) or **Groq API key** (for Notebook 1)
- Optionally a **Tavily API key** (for web research mode) and **Google API key** (for image generation)

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/udayrastogi0531/Blog-Writing-agent-main.git
cd Blog-Writing-agent-main

# 2. Create and activate a virtual environment (recommended)
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up environment variables
cp .env.example .env
# Then edit .env and add your real API keys
```

---

## Environment Variables Setup

Create a `.env` file in the project root:

```env
# Required for bwa_backend.py and notebooks 2–5
OPENAI_API_KEY=sk-...

# Required for 1_bwa_basic.ipynb (ChatGroq)
GROQ_API_KEY=gsk_...

# Optional — enables web research mode (hybrid / open_book)
TAVILY_API_KEY=tvly-...

# Optional — enables AI image generation via Gemini
GOOGLE_API_KEY=AIza...
```

> **Never commit your `.env` file.** It is listed in `.gitignore`. Use `.env.example` as the template.

### API Keys & Where to Get Them

| Key | Service | URL | Required |
|---|---|---|---|
| `OPENAI_API_KEY` | OpenAI Platform | https://platform.openai.com/api-keys | Yes (backend) |
| `GROQ_API_KEY` | Groq Console | https://console.groq.com | Yes (notebook 1) |
| `TAVILY_API_KEY` | Tavily Dashboard | https://app.tavily.com | Optional |
| `GOOGLE_API_KEY` | Google AI Studio | https://aistudio.google.com | Optional |

---

## How to Run the Project

### Option 1: Streamlit UI (Recommended)

```bash
streamlit run bwa_frontend.py
```

Then open `http://localhost:8501` in your browser.

**Usage:**
1. Enter a topic in the sidebar (e.g., `"Self-Attention Mechanism in Transformers"`)
2. Set the "as-of" date (defaults to today)
3. Click **Generate Blog**
4. Watch the graph execute in real time — tabs update as each node completes
5. Download the Markdown file or the full bundle (MD + images ZIP)

### Option 2: Python Script

```python
from datetime import date
from bwa_backend import app

result = app.invoke({
    "topic": "Self-Attention Mechanism in Transformers",
    "mode": "",
    "needs_research": False,
    "queries": [],
    "evidence": [],
    "plan": None,
    "as_of": date.today().isoformat(),
    "recency_days": 7,
    "sections": [],
    "merged_md": "",
    "md_with_placeholders": "",
    "image_specs": [],
    "final": "",
})

print(result["final"][:500])
```

### Option 3: Jupyter Notebooks

Open any notebook in Jupyter Lab or VS Code. Each notebook is self-contained and builds on the previous:

```bash
jupyter lab
```

---

## Example Input and Output

### Input

```
Topic: "Demystifying Self-Attention: How Transformers Learn to Attend"
As-of date: 2026-11-29
```

### Router Decision

```json
{
  "needs_research": false,
  "mode": "closed_book",
  "reason": "Self-attention is a well-established concept in deep learning literature. No live data required."
}
```

### Generated Plan (sample)

```json
{
  "blog_title": "Demystifying Self-Attention: How Transformers Learn to Attend",
  "audience": "ML practitioners and developers learning transformers",
  "tone": "technical but accessible",
  "blog_kind": "explainer",
  "tasks": [
    {"id": 1, "title": "Introduction to Attention", "target_words": 250, "requires_code": false},
    {"id": 2, "title": "Query, Key, and Value Vectors", "target_words": 350, "requires_code": true},
    {"id": 3, "title": "Scaled Dot-Product Attention", "target_words": 400, "requires_code": true},
    {"id": 4, "title": "Multi-Head Attention", "target_words": 350, "requires_code": false},
    {"id": 5, "title": "Positional Encoding", "target_words": 300, "requires_code": false},
    {"id": 6, "title": "Practical Implications and Use Cases", "target_words": 280, "requires_code": false}
  ]
}
```

All 6 workers execute **in parallel**. After ~15–25 seconds, the reducer assembles:

```
demystifying_self-attention_how_transformers_learn_to_attend.md
```

### Sample Generated Blog Excerpt

```markdown
# Demystifying Self-Attention: How Transformers Learn to Attend

## Introduction to Attention

Attention mechanisms transformed NLP by allowing models to focus on relevant
parts of an input sequence when generating each output token. Unlike RNNs,
which pass information through a sequential hidden state bottleneck,
self-attention computes relationships between *all* pairs of tokens in a
single parallel operation...

## Query, Key, and Value Vectors

At the heart of self-attention are three learned linear projections of each
input embedding: **Query (Q)**, **Key (K)**, and **Value (V)**...

```python
import torch
import torch.nn.functional as F

def scaled_dot_product_attention(Q, K, V):
    d_k = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / (d_k ** 0.5)
    weights = F.softmax(scores, dim=-1)
    return torch.matmul(weights, V)
```

```

---

## Notebook Learning Progression

The five Jupyter notebooks form a step-by-step learning path from a minimal multi-agent prototype to the full production pipeline:

| Notebook | LLM | New Concept Introduced |
|---|---|---|
| `1_bwa_basic.ipynb` | **ChatGroq** (`openai/gpt-oss-120b`) | Core pattern: `orchestrator → Send → worker → reducer`, `operator.add`, basic `Plan`/`Task` Pydantic schemas, Markdown file save |
| `2_bwa_improved_prompting.ipynb` | ChatOpenAI (`gpt-4.1-mini`) | `blog_kind` and `constraints` fields, improved system prompts for tone/audience control |
| `3_bwa_research.ipynb` | ChatOpenAI | Router node (`RouterDecision`), Tavily `research_node`, evidence-grounded worker prompts, `EvidenceItem` schema |
| `4_bwa_research_fine_tuned.ipynb` | ChatOpenAI | `as_of` date, `recency_days` filtering, `open_book` vs `hybrid` recency cutoffs, `(task_id, section_md)` ordered tuple sections |
| `5_bwa_image.ipynb` | ChatOpenAI + Gemini | `GlobalImagePlan` / `ImageSpec` schemas, reducer subgraph (`merge_content → decide_images → generate_and_place_images`), Gemini image API integration |

> **Note:** Notebook 1 uses ChatGroq with `langchain-groq` and requires a `GROQ_API_KEY`. Notebooks 2–5 use `ChatOpenAI` and require an `OPENAI_API_KEY`. The production backend (`bwa_backend.py`) uses ChatOpenAI.

---

## Screenshots

> _Screenshots will be added after the first successful run. Run `streamlit run bwa_frontend.py` and generate a blog to populate these._

**Sidebar — Topic Input**
![Sidebar topic input](docs/screenshots/01_sidebar.png)

**Plan Tab — Generated Blog Structure**
![Plan tab showing task breakdown](docs/screenshots/02_plan_tab.png)

**Evidence Tab — Research Results**
![Evidence tab showing Tavily results](docs/screenshots/03_evidence_tab.png)

**Markdown Preview — Generated Blog**
![Markdown preview of generated blog](docs/screenshots/04_preview_tab.png)

**Images Tab — AI-Generated Diagrams**
![Images tab showing Gemini-generated diagrams](docs/screenshots/05_images_tab.png)

---

## Future Improvements

| Priority | Improvement | Description |
|---|---|---|
| High | Persistent storage | Save blogs to SQLite or a cloud store (S3/GCS) instead of local `.md` files |
| High | Human-in-the-loop | Add a LangGraph `interrupt` between orchestrator and fan-out so users can edit the plan before writing begins |
| High | LangSmith tracing | Integrate LangSmith for full distributed trace observability across all parallel worker calls |
| Medium | Custom citation formatter | Auto-generate IEEE / APA footnotes from `EvidenceItem` objects |
| Medium | Style profiles | Allow users to upload their own writing samples and fine-tune tone/style matching |
| Medium | Multi-modal research | Add image search to the research node for richer evidence (Bing Image Search / Google Custom Search) |
| Low | PDF export | Add a one-click PDF export option in the Streamlit UI using `weasyprint` or `pandoc` |
| Low | Blog series planner | Extend the orchestrator to plan a 5-part series from a single high-level topic |
| Low | RAG over past blogs | Build a vector store from generated blogs to enable semantic search and avoid duplicate content |

---

## Learning Outcomes

Working through this project demonstrates deep understanding of:

- **LangGraph architecture** — how `StateGraph`, nodes, edges, conditional edges, and subgraphs compose into a production workflow
- **Parallel multi-agent patterns** — the `Send` API, fan-out semantics, and how `operator.add` annotated fields aggregate distributed worker outputs
- **Orchestrator–Worker decomposition** — breaking a complex task into an independent plan step and N parallel execution agents
- **Pydantic structured output** — schema-enforcing LLM responses to make agent behavior deterministic and debuggable
- **Conditional routing** — LLM-driven routing decisions that adapt the graph's execution path based on topic characteristics
- **Tool-augmented agents** — integrating external APIs (Tavily, Gemini) as optional, gracefully-degrading components
- **Stateful reducers** — the difference between `operator.add` (append) and default LangGraph overwrite semantics
- **Subgraph patterns** — compiling a nested `StateGraph` and embedding it as a single node in a parent graph
- **Streamlit + LangGraph streaming** — consuming `stream_mode="updates"` events and rendering real-time graph progress

---

## Challenges and Solutions

| Challenge | Solution |
|---|---|
| **Non-deterministic section ordering** when parallel workers complete at different times | Switched from `List[str]` to `List[tuple[int, str]]` with `task_id`; `merge_content` sorts by `task_id` before assembly |
| **Duplicate LLM invocation** in the original `try_stream()` — the graph ran twice per button click | Fixed: accumulate state from streaming events; never call `graph_app.invoke()` after `graph_app.stream()` completes |
| **Windows-invalid filename characters** in LLM-generated image filenames (path traversal risk) | Added `_safe_image_filename()` using `Path.name` to strip path prefixes and `re.sub` to remove invalid characters |
| **Hardcoded absolute `.env` path** in Notebook 1, breaking portability across machines | Replaced `load_dotenv(r"D:\...\env")` with `load_dotenv()` to use standard `.env` discovery |
| **Graceful degradation** when optional APIs (Tavily, Gemini) are absent | Tavily: returns `[]` and skips research; Gemini: catches exception and inserts descriptive blockquote instead of image |
| **LLM plan drift in news_roundup mode** (workers writing tutorial content instead of event analysis) | Added scope guard in `WORKER_SYSTEM` prompt: explicitly prohibits tutorial drift when `blog_kind == "news_roundup"` |

---

## Author Information

**Uday Rastogi**
AI Engineer | LangGraph & Multi-Agent Systems

- **GitHub:** [@udayrastogi0531](https://github.com/udayrastogi0531)
- **Repository:** [Blog-Writing-agent-main](https://github.com/udayrastogi0531/Blog-Writing-agent-main)

---

## License

This project is licensed under the MIT License.

```
MIT License

Copyright (c) 2026 Uday Rastogi

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
