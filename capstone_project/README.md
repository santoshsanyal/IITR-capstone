# AI Investment Research Assistant

Multi-agent assistant that reads **synthetic market reports** and **financial-news PDFs**, runs a
**parallel research workflow** (Market Research ∥ Trend Analysis → Summary), asks a human to
**approve / edit / reject** the brief, and saves the approved brief to **S3** (or local disk).
Deployable on **AWS EC2 + S3 with Docker**. See [ROADMAP.md](ROADMAP.md) for the 4-week plan and targets T1–T11.
The final report draft and slides are in [docs/](docs/) (`Final_Presentation.pptx`, `screenshots/`).

```
User query (Streamlit)
      │
   Router Agent ── simple Q&A ──► RAG answer (with memory)
      │ complex research request
      ▼
 ┌──────────────┴──────────────┐   parallel fan-out (ThreadPoolExecutor)
 Market Research Agent    Trend Analysis Agent
 (RAG over reports + news)  (Claude tool use: KPI calc, sentiment)
 └──────────────┬──────────────┘   fan-in
                ▼
          Summary Agent → Human approval → S3 / download
```

## Features

| Requirement | Where |
|---|---|
| Synthetic market reports (PDF) + KPI table (CSV) | `src/research_assistant/data_gen/synthetic.py` |
| Financial news PDFs | same file, `write_news_pdfs` |
| Market trend summarization | Trend Analysis Agent + Summary Agent "Trend Summary" |
| Investment insights | Summary Agent "Investment Insights" (Overweight / Neutral / Underweight) |
| Comparative analysis | pandas comparison table (`tools/kpi.py`) + interpretation |
| Router / Market Research / Trend Analysis / Summary agents | `src/research_assistant/agents/` |
| Parallel workflow + human approval | `src/research_assistant/workflow.py` |
| RAG with conversation memory | `rag/store.py` (FAISS + bge-small embeddings, TF-IDF fallback), `agents/qa.py`, `memory.py` |
| Tool-using agent | `agents/trend_analysis.py`: Claude picks `get_sector_trends`, `get_quarterly_series`, `get_news_sentiment` (strict schemas) |
| Error handling and retries | `resilience.py` (retry with back-off, input validation, event log), branch isolation in `workflow.py`, API fallback in `llm.py` |
| Dataset (committed) | `data/raw/`: 5 report PDFs, 40 news PDFs, `kpis/sector_kpis.csv` |
| S3 storage | `storage.py` |
| Streamlit UI | `app/streamlit_app.py` |
| Docker / EC2 deployment | `Dockerfile`, `deploy/aws/` ([DEPLOY.md](deploy/aws/DEPLOY.md)) |

## Quick start (local)

Python 3.10+ recommended (the Docker image uses 3.11).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python scripts/generate_data.py          # optional: data/raw is committed; regenerates PDFs, CSV and index
streamlit run app/streamlit_app.py       # http://localhost:8501
```

**Claude credentials:** run `ant auth login` (browser sign-in to a Claude Console account), or set
`ANTHROPIC_API_KEY` in `.env`. Without credentials the app runs in **offline mode**: same workflow,
deterministic extractive output, no API calls — useful for tests and demos.
The default model is `claude-opus-5-5` (change `CLAUDE_MODEL`). Each agent sets its own `effort`
(router/Q&A `low`, research/trend `medium`, summary `high`), and requests opt into the API's
server-side refusal fallback.

CLI (handy over SSH):

```bash
python scripts/run_cli.py "Compare Technology and Energy and give investment insights"
python scripts/run_cli.py "What risks does the Healthcare report mention?"
```

Tests (offline, no keys needed) and the retrieval evaluation:

```bash
LLM_MODE=offline python -m pytest -q     # 14 tests
python scripts/eval_retrieval.py         # Hit@5 / MRR, FAISS vs TF-IDF (FAISS: 10/10, MRR 0.80)
```

Retrieval uses `BAAI/bge-small-en-v1.5` embeddings (fastembed, CPU) in a FAISS index. The model
(~130 MB) downloads to `models/` on first use; set `EMBEDDING_BACKEND=tfidf` to skip it.

## Docker

```bash
cp .env.example .env    # add ANTHROPIC_API_KEY / S3_BUCKET if you have them
docker compose up --build -d
```

## AWS

`deploy/aws/setup_aws.sh` creates a private encrypted S3 bucket, stores the API key in SSM Parameter
Store, creates a least-privilege IAM role, a security group open only to your IP, and an EC2 instance
whose user-data installs Docker and starts the app. Full guide, console walkthrough and clean-up
commands: [deploy/aws/DEPLOY.md](deploy/aws/DEPLOY.md).

## Project layout

```
app/streamlit_app.py            UI: Ask · Review & approve · Data
src/research_assistant/
  config.py  llm.py  memory.py  resilience.py  storage.py  workflow.py
  agents/   router.py  qa.py  market_research.py  trend_analysis.py  summary.py
  rag/      store.py           (loaders, chunking, embeddings, FAISS index, TF-IDF fallback)
  tools/    kpi.py  sentiment.py
  data_gen/ synthetic.py
scripts/    generate_data.py  run_cli.py  eval_retrieval.py
data/raw/   reports/  news/  kpis/sector_kpis.csv
docs/       Final_Presentation.pptx  screenshots/
deploy/aws/ setup_aws.sh  user_data.sh  push_code.sh  iam_policy.json  DEPLOY.md
tests/      test_pipeline.py
```

All companies and numbers are fictional. Output is not investment advice.
