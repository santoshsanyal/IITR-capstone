# Roadmap — AI Investment Research Assistant

**Problem:** Analysts spend hours reading many market reports and news items to answer one question.
**Goal:** A multi-agent assistant that reads synthetic market reports and financial-news PDFs, runs research and trend analysis **in parallel**, and produces a reviewed, downloadable investment brief — deployed on **AWS (EC2 + S3, Docker)**.

> Note: no document was attached to the request, so this roadmap follows the topic brief, the AWS expectations table and the architecture diagram supplied in the prompt.

---

## 1. Target architecture

```
User query (Streamlit)
      │
   Router Agent ── simple Q&A ──► RAG answer (with conversation memory)
      │ complex research request
      ▼
 ┌──────────────┴──────────────┐   (parallel fan-out, ThreadPoolExecutor)
 Market Research Agent    Trend Analysis Agent
 (RAG over reports + news)  (tools: pandas KPI calc, news sentiment)
 └──────────────┬──────────────┘   (fan-in)
                ▼
          Summary Agent
   (trend summary, insights, comparison table)
                ▼
     Human Approval step (approve / edit / reject → regenerate)
                ▼
      Final brief → saved to S3 (or local) + downloadable
```

| Layer | Choice | Code |
|---|---|---|
| UI | Streamlit | `app/streamlit_app.py` |
| LLM | Claude (`claude-opus-5-5`) via Anthropic SDK, offline fallback mode | `src/research_assistant/llm.py` |
| Retrieval | TF-IDF vector store (scikit-learn), chunked with source metadata | `src/research_assistant/rag/` |
| Tools | pandas KPI calculator, lexicon news-sentiment scorer | `src/research_assistant/tools/` |
| Agents | Router, Market Research, Trend Analysis, Summary | `src/research_assistant/agents/` |
| Orchestration | Parallel fan-out / fan-in + approval state | `src/research_assistant/workflow.py` |
| Storage | S3 (boto3) with local-disk fallback | `src/research_assistant/storage.py` |
| Deploy | Docker → EC2 (IAM role for S3, API key in SSM) | `Dockerfile`, `deploy/aws/` |

---

## 2. Phased plan (6 weeks)

### Phase 0 — Kick-off & setup (Week 1, days 1–2)
- Agree scope, roles, Git repo, branch rules, coding standards.
- Create Python 3.11 env, `requirements.txt`, `.env.example`.
- Get Claude API access (`ant auth login` or `ANTHROPIC_API_KEY`) and an AWS account/sandbox.
- **Deliverable:** repo skeleton, README, this roadmap.

### Phase 1 — Synthetic data (Week 1)
- Generator for **synthetic market reports** (5 sectors × 8 quarters of KPIs + narrative report per sector, as PDF + CSV).
- Generator for **financial news PDFs** (dated headlines/articles with positive/negative/neutral tone, tagged by sector & fictional company).
- All companies are fictional; reproducible with a random seed.
- **Deliverable:** `scripts/generate_data.py` → `data/raw/{reports,news,kpis}`.
- **Exit criteria:** ≥ 5 reports, ≥ 30 news PDFs, 1 KPI CSV; files open correctly.

### Phase 2 — Ingestion & RAG (Week 2)
- PDF/TXT/MD/CSV loaders (pypdf), chunking (~900 chars, overlap 150) with `source`, `doc_type`, `sector` metadata.
- TF-IDF index (persisted with joblib); top-k retrieval with sector filter.
- Simple-Q&A chain: retrieve → Claude answer with citations → **conversation memory** (last N turns).
- **Deliverable:** `rag/` package, `scripts/build_index.py`.
- **Exit criteria:** relevant chunk in top-5 for ≥ 8/10 hand-written test questions.

### Phase 3 — Tools & agents (Week 3)
- **Router Agent:** classifies query → `simple_qa` vs `research` (LLM + keyword fallback) and extracts target sectors.
- **Market Research Agent:** multi-query RAG over reports + news → findings with citations.
- **Trend Analysis Agent:** tools — pandas KPI calc (QoQ/YoY growth, margins, rankings, comparison table) and news sentiment (per sector, per period) → trend narrative.
- **Summary Agent:** merges both outputs → *Trend summary*, *Investment insights*, *Comparative analysis table*, *Risks*.
- **Exit criteria:** each agent unit-tested in offline mode.

### Phase 4 — Parallel workflow & human approval (Week 4)
- Fan-out Market Research + Trend Analysis concurrently; fan-in to Summary; timing captured per agent.
- Human-in-the-loop: **approve** (save), **edit** (save edited text), **reject + feedback** (Summary Agent regenerates).
- Final brief saved to S3 `briefs/` (or `outputs/` locally) and offered as Markdown download.
- **Deliverable:** `workflow.py`, Streamlit UI with Chat, Research, Data tabs.
- **Exit criteria:** end-to-end run < 90 s; parallel run faster than sequential.

### Phase 5 — AWS deployment (Week 5)
- Dockerfile + docker-compose; health check.
- S3 bucket (`raw/`, `briefs/`), block public access, SSE-S3 encryption.
- EC2 (t3.small+, Amazon Linux 2023) with IAM instance role (S3 + SSM read) — **no keys on disk**.
- Claude API key in **SSM Parameter Store** (SecureString), read at container start by user-data.
- Security group: 8501 from your IP only (or 80 behind nginx); SSH restricted.
- **Deliverable:** `deploy/aws/*` scripts + `deploy/aws/DEPLOY.md`; public URL demo.

### Phase 6 — Testing, evaluation & demo (Week 6)
- pytest suite (data gen, RAG, tools, workflow offline).
- Small eval set: 10 questions with expected facts; check citations & numbers match KPI CSV.
- Cost/latency notes; README screenshots; 10-minute demo + slide walk-through.
- **Stretch:** LangGraph port, embeddings (Amazon Titan / Voyage), OpenSearch/FAISS, Cognito login, CloudWatch logs, CI/CD with GitHub Actions → ECR.

---

## 3. Team roles (4–5 learners)

| Role | Owns |
|---|---|
| Data engineer | Synthetic generators, loaders, KPI CSV |
| RAG engineer | Chunking, index, Q&A chain, memory |
| Agent engineer | Router / Research / Trend / Summary agents, workflow |
| App engineer | Streamlit UI, approval flow, downloads |
| Cloud engineer | Docker, S3, EC2, IAM, SSM, deployment docs |

## 4. Milestones & checkpoints

| Week | Milestone | Demo |
|---|---|---|
| 1 | Data ready | Show generated PDFs + CSV |
| 2 | RAG Q&A | Ask a question, see cited answer |
| 3 | Agents | Each agent runs from CLI |
| 4 | Workflow + HITL | Full brief with approve/edit/reject |
| 5 | On AWS | Public EC2 URL, brief lands in S3 |
| 6 | Final | Eval results, demo, retrospective |

## 5. Risks & mitigations

| Risk | Mitigation |
|---|---|
| No / expired API key during demo | Offline mode (`LLM_MODE=offline`) gives deterministic, extractive output |
| Hallucinated numbers | Numbers come from pandas tool output; Summary prompt forbids inventing figures |
| Cost overrun | `effort` set per agent, small top-k, one summary call per run |
| Secrets leakage | `.env` git-ignored; on AWS key lives in SSM, S3 via IAM role |
| EC2 exposed | Security group limited to your IP; S3 public access blocked |
