# Roadmap — AI Investment Research Assistant

**Programme:** Advanced PG Certification in AI Engineering on Cloud and AIOps (IIT Roorkee × Futurense)
**Domain / Theme:** Finance — Theme 15: AI Investment Research Assistant
**Duration:** 4 weeks · **Team:** 5–6 learners · **Deadline:** 3 January 2027 (LMS, Module 14)

**Problem:** Analysts spend hours reading many market reports and news items to answer one question.
**Goal:** A multi-agent assistant that reads synthetic market reports and financial-news PDFs, runs research and trend analysis **in parallel**, and produces a human-approved investment brief, deployed on **AWS EC2 with S3 storage** (Docker).

---

## 1. Project targets (defined at the start)

| # | Target | Success criterion (measurable) |
|---|---|---|
| T1 | Synthetic data | ≥ 5 sector market-report PDFs, ≥ 30 financial-news PDFs, 1 KPI CSV (8 quarters × 5 sectors), reproducible from a seed |
| T2 | RAG pipeline | Embedding search (FAISS) returns a relevant chunk in the top 5 for ≥ 8 of 10 test questions; answers cite their sources |
| T3 | Multi-agent workflow | Router + Market Research + Trend Analysis + Summary agents; research and trend agents run in parallel; summary runs after them |
| T4 | Tool-using agent | Trend Analysis Agent calls KPI and sentiment tools through Claude tool use; numbers in the brief come from tool output |
| T5 | Human approval | Reviewer can approve, edit-and-approve, or reject with feedback; rejection regenerates the brief |
| T6 | Memory | Follow-up questions use the last 5 turns of conversation |
| T7 | Error handling | Retries with back-off on LLM/S3 errors; one failed agent does not crash the run; invalid input rejected with a clear message |
| T8 | Frontend | Streamlit app with Ask, Review & approve, and Data tabs |
| T9 | AWS deployment | App reachable on an EC2 public URL; reports, news and approved briefs stored in S3 |
| T10 | Quality | Automated test suite passes; end-to-end research run < 90 s |
| T11 | Deliverables | Final report, PPT, recorded presentation, AWS proof, dataset, source code submitted on time |

---

## 2. Target architecture

```
User query (Streamlit on EC2)
      │  input validation
   Router Agent ── simple Q&A ──► RAG answer (FAISS retrieval + conversation memory)
      │ research request
      ▼
 ┌──────────────┴──────────────┐   parallel fan-out
 Market Research Agent    Trend Analysis Agent
 (RAG over reports + news)  (Claude tool use: KPI calculator, news sentiment)
 └──────────────┬──────────────┘   fan-in (a failed branch degrades, not crashes)
                ▼
          Summary Agent  (sequential step)
   (trend summary, insights, comparison table, risks)
                ▼
     Human approval (approve / edit / reject → regenerate)
                ▼
      Approved brief → S3 briefs/ + download
```

---

## 3. Sprint plan (aligned with RFP section 5)

### Week 1 — Theme selection, problem understanding, data planning, architecture
- Select Finance / Theme 15; write the problem statement and the targets above.
- Design the architecture, agent responsibilities and data model (sectors, quarters, KPIs, news schema).
- Set up the Git repo, Python env, Claude API access, AWS account, coding conventions.
- **Deliverables:** problem statement, architecture diagram, data plan, repo skeleton, this roadmap.
- **Targets addressed:** T1 (design), T3 (design).

### Week 2 — Data creation, RAG setup, agent workflow planning, basic prototype
- Build the synthetic data generators: market-report PDFs, news PDFs, KPI CSV.
- Ingestion: PDF parsing, chunking with metadata (source, type, sector, date).
- Embeddings (BGE-small via fastembed) + FAISS vector index; retrieval with sector filter.
- RAG Q&A with citations and conversation memory; Router Agent; CLI prototype.
- **Deliverables:** dataset in repo, working RAG Q&A from the CLI.
- **Targets addressed:** T1, T2, T6.

### Week 3 — Multi-agent implementation, workflow integration, frontend
- Market Research Agent (multi-query RAG), Trend Analysis Agent (Claude tool use over KPI + sentiment tools), Summary Agent.
- Parallel fan-out / fan-in orchestration, human approval loop, error handling and retries.
- Streamlit UI: chat, review & approve, data management, KPI chart.
- Automated tests for every component.
- **Deliverables:** full workflow working locally with tests passing.
- **Targets addressed:** T3, T4, T5, T7, T8, T10.

### Week 4 — AWS deployment, testing, report, PPT, recording
- Docker image; S3 bucket (private, encrypted); API key in SSM Parameter Store; IAM role; EC2 instance.
- Upload dataset to S3, deploy the container, test end to end on the public URL, capture screenshots.
- Final report, PPT, recorded presentation, submission package (ZIP or Drive link) on the LMS.
- **Deliverables:** live EC2 URL, AWS proof, report, PPT, recording.
- **Targets addressed:** T9, T11.

---

## 4. Team roles (5–6 learners)

| Role | Owns | Report/PPT sections |
|---|---|---|
| Project lead / PM | Sprint tracking, weekly progress notes, submission | Sprint-wise progress, contributions |
| Data engineer | Synthetic generators, dataset, ingestion | Dataset creation |
| RAG engineer | Embeddings, FAISS index, Q&A chain, memory | RAG pipeline, memory |
| Agent engineer | Router, research, trend (tool use), summary agents, orchestration, error handling | Agent workflow, error handling |
| App & QA engineer | Streamlit UI, approval flow, tests | Screenshots, testing |
| Cloud engineer | Docker, S3, IAM, SSM, EC2 | AWS deployment, proof |

(With 5 members, the PM also owns QA.)

## 5. Weekly checkpoints

| End of week | Checkpoint | Evidence |
|---|---|---|
| 1 | Plan approved | Architecture diagram, targets table |
| 2 | RAG prototype | CLI cited answer, dataset committed |
| 3 | Full workflow | Brief with approve/edit/reject; tests green |
| 4 | Live on AWS | EC2 URL, S3 listing, report + PPT + recording submitted |

## 6. Risks and mitigations

| Risk | Mitigation |
|---|---|
| API key missing or expired during the demo | Offline mode gives deterministic extractive output; key stored in SSM |
| LLM or S3 transient errors | Retries with exponential back-off; S3 write falls back to local disk |
| One agent fails | Parallel stage catches the error, the brief is produced from the other branch and flags the gap |
| Hallucinated numbers | Figures only come from tool output; summary prompt forbids inventing numbers |
| Embedding model download blocked on EC2 | Automatic fallback to TF-IDF retrieval |
| Cost overrun | Effort level per agent; small top-k; one summary call per run |
| Secrets leakage | `.env` git-ignored; key in SSM; S3 access through the EC2 IAM role |
| EC2 exposed | Security group limited to team IPs; S3 public access blocked |
