"""Streamlit front end: chat (router → Q&A or research), human approval, data management."""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from research_assistant.config import SECTORS, settings  # noqa: E402
from research_assistant.data_gen.synthetic import generate_all  # noqa: E402
from research_assistant.llm import mode_label  # noqa: E402
from research_assistant.memory import ConversationMemory  # noqa: E402
from research_assistant.tools import kpi  # noqa: E402
from research_assistant.resilience import ValidationError, validate_upload  # noqa: E402
from research_assistant.workflow import ResearchAssistant, ResearchFailed  # noqa: E402

st.set_page_config(page_title="AI Investment Research Assistant", page_icon="📈", layout="wide")


@st.cache_resource
def get_assistant() -> ResearchAssistant:
    ra = ResearchAssistant()
    if len(ra.store) == 0:
        # Fresh container: try S3 first, else generate synthetic data locally.
        if ra.storage.sync_raw_from_s3() == 0:
            generate_all(settings.raw_dir)
        ra.reindex()
    return ra


ra = get_assistant()
ss = st.session_state
ss.setdefault("memory", ConversationMemory(max_turns=5))
ss.setdefault("chat", [])  # list of {"role", "content"}
ss.setdefault("run", None)
ss.setdefault("saved", [])

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("📈 Research Assistant")
    st.caption(f"**LLM:** {mode_label()}")
    st.caption(f"**Storage:** {ra.storage.backend}")
    st.caption(f"**Retrieval:** {ra.store.backend_label}")
    st.caption(f"**Indexed:** {len(ra.store)} chunks · {len(ra.store.sources())} files")
    route_choice = st.radio("Routing", ["Auto (Router Agent)", "Force simple Q&A", "Force research"], index=0)
    sector_filter = st.multiselect("Sectors for research (empty = router decides)", SECTORS)
    if st.button("Clear conversation memory"):
        ss.memory.clear()
        ss.chat = []
        st.rerun()
    st.divider()
    st.markdown("**Try:**\n- *Compare Technology and Energy and give investment insights*\n"
                "- *What risks does the Healthcare report mention?*\n- *Which sector has the strongest momentum?*")

tab_chat, tab_review, tab_data = st.tabs(["💬 Ask", "✅ Review & approve", "🗂️ Data"])

# ---------------------------------------------------------------- chat
with tab_chat:
    for m in ss.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    query = st.chat_input("Ask a question or request a research brief…")
    if query:
        ss.chat.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)
        force = {"Force simple Q&A": "simple_qa", "Force research": "research"}.get(route_choice)
        with st.chat_message("assistant"):
            out = None
            with st.status("Routing…", expanded=True) as status:
                try:
                    if sector_filter and force != "simple_qa":
                        status.write("Router Agent → research (sectors chosen in sidebar)")
                        status.update(label="Running Market Research ∥ Trend Analysis…")
                        out = {"route": "research", "run": ra.research(query, sector_filter)}
                    else:
                        out = ra.handle(query, ss.memory, force_route=force)
                        d = out["decision"]
                        status.write(f"Router Agent → **{out['route']}** · sectors: {d.sectors or 'all'} · {d.reason}")
                    if out["route"] == "research":
                        run = out["run"]
                        status.write(f"Parallel stage: market research {run.timings.get('market_research')}s ∥ "
                                     f"trend analysis {run.timings.get('trend_analysis')}s → wall "
                                     f"{run.timings.get('parallel_stage_wall')}s; summary {run.timings.get('summary')}s")
                    status.update(label="Done", state="complete", expanded=False)
                except ValidationError as e:
                    status.update(label="Invalid input", state="error", expanded=False)
                    st.warning(str(e))
                except ResearchFailed as e:
                    status.update(label="Research failed", state="error", expanded=False)
                    st.error(str(e))
                except Exception as e:  # never show a stack trace to the user
                    status.update(label="Something went wrong", state="error", expanded=False)
                    st.error(f"Unexpected error ({e.__class__.__name__}). Please try again; details are in the server log.")
            if out is None:
                ss.chat.pop()
            elif out["route"] == "simple_qa":
                for w in out.get("errors", []):
                    st.warning(w)
                st.markdown(out["answer"])
                with st.expander("Sources"):
                    for i, h in enumerate(out["sources"], 1):
                        st.markdown(f"**[{i}] {h['source']}** · {h['doc_type']} · score {h['score']:.2f}\n\n> {h['text'][:400]}…")
                ss.chat.append({"role": "assistant", "content": out["answer"]})
            else:
                ss.run = out["run"]
                msg = "Draft research brief is ready — open the **✅ Review & approve** tab to approve, edit or reject it."
                st.success(msg)
                st.markdown(ss.run.brief)
                ss.chat.append({"role": "assistant", "content": msg})

# ---------------------------------------------------------------- review / human approval
with tab_review:
    run = ss.run
    if run is None:
        st.info("No draft yet. Ask for a research brief in the **Ask** tab, e.g. *Compare Technology and Consumer*.")
    else:
        st.subheader(f"Draft brief · status: `{run.status}` · revisions: {run.revisions}")
        for w in run.errors:
            st.warning(w)
        c1, c2 = st.columns([3, 2])
        with c1:
            edited = st.text_area("Brief (editable Markdown)", run.brief, height=520, key=f"edit_{run.revisions}_{run.status}")
        with c2:
            st.markdown("**Comparison table (computed with pandas)**")
            st.dataframe(run.trend["comparison"], use_container_width=True, hide_index=True)
            st.markdown("**Agent timings (s)**")
            st.json(run.timings)
            calls = run.trend.get("tool_calls", [])
            with st.expander(f"Trend Analysis Agent — {len(calls)} tool calls ({run.trend.get('tool_mode')})"):
                st.code(run.trend["tool_output"])
            with st.expander("Market Research Agent — findings"):
                st.markdown(run.research["findings"])
            if run.history:
                with st.expander("Review history"):
                    st.json(run.history)

        a, e, r = st.columns(3)
        if a.button("✅ Approve", type="primary", disabled=run.status == "approved"):
            ra.approve(run)
            ss.saved.append(run.saved_to)
            st.rerun()
        if e.button("✏️ Save edits & approve", disabled=run.status == "approved"):
            ra.approve(run, edited_brief=edited)
            ss.saved.append(run.saved_to)
            st.rerun()
        feedback = r.text_input("Rejection feedback", placeholder="e.g. add more on valuation risk")
        if r.button("❌ Reject & regenerate", disabled=run.status == "approved" or not feedback):
            try:
                with st.spinner("Summary Agent is revising the brief…"):
                    ra.reject(run, feedback)
                st.rerun()
            except ValidationError as err:
                st.warning(str(err))

        if run.status == "approved":
            st.success(f"Approved and saved → `{run.saved_to}`")
            st.download_button("⬇️ Download brief (.md)", run.brief, file_name=Path(run.saved_to).name,
                               mime="text/markdown")

# ---------------------------------------------------------------- data
with tab_data:
    st.subheader("Documents")
    up = st.file_uploader("Upload market reports / news (PDF, TXT, MD)", type=["pdf", "txt", "md"], accept_multiple_files=True)
    if up and st.button("Ingest uploads"):
        ok = 0
        for f in up:
            try:
                validate_upload(f.name, f.getvalue())
                ra.storage.save_upload(f.name, f.getvalue())
                ok += 1
            except ValidationError as err:
                st.warning(str(err))
        if ok:
            n = ra.reindex()
            st.success(f"Ingested {ok} file(s). Index now has {n} chunks.")

    c1, c2 = st.columns(2)
    if c1.button("Regenerate synthetic data"):
        with st.spinner("Generating reports and news PDFs…"):
            generate_all(settings.raw_dir)
            n = ra.reindex()
        st.success(f"Done. Index has {n} chunks.")
    if c2.button("Upload data/raw to S3", disabled=not settings.s3_bucket):
        st.success(f"Uploaded {ra.storage.sync_raw_to_s3()} files to {ra.storage.backend}")

    if settings.kpi_csv.exists():
        df = kpi.load_kpis(settings.kpi_csv)
        st.markdown("**Sector KPI table (synthetic)**")
        st.line_chart(df.pivot(index="quarter", columns="sector", values="sector_index"))
        st.dataframe(df, use_container_width=True, hide_index=True)
    st.markdown("**Indexed files**")
    st.write(ra.store.sources())
    st.markdown("**Saved briefs**")
    st.write(ra.storage.list_briefs())
