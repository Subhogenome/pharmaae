"""
app.py
------
PharmAE — Adverse Event Intelligence
Streamlit UI entry point. Contains ONLY UI code.
All extraction / normalization logic lives in core/ and utils/.

Run:
    streamlit run app.py

Required env:
    GROQ_API_KEY

Optional env:
    GROQ_CHAT_MODEL    (default: llama-3.3-70b-versatile)
    GROQ_AUDIO_MODEL   (default: whisper-large-v3-turbo)
"""

import json
import time

import pandas as pd
import streamlit as st

from core.pipeline     import run_many
from utils.file_reader import read_uploaded

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PharmAE · Adverse Event Intelligence",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ── Sidebar — about ───────────────────────────────────────────────────────────
with st.sidebar:
    st.title("💊 PharmAE")
    st.caption("Adverse Event Intelligence")
    st.divider()
    st.markdown(
        "**PharmAE** extracts drug–adverse event pairs "
        "from clinical text, PDFs, and audio transcripts, "
        "then normalizes each AE to its **MedDRA Preferred Term** "
        "using Groq Llama."
    )
    st.divider()
    st.markdown("**Input formats**")
    st.markdown("- 📄 PDF\n- 📝 TXT\n- 🎙️ MP3 / WAV / M4A\n- ✍️ Pasted text")
    st.divider()
    st.caption("Model: Llama 3.3 70B · Groq")


# ── Header ────────────────────────────────────────────────────────────────────
st.title("💊 PharmAE — Adverse Event Intelligence")
st.caption(
    "Drug–adverse event extraction  ·  MedDRA Preferred Term normalization  "
    "·  Causality & severity classification"
)
st.divider()


# ── Input section ─────────────────────────────────────────────────────────────
col_input, col_run = st.columns([3, 2], gap="large")

with col_input:
    st.subheader("📁 Input")
    tab_files, tab_audio, tab_text = st.tabs(
        ["📄 PDF / TXT", "🎙️ Audio", "✍️ Paste Text"]
    )

    with tab_files:
        uploaded_files = st.file_uploader(
            "Upload one or more documents",
            type=["pdf", "txt"],
            accept_multiple_files=True,
            key="file_upload",
        )
        if uploaded_files:
            for f in uploaded_files:
                icon = "📄" if f.name.endswith(".pdf") else "📝"
                st.caption(f"{icon} `{f.name}`  —  {f.size // 1024} KB")

    with tab_audio:
        st.caption("Supported: mp3, wav, m4a, webm")
        uploaded_audio = st.file_uploader(
            "Upload audio file",
            type=["mp3", "wav", "m4a", "webm"],
            key="audio_upload",
        )
        if uploaded_audio:
            st.caption(f"🎙️ `{uploaded_audio.name}`  —  {uploaded_audio.size // 1024} KB")

    with tab_text:
        pasted_text = st.text_area(
            "Paste clinical text",
            height=200,
            placeholder=(
                "Drug labels, case reports, clinical trial summaries, "
                "adverse event narratives…"
            ),
            key="text_input",
        )

with col_run:
    st.subheader("⚙️ Run")

    any_input = bool(
        uploaded_files
        or uploaded_audio
        or (pasted_text or "").strip()
    )

    run_btn = st.button(
        "▶  Extract Adverse Events",
        type="primary",
        use_container_width=True,
        disabled=not any_input,
    )

    st.subheader("📟 Log")
    log_placeholder = st.empty()

# ── Log helper ────────────────────────────────────────────────────────────────
_log_lines: list[str] = []

def _log(msg: str, level: str = "info") -> None:
    icons = {"info": "ℹ️", "ok": "✅", "warn": "⚠️", "err": "❌"}
    ts    = time.strftime("%H:%M:%S")
    _log_lines.append(f"`[{ts}]` {icons.get(level, 'ℹ️')} {msg}")
    log_placeholder.markdown("\n\n".join(_log_lines[-12:]))


# ── Run ───────────────────────────────────────────────────────────────────────
if run_btn:
    sources: list[tuple[str, str]] = []

    # Collect file sources
    for f in (uploaded_files or []):
        _log(f"Reading `{f.name}`…")
        try:
            text = read_uploaded(f)
            if text.strip():
                sources.append((f.name, text))
                _log(f"`{f.name}` → {len(text):,} chars extracted", "ok")
            else:
                _log(f"`{f.name}` → empty after extraction", "warn")
        except Exception as exc:
            _log(f"`{f.name}` read failed: {exc}", "err")

    # Collect audio source
    if uploaded_audio:
        _log(f"Transcribing `{uploaded_audio.name}`…")
        try:
            text = read_uploaded(uploaded_audio)
            sources.append((uploaded_audio.name, text))
            _log(f"`{uploaded_audio.name}` → {len(text):,} chars transcribed", "ok")
        except Exception as exc:
            _log(f"Transcription failed: {exc}", "err")

    # Collect pasted text
    if (pasted_text or "").strip():
        sources.append(("Pasted Text", pasted_text.strip()))
        _log("Pasted text accepted", "ok")

    if not sources:
        st.error("No readable content found. Please provide at least one input.")
        st.stop()

    # Progress bar
    progress_bar  = st.progress(0, text="Starting pipeline…")
    progress_text = st.empty()

    def _on_progress(done: int, total: int) -> None:
        pct = done / total
        progress_bar.progress(pct, text=f"Processed {done} / {total} sources…")
        _log(f"Source {done}/{total} complete", "ok")

    # Run pipeline
    _log(f"Running pipeline on {len(sources)} source(s)…")
    final_df = run_many(sources, progress_cb=_on_progress)
    progress_bar.empty()
    progress_text.empty()

    if final_df.empty:
        st.warning(
            "⚠️ No adverse events with causal drug links were detected "
            "across all inputs."
        )
        st.stop()

    _log(f"Pipeline complete — {len(final_df)} AE rows", "ok")
    st.divider()

    # ── Summary metrics ───────────────────────────────────────────────────────
    n_sources = final_df["Source"].nunique()
    n_drugs   = final_df["Drug"].nunique()
    n_aes     = len(final_df)
    n_mapped  = (final_df["MedDRA PT"].notna() & (final_df["MedDRA PT"] != "")).sum()
    n_serious = (final_df["Serious"] == True).sum()  # noqa: E712

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Sources",       n_sources)
    m2.metric("Drugs",         n_drugs)
    m3.metric("Total AEs",     n_aes)
    m4.metric("MedDRA Mapped", int(n_mapped))
    m5.metric("Serious AEs",   int(n_serious))

    st.divider()

    # ── Results table ─────────────────────────────────────────────────────────
    st.subheader("📊 Extracted Adverse Events")

    display_cols = [
        "Source", "Drug", "Adverse Event",
        "MedDRA PT", "SOC", "HLGT",
        "Severity", "Causality", "Frequency",
        "Serious", "MedDRA Confidence",
    ]
    st.dataframe(
        final_df[[c for c in display_cols if c in final_df.columns]],
        use_container_width=True,
        height=420,
    )

    # ── Reference sentences ───────────────────────────────────────────────────
    with st.expander("📑 Source Reference Sentences"):
        ref_cols = ["Source", "Drug", "Adverse Event", "Reference"]
        st.dataframe(
            final_df[[c for c in ref_cols if c in final_df.columns]],
            use_container_width=True,
        )

    # ── MedDRA detail ─────────────────────────────────────────────────────────
    with st.expander("🔬 Full MedDRA Detail"):
        meddra_cols = [
            "Drug", "Adverse Event", "MedDRA PT", "SOC",
            "HLGT", "Serious", "MedDRA Confidence", "MedDRA Synonyms",
        ]
        st.dataframe(
            final_df[[c for c in meddra_cols if c in final_df.columns]],
            use_container_width=True,
        )

    st.divider()

    # ── Downloads ─────────────────────────────────────────────────────────────
    st.subheader("⬇️ Export")
    col_csv, col_json = st.columns(2)

    col_csv.download_button(
        label="Download CSV",
        data=final_df.to_csv(index=False).encode("utf-8"),
        file_name="pharmae_results.csv",
        mime="text/csv",
        use_container_width=True,
    )
    col_json.download_button(
        label="Download JSON",
        data=json.dumps(
            final_df.to_dict("records"), indent=2, default=str
        ).encode("utf-8"),
        file_name="pharmae_results.json",
        mime="application/json",
        use_container_width=True,
    )
