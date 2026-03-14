# PharmAE — Adverse Event Intelligence

LLM-powered drug–adverse event extraction from clinical text, PDFs, and audio.  
Each AE is normalized to its **MedDRA Preferred Term** via Groq Llama.

---

## What it does

1. **Extracts** all drug–AE causal pairs from the input text in a single LLM pass
2. **Normalizes** each AE to MedDRA PT + SOC + HLGT in parallel
3. **Classifies** severity, causality, and ICH E2A seriousness
4. **Exports** results as CSV or JSON

---

## Project structure

```
pharmae/
├── app.py                  ← Streamlit UI (entry point, UI only)
├── config.py               ← all env vars & pipeline constants
│
├── core/
│   ├── __init__.py
│   ├── extractor.py        ← LLM drug–AE pair extraction
│   ├── normalizer.py       ← LLM MedDRA PT normalization
│   └── pipeline.py         ← orchestration + parallel execution + DataFrame
│
└── utils/
    ├── __init__.py
    ├── llm.py              ← Groq client (chat, chat_json, transcribe)
    └── file_reader.py      ← PDF / TXT / audio text extraction
```

**Dependency rule:** `app.py` → `core/` → `utils/`  
`app.py` never imports from `utils/` directly. `core/` never imports from `app.py`.

---

## Setup

```bash
# 1. Clone / enter the folder
cd pharmae

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# Edit .env and add your GROQ_API_KEY

# 5. Run
streamlit run app.py
```

---

## Environment variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `GROQ_API_KEY` | ✅ | — | [console.groq.com](https://console.groq.com) |
| `GROQ_CHAT_MODEL` | ❌ | `llama-3.3-70b-versatile` | Groq chat model |
| `GROQ_AUDIO_MODEL` | ❌ | `whisper-large-v3-turbo` | Groq Whisper model |

---

## Supported inputs

| Type | Formats |
|---|---|
| Documents | PDF, TXT |
| Audio | MP3, WAV, M4A, WebM |
| Direct | Pasted text |

---

## Output columns

| Column | Description |
|---|---|
| Drug | Extracted drug name |
| Adverse Event | Raw AE term from text |
| MedDRA PT | Normalized Preferred Term |
| SOC | System Organ Class |
| HLGT | High Level Group Term |
| Severity | mild / moderate / severe / unknown |
| Causality | definite / probable / possible / unlikely / unknown |
| Serious | ICH E2A serious AE flag |
| MedDRA Confidence | LLM mapping confidence (0–1) |
| Reference | Exact sentence from source |
