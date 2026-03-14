"""
config.py
---------
Single source of truth for all environment variables and constants.
Every other module imports from here — no bare os.environ calls elsewhere.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ── Groq ──────────────────────────────────────────────────────────────────────
GROQ_API_KEY     = os.environ.get("GROQ_API_KEY", "")
GROQ_CHAT_MODEL  = os.environ.get("GROQ_CHAT_MODEL",  "llama-3.3-70b-versatile")
GROQ_AUDIO_MODEL = os.environ.get("GROQ_AUDIO_MODEL", "whisper-large-v3-turbo")

# ── Pipeline tuning ───────────────────────────────────────────────────────────
MAX_INPUT_CHARS   = 9_000   # characters sent to the extraction LLM per source
MAX_WORKERS       = 3       # parallel source-level workers
NORMALIZE_WORKERS = 6       # parallel MedDRA normalization workers
LLM_RETRIES       = 4       # exponential-backoff attempts before giving up
