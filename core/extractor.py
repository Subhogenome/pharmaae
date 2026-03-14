"""
core/extractor.py
-----------------
LLM-based drug–adverse event (AE) pair extraction.

Single public function:
    extract_ae_pairs(text: str) -> dict

Returns a parsed dict with keys:
    has_causal_relation  (bool)
    drugs                (list[str])
    drug_ae_pairs        (list[dict])
"""

from utils.llm import chat_json
from config    import MAX_INPUT_CHARS

_SYSTEM = (
    "You are a senior pharmacovigilance scientist. "
    "Return ONLY valid JSON — no markdown, no commentary, no explanation."
)

_PROMPT = """\
Analyze the biomedical text below. Do ALL of the following in one pass:

1. Determine whether any drug–adverse event CAUSAL relationship exists.
   Causal signals include: "caused", "led to", "induced", "triggered",
   "associated with", "attributed to", "secondary to", "rechallenge confirmed",
   "known side effect", "reported in X% of patients", or any table/section
   that lists adverse events under a specific drug.

2. Extract all drug names (generic, brand, investigational, biologics, combinations).

3. For each drug, extract ALL causally linked adverse events with:
   - Severity  (mild | moderate | severe | unknown)
   - Frequency (numeric value, percentage, or "unknown")
   - Causality (definite | probable | possible | unlikely | unknown)
   - The exact sentence from the text that supports the link

Return STRICT JSON — no other text:
{{
  "has_causal_relation": true,
  "drugs": ["DrugA", "DrugB"],
  "drug_ae_pairs": [
    {{
      "drug": "DrugA",
      "adverse_events": [
        {{
          "event": "EventName",
          "severity": "moderate",
          "frequency": "12%",
          "causality": "probable",
          "reference_sentence": "exact sentence from the source text"
        }}
      ]
    }}
  ]
}}

TEXT:
{text}
"""


def extract_ae_pairs(text: str) -> dict:
    """
    Extract drug–AE pairs from clinical text using Groq LLM.

    Args:
        text: Raw clinical text (truncated to MAX_INPUT_CHARS internally).

    Returns:
        Parsed dict with has_causal_relation, drugs, drug_ae_pairs.
        Returns empty dict on LLM failure.
    """
    result = chat_json(
        _PROMPT.format(text=text[:MAX_INPUT_CHARS]),
        system=_SYSTEM,
        max_tokens=4096,
    )
    return result if isinstance(result, dict) else {}
