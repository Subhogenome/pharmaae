"""
core/normalizer.py
------------------
LLM-based MedDRA Preferred Term normalization.

Single public function:
    normalize_ae(term: str) -> dict

Returns a dict with keys:
    preferred_term       (str)   — MedDRA PT
    system_organ_class   (str)   — MedDRA SOC
    hlgt                 (str)   — High Level Group Term
    synonyms             (list)  — alternate names
    is_serious           (bool)  — serious AE flag
    confidence           (float) — 0.0–1.0
"""

from utils.llm import chat_json

_SYSTEM = (
    "You are a clinical terminology expert trained in MedDRA v27. "
    "Return ONLY valid JSON — no markdown, no commentary."
)

_PROMPT = """\
Standardize the adverse event term below to its MedDRA Preferred Term (PT).

Adverse event: "{term}"

Rules:
- Use the most specific MedDRA PT that accurately represents the term.
- If multiple PTs are possible, choose the most clinically appropriate one.
- is_serious = true if the AE meets ICH E2A serious criteria
  (death, life-threatening, hospitalization, disability, congenital anomaly).
- confidence reflects how certain you are about the mapping (0.0–1.0).

Return STRICT JSON:
{{
  "preferred_term": "MedDRA Preferred Term here",
  "system_organ_class": "MedDRA SOC here",
  "hlgt": "High Level Group Term here",
  "synonyms": ["alternate term 1", "alternate term 2"],
  "is_serious": false,
  "confidence": 0.92
}}
"""


def normalize_ae(term: str) -> dict:
    """
    Map a free-text AE term to MedDRA via LLM.

    Args:
        term: Raw AE term from extraction (e.g., "elevated liver enzymes").

    Returns:
        Parsed MedDRA mapping dict, or {} on failure.
    """
    if not term or not term.strip():
        return {}
    result = chat_json(_PROMPT.format(term=term.strip()), system=_SYSTEM)
    return result if isinstance(result, dict) else {}
