"""
core/pipeline.py
----------------
Orchestrates extract → normalize → build DataFrame for one text source.

Public API:
    run(text, source_label) -> pd.DataFrame
    run_many(sources, progress_cb) -> pd.DataFrame
"""

import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from core.extractor  import extract_ae_pairs
from core.normalizer import normalize_ae
from config          import MAX_WORKERS, NORMALIZE_WORKERS

log = logging.getLogger(__name__)


# ── Internal helpers ──────────────────────────────────────────────────────────

def _normalize_all(drug_ae_pairs: list) -> list:
    """
    Run MedDRA normalization for every AE across all drugs — in parallel.
    Attaches results in-place under ae["meddra"].
    """
    # Build (drug_idx, ae_idx, term) task list
    tasks: list[tuple[int, int, str]] = [
        (di, ai, ae.get("event", ""))
        for di, drug in enumerate(drug_ae_pairs)
        for ai, ae   in enumerate(drug.get("adverse_events", []))
    ]

    results: dict[tuple[int, int], dict] = {}
    with ThreadPoolExecutor(max_workers=NORMALIZE_WORKERS) as ex:
        future_map = {
            ex.submit(normalize_ae, term): (di, ai)
            for di, ai, term in tasks
        }
        for fut in as_completed(future_map):
            key = future_map[fut]
            try:
                results[key] = fut.result()
            except Exception as exc:
                log.warning("normalize_ae failed for key %s: %s", key, exc)
                results[key] = {}

    # Attach back
    for di, drug in enumerate(drug_ae_pairs):
        for ai, ae in enumerate(drug.get("adverse_events", [])):
            ae["meddra"] = results.get((di, ai), {})

    return drug_ae_pairs


def _to_dataframe(drug_ae_pairs: list, source: str) -> pd.DataFrame:
    """Flatten normalized drug–AE pairs into a DataFrame row per AE."""
    rows = []
    for drug_entry in drug_ae_pairs:
        drug = drug_entry.get("drug", "Unknown")
        for ae in drug_entry.get("adverse_events", []):
            mdr = ae.get("meddra", {})
            rows.append({
                "Source":            source,
                "Drug":              drug,
                "Adverse Event":     ae.get("event", ""),
                "Severity":          ae.get("severity", "unknown"),
                "Causality":         ae.get("causality", "unknown"),
                "Frequency":         ae.get("frequency", "unknown"),
                "MedDRA PT":         mdr.get("preferred_term", ""),
                "SOC":               mdr.get("system_organ_class", ""),
                "HLGT":              mdr.get("hlgt", ""),
                "Serious":           mdr.get("is_serious", ""),
                "MedDRA Confidence": mdr.get("confidence", ""),
                "MedDRA Synonyms":   ", ".join(mdr.get("synonyms", [])),
                "Reference":         ae.get("reference_sentence", ""),
            })
    return pd.DataFrame(rows)


# ── Public API ────────────────────────────────────────────────────────────────

def run(text: str, source_label: str) -> pd.DataFrame:
    """
    Full pipeline for a single text source.

    Steps:
        1. Extract drug–AE pairs via LLM
        2. Normalize each AE term to MedDRA (parallel)
        3. Return a flat DataFrame

    Returns empty DataFrame if no causal AEs found.
    """
    raw     = extract_ae_pairs(text)
    has_ae  = raw.get("has_causal_relation", False)
    pairs   = raw.get("drug_ae_pairs", [])
    drugs   = raw.get("drugs", [])

    if not has_ae or not pairs:
        log.info("[%s] No causal AEs detected.", source_label)
        return pd.DataFrame()

    log.info("[%s] Found %d drug(s). Normalizing AEs…", source_label, len(drugs))
    pairs = _normalize_all(pairs)
    df    = _to_dataframe(pairs, source_label)
    log.info("[%s] %d AE rows built.", source_label, len(df))
    return df


def run_many(
    sources: list[tuple[str, str]],
    progress_cb=None,
) -> pd.DataFrame:
    """
    Process multiple (label, text) sources in parallel.

    Args:
        sources:     list of (label, text) tuples
        progress_cb: optional callable(done: int, total: int) for progress updates

    Returns:
        Concatenated DataFrame of all results.
    """
    all_dfs: list[pd.DataFrame] = []
    lock  = threading.Lock()
    done  = [0]
    total = len(sources)

    def _process(label: str, text: str) -> pd.DataFrame:
        return run(text, label)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        future_map = {
            ex.submit(_process, label, text): label
            for label, text in sources
        }
        for fut in as_completed(future_map):
            label = future_map[fut]
            try:
                df = fut.result()
            except Exception as exc:
                log.error("[%s] Pipeline failed: %s", label, exc)
                df = pd.DataFrame()

            with lock:
                done[0] += 1
                if progress_cb:
                    progress_cb(done[0], total)
                if not df.empty:
                    all_dfs.append(df)

    return pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()
