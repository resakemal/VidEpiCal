#!/usr/bin/env python3
"""
compute_iaa_piu.py
====================
Computes PIU-based inter-annotator agreement (IAA) from a CSV export of
the Supabase overlap-clip query (see conversation for the SQL). Reuses
the same PIU extraction (DeepSeek V4 Flash API) and entailment scoring
(EntailmentVerifier via Modal MiniCheck) as the main VidEpiCal pipeline,
so IAA is measured with the identical methodology used for Factual
Accuracy, Recall, and every other calibration dimension in the study.

WHY PIU-BASED INSTEAD OF ROUGE
---------------------------------
ROUGE penalises paraphrase: two annotators describing the same clip in
different words ("a man picks up a red mug" vs "someone grabs a mug
that's red") would score as partial disagreement despite complete
content agreement. PIU-based comparison decomposes both captions into
atomic propositions and checks entailment against the OTHER caption as
a document premise -- paraphrase is transparent to this method the same
way it already is for the main study's Factual Accuracy metric.

METHOD
-------
For each overlap pair (Annotator A's caption, Annotator B's caption)
on the same clip/level:
  1. Extract literal PIUs from caption A and from caption B independently
     (same EXTRACTION_SYSTEM_PROMPT as the main pipeline).
  2. Precision(A->B) = fraction of A's literal PIUs entailed by caption B
     (caption B used as document premise, exactly as Hq is used in the
     main FA computation).
  3. Precision(B->A) = fraction of B's literal PIUs entailed by caption A.
  4. PIU-F1 = harmonic mean of the two directions -- this is the headline
     per-clip IAA statistic, symmetric by construction (order of A/B in
     the CSV doesn't matter).

Aggregate PIU-F1 across all overlap pairs (mean, median, by stage) is
the overall IAA figure to report in the dissertation methods section.

INPUT CSV SCHEMA (from the Supabase overlap query)
-----------------------------------------------------
Required columns: clip_name, level, stage, annotator_id_a, annotator_id_b,
name_a, name_b, caption_a, caption_b

USAGE
------
    export DEEPSEEK_API_KEY=sk-xxxx
    python compute_iaa_piu.py \\
        --input iaa_export.csv \\
        --output iaa_results.csv \\
        --workers 8

Requires modal_minicheck_app.py already deployed:
    modal deploy modal_minicheck_app.py

OUTPUT
-------
One row per overlap pair with: clip_name, level, stage, name_a, name_b,
n_pius_a, n_pius_b, precision_a_to_b, precision_b_to_a, piu_f1,
plus a printed summary (mean/median PIU-F1 overall and by stage).
"""

import argparse
import concurrent.futures
import csv
import json
import logging
import os
import re
import sys
import threading
import time
from pathlib import Path

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

# ----------------------------------------------------------------------------
# DeepSeek API config -- identical to run_piu_extraction.py
# ----------------------------------------------------------------------------

DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-v4-flash"
DEEPSEEK_MAX_TOKENS = 32768
MAX_RETRIES = 5
RETRY_BASE_DELAY = 2.0

VALID_CATEGORIES = {
    "literal", "figurative_restatement", "subjective_evaluation", "inferred_affective",
}
LITERAL = "literal"

# ----------------------------------------------------------------------------
# Extraction prompt -- identical to run_piu_extraction.py
# run_piu_extraction.py. Kept in this file so compute_iaa_piu.py has no
# import dependency on the main pipeline's module layout.
# ----------------------------------------------------------------------------

EXTRACTION_SYSTEM_PROMPT = """You are a precise information-extraction system. \
You decompose a video caption into Propositional Information Units (PIUs): \
the smallest self-sufficient claims the caption makes about the video.

For EVERY PIU you extract (literal or not), output an object with these \
NINE fields:

1. "proposition": the claim with ALL epistemic hedging removed, as a bare \
declarative (e.g. "a man is present", not "there appears to be a man").

2. "head_noun": the single head noun the proposition is primarily about, \
lemmatised to singular form. Use null if there is no clear single head noun.

3. "category": exactly one of "literal", "figurative_restatement", \
"subjective_evaluation", "inferred_affective".
   - "literal": a directly verifiable claim about visible/audible content.
   - "figurative_restatement": metaphorical, atmospheric, stylistic language.
   - "subjective_evaluation": an evaluative/aesthetic judgement.
   - "inferred_affective": an affective/mental-state claim weakly groundable
     in observable cues but still an inference.

4. "modality": "visual" or "audio".

5. "temporal_type": "static" or "sequenced". "sequenced" ONLY for claims
   describing motion/transition/events whose ORDER matters.

6. "ordinal_rank": for "sequenced" PIUs only, integer position (1,2,3,...)
   relative to other sequenced PIUs in this caption. null for "static".

7. "hedged": true if the original phrasing contained an epistemic marker
   (e.g. "appears to", "seems", "possibly", "might be"), else false.
   "hedge_marker": the exact marker text, or null.

8. "sentence_type": exactly one of "summary", "visual_description",
   "dynamic_action" -- classify the SOURCE SENTENCE.

9. "source_sentence_id": 0-indexed sentence position this PIU came from.

Rules:
- Each PIU should be a single atomic fact. Split compound sentences.
- Extract and tag EVERY claim, including figurative/subjective/affective
  ones -- do NOT discard them.
- There is no upper PIU count limit. Do not stop at a round number.
- Output ONLY a JSON array of objects. No preamble, no markdown fences.

Example (short caption, 3 sentences -> 7 PIUs):
Input: "A man appears to be running through the park, clearly \
enjoying himself. He is definitely wearing a red shirt. Soft music plays \
as the camera pans right, capturing the endless beauty of the morning \
light."

Output:
[
  {"proposition": "a man is running", "head_noun": "man", "category": "literal", "modality": "visual", "temporal_type": "static", "ordinal_rank": null, "hedged": true, "hedge_marker": "appears to", "sentence_type": "summary", "source_sentence_id": 0},
  {"proposition": "the man is in a park", "head_noun": "park", "category": "literal", "modality": "visual", "temporal_type": "static", "ordinal_rank": null, "hedged": false, "hedge_marker": null, "sentence_type": "summary", "source_sentence_id": 0},
  {"proposition": "the man is enjoying himself", "head_noun": "man", "category": "inferred_affective", "modality": "visual", "temporal_type": "static", "ordinal_rank": null, "hedged": false, "hedge_marker": null, "sentence_type": "summary", "source_sentence_id": 0},
  {"proposition": "the man is wearing a red shirt", "head_noun": "shirt", "category": "literal", "modality": "visual", "temporal_type": "static", "ordinal_rank": null, "hedged": false, "hedge_marker": null, "sentence_type": "visual_description", "source_sentence_id": 1},
  {"proposition": "music plays", "head_noun": "music", "category": "literal", "modality": "audio", "temporal_type": "static", "ordinal_rank": null, "hedged": false, "hedge_marker": null, "sentence_type": "visual_description", "source_sentence_id": 2},
  {"proposition": "the camera pans right", "head_noun": "camera", "category": "literal", "modality": "visual", "temporal_type": "sequenced", "ordinal_rank": 1, "hedged": false, "hedge_marker": null, "sentence_type": "dynamic_action", "source_sentence_id": 2},
  {"proposition": "the morning light has endless beauty", "head_noun": "light", "category": "subjective_evaluation", "modality": "visual", "temporal_type": "static", "ordinal_rank": null, "hedged": false, "hedge_marker": null, "sentence_type": "dynamic_action", "source_sentence_id": 2}
]
"""


# ----------------------------------------------------------------------------
# DeepSeek API client + extraction (identical pattern to run_piu_extraction.py)
# ----------------------------------------------------------------------------

def _make_client():
    try:
        import openai
    except ImportError:
        sys.exit("ERROR: 'openai' package not installed. Run: pip install openai")
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        sys.exit(
            "ERROR: DEEPSEEK_API_KEY not set.\n"
            "  Windows: set DEEPSEEK_API_KEY=sk-xxxx\n"
            "  Linux/macOS: export DEEPSEEK_API_KEY=sk-xxxx"
        )
    return openai.OpenAI(api_key=api_key, base_url=DEEPSEEK_BASE_URL)


def _call_api(client, caption: str) -> str:
    import openai
    delay = RETRY_BASE_DELAY
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=DEEPSEEK_MODEL,
                messages=[
                    {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                    {"role": "user", "content": caption},
                ],
                response_format={"type": "json_object"},
                temperature=0.0,
                max_tokens=DEEPSEEK_MAX_TOKENS,
            )
            raw = response.choices[0].message.content
            if response.choices[0].finish_reason == "length":
                logger.warning("finish_reason='length' for caption %r...", caption[:60])
            return raw
        except openai.RateLimitError as e:
            if attempt == MAX_RETRIES:
                raise
            logger.warning("Rate limit (attempt %d/%d); retrying in %.0fs",
                          attempt, MAX_RETRIES, delay)
            time.sleep(delay)
            delay *= 2
        except openai.APIStatusError as e:
            if e.status_code >= 500 and attempt < MAX_RETRIES:
                logger.warning("Server error %d (attempt %d/%d); retrying in %.0fs",
                              e.status_code, attempt, MAX_RETRIES, delay)
                time.sleep(delay)
                delay *= 2
            else:
                raise


def _salvage_truncated_json_array(text: str):
    """Best-effort recovery for a JSON array cut off mid-object (e.g. the
    model hit max_tokens). Keeps every syntactically complete top-level
    object up to the truncation point and closes the array there."""
    start_idx = text.find("[")
    if start_idx == -1:
        return None
    depth = 0
    in_string = False
    escape = False
    last_valid_end = None
    for i in range(start_idx, len(text)):
        c = text[i]
        if in_string:
            if escape:
                escape = False
            elif c == "\\":
                escape = True
            elif c == '"':
                in_string = False
            continue
        if c == '"':
            in_string = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                last_valid_end = i
    if last_valid_end is None:
        return None
    try:
        return json.loads(text[start_idx:last_valid_end + 1] + "]")
    except json.JSONDecodeError:
        return None


def _parse_piu_json(raw: str, source_caption: str) -> list:
    text = (raw or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        salvaged = _salvage_truncated_json_array(text)
        if salvaged is not None:
            logger.warning("Salvaged %d PIU(s) from truncated response for caption %r",
                           len(salvaged), source_caption[:80])
            parsed = salvaged
        else:
            logger.error("JSON parse failed for caption %r", source_caption[:80])
            return []
    if isinstance(parsed, dict):
        for v in parsed.values():
            if isinstance(v, list):
                parsed = v
                break
        else:
            return []
    if not isinstance(parsed, list):
        return []
    cleaned = []
    for item in parsed:
        if not isinstance(item, dict) or "proposition" not in item:
            continue
        category = item.get("category")
        if category not in VALID_CATEGORIES:
            category = "literal"
        cleaned.append({
            "proposition": str(item.get("proposition", "")).strip(),
            "category": category,
        })
    return cleaned


def extract_pius_for_captions(captions: list[str], workers: int = 8) -> dict[str, list]:
    """Extract PIUs for a list of UNIQUE captions in parallel, returning
    {caption: [pius]}. Deduplicates so identical captions (rare but
    possible if two rows reference the same text) are only extracted once."""
    client = _make_client()
    unique = list(dict.fromkeys(captions))  # preserve order, dedupe
    results: dict[str, list] = {}
    lock = threading.Lock()

    def extract_one(cap):
        try:
            raw = _call_api(client, cap)
            pius = _parse_piu_json(raw, cap)
        except Exception as e:
            logger.error("Extraction failed for %r: %s", cap[:60], e)
            pius = []
        with lock:
            results[cap] = pius

    n_workers = min(workers, len(unique)) or 1
    print(f"Extracting PIUs for {len(unique)} unique caption(s) "
          f"({n_workers} workers)...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
        list(pool.map(extract_one, unique))

    n_empty = sum(1 for v in results.values() if not v)
    if n_empty:
        print(f"WARNING: {n_empty}/{len(unique)} caption(s) produced zero PIUs.")
    return results


# ----------------------------------------------------------------------------
# Entailment scoring via Modal MiniCheck (same interface as compute_factual_accuracy.py)
# ----------------------------------------------------------------------------

class ModalEntailmentClient:
    """Thin wrapper around the deployed MiniCheckServer, matching the
    score_many_remote() interface used by compute_factual_accuracy.py.
    No local model, no local GPU -- pure RPC to Modal."""

    def __init__(self):
        try:
            import modal
        except ImportError:
            sys.exit("ERROR: 'modal' package not installed. Run: pip install modal")
        print("Connecting to Modal app 'videpical-minicheck-entailment'...")
        ModalCls = modal.Cls.from_name("videpical-minicheck-entailment", "MiniCheckServer")
        self._server = ModalCls()
        print("Connected.")

    def score_many(self, pairs: list[tuple[list[str], str]]) -> list[list[float]]:
        """pairs: list of (hypotheses, document). Returns list of score lists."""
        return self._server.score_many.remote(pairs)


def literal_props(pius: list) -> list[str]:
    return [p["proposition"] for p in pius if p.get("category") == LITERAL]


# ----------------------------------------------------------------------------
# Main IAA computation
# ----------------------------------------------------------------------------

def compute_iaa(rows: list[dict], pius_by_caption: dict[str, list],
                entailment_client: ModalEntailmentClient,
                threshold: float = 0.5) -> list[dict]:
    """Compute PIU-F1 for every overlap row using batched Modal calls.
    One score_many call per row (2 pairs: A->B and B->A), matching the
    batching strategy in compute_factual_accuracy.py's score_clip_level_source."""

    results = []
    print(f"Scoring entailment for {len(rows)} overlap pair(s)...")

    for i, row in enumerate(rows, start=1):
        cap_a, cap_b = row["caption_a"], row["caption_b"]
        pius_a = pius_by_caption.get(cap_a, [])
        pius_b = pius_by_caption.get(cap_b, [])
        props_a = literal_props(pius_a)
        props_b = literal_props(pius_b)

        pairs = [
            (props_a, cap_b),  # precision A->B: are A's claims entailed by B's caption?
            (props_b, cap_a),  # precision B->A: are B's claims entailed by A's caption?
        ]
        scores = entailment_client.score_many(pairs)
        scores_a_to_b, scores_b_to_a = scores[0], scores[1]

        precision_a_to_b = (
            sum(1 for s in scores_a_to_b if s >= threshold) / len(props_a)
            if props_a else None
        )
        precision_b_to_a = (
            sum(1 for s in scores_b_to_a if s >= threshold) / len(props_b)
            if props_b else None
        )

        if precision_a_to_b is not None and precision_b_to_a is not None \
                and (precision_a_to_b + precision_b_to_a) > 0:
            piu_f1 = (2 * precision_a_to_b * precision_b_to_a /
                     (precision_a_to_b + precision_b_to_a))
        else:
            piu_f1 = None

        results.append({
            "clip_name": row.get("clip_name"),
            "level": row.get("level"),
            "stage": row.get("stage"),
            "name_a": row.get("name_a"),
            "name_b": row.get("name_b"),
            "n_pius_a": len(props_a),
            "n_pius_b": len(props_b),
            "precision_a_to_b": precision_a_to_b,
            "precision_b_to_a": precision_b_to_a,
            "piu_f1": piu_f1,
        })

        if i % 10 == 0 or i == len(rows):
            print(f"  Scored {i}/{len(rows)} pairs...")

    return results


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, required=True,
                   help="CSV export of the Supabase overlap query. Required "
                        "columns: clip_name, level, stage, name_a, name_b, "
                        "caption_a, caption_b")
    p.add_argument("--output", type=Path, required=True,
                   help="Output CSV path for per-pair IAA results.")
    p.add_argument("--workers", type=int, default=8,
                   help="Concurrent DeepSeek API calls for PIU extraction (default 8).")
    p.add_argument("--threshold", type=float, default=0.5,
                   help="Entailment probability threshold for 'supported' (default 0.5).")
    args = p.parse_args()

    if not args.input.exists():
        sys.exit(f"ERROR: input file not found: {args.input}")

    # --- Load CSV ---
    with open(args.input, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    required_cols = {"clip_name", "level", "stage", "name_a", "name_b",
                     "caption_a", "caption_b"}
    missing = required_cols - set(rows[0].keys()) if rows else required_cols
    if missing:
        sys.exit(f"ERROR: input CSV missing required column(s): {missing}")

    rows = [r for r in rows if r.get("caption_a", "").strip()
            and r.get("caption_b", "").strip()]
    print(f"Loaded {len(rows)} overlap pair(s) with non-empty captions.")

    if not rows:
        sys.exit("ERROR: no valid rows with both captions present.")

    # --- Extract PIUs for all unique captions (both columns) ---
    all_captions = [r["caption_a"] for r in rows] + [r["caption_b"] for r in rows]
    pius_by_caption = extract_pius_for_captions(all_captions, workers=args.workers)

    # --- Score entailment via Modal ---
    entailment_client = ModalEntailmentClient()
    iaa_results = compute_iaa(rows, pius_by_caption, entailment_client,
                              threshold=args.threshold)

    # --- Write output ---
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["clip_name", "level", "stage", "name_a", "name_b",
                 "n_pius_a", "n_pius_b", "precision_a_to_b", "precision_b_to_a",
                 "piu_f1"]
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(iaa_results)
    print(f"\nWrote {len(iaa_results)} row(s) to {args.output}")

    # --- Summary statistics ---
    valid_f1 = [r["piu_f1"] for r in iaa_results if r["piu_f1"] is not None]
    if valid_f1:
        import statistics
        print(f"\n=== PIU-F1 IAA Summary ===")
        print(f"  n pairs scored:  {len(valid_f1)}/{len(iaa_results)}")
        print(f"  mean PIU-F1:     {statistics.mean(valid_f1):.3f}")
        print(f"  median PIU-F1:   {statistics.median(valid_f1):.3f}")
        if len(valid_f1) > 1:
            print(f"  stdev PIU-F1:    {statistics.stdev(valid_f1):.3f}")

        # By stage, if present
        stages = sorted({r["stage"] for r in iaa_results if r.get("stage")})
        for stage in stages:
            stage_f1 = [r["piu_f1"] for r in iaa_results
                       if r.get("stage") == stage and r["piu_f1"] is not None]
            if stage_f1:
                print(f"  {stage}: mean={statistics.mean(stage_f1):.3f} "
                      f"(n={len(stage_f1)})")
    else:
        print("\nWARNING: no valid PIU-F1 scores computed -- check extraction "
              "output above for errors.")


if __name__ == "__main__":
    main()
