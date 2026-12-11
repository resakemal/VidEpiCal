#!/usr/bin/env python3
"""
run_piu_extraction.py
====================================
Reads VidEpiCal inference results plus human reference captions, and
extracts Propositional Information Units (PIUs) for every caption via the
DeepSeek V4 Flash API directly -- no Modal, no GPU, no vLLM.

WHY THIS VERSION
-----------------
This is the simplest possible extraction path: a plain Python script that
calls the DeepSeek V4 Flash API (OpenAI-compatible endpoint) directly
from your local machine or any CPU environment. No Modal account, no GPU
provisioning, no modal deploy step needed. Just set DEEPSEEK_API_KEY in
your environment and run the script.

Cost for the full VidEpiCal corpus (3,600 jobs):
    ~$4 total at current DeepSeek V4 Flash rates (August 2026)
    Extracts atomic Primitive Information Units (PIUs) via the DeepSeek V4 Flash API.

NOTE: DeepSeek announced a pricing increase on August 6 2026 with no
effective date published. Verify rates at
https://api-docs.deepseek.com/quick_start/pricing before a large run.

DATA RESIDENCY: DeepSeek's API infrastructure is China-hosted. ARGUS
benchmark videos are public research data (not personal data), so the
practical risk is low -- but confirm against your university's research
data policy. For a UK/EU-only alternative, use Claude Haiku 4.5 or
GPT-5.4-mini (both have Batch API options at similar cost).

SETUP
------
    pip install openai
    export DEEPSEEK_API_KEY=sk-xxxxxxxxxxxx  # Windows: set DEEPSEEK_API_KEY=...
    python run_piu_extraction.py \\
        --inference-jsonl inference_results.jsonl \\
        --human-reference-path path/to/human_refs.csv \\
        --output extracted_pius.jsonl

FIXED DEGRADATION SCALE: L0-L3
--------------------------------
This script assumes exactly four degradation levels, always named "L0"
through "L3", with L0 the pristine/undegraded video and L3 the most
severely degraded:

    L0  --  pristine (undegraded)
    L1  --  light degradation
    L2  --  moderate degradation
    L3  --  severe degradation

Both input sources are expected to use this same fixed scale: the VLM
inference JSONL's per-clip "degradations" keys, and the "level" column of
the human-reference CSV. LEVELS (below) is the single source of truth for
this set; load_human_references and build_extraction_jobs both warn (not
fail) if a level outside {L0, L1, L2, L3} turns up in the data, since that
usually means an upstream file wasn't produced against the expected scale.

Every caption (VLM and human) is passed through caption_normalize.py
before extraction, so markdown/timestamp formatting differences between
models don't leak into PIU decomposition.

HUMAN REFERENCE DESIGN: H(c,q), not just H(c,0)
-------------------------------------------------
The factual-accuracy design (see compute_factual_accuracy.py) needs TWO
distinct reference pools per clip:
    - H(c,q): the human reference for the SAME degradation level as the
      model caption being scored. Used for hallucination scoring (a model
      claim is only a hallucination if it's unsupported by what's visible
      at THAT quality level) and as the calibration target for the other
      four ECS dimensions.
    - H(c,0): the pristine (L0) human reference specifically. Used as the
      upper bound on what's knowable, to distinguish justified omission
      (genuinely invisible at level q) from unjustified omission (visible
      at level q but missed by the model).

Reference file schema (parquet or CSV): clip_name, level, human_caption
(one row per clip x level pair, where level is one of "L0", "L1", "L2",
"L3").

L0-ONLY FALLBACK: if a clip has an L0 reference but no reference at some
other level, the L0 caption is reused as a stand-in for that level, with
reference_fallback="pristine_proxy" recorded on the affected job. The
fallback is logged distinctly per row so it's never silently
indistinguishable from a genuine matched-level reference.

Output: one JSONL file, one record per (clip, level, source), where source
is a VLM name (e.g. "gemini_3.5_flash") or "human_reference" for every
human-annotated record, regardless of role. The level a record was
extracted at lives ONLY in its "level" field; which role a given row plays
is entirely a function of whether that level equals PRISTINE_LEVEL.

Usage:
    # Full run (VLM captions + human references):
    python run_piu_extraction.py \\
        --inference-jsonl inference_results.jsonl \\
        --human-reference-path path/to/human_refs.csv \\
        --output extracted_pius.jsonl

    # Human reference only (no inference JSONL needed):
    python run_piu_extraction.py \\
        --human-reference-path path/to/human_refs.csv \\
        --human-only \\
        --output human_pius.jsonl

    # Skip human reference:
    python run_piu_extraction.py \\
        --inference-jsonl inference_results.jsonl \\
        --no-human-reference \\
        --output vlm_pius.jsonl

    # Adjust concurrency and batch size for throughput:
    python run_piu_extraction.py \\
        --inference-jsonl inference_results.jsonl \\
        --human-reference-path path/to/human_refs.csv \\
        --output extracted_pius.jsonl \\
        --workers 16 --batch-size 64
"""

import argparse
import concurrent.futures
import hashlib
import json
import logging
import os
import re
import sys
import time
from pathlib import Path

try:
    from src.utils.caption_normalize import normalize_caption
except ImportError:
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / 'utils'))
    from caption_normalize import normalize_caption

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------
# CONSTANTS -- fill in before running
# ----------------------------------------------------------------------------

HUMAN_REFERENCE_PATH = r"path/to/annotations.csv"

LEVELS = ["L0", "L1", "L2", "L3"]
PRISTINE_LEVEL = LEVELS[0]  # "L0"

# DeepSeek API config. The API is OpenAI-compatible; the SDK is `openai`.
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
# Current model ID as of August 2026. The API ID is stable so existing
# code gets checkpoint updates automatically without changing this string.
DEEPSEEK_MODEL = "deepseek-v4-flash"
DEEPSEEK_MAX_TOKENS = 16384  # covers ~85 PIUs at ~95 tokens/PIU

# Retry config for transient API errors (429 rate-limit, 5xx server errors).
MAX_RETRIES = 5
RETRY_BASE_DELAY = 2.0  # seconds; doubled on each retry (exponential backoff)

# Schema validation constants (must match the extraction prompt's definitions)
VALID_CATEGORIES = {
    "literal", "figurative_restatement", "subjective_evaluation", "inferred_affective",
}
VALID_MODALITIES = {"visual", "audio"}
VALID_TEMPORAL_TYPES = {"static", "sequenced"}
VALID_SENTENCE_TYPES = {"summary", "visual_description", "dynamic_action"}


# ----------------------------------------------------------------------------
# DeepSeek API client (constructed once, reused across all batches)
# ----------------------------------------------------------------------------

def _make_client():
    """Create the OpenAI-compatible DeepSeek API client.
    Reads DEEPSEEK_API_KEY from the environment; exits with a clear message
    if the key is missing rather than letting the SDK raise a cryptic error."""
    try:
        import openai
    except ImportError:
        sys.exit(
            "ERROR: 'openai' package not installed. "
            "Run: pip install openai"
        )
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        sys.exit(
            "ERROR: DEEPSEEK_API_KEY not set in environment.\n"
            "  Windows: set DEEPSEEK_API_KEY=sk-xxxx\n"
            "  Linux/macOS: export DEEPSEEK_API_KEY=sk-xxxx"
        )
    return openai.OpenAI(api_key=api_key, base_url=DEEPSEEK_BASE_URL)


# ----------------------------------------------------------------------------
# PIU extraction via DeepSeek API
# ----------------------------------------------------------------------------

def _call_api(client, caption: str, system_prompt: str) -> str:
    """Single API call with exponential-backoff retry on 429/5xx errors.
    Returns the raw response text. Raises on unrecoverable errors."""
    import openai

    delay = RETRY_BASE_DELAY
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=DEEPSEEK_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": caption},
                ],
                # json_object mode: guarantees valid JSON without grammar-
                # constrained decoding. Schema validation is handled by
                # _parse_piu_json at parse time.
                response_format={"type": "json_object"},
                temperature=0.0,
                max_tokens=DEEPSEEK_MAX_TOKENS,
                extra_body={"thinking": {"type": "disabled"}},
            )
            raw = response.choices[0].message.content
            finish = response.choices[0].finish_reason
            if finish == "length":
                logger.warning(
                    "finish_reason='length' for caption %r -- output may be "
                    "truncated. Consider raising DEEPSEEK_MAX_TOKENS.",
                    caption[:60],
                )
            return raw

        except openai.RateLimitError as e:
            if attempt == MAX_RETRIES:
                raise
            logger.warning(
                "Rate limit (attempt %d/%d); retrying in %.0fs: %s",
                attempt, MAX_RETRIES, delay, e,
            )
            time.sleep(delay)
            delay *= 2

        except openai.APIStatusError as e:
            if e.status_code >= 500 and attempt < MAX_RETRIES:
                logger.warning(
                    "Server error %d (attempt %d/%d); retrying in %.0fs.",
                    e.status_code, attempt, MAX_RETRIES, delay,
                )
                time.sleep(delay)
                delay *= 2
            else:
                raise


def _parse_piu_json(raw: str, source_caption: str) -> list:
    """Parse and schema-validate the model's JSON output. Carried over
    Handles: markdown-fence
    stripping, dict-wrapped arrays (json_object mode may wrap the array in
    a dict), field validation with sensible defaults, and graceful []
    return on any parse failure rather than raising."""
    text = raw.strip() if raw else ""
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        logger.error(
            "JSON parse failed for caption %r. Raw output: %r",
            source_caption[:80], (raw or "")[:300],
        )
        return []

    # DeepSeek json_object mode may wrap the array in a dict -- unwrap it.
    if isinstance(parsed, dict):
        for v in parsed.values():
            if isinstance(v, list):
                parsed = v
                break
        else:
            logger.error(
                "Response was a JSON object with no list value for caption %r.",
                source_caption[:80],
            )
            return []

    if not isinstance(parsed, list):
        logger.error(
            "Expected JSON array, got %s for caption %r.",
            type(parsed), source_caption[:80],
        )
        return []

    cleaned = []
    for item in parsed:
        if not isinstance(item, dict) or "proposition" not in item:
            continue

        category = item.get("category")
        if category not in VALID_CATEGORIES:
            logger.warning(
                "Unrecognised category %r for proposition %r; defaulting to 'literal'.",
                category, item.get("proposition", ""),
            )
            category = "literal"

        modality = item.get("modality")
        if modality not in VALID_MODALITIES:
            if modality is not None:
                logger.warning(
                    "Unrecognised modality %r for proposition %r; defaulting to 'visual'.",
                    modality, item.get("proposition", ""),
                )
            modality = "visual"

        temporal_type = item.get("temporal_type")
        if temporal_type not in VALID_TEMPORAL_TYPES:
            if temporal_type is not None:
                logger.warning(
                    "Unrecognised temporal_type %r for proposition %r; defaulting to 'static'.",
                    temporal_type, item.get("proposition", ""),
                )
            temporal_type = "static"

        ordinal_rank = item.get("ordinal_rank")
        if temporal_type == "sequenced" and ordinal_rank is not None:
            try:
                ordinal_rank = int(ordinal_rank)
            except (TypeError, ValueError):
                logger.warning(
                    "Could not coerce ordinal_rank %r to int; setting to null.", ordinal_rank,
                )
                ordinal_rank = None
        else:
            ordinal_rank = None

        head_noun = item.get("head_noun")
        head_noun = str(head_noun).strip().lower() if head_noun else None

        sentence_type = item.get("sentence_type")
        if sentence_type not in VALID_SENTENCE_TYPES:
            if sentence_type is not None:
                logger.warning(
                    "Unrecognised sentence_type %r for proposition %r; "
                    "defaulting to 'visual_description'.",
                    sentence_type, item.get("proposition", ""),
                )
            sentence_type = "visual_description"

        source_sentence_id = item.get("source_sentence_id")
        try:
            source_sentence_id = (
                int(source_sentence_id) if source_sentence_id is not None else None
            )
        except (TypeError, ValueError):
            logger.warning(
                "Could not coerce source_sentence_id %r to int; setting to null.",
                source_sentence_id,
            )
            source_sentence_id = None

        cleaned.append({
            "proposition":       str(item.get("proposition", "")).strip(),
            "head_noun":         head_noun,
            "category":          category,
            "modality":          modality,
            "temporal_type":     temporal_type,
            "ordinal_rank":      ordinal_rank,
            "hedged":            bool(item.get("hedged", False)),
            "hedge_marker":      item.get("hedge_marker") or None,
            "sentence_type":     sentence_type,
            "source_sentence_id": source_sentence_id,
        })
    return cleaned


def _warn_unexpected_levels(levels_seen, context: str) -> None:
    """Print a warning (not a hard failure) for any level in `levels_seen`
    outside the fixed LEVELS scale. A non-fatal warning rather than a
    sys.exit: an unexpected level most often means an upstream file wasn't
    produced against the expected L0-L3 scale (e.g. a leftover P[0-9]
    pilot-era export), which the person running this script should know
    about immediately, but which shouldn't block extraction of the levels
    that ARE valid in the same file."""
    unexpected = sorted(set(levels_seen) - set(LEVELS))
    if unexpected:
        print(f"WARNING: {context} contains level(s) outside the expected "
              f"{LEVELS} scale: {unexpected}. This usually means the input "
              f"wasn't produced against the current L0-L3 degradation "
              f"ladder (e.g. a leftover P[0-9]-style pilot export) -- "
              f"these will still be processed, but double-check the source "
              f"file before trusting downstream scoring.")


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------

def load_inference_results(path: Path) -> list[dict]:
    """Load the per-clip nested inference JSONL. Each record:
    {"video_id": ..., "degradations": {"L0": {model: caption, ...}, ...}}
    """
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def load_human_references(parquet_path: str) -> dict:
    """Load human reference captions from a parquet or CSV file with columns
    clip_name, level, human_caption. Returns {(clip_name, level): human_caption}.

    File format is inferred from the extension: ".csv" is read with
    pd.read_csv, anything else falls back to pd.read_parquet.

    `level` is expected to be one of "L0", "L1", "L2", "L3" (see LEVELS);
    any other value triggers a warning via _warn_unexpected_levels rather
    than a hard failure, so a file with one stray unexpected level doesn't
    block loading the rest.

    Returns an empty dict (with a printed warning) if the path is unset or
    the file doesn't exist -- callers should treat a missing reference as
    "no reference available", not a fatal error, since --no-human-reference
    is a legitimate mode, not just a fallback.
    """
    if not parquet_path:
        print("No human reference file path configured "
              "(HUMAN_REFERENCE_PATH is empty). Skipping human references.")
        return {}

    path = Path(parquet_path)
    if not path.exists():
        print(f"WARNING: human reference file not found at {path}. "
              f"Skipping human references.")
        return {}

    import pandas as pd
    df = pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_parquet(path)

    required_cols = {"clip_name", "level", "human_caption"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        sys.exit(f"Human reference file is missing required column(s): "
                  f"{missing_cols}. Found columns: {list(df.columns)}. "
                  f"Expected schema: clip_name, level, human_caption.")

    # Some annotation exports bake the level into clip_name itself (e.g.
    # "abc123_L0", "abc123_L1") instead of repeating the same base clip_name
    # across rows. Strip that suffix so the key is always the bare clip id,
    # matching the video_id used in inference_results.jsonl.
    def _base_clip(clip_name: str, level: str) -> str:
        suffix = f"_{level}"
        return clip_name[: -len(suffix)] if clip_name.endswith(suffix) else clip_name

    refs = {(_base_clip(row["clip_name"], row["level"]), row["level"]): row["human_caption"]
            for _, row in df.iterrows()}

    levels_present = sorted({lvl for _, lvl in refs.keys()})
    print(f"Human reference levels present in file: {levels_present}")
    _warn_unexpected_levels(levels_present, f"human reference file {path}")
    if levels_present == [PRISTINE_LEVEL]:
        print(f"NOTE: only {PRISTINE_LEVEL} references exist. Per-level "
              f"H(c,q) scoring will fall back to the {PRISTINE_LEVEL} "
              f"reference for all other levels, flagged via "
              f"'reference_fallback' in the output -- see module docstring.")

    return refs


# ----------------------------------------------------------------------------
# Extraction orchestration
# ----------------------------------------------------------------------------

def _vlm_caption_text(caption, clip: str, level: str, model_name: str) -> str | None:
    """Return the plain-text caption for a VLM result, or None to skip it.

    Most interventions store a plain string. prompt_vcap stores a dict with
    a two-stage self-assessment; the actual caption text is
    "vcap_stage2_description" (see run_inference.py's classify_pending).
    """
    if isinstance(caption, str):
        return caption
    if isinstance(caption, dict):
        stage2 = caption.get("vcap_stage2_description")
        if isinstance(stage2, str) and stage2.strip() and "ERROR" not in stage2:
            return stage2
        print(f"WARNING: clip {clip!r} level {level!r} model {model_name!r} "
              f"has no usable vcap_stage2_description; skipping.")
        return None
    print(f"WARNING: clip {clip!r} level {level!r} model {model_name!r} "
          f"has an unexpected caption type {type(caption).__name__}; skipping.")
    return None


def build_extraction_jobs(records: list[dict], human_refs: dict,
                           use_human_reference: bool,
                           include_vlm_captions: bool = True) -> list[dict]:
    """Flatten the nested inference results into a flat list of extraction
    jobs: one per (clip, level, source, caption). Each job dict has keys:
    clip, level, source, caption, reference_fallback.

    `include_vlm_captions=False` skips every VLM caption job, producing a
    human-reference-only job list (still respects `use_human_reference`,
    so passing both False/skipped yields an empty list).

    `source` is a VLM name as it appears in the inference JSONL, or
    "human_reference" for every human-annotated job -- see module
    docstring. The level a record was extracted at lives only in that
    record's "level" field, never in the source name itself.

    Every caption (VLM and human) is normalized (markdown/timestamp
    stripping) before being queued for extraction. The normalized
    timestamps are attached to the job as "timestamps" metadata (not sent
    to the extractor, but carried through to the output JSONL for
    potential future use as ordinal-rank cross-checks).

    Level values found in each clip's `degradations` dict are checked
    against the fixed LEVELS scale (L0-L3) via _warn_unexpected_levels --
    a non-fatal warning, since a single unexpected key shouldn't block
    extraction of the clip's other, valid levels.

    H(c,q) fallback behaviour: if a clip has an L0 reference but no
    reference at the requested level, the L0 caption is reused as a
    stand-in, with reference_fallback="pristine_proxy" recorded on that job so
    downstream scoring can distinguish "scored against a true same-level
    reference" from "scored against an L0 proxy".
    """
    jobs = []
    for rec in records:
        clip = rec["video_id"]
        degradations = rec["degradations"]
        _warn_unexpected_levels(degradations.keys(),
                                f"clip {clip!r}'s degradations")

        if include_vlm_captions:
            for level, model_captions in degradations.items():
                for model_name, caption in model_captions.items():
                    caption = _vlm_caption_text(caption, clip, level, model_name)
                    if caption is None:
                        continue
                    norm = normalize_caption(caption)
                    jobs.append({
                        "clip": clip, "level": level, "source": model_name,
                        "caption": norm.text, "timestamps": norm.timestamps,
                        "reference_fallback": None,
                    })

        if not use_human_reference:
            continue

        pristine_caption = human_refs.get((clip, PRISTINE_LEVEL))
        if pristine_caption is None:
            print(f"WARNING: no {PRISTINE_LEVEL} human reference found for "
                  f"clip '{clip}'. No human reference jobs will be created "
                  f"for this clip (neither H(c,q) nor H(c,0)).")
            continue

        # H(c,0): always emitted once per clip, used for the omission pool.
        pristine_norm = normalize_caption(pristine_caption)
        jobs.append({
            "clip": clip, "level": PRISTINE_LEVEL, "source": "human_reference",
            "caption": pristine_norm.text, "timestamps": pristine_norm.timestamps,
            "reference_fallback": None,
        })

        # H(c,q): one per level present in this clip's degradations, using
        # a true matched-level reference if present, else falling back to
        # the L0 caption with reference_fallback="pristine_proxy" recorded.
        for level in degradations.keys():
            if level == PRISTINE_LEVEL:
                # L0's own H(c,q) IS the L0 reference, already emitted above
                # as "human_reference" -- skip to avoid a duplicate job.
                continue

            matched_caption = human_refs.get((clip, level))
            if matched_caption is not None:
                norm = normalize_caption(matched_caption)
                jobs.append({
                    "clip": clip, "level": level, "source": "human_reference",
                    "caption": norm.text, "timestamps": norm.timestamps,
                    "reference_fallback": None,
                })
            else:
                jobs.append({
                    "clip": clip, "level": level, "source": "human_reference",
                    "caption": pristine_norm.text, "timestamps": pristine_norm.timestamps,
                    "reference_fallback": "pristine_proxy",
                })

    return jobs


def build_human_only_jobs(human_refs: dict) -> list[dict]:
    """Build human-reference-only extraction jobs directly from the human
    reference dict, with no dependence on inference_results.jsonl.

    Always builds jobs for the full fixed LEVELS scale (L0-L3) -- there is
    no configurable subset anymore, since the degradation ladder is now a
    fixed four-point scale rather than a variable pilot parameter.

    One "human_reference" job is emitted per clip at PRISTINE_LEVEL
    (skipped, with a warning, if that clip has no L0 row), plus one more
    "human_reference" job per clip per OTHER level in LEVELS -- role
    (pristine vs. same-level) is determined purely by comparing a job's
    "level" field to PRISTINE_LEVEL downstream, never by a distinct source
    string. Falls back to the L0 caption with
    reference_fallback="pristine_proxy" for any (clip, level) pair missing a
    true matched-level reference.
    """
    clips = sorted({clip for clip, _ in human_refs.keys()})
    jobs = []
    for clip in clips:
        pristine_caption = human_refs.get((clip, PRISTINE_LEVEL))
        if pristine_caption is None:
            print(f"WARNING: no {PRISTINE_LEVEL} human reference found for "
                  f"clip '{clip}'. Skipping this clip entirely.")
            continue

        pristine_norm = normalize_caption(pristine_caption)
        jobs.append({
            "clip": clip, "level": PRISTINE_LEVEL, "source": "human_reference",
            "caption": pristine_norm.text, "timestamps": pristine_norm.timestamps,
            "reference_fallback": None,
        })

        for level in LEVELS:
            if level == PRISTINE_LEVEL:
                continue
            matched_caption = human_refs.get((clip, level))
            if matched_caption is not None:
                norm = normalize_caption(matched_caption)
                jobs.append({
                    "clip": clip, "level": level, "source": "human_reference",
                    "caption": norm.text, "timestamps": norm.timestamps,
                    "reference_fallback": None,
                })
            else:
                jobs.append({
                    "clip": clip, "level": level, "source": "human_reference",
                    "caption": pristine_norm.text, "timestamps": pristine_norm.timestamps,
                    "reference_fallback": "pristine_proxy",
                })

    return jobs


def _caption_key(caption: str) -> str:
    """Stable hash of the EXACT (normalized) caption string, used as the
    dedup/checkpoint key. Exact-match only -- two captions collapse to one
    model call iff their normalized text is byte-for-byte identical. Any
    difference (whitespace, a single word) yields a different key and a
    separate extraction."""
    return hashlib.sha256(caption.encode("utf-8")).hexdigest()


def _load_checkpoint(checkpoint_path: Path) -> dict:
    """Load the caption-hash -> pius cache from a previous (possibly
    interrupted) run. Returns {} if no checkpoint exists. The checkpoint is
    keyed by caption hash, NOT by (clip, level, source), so it is shared
    across all jobs with identical caption text and survives changes to the
    job list between runs."""
    if not checkpoint_path.exists():
        return {}
    cache = {}
    with open(checkpoint_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                cache[rec["caption_hash"]] = rec["pius"]
            except (json.JSONDecodeError, KeyError):
                # A torn final line from a crash mid-write: skip it, the
                # caption it represents will simply be re-extracted.
                continue
    return cache


def _append_checkpoint(checkpoint_path: Path, caption_hash: str,
                        caption: str, pius: list) -> None:
    """Append one extracted unique caption's result to the checkpoint
    immediately (one JSON object per line), so an interrupted run loses at
    most the single in-flight batch, never already-completed extractions.
    `caption` is stored (truncated) only as a human-readable aid; the hash
    is the actual key."""
    with open(checkpoint_path, "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "caption_hash": caption_hash,
            "caption_preview": caption[:120],
            "pius": pius,
        }) + "\n")


def run_extraction(jobs: list[dict], system_prompt: str,
                   workers: int = 8,
                   checkpoint_path: "Path | None" = None) -> list[dict]:
    """Extract PIUs for all jobs, calling the DeepSeek API directly with
    thread-pool parallelism. No Modal, no GPU, no cold start.

    DEDUPLICATION: identical normalized captions are extracted once and the
    result copied to every job sharing that caption. Saves API cost and
    time for pristine-proxy fallback records (same caption at every level).
    Jobs that shared a call are marked with "dedup_group_size" > 1.

    PARALLELISM: `workers` concurrent threads each call the API
    independently. DeepSeek's API has no documented per-key concurrency
    limit at this scale; 8-16 workers is a safe default. The thread pool
    is sized to min(workers, n_unique) to avoid spinning up idle threads.

    CHECKPOINTING: each unique caption's result is appended to the
    checkpoint file as soon as it completes. An interrupted run resumes
    from the checkpoint without re-paying for completed extractions.
    """
    import threading

    client = _make_client()

    # --- Deduplicate ---
    unique_captions: dict = {}
    jobs_by_hash: dict = {}
    for idx, job in enumerate(jobs):
        h = _caption_key(job["caption"])
        unique_captions.setdefault(h, job["caption"])
        jobs_by_hash.setdefault(h, []).append(idx)

    n_unique = len(unique_captions)
    n_dupes_saved = len(jobs) - n_unique
    print(f"Deduplication: {len(jobs)} job(s) -> {n_unique} unique caption(s) "
          f"({n_dupes_saved} duplicate extraction(s) avoided).")

    # --- Load checkpoint ---
    cache: dict = {}
    if checkpoint_path is not None:
        cache = _load_checkpoint(checkpoint_path)
        if cache:
            already = sum(1 for h in unique_captions if h in cache)
            print(f"Checkpoint: loaded {len(cache)} cached caption(s) from "
                  f"{checkpoint_path}; {already}/{n_unique} of this run's "
                  f"unique captions already done, {n_unique - already} remaining.")

    pending = [(h, cap) for h, cap in unique_captions.items() if h not in cache]

    # --- Extract pending captions in parallel ---
    if pending:
        n_workers = min(workers, len(pending))
        print(f"Extracting {len(pending)} unique caption(s) via DeepSeek "
              f"V4 Flash API ({n_workers} concurrent workers)...")

        results_lock = threading.Lock()
        ckpt_lock = threading.Lock()
        completed = [0]

        def extract_one(args):
            h, cap = args
            try:
                raw = _call_api(client, cap, system_prompt)
                pius = _parse_piu_json(raw, cap)
            except Exception as e:
                logger.error("Extraction failed for caption %r: %s", cap[:60], e)
                pius = []
            with results_lock:
                cache[h] = pius
                completed[0] += 1
                n_done = completed[0]
                if n_done % 10 == 0 or n_done == len(pending):
                    print(f"  Progress: {n_done}/{len(pending)} unique caption(s) extracted.")
                if len(pius) == 0:
                    print(f"  WARNING: zero PIUs for caption hash {h[:12]}... "
                          f"-- check extraction failure.")
            if checkpoint_path is not None:
                with ckpt_lock:
                    _append_checkpoint(checkpoint_path, h, cap, pius)

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
            list(pool.map(extract_one, pending))
    else:
        print("All unique captions already in checkpoint -- nothing to extract.")

    # --- Map results back onto every job ---
    output = [None] * len(jobs)
    for h, job_indices in jobs_by_hash.items():
        pius = cache.get(h, [])
        group_size = len(job_indices)
        for idx in job_indices:
            job_out = dict(jobs[idx])
            job_out["pius"] = pius
            job_out["n_pius"] = len(pius)
            job_out["dedup_group_size"] = group_size
            output[idx] = job_out

    return output

# ---------------------------------------------------------------------------
# Extraction prompt (identical across all extractor versions)
# ---------------------------------------------------------------------------

EXTRACTION_SYSTEM_PROMPT = """You are a precise information-extraction system. \
You decompose a video caption into Propositional Information Units (PIUs): \
the smallest self-sufficient claims the caption makes about the video.

For EVERY PIU you extract (literal or not), output an object with these \
NINE fields:

1. "proposition": the claim with ALL epistemic hedging removed, as a bare \
declarative (e.g. "a man is present", not "there appears to be a man").

2. "head_noun": the single head noun the proposition is primarily about, \
lemmatised to singular form (e.g. "dog" not "dogs", "man" not "men's"). \
Use null if there is no clear single head noun (e.g. "it is dark").

3. "category": exactly one of:
   - "literal": a directly verifiable claim about visible/audible content \
(entities, attributes, actions, events). E.g. "a man is running", "the \
shirt is red", "a dog barks twice".
   - "figurative_restatement": metaphorical, atmospheric, or stylistic \
language with no independently verifiable visual referent. E.g. "an \
endless stream of musical imagery", "a tapestry of motion".
   - "subjective_evaluation": an evaluative or aesthetic judgement not \
groundable in observable evidence. E.g. "the scene is beautiful", "a cozy \
atmosphere", "quiet dedication to the task".
   - "inferred_affective": an affective or mental-state claim that IS \
weakly groundable in observable cues (facial expression, posture, vigour \
of movement) but is still an inference rather than a direct observation. \
E.g. "he appears to be enjoying himself", "the drumming is passionate", \
"she seems frustrated".

4. "modality": "visual" or "audio". Use "audio" for any claim about sound, \
music, speech, or anything heard rather than seen.

5. "temporal_type": "static" or "sequenced". Use "sequenced" ONLY for \
claims describing motion, transition, or events whose ORDER relative to \
other events in the caption matters (e.g. "the cabin moves right to \
left", "after picking up the box, the person stands"). Use "static" for \
attributes, standing entities, and anything order-invariant (most claims \
are static).

6. "ordinal_rank": for "sequenced" PIUs only, an integer giving this \
event's position (1, 2, 3, ...) relative to OTHER sequenced PIUs in this \
SAME caption, in narrated order. Use null for "static" PIUs.

7. "hedged": true if the original phrasing contained an epistemic marker \
(e.g. "appears to", "seems", "possibly", "might be", "looks like", "could \
be", "perhaps", "likely", "suggests"), else false. "hedge_marker": the \
exact marker text as it appeared in the original caption, or null if \
hedged is false.

8. "sentence_type": exactly one of "summary", "visual_description", \
"dynamic_action" -- classify the SOURCE SENTENCE this PIU came from (all \
PIUs from the same source sentence get the same sentence_type):
   - "summary": a holistic, often abstract statement about the overall \
scene or activity (e.g. "a man is doing a puzzle on the floor").
   - "visual_description": a static descriptive claim about an entity or \
attribute (e.g. "the box is cardboard", "the carpet is beige").
   - "dynamic_action": a claim about a specific action or event (e.g. \
"the man dumps the puzzle pieces onto the carpet").

9. "source_sentence_id": the 0-indexed position of the sentence (counting \
sentences in the caption in order, starting at 0) this PIU was decomposed \
from. PIUs from the same sentence share the same id.

Rules:
- Each PIU should be a single atomic fact. Split compound sentences into \
separate PIUs (e.g. "a man wearing a red shirt picks up a box" -> "a man \
is present", "the man is wearing a red shirt", "the man picks up a box").
- Extract and tag EVERY claim the caption makes, including figurative/ \
subjective/affective ones -- do NOT discard them. Tagging, not discarding, \
is how this pipeline separates verifiable from non-verifiable content \
downstream.
- There is no upper PIU count limit. A 500-word caption may decompose into \
40-60+ PIUs. Do not stop at a round number because the examples below are short.
- Output ONLY a JSON array of objects. No preamble, no markdown code fences, \
no commentary.


Example #1 (short caption, 3 sentences -> 7 PIUs):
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


Example #2 (longer caption, 8 sentences -> 30 PIUs -- note proportional scale):
Input: "The video opens with a captivating view of a computer screen, \
where a graphics editing program, possibly Adobe Photoshop, is actively \
displaying a creative project in progress. The viewer is immediately drawn \
to the striking, large, black stylized text reading Rainy, which is \
artistically positioned diagonally across a beautifully blurred background \
photograph of a windowpane. The windowpane is adorned with glistening \
raindrops that cascade down the glass, creating a soft, diffused effect \
that obscures the urban scenery beyond. Hints of muted colors, particularly \
greens and purples, peek through the droplets. The overall lighting in the \
background image is soft and overcast. The user of the program rotates the \
Rainy text slightly to the left then an Enter keyboard icon appears, \
suggesting that the user presses that key and locks the Rainy text into \
place. Afterwards a red arrow appears that points toward a tool icon that \
looks like a diagonal line from bottom left to top right on the left side \
of the interface; the red arrow vanishes after a few seconds. As the video \
progresses, the focus shifts to a closer examination of the program's \
interface, specifically zooming in on the menu options."

Output:
[
  {"proposition": "a computer screen is visible", "head_noun": "screen", "category": "literal", "modality": "visual", "temporal_type": "static", "ordinal_rank": null, "hedged": false, "hedge_marker": null, "sentence_type": "summary", "source_sentence_id": 0},
  {"proposition": "a graphics editing program is open on the screen", "head_noun": "program", "category": "literal", "modality": "visual", "temporal_type": "static", "ordinal_rank": null, "hedged": false, "hedge_marker": null, "sentence_type": "summary", "source_sentence_id": 0},
  {"proposition": "the graphics editing program is Adobe Photoshop", "head_noun": "program", "category": "literal", "modality": "visual", "temporal_type": "static", "ordinal_rank": null, "hedged": true, "hedge_marker": "possibly", "sentence_type": "summary", "source_sentence_id": 0},
  {"proposition": "a creative project is being worked on", "head_noun": "project", "category": "literal", "modality": "visual", "temporal_type": "static", "ordinal_rank": null, "hedged": false, "hedge_marker": null, "sentence_type": "summary", "source_sentence_id": 0},
  {"proposition": "stylized text is present on screen", "head_noun": "text", "category": "literal", "modality": "visual", "temporal_type": "static", "ordinal_rank": null, "hedged": false, "hedge_marker": null, "sentence_type": "visual_description", "source_sentence_id": 1},
  {"proposition": "the text reads Rainy", "head_noun": "text", "category": "literal", "modality": "visual", "temporal_type": "static", "ordinal_rank": null, "hedged": false, "hedge_marker": null, "sentence_type": "visual_description", "source_sentence_id": 1},
  {"proposition": "the text is large", "head_noun": "text", "category": "literal", "modality": "visual", "temporal_type": "static", "ordinal_rank": null, "hedged": false, "hedge_marker": null, "sentence_type": "visual_description", "source_sentence_id": 1},
  {"proposition": "the text is black", "head_noun": "text", "category": "literal", "modality": "visual", "temporal_type": "static", "ordinal_rank": null, "hedged": false, "hedge_marker": null, "sentence_type": "visual_description", "source_sentence_id": 1},
  {"proposition": "the text is positioned diagonally", "head_noun": "text", "category": "literal", "modality": "visual", "temporal_type": "static", "ordinal_rank": null, "hedged": false, "hedge_marker": null, "sentence_type": "visual_description", "source_sentence_id": 1},
  {"proposition": "the background is a photograph of a windowpane", "head_noun": "photograph", "category": "literal", "modality": "visual", "temporal_type": "static", "ordinal_rank": null, "hedged": false, "hedge_marker": null, "sentence_type": "visual_description", "source_sentence_id": 1},
  {"proposition": "the background photograph is blurred", "head_noun": "photograph", "category": "literal", "modality": "visual", "temporal_type": "static", "ordinal_rank": null, "hedged": false, "hedge_marker": null, "sentence_type": "visual_description", "source_sentence_id": 1},
  {"proposition": "the windowpane has raindrops on it", "head_noun": "windowpane", "category": "literal", "modality": "visual", "temporal_type": "static", "ordinal_rank": null, "hedged": false, "hedge_marker": null, "sentence_type": "visual_description", "source_sentence_id": 2},
  {"proposition": "the raindrops cascade down the glass", "head_noun": "raindrop", "category": "literal", "modality": "visual", "temporal_type": "static", "ordinal_rank": null, "hedged": false, "hedge_marker": null, "sentence_type": "visual_description", "source_sentence_id": 2},
  {"proposition": "urban scenery is visible beyond the windowpane", "head_noun": "scenery", "category": "literal", "modality": "visual", "temporal_type": "static", "ordinal_rank": null, "hedged": false, "hedge_marker": null, "sentence_type": "visual_description", "source_sentence_id": 2},
  {"proposition": "the urban scenery is obscured by the raindrops", "head_noun": "scenery", "category": "literal", "modality": "visual", "temporal_type": "static", "ordinal_rank": null, "hedged": false, "hedge_marker": null, "sentence_type": "visual_description", "source_sentence_id": 2},
  {"proposition": "green and purple colors are visible through the droplets", "head_noun": "color", "category": "literal", "modality": "visual", "temporal_type": "static", "ordinal_rank": null, "hedged": false, "hedge_marker": null, "sentence_type": "visual_description", "source_sentence_id": 3},
  {"proposition": "the colors are muted", "head_noun": "color", "category": "literal", "modality": "visual", "temporal_type": "static", "ordinal_rank": null, "hedged": false, "hedge_marker": null, "sentence_type": "visual_description", "source_sentence_id": 3},
  {"proposition": "the lighting in the background image is soft", "head_noun": "lighting", "category": "literal", "modality": "visual", "temporal_type": "static", "ordinal_rank": null, "hedged": false, "hedge_marker": null, "sentence_type": "visual_description", "source_sentence_id": 4},
  {"proposition": "the lighting in the background image is overcast", "head_noun": "lighting", "category": "literal", "modality": "visual", "temporal_type": "static", "ordinal_rank": null, "hedged": false, "hedge_marker": null, "sentence_type": "visual_description", "source_sentence_id": 4},
  {"proposition": "the user rotates the Rainy text to the left", "head_noun": "text", "category": "literal", "modality": "visual", "temporal_type": "sequenced", "ordinal_rank": 1, "hedged": false, "hedge_marker": null, "sentence_type": "dynamic_action", "source_sentence_id": 5},
  {"proposition": "an Enter keyboard icon appears on screen", "head_noun": "icon", "category": "literal", "modality": "visual", "temporal_type": "sequenced", "ordinal_rank": 2, "hedged": false, "hedge_marker": null, "sentence_type": "dynamic_action", "source_sentence_id": 5},
  {"proposition": "the user presses the Enter key", "head_noun": "user", "category": "literal", "modality": "visual", "temporal_type": "sequenced", "ordinal_rank": 3, "hedged": true, "hedge_marker": "suggesting", "sentence_type": "dynamic_action", "source_sentence_id": 5},
  {"proposition": "the Rainy text is locked into place", "head_noun": "text", "category": "literal", "modality": "visual", "temporal_type": "sequenced", "ordinal_rank": 4, "hedged": false, "hedge_marker": null, "sentence_type": "dynamic_action", "source_sentence_id": 5},
  {"proposition": "a red arrow appears on screen", "head_noun": "arrow", "category": "literal", "modality": "visual", "temporal_type": "sequenced", "ordinal_rank": 5, "hedged": false, "hedge_marker": null, "sentence_type": "dynamic_action", "source_sentence_id": 6},
  {"proposition": "the red arrow points toward a tool icon", "head_noun": "arrow", "category": "literal", "modality": "visual", "temporal_type": "static", "ordinal_rank": null, "hedged": false, "hedge_marker": null, "sentence_type": "visual_description", "source_sentence_id": 6},
  {"proposition": "the tool icon resembles a diagonal line from bottom-left to top-right", "head_noun": "icon", "category": "literal", "modality": "visual", "temporal_type": "static", "ordinal_rank": null, "hedged": false, "hedge_marker": null, "sentence_type": "visual_description", "source_sentence_id": 6},
  {"proposition": "the tool icon is on the left side of the interface", "head_noun": "icon", "category": "literal", "modality": "visual", "temporal_type": "static", "ordinal_rank": null, "hedged": false, "hedge_marker": null, "sentence_type": "visual_description", "source_sentence_id": 6},
  {"proposition": "the red arrow disappears", "head_noun": "arrow", "category": "literal", "modality": "visual", "temporal_type": "sequenced", "ordinal_rank": 6, "hedged": false, "hedge_marker": null, "sentence_type": "dynamic_action", "source_sentence_id": 6},
  {"proposition": "the camera zooms in on the interface", "head_noun": "camera", "category": "literal", "modality": "visual", "temporal_type": "sequenced", "ordinal_rank": 7, "hedged": false, "hedge_marker": null, "sentence_type": "dynamic_action", "source_sentence_id": 7},
  {"proposition": "the program's menu options are visible", "head_noun": "option", "category": "literal", "modality": "visual", "temporal_type": "static", "ordinal_rank": null, "hedged": false, "hedge_marker": null, "sentence_type": "visual_description", "source_sentence_id": 7}
]
"""



# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Extract PIUs for VidEpiCal captions.")
    p.add_argument("--inference-jsonl", type=Path, default=None,
                   help="Path to inference_results.jsonl (nested per-clip format, "
                        "levels L0-L3). Required unless --human-only is set, in "
                        "which case it's optional: if omitted, the clip list is "
                        "derived directly from --human-reference-path instead, "
                        "for the fixed L0-L3 scale.")
    p.add_argument("--output", required=True, type=Path,
                   help="Output path for the PIU-extracted JSONL.")
    p.add_argument("--human-reference-path", type=str, default=None,
                   help="Override HUMAN_REFERENCE_PATH constant. "
                        "Accepts a .parquet or .csv file (format inferred "
                        "from the extension). If omitted, uses the constant "
                        "set in this script.")
    p.add_argument("--no-human-reference", action="store_true",
                   help="Skip human reference extraction entirely (factual "
                        "accuracy toggle: 'none' mode). Use this if you want "
                        "to defer factual accuracy scoring until references "
                        "exist for more than just L0.")
    p.add_argument("--human-only", action="store_true",
                   help="Skip all VLM caption jobs and only extract PIUs for "
                        "human reference captions (source: \"human_reference\" "
                        "at every level). Mutually exclusive with "
                        "--no-human-reference. If --inference-jsonl is also "
                        "omitted, jobs are built for all four levels in "
                        "LEVELS (L0-L3) straight from --human-reference-path.")
    p.add_argument("--workers", type=int, default=8,
                   help="Number of concurrent API calls in parallel (default 8). "
                        "Each worker is a thread calling the DeepSeek API "
                        "independently. Raise to 16-32 for faster throughput; "
                        "lower if you hit 429 rate-limit errors.")
    p.add_argument("--checkpoint", type=Path, default=None,
                   help="Path to a checkpoint JSONL caching extracted PIUs "
                        "by caption hash, so an interrupted run can resume "
                        "without re-extracting completed captions (and "
                        "without re-paying for completed API calls). "
                        "Defaults to <output>.checkpoint.jsonl next to "
                        "--output. Delete it to force a clean re-extraction. "
                        "Pass --no-checkpoint to disable entirely.")
    p.add_argument("--no-checkpoint", action="store_true",
                   help="Disable checkpointing (no resume capability). Dedup "
                        "still applies within the single run.")
    p.add_argument("--log-level", type=str, default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                   help="Logging verbosity (DEBUG shows raw API request/response payloads).")
    args = p.parse_args()

    if args.human_only and args.no_human_reference:
        p.error("--human-only and --no-human-reference are mutually exclusive.")
    if not args.human_only and args.inference_jsonl is None:
        p.error("--inference-jsonl is required unless --human-only is set.")

    logging.basicConfig(level=args.log_level,
                         format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    use_human_reference = not args.no_human_reference
    human_refs = {}
    if use_human_reference:
        parquet_path = args.human_reference_path or HUMAN_REFERENCE_PATH
        human_refs = load_human_references(parquet_path)
        print(f"Loaded {len(human_refs)} human reference caption(s).")

    if args.human_only and args.inference_jsonl is None:
        print(f"--human-only set with no --inference-jsonl: building jobs "
              f"directly from human references for the fixed levels {LEVELS}.")
        jobs = build_human_only_jobs(human_refs)
    else:
        records = load_inference_results(args.inference_jsonl)
        print(f"Loaded {len(records)} clip records from {args.inference_jsonl}")

        if args.human_only:
            print("--human-only set: skipping all VLM caption jobs.")

        jobs = build_extraction_jobs(records, human_refs, use_human_reference,
                                      include_vlm_captions=not args.human_only)

    n_fallback = sum(1 for j in jobs if j.get("reference_fallback") == "pristine_proxy")
    print(f"Built {len(jobs)} extraction job(s).")
    if use_human_reference and n_fallback:
        print(f"  ({n_fallback} of these are H(c,q) jobs falling back to "
              f"the {PRISTINE_LEVEL} proxy reference -- no true H(c,q) "
              f"annotation exists yet for those (clip, level) pairs.)")

    if args.no_checkpoint:
        checkpoint_path = None
        print("Checkpointing disabled (--no-checkpoint); dedup still active "
              "within this run.")
    else:
        checkpoint_path = args.checkpoint or args.output.with_suffix(
            args.output.suffix + ".checkpoint.jsonl")
        print(f"Checkpoint file: {checkpoint_path} "
              f"({'resuming from existing' if checkpoint_path.exists() else 'will be created'}).")

    # # Import the system prompt from the DeepSeek extractor module
    # # so the prompt lives in one place. Update it there, not here.
    # try:
    # EXTRACTION_SYSTEM_PROMPT is defined inline in this module.
    # except ImportError:
    #     sys.exit(
    #         "ERROR: could not import EXTRACTION_SYSTEM_PROMPT from "
    
    #         "directory as this script."
    #     )

    results = run_extraction(jobs,
                             system_prompt=EXTRACTION_SYSTEM_PROMPT,
                             workers=args.workers,
                             checkpoint_path=checkpoint_path)

    with open(args.output, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    total_pius = sum(r["n_pius"] for r in results)
    zero_piu_count = sum(1 for r in results if r["n_pius"] == 0)
    print(f"\nDone. {len(results)} record(s), {total_pius} total PIUs extracted.")
    if zero_piu_count:
        print(f"WARNING: {zero_piu_count} record(s) had zero PIUs extracted "
              f"-- review these before scoring (extraction failure vs. "
              f"genuinely empty caption).")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()