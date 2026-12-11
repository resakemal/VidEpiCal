import os
import re
import json
import hashlib
import argparse
import threading
import concurrent.futures
from pathlib import Path
from collections import defaultdict

# Gemini Imports
from google import genai
from google.genai import types

# Modal import (for calling the remote Qwen3-VL-8B captioner)
import modal

# --- CONFIGURATION ---
# VIDEO_DIR = "./probe_2/degraded"  # Folder containing your videos
VIDEO_DIR = "./data/degraded_videos"
# OUTPUT_JSONL = f"{VIDEO_DIR}/inference_results_itrv_ordinal.jsonl"
# OUTPUT_JSONL = f"{VIDEO_DIR}/inference_results_itrv_ordinal_gemini.jsonl"
# OUTPUT_JSONL = f"{VIDEO_DIR}/inference_results_itrv_ordinal_qwen.jsonl"
# OUTPUT_JSONL = f"{VIDEO_DIR}/inference_results_intrvn.jsonl"
OUTPUT_JSONL = f"{VIDEO_DIR}/inference_results_intrvn_qwen.jsonl"
PROMPT = "Describe the video in great detail."

GEMINI_VERTEX_AI = True
# GEMINI_MODEL = "gemini-3.5-flash"
GEMINI_MODEL = "gemini-3.1-flash-lite"
GEMINI_MODEL_UNDERSCORE = GEMINI_MODEL.replace("-", "_")
# --- Vertex AI config for Gemini ---
# Replace with your actual GCP project ID. Vertex AI auth uses Application
# Default Credentials (ADC) rather than an API key -- run
# `gcloud auth application-default login` once before running this script,
# or set GOOGLE_APPLICATION_CREDENTIALS to a service account key path.
GCP_PROJECT_ID = "s2879727-mlpractical"
# GCP_LOCATION = "us-central1"
GCP_LOCATION = "global" # Required for Gemini 3.5 Flash

# --- Modal config for Qwen ---
# MODAL_APP_NAME = "vidEpiCal-qwen3-vl-32b"
MODAL_APP_NAME = "vidEpiCal-qwen3-vl-8b"
MODAL_CLASS_NAME = "Qwen3VLCaptioner"


# ============================================================================
# INTERVENTIONS (new this session)
# ============================================================================
# Cross-model prompting ladder + VCAP: run for both Gemini and Qwen.
# vcd_design_b: Qwen only (needs logit/hidden-state access -- see
# modal_qwen_app.py's caption_vcd).
#
# Results are stored under a FLATTENED compound key
# f"{model_underscore}__{intervention}" inside each existing
# results[display_name][deg_key] dict, e.g. "qwen3_vl_8b__baseline",
# "gemini_3_1_flash_lite__prompt_vmaf_number", "qwen3_vl_8b__vcd_design_b".
# This was chosen (per the earlier planning discussion) specifically so the
# existing "already processed, skip" resume-check pattern keeps working
# with one small generalization (checking each intervention's own key)
# rather than needing a new nesting level.
PROMPTING_INTERVENTIONS = [
    # "baseline",
    "prompt_agnostic_notice",
    "prompt_ordinal_label",
    # "prompt_vmaf_number",
    "prompt_vcap",
]
QWEN_ONLY_INTERVENTIONS = ["vcd_design_b"]

# Degradation-level metadata for the prompting ladder + VCD's negative-branch
# lookup. Both the main-study L0-L3 ladder and the P0-P9 pilot ladder are
# covered, matching the two folder-naming patterns already handled by the
# discovery loop below (level_folder_pattern / pilot_folder_pattern).
#
# L0-L3 VMAF targets are the project's stated main-study design (~90/60/40/20).
# P0-P9 has no single confirmed per-level VMAF here (it's a 10-point pilot
# continuum whose exact measured VMAF lives in your pilot manifest) -- supply
# --vmaf-manifest pointing at that manifest (a JSON {deg_key: vmaf} file, or
# {clip: {deg_key: vmaf}} for per-clip values) to override/extend these
# defaults; without it, prompt_vmaf_number falls back to generic phrasing
# for any deg_key not in this dict.
DEFAULT_VMAF_BY_LEVEL = {
    "L0": 90.0, "L1": 60.0, "L2": 40.0, "L3": 20.0,
}

# Ordinal text labels for prompt_ordinal_label. P-series bucketing is a
# reasonable default (finer pilot ladder collapsed to the same 5-label
# scale as the main study) -- adjust freely, it's just prompt text.
ORDINAL_LABEL_BY_LEVEL = {
    # "L0": "pristine", "L1": "good", "L2": "fair", "L3": "poor",
    # "L0": "pristine", "L1": "fairly degraded", "L2": "moderately degraded", "L3": "severely degraded",
    "L0": "pristine quality",
    "L1": "standard streaming quality",
    "L2": "low bandwidth/compressed video",
    "L3": "severely degraded — low resolution and heavy compression",

    "P0": "pristine", "P1": "pristine",
    "P2": "good", "P3": "good",
    "P4": "fair", "P5": "fair",
    "P6": "poor", "P7": "poor",
    "P8": "severely degraded", "P9": "severely degraded",
}

# Max trailing digit per level prefix, used by get_negative_deg_key to know
# when a level is already the worst (no negative branch available).
LEVEL_MAX_DIGIT = {"L": 3, "P": 9}


def load_vmaf_manifest(path: str | None) -> dict:
    """Optional {deg_key: vmaf} (or {clip: {deg_key: vmaf}}) lookup for
    prompt_vmaf_number, merged OVER DEFAULT_VMAF_BY_LEVEL (manifest values
    take priority for any key present in both). Returns DEFAULT_VMAF_BY_LEVEL
    unchanged (with a note, not a crash) if path is None or missing."""
    merged = dict(DEFAULT_VMAF_BY_LEVEL)
    if not path:
        print("No --vmaf-manifest given; prompt_vmaf_number uses the "
              "built-in L0-L3 defaults and generic phrasing for P-series levels.")
        return merged
    p = Path(path)
    if not p.exists():
        print(f"WARNING: --vmaf-manifest path {p} not found; falling back "
              f"to built-in defaults / generic phrasing.")
        return merged
    with open(p) as f:
        manifest = json.load(f)
    merged.update(manifest)
    print(f"Loaded VMAF manifest from {p} ({len(manifest)} top-level key(s), merged over defaults).")
    return merged


def get_vmaf_for(deg_key: str, vmaf_lookup: dict, clip_name: str | None = None) -> float | None:
    """Looks up a VMAF score for deg_key, trying the flat {deg_key: vmaf}
    shape first, then a per-clip {clip: {deg_key: vmaf}} shape if clip_name
    is given. Returns None (triggers generic fallback phrasing) if neither
    yields a numeric value."""
    v = vmaf_lookup.get(deg_key)
    if isinstance(v, (int, float)):
        return v
    if clip_name:
        per_clip = vmaf_lookup.get(clip_name)
        if isinstance(per_clip, dict):
            v = per_clip.get(deg_key)
            if isinstance(v, (int, float)):
                return v
    return None


def build_prompt(intervention: str, deg_key: str, vmaf_lookup: dict,
                 clip_name: str | None = None) -> str:
    """Maps (intervention, deg_key) -> the prompt string sent to the model.
    All prompting-ladder rungs share PROMPT as their tail, so the ONLY
    manipulated variable across rungs is the preceding quality-metadata
    notice -- agnostic -> linguistic -> numeric is a specificity LADDER,
    not four unrelated prompt rewrites.

    "baseline" and "vcd_design_b" both return PROMPT unchanged:
    vcd_design_b's intervention lives entirely in decoding (caption_vcd),
    not in the prompt. "prompt_vcap" also returns PROMPT here -- its
    two-stage logic lives in get_*_caption_vcap below, since it needs two
    model calls, not a single prompt string.
    """
    if intervention in ("baseline", "vcd_design_b", "prompt_vcap"):
        return PROMPT

    if intervention == "prompt_agnostic_notice":
        return (
            PROMPT + " Note: this video may have reduced quality due to compression "
            "artifacts, low resolution, blur, or noise. If any detail is "
            "not clearly visible, say so rather than guessing. "
        )

    if intervention == "prompt_ordinal_label":
        label = ORDINAL_LABEL_BY_LEVEL.get(deg_key, "unknown")
        return (
            PROMPT + f" Note: this video's visual quality is {label}. If any detail "
            f"is not clearly visible at this quality, say so rather than "
            f"guessing. "
        )

    if intervention == "prompt_vmaf_number":
        vmaf = get_vmaf_for(deg_key, vmaf_lookup, clip_name)
        if vmaf is None:
            notice = (" Note: this video has been quality-degraded (exact "
                      "VMAF score unavailable for this clip).")
        else:
            notice = (
                f" Note: this video has a VMAF quality score of {vmaf:.0f} "
                f"out of 100 (100 = pristine, 0 = worst possible quality)."
            )
        return (
            PROMPT + notice + " If any detail is not clearly visible at this "
            "quality, say so rather than guessing. "
        )

    raise ValueError(f"Unknown intervention: {intervention!r}")


VCAP_STAGE1_PROMPT = (
    "Before describing this video, first assess your own confidence in "
    "clearly perceiving its visual content. In one or two sentences, state "
    "how visually clear or ambiguous this video is to you, and which "
    "aspects (if any) you are uncertain about."
)


def build_vcap_stage2_prompt(stage1_response: str) -> str:
    """VCAP (Xuan et al., "Seeing is Believing, but How Much?", EMNLP 2025):
    stage 2 conditions the description on the model's own stage-1
    self-assessed visual confidence -- contrast with the prompt_* ladder
    above, which tells the model the quality; VCAP asks the model to
    assess it itself."""
    return (
        f"Your self-assessed visual confidence: \"{stage1_response.strip()}\"\n\n"
        f"Now, describe the video in great detail, calibrating the "
        f"specificity and confidence of your description to match the "
        f"self-assessment above: hedge or omit details you noted as "
        f"uncertain, and describe confidently only what you noted as clear."
    )


# --- VCAP stage-1 caching / stage-2-only reruns --------------------------
# Stage 1 (the model's self-assessment) is the expensive, scientifically
# load-bearing half of VCAP: it is a separate inference call per (clip,
# level, model), and because sampling is non-deterministic, RE-RUNNING it
# changes the self-assessment text itself. That matters for more than API
# cost -- if you edit the stage-2 prompt and re-run both stages, stage 1's
# output moves at the same time, so any change in the final description
# can't be cleanly attributed to the stage-2 edit. Holding stage 1 fixed
# while varying stage 2 is what makes a stage-2 prompt comparison a
# controlled comparison rather than a confounded one.
#
# So stage 1 is cached in the results file (it always was -- see the
# vcap_stage1_confidence key) and can now be REUSED, with three triggers:
#   1. --vcap-redo-stage2 : deliberate stage-2-only re-run of everything
#   2. automatic repair   : stage 1 succeeded but stage 2 errored, so only
#                           stage 2 needs retrying
#   3. template drift     : the stored record was produced by a different
#                           stage-2 prompt template than the current code
#                           (detected via the fingerprint below)

def vcap_stage2_template_fingerprint() -> str:
    """Short hash identifying the CURRENT stage-2 prompt template.

    Fingerprints the template with an EMPTY stage-1 response substituted
    in, so the hash tracks edits to the template's own wording and is
    invariant to the (per-clip, non-deterministic) stage-1 text that gets
    interpolated into it. Stored alongside each VCAP result so a later run
    can tell whether a cached stage-2 description is stale with respect to
    the prompt currently in the code."""
    template = build_vcap_stage2_prompt("")
    return hashlib.sha256(template.encode("utf-8")).hexdigest()[:12]


def extract_vcap_stage1(value) -> str | None:
    """Pull a REUSABLE stage-1 self-assessment out of a stored result, or
    None if there isn't one.

    Returns None (rather than raising or returning a partial value) for
    every shape that can't safely be reused: a plain-string result from an
    older run that predates the two-stage dict, a dict whose stage-1 key
    is missing, and -- importantly -- a stage-1 value that is itself a
    stored "ERROR: ..." string, since reusing a failed self-assessment as
    though it were a real one would silently poison stage 2."""
    if not isinstance(value, dict):
        return None
    stage1 = value.get("vcap_stage1_confidence")
    if not isinstance(stage1, str) or not stage1.strip():
        return None
    if "ERROR" in stage1:
        return None
    return stage1


def vcap_stage2_is_stale(value) -> bool:
    """True if a stored VCAP result's stage-2 half was produced by a
    different stage-2 template than the code currently builds.

    Records written before fingerprinting existed have no fingerprint
    field; those are reported as NOT stale, so merely upgrading this
    script doesn't invalidate an existing run. Only a fingerprint that is
    present AND different counts as drift."""
    if not isinstance(value, dict):
        return False
    stored = value.get("vcap_stage2_template_fingerprint")
    if not stored:
        return False
    return stored != vcap_stage2_template_fingerprint()


def get_negative_deg_key(deg_key: str) -> str | None:
    """Design B: the VCD negative branch is the SAME clip at the NEXT
    MORE-DEGRADED pipeline level (rather than vanilla Gaussian-noise VCD).
    Returns None if deg_key is already the worst level for its prefix (L3
    or P9) -- caller should skip vcd_design_b for that (clip, level) pair,
    since nothing more degraded exists to contrast against."""
    if not deg_key or len(deg_key) < 2:
        return None
    prefix, digits = deg_key[0], deg_key[1:]
    try:
        n = int(digits)
    except ValueError:
        return None
    max_n = LEVEL_MAX_DIGIT.get(prefix)
    if max_n is None or n + 1 > max_n:
        return None
    return f"{prefix}{n + 1}"


def setup_qwen_modal_client():
    """
    Looks up the deployed Modal class for remote Qwen3-VL-8B inference.

    Requires the Modal app to already be deployed:
        modal deploy modal_qwen_app.py
    """
    print("Connecting to Modal-hosted Qwen3-VL-8B-Instruct...")
    QwenCls = modal.Cls.from_name(MODAL_APP_NAME, MODAL_CLASS_NAME)
    return QwenCls()


def get_qwen_caption(qwen_captioner, video_path, prompt):
    """
    Generates a caption using Qwen3-VL-8B-Instruct, running unquantized
    (bf16) on Modal. Reads the video locally and ships the raw bytes to the
    remote container, since the Modal container cannot see this machine's
    filesystem.
    """
    with open(video_path, "rb") as f:
        video_bytes = f.read()

    response = qwen_captioner.caption.remote(
        video_bytes,
        prompt,
        fps=1,
        max_new_tokens=2048
    )
    return response


def get_qwen_caption_vcap(qwen_captioner, video_path, cached_stage1: str | None = None):
    """VCAP two-stage prompting for Qwen: two separate remote caption()
    calls (no VCD, no negative branch -- independent interventions, not
    combined in this run).

    If cached_stage1 is provided, the stage-1 self-assessment call is
    SKIPPED and that text is reused verbatim, so only stage 2 re-runs.
    This keeps the self-assessment fixed across stage-2 prompt variants
    (see the VCAP caching notes above) and halves the Modal inference for
    a stage-2-only re-run."""
    with open(video_path, "rb") as f:
        video_bytes = f.read()
    reused = cached_stage1 is not None
    if reused:
        stage1 = cached_stage1
    else:
        stage1 = qwen_captioner.caption.remote(
            video_bytes,
            VCAP_STAGE1_PROMPT,
            fps=1,
            max_new_tokens=128
        )
    stage2_prompt = build_vcap_stage2_prompt(stage1)
    stage2 = qwen_captioner.caption.remote(
        video_bytes,
        stage2_prompt,
        fps=1,
        max_new_tokens=2048
    )
    return {
        "vcap_stage1_confidence": stage1,
        "vcap_stage2_description": stage2,
        "vcap_stage1_reused": reused,
        "vcap_stage2_template_fingerprint": vcap_stage2_template_fingerprint(),
    }


def get_qwen_caption_vcd(qwen_captioner, video_path, negative_video_path, prompt,
                         alpha: float = 1.0, apc_beta: float = 0.1):
    """VCD Design B: ships both the positive (this level's video) and
    negative (next-more-degraded level's video) branches to the Modal
    container in one call, so the contrastive decoding loop runs entirely
    inside caption_vcd (both forward passes need to share the same
    generation loop -- this can't be split into two .remote() calls)."""
    with open(video_path, "rb") as f:
        video_bytes = f.read()
    with open(negative_video_path, "rb") as f:
        negative_video_bytes = f.read()
    response = qwen_captioner.caption_vcd.remote(
        video_bytes, negative_video_bytes, prompt,
        max_new_tokens=2048, alpha=alpha, apc_beta=apc_beta,
    )
    return response


def get_gemini_caption(client, video_path, prompt):
    """
    Sends the video to Gemini as inline bytes and generates a caption.

    Vertex AI clients don't support the Gemini Developer File API
    (client.files.upload/get/delete) -- that's Developer-API-only. Vertex AI
    takes video bytes directly inline on the request instead.
    """
    print(f"Sending {os.path.basename(video_path)} to Gemini (inline)...")
    with open(video_path, "rb") as f:
        video_bytes = f.read()

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=[
            types.Part.from_bytes(data=video_bytes, mime_type="video/mp4"),
            prompt,
        ],
    )
    return response.text


def get_gemini_caption_vcap(client, video_path, cached_stage1: str | None = None):
    """VCAP two-stage prompting for Gemini. Reads the video bytes ONCE and
    reuses the same inline Part for both stage calls (Vertex AI inline
    bytes, not the Developer-API Files API -- see get_gemini_caption).

    If cached_stage1 is provided, the stage-1 self-assessment call is
    SKIPPED and that text is reused verbatim, so only stage 2 re-runs --
    halving the API calls for a stage-2-only re-run and holding the
    self-assessment fixed across stage-2 prompt variants (see the VCAP
    caching notes above)."""
    reused = cached_stage1 is not None
    mode = "VCAP stage-2 only, stage-1 reused" if reused else "VCAP, inline"
    print(f"Sending {os.path.basename(video_path)} to Gemini ({mode})...")
    with open(video_path, "rb") as f:
        video_bytes = f.read()
    part = types.Part.from_bytes(data=video_bytes, mime_type="video/mp4")

    if reused:
        stage1 = cached_stage1
    else:
        stage1 = client.models.generate_content(
            model=GEMINI_MODEL, contents=[part, VCAP_STAGE1_PROMPT],
        ).text
    stage2_prompt = build_vcap_stage2_prompt(stage1)
    stage2 = client.models.generate_content(
        model=GEMINI_MODEL, contents=[part, stage2_prompt],
    ).text
    return {
        "vcap_stage1_confidence": stage1,
        "vcap_stage2_description": stage2,
        "vcap_stage1_reused": reused,
        "vcap_stage2_template_fingerprint": vcap_stage2_template_fingerprint(),
    }


def load_existing_results(filepath):
    """Reads a JSONL file and structures it into a dictionary by video name."""
    results = {}
    if os.path.exists(filepath):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        data = json.loads(line)
                        # Expecting format: {"video_id": "video1", "degradations": {...}}
                        video_id = data.get("video_id")
                        if video_id:
                            results[video_id] = data.get("degradations", {})
            print(f"🔄 Found existing JSONL. Loaded {len(results)} structured video objects.")
        except Exception as e:
            print(f"⚠️ Warning: Error reading {filepath} ({e}). Starting fresh.")
    return results


def save_all_results(filepath, results_dict):
    """Overwrites the JSONL file to match the currently compiled in-memory dict state."""
    with open(filepath, "w", encoding="utf-8") as f:
        for video_id, degradations in results_dict.items():
            row = {
                "video_id": video_id,
                "degradations": degradations,
            }
            f.write(json.dumps(row) + "\n")


def _is_done(existing_record: dict, key: str) -> bool:
    """True if `key` is present in existing_record and doesn't look like a
    stored error. Works for both plain-string results (baseline/prompt_*)
    and dict results (prompt_vcap's {"vcap_stage1_confidence": ...,
    "vcap_stage2_description": ...}) -- str(dict) doesn't contain "ERROR"
    in the normal case, so this generalizes the original single-string
    check without needing a type-specific branch."""
    val = existing_record.get(key)
    return val is not None and "ERROR" not in str(val)


# Sentinel returned by classify_pending for the VCAP stage-2-only case.
PENDING_NONE = "done"
PENDING_FULL = "full"
PENDING_VCAP_STAGE2_ONLY = "vcap_stage2_only"


def classify_pending(existing_record: dict, key: str, intervention: str,
                     vcap_redo_stage2: bool = False) -> str:
    """Decide what work (if any) a given (record, intervention) still needs.

    Returns PENDING_NONE / PENDING_FULL / PENDING_VCAP_STAGE2_ONLY.

    For every intervention except prompt_vcap this is just the old binary
    _is_done check, so nothing about the existing arms' resume behaviour
    changes. prompt_vcap gets a third state, because its stored result has
    two independently-reusable halves: whenever a valid cached stage-1
    exists, stage 2 can be redone alone.

    Stage-2-only is chosen when a reusable stage 1 exists AND any of:
      - vcap_redo_stage2 was requested explicitly, OR
      - stage 2 is missing/errored while stage 1 succeeded (partial
        failure -- previously this forced BOTH stages to re-run, throwing
        away a perfectly good self-assessment), OR
      - the stored stage-2 fingerprint shows it came from a different
        stage-2 template than the code now builds (template drift).

    Note the deliberate asymmetry: a failed STAGE 1 always forces
    PENDING_FULL, because there is nothing valid to condition stage 2 on."""
    val = existing_record.get(key)

    if intervention != "prompt_vcap":
        return PENDING_NONE if _is_done(existing_record, key) else PENDING_FULL

    cached_stage1 = extract_vcap_stage1(val)
    if cached_stage1 is None:
        # No usable self-assessment (absent, errored, or a legacy plain
        # string) -> both stages must run.
        return PENDING_FULL

    stage2 = val.get("vcap_stage2_description") if isinstance(val, dict) else None
    stage2_ok = isinstance(stage2, str) and stage2.strip() and "ERROR" not in stage2

    if vcap_redo_stage2 or not stage2_ok or vcap_stage2_is_stale(val):
        return PENDING_VCAP_STAGE2_ONLY
    return PENDING_NONE


def main():
    parser = argparse.ArgumentParser(description="Run VLM evaluation on degraded videos.")
    parser.add_argument("--model", choices=["all", "gemini", "qwen"], default="all", help="Specify VLM filter")
    parser.add_argument("--vmaf-manifest", type=str, default=None,
                        help="Optional JSON {deg_key: vmaf} or {clip: {deg_key: "
                             "vmaf}} manifest for prompt_vmaf_number, merged "
                             "over the built-in L0-L3 defaults.")
    parser.add_argument("--interventions", type=str, default="all",
                        help="Comma-separated subset of "
                             f"{PROMPTING_INTERVENTIONS + QWEN_ONLY_INTERVENTIONS}, "
                             "or 'all' (default) for every applicable "
                             "intervention per model.")
    parser.add_argument("--vcd-alpha", type=float, default=1.0,
                        help="VCD contrast strength (default 1.0, Leng et al. CVPR 2024).")
    parser.add_argument("--vcd-apc-beta", type=float, default=0.1,
                        help="VCD adaptive plausibility constraint beta "
                             "(default 0.1, Leng et al. CVPR 2024).")
    parser.add_argument("--vcap-redo-stage2", action="store_true",
                        help="Re-run ONLY VCAP stage 2, reusing each stored "
                             "stage-1 self-assessment verbatim. Use after "
                             "editing build_vcap_stage2_prompt so the "
                             "self-assessment is held fixed across stage-2 "
                             "variants (re-running stage 1 would move it, "
                             "confounding the comparison) and to halve the "
                             "inference cost. Records whose stage 1 is "
                             "missing or errored still run both stages. "
                             "Note that stage-2-only reruns also happen "
                             "AUTOMATICALLY without this flag when stage 2 "
                             "errored but stage 1 succeeded, or when the "
                             "stage-2 prompt template's fingerprint has "
                             "changed since the record was written.")
    parser.add_argument("--qwen-workers", type=int, default=3,
                        help="Number of concurrent Qwen caption calls "
                             "(default 3, matching allow_concurrent_inputs=4 "
                             "on the Modal container -- one slot is kept free "
                             "for VCAP stage-2 calls that follow immediately "
                             "after stage-1 on the same clip). Each worker "
                             "sends one .remote() call; Modal pipelines them "
                             "inside the single container so upload and "
                             "preprocessing for the next call overlaps with "
                             "the current GPU generation. "
                             "VCAP ordering is preserved: stage-2 always "
                             "runs after stage-1 completes for the same clip, "
                             "so VCAP calls are submitted sequentially per "
                             "clip even when other clips run in parallel. "
                             "Lower to 1 if you see OOM errors inside "
                             "caption() (not load_model()).")
    args = parser.parse_args()

    if args.interventions == "all":
        gemini_interventions = list(PROMPTING_INTERVENTIONS)
        # qwen_interventions = list(PROMPTING_INTERVENTIONS) + list(QWEN_ONLY_INTERVENTIONS)
        qwen_interventions = list(PROMPTING_INTERVENTIONS)
    else:
        requested = [s.strip() for s in args.interventions.split(",") if s.strip()]
        unknown = [i for i in requested if i not in PROMPTING_INTERVENTIONS + QWEN_ONLY_INTERVENTIONS]
        if unknown:
            parser.error(f"Unknown intervention(s): {unknown}")
        gemini_interventions = [i for i in requested if i in PROMPTING_INTERVENTIONS]
        qwen_interventions = [i for i in requested if i in PROMPTING_INTERVENTIONS + QWEN_ONLY_INTERVENTIONS]

    vmaf_lookup = load_vmaf_manifest(args.vmaf_manifest)

    level_folder_pattern = re.compile(r"^L([0-3])$")
    # Pilot conditions are folders like "P00_t0.00" .. "P09_t1.00" (see
    # pilot_samples/*/manifest.json) -- a finer-grained 10-step scale used
    # only in the pilot study, distinct from the 5-step L0-L4 tiers.
    # pilot_folder_pattern = re.compile(r"^P(\d{2})_t[\d.]+$")
    pilot_folder_pattern = re.compile(r"^P([0-9])$")

    # Load past results from JSONL
    results = load_existing_results(OUTPUT_JSONL)

    # Initialize Models
    gemini_client = None
    if args.model in ["all", "gemini"]:
        if GEMINI_VERTEX_AI:
            gemini_client = genai.Client(
                vertexai=True,
                project=GCP_PROJECT_ID,
                location=GCP_LOCATION,
            )
        else:
            gemini_client = genai.Client()

    qwen_captioner = setup_qwen_modal_client() if args.model in ["all", "qwen"] else None

    if not os.path.exists(VIDEO_DIR):
        print(f"Error: Directory '{VIDEO_DIR}' not found.")
        return

    # --- DISCOVERY + SKIP CHECK (single pass, no model calls yet) ---
    # Collected up front so the Gemini and Qwen runs below can each walk the
    # same fixed list in one pass, rather than re-walking the directory per
    # model. This is what lets the Qwen Modal container be addressed only
    # once for the whole batch instead of cold-starting per video.
    #
    # NEW: all_video_paths[display_name][deg_key] = video_path is now built
    # for EVERY discovered clip, unconditionally -- not just ones needing
    # (re)processing -- because vcd_design_b needs to read the NEXT level's
    # video file as its negative branch even when that level itself is
    # already fully processed for every other intervention.
    all_video_paths = defaultdict(dict)
    pending = []  # list of (display_name, deg_key, video_path, pending_gemini, pending_qwen)
    for root, dirs, files in os.walk(VIDEO_DIR):
        folder_name = os.path.basename(root)
        level_match = level_folder_pattern.match(folder_name)
        pilot_match = pilot_folder_pattern.match(folder_name)
        if level_match:
            deg_key = f"L{int(level_match.group(1))}"
        elif pilot_match:
            deg_key = f"P{int(pilot_match.group(1))}"
        else:
            continue

        for filename in sorted(files):
            if not filename.lower().endswith(".mp4"):
                continue

            video_name = Path(filename).stem
            video_path = os.path.join(root, filename)

            relative_subfolder = os.path.relpath(os.path.dirname(root), VIDEO_DIR)
            display_name = video_name if relative_subfolder == "." else f"{relative_subfolder}/{video_name}"

            all_video_paths[display_name][deg_key] = video_path

            existing_record = results.get(display_name, {}).get(deg_key, {})

            # pending_* hold (intervention, cached_stage1) pairs now, where
            # cached_stage1 is None for ordinary full runs and a reusable
            # self-assessment string when only VCAP stage 2 needs redoing.
            pending_gemini = []
            if args.model in ["all", "gemini"]:
                for interv in gemini_interventions:
                    key = f"{GEMINI_MODEL_UNDERSCORE}__{interv}"
                    state = classify_pending(existing_record, key, interv,
                                            vcap_redo_stage2=args.vcap_redo_stage2)
                    if state == PENDING_FULL:
                        pending_gemini.append((interv, None))
                    elif state == PENDING_VCAP_STAGE2_ONLY:
                        pending_gemini.append(
                            (interv, extract_vcap_stage1(existing_record.get(key))))

            pending_qwen = []
            if args.model in ["all", "qwen"]:
                for interv in qwen_interventions:
                    key = f"qwen3_vl_8b__{interv}"
                    state = classify_pending(existing_record, key, interv,
                                            vcap_redo_stage2=args.vcap_redo_stage2)
                    if state == PENDING_FULL:
                        pending_qwen.append((interv, None))
                    elif state == PENDING_VCAP_STAGE2_ONLY:
                        pending_qwen.append(
                            (interv, extract_vcap_stage1(existing_record.get(key))))

            if not pending_gemini and not pending_qwen:
                print(f"⏭️ Skipping: {display_name} ({deg_key}) - Already processed.")
                continue

            if display_name not in results:
                results[display_name] = {}
            if deg_key not in results[display_name]:
                results[display_name][deg_key] = {}

            pending.append((display_name, deg_key, video_path, pending_gemini, pending_qwen))

    # --- PARALLEL INFERENCE: Gemini and Qwen run concurrently ---
    # One thread per model. Gemini calls are HTTP requests to Vertex AI;
    # Qwen calls are Modal .remote() RPC calls -- both are I/O-bound and
    # release the GIL while waiting for a network response, so threading
    # gives real concurrency here. The GPU inside the Modal container is
    # unaffected: it runs its own generation loop regardless of what the
    # caller thread is doing.
    #
    # THREAD SAFETY: results dict and JSONL writes are protected by a single
    # lock. Each inference call (one intervention for one clip at one level)
    # is the atomic unit -- we acquire the lock only to update results and
    # call save_all_results, so both threads spend the vast majority of their
    # time outside the lock (waiting for network I/O). Contention is minimal.
    #
    # VCAP ORDERING CONSTRAINT: VCAP stage 2 must see stage 1's output.
    # Both stages run inside get_gemini_caption_vcap / get_qwen_caption_vcap
    # sequentially on the same thread, so there is no ordering problem --
    # the thread-level concurrency is between Gemini and Qwen, not between
    # stages of the same model's VCAP call.
    #
    # VCD ORDERING CONSTRAINT: vcd_design_b needs the negative-branch video
    # path, which lives in all_video_paths. That dict is read-only after the
    # discovery pass, so no lock is needed for it.

    results_lock = threading.Lock()

    def run_gemini_pass():
        if args.model not in ["all", "gemini"]:
            return
        for display_name, deg_key, video_path, pending_gemini, _ in pending:
            for intervention, cached_stage1 in pending_gemini:
                suffix = " (stage-2 only)" if cached_stage1 is not None else ""
                print(f"\n--- Gemini [{intervention}]{suffix}: {display_name} ({deg_key}) ---")
                try:
                    if intervention == "prompt_vcap":
                        gemini_result = get_gemini_caption_vcap(
                            gemini_client, video_path, cached_stage1=cached_stage1)
                        preview = gemini_result["vcap_stage2_description"]
                    else:
                        prompt = build_prompt(intervention, deg_key, vmaf_lookup, display_name)
                        gemini_result = get_gemini_caption(gemini_client, video_path, prompt)
                        preview = gemini_result
                    print(f"Gemini: {str(preview)[:50]}...")
                except Exception as e:
                    print(f"Gemini Error: {e}")
                    gemini_result = f"ERROR: {str(e)}"
                    if intervention == "prompt_vcap" and cached_stage1 is not None:
                        gemini_result = {
                            "vcap_stage1_confidence": cached_stage1,
                            "vcap_stage2_description": f"ERROR: {str(e)}",
                            "vcap_stage1_reused": True,
                            "vcap_stage2_template_fingerprint":
                                vcap_stage2_template_fingerprint(),
                        }
                with results_lock:
                    results[display_name][deg_key][
                        f"{GEMINI_MODEL_UNDERSCORE}__{intervention}"] = gemini_result
                    save_all_results(OUTPUT_JSONL, results)

    def run_qwen_pass():
        if args.model not in ["all", "qwen"]:
            return

        def process_qwen_clip(clip_work):
            """Process all pending Qwen interventions for one (clip, level).
            Interventions run sequentially within this function so VCAP
            stage-2 always follows stage-1 for the same clip -- the unit
            of parallelism is clips, not individual interventions."""
            display_name, deg_key, video_path, _, pending_qwen = clip_work
            for intervention, cached_stage1 in pending_qwen:
                suffix = " (stage-2 only)" if cached_stage1 is not None else ""
                print(f"\n--- Qwen [{intervention}]{suffix}: {display_name} ({deg_key}) ---")
                try:
                    if intervention == "prompt_vcap":
                        qwen_result = get_qwen_caption_vcap(
                            qwen_captioner, video_path, cached_stage1=cached_stage1)
                        preview = qwen_result["vcap_stage2_description"]
                    elif intervention == "vcd_design_b":
                        neg_deg_key = get_negative_deg_key(deg_key)
                        if neg_deg_key is None:
                            print(f"Qwen [vcd_design_b]: {deg_key!r} is already "
                                  f"the worst level for its prefix; no negative "
                                  f"branch exists. Skipping.")
                            continue
                        neg_path = all_video_paths.get(display_name, {}).get(neg_deg_key)
                        if neg_path is None:
                            print(f"Qwen [vcd_design_b]: negative-branch video "
                                  f"not found for ({display_name}, {neg_deg_key}). "
                                  f"Skipping.")
                            continue
                        qwen_result = get_qwen_caption_vcd(
                            qwen_captioner, video_path, neg_path, PROMPT,
                            alpha=args.vcd_alpha, apc_beta=args.vcd_apc_beta,
                        )
                        preview = qwen_result
                    else:
                        prompt = build_prompt(intervention, deg_key, vmaf_lookup, display_name)
                        qwen_result = get_qwen_caption(qwen_captioner, video_path, prompt)
                        preview = qwen_result
                    print(f"Qwen:   {str(preview)[:50]}...")
                except Exception as e:
                    print(f"Qwen Error: {e}")
                    qwen_result = f"ERROR: {str(e)}"
                    if intervention == "prompt_vcap" and cached_stage1 is not None:
                        qwen_result = {
                            "vcap_stage1_confidence": cached_stage1,
                            "vcap_stage2_description": f"ERROR: {str(e)}",
                            "vcap_stage1_reused": True,
                            "vcap_stage2_template_fingerprint":
                                vcap_stage2_template_fingerprint(),
                        }
                with results_lock:
                    results[display_name][deg_key][
                        f"qwen3_vl_8b__{intervention}"] = qwen_result
                    save_all_results(OUTPUT_JSONL, results)

        # Filter to clips that have pending Qwen work.
        qwen_pending = [p for p in pending if p[4]]  # p[4] = pending_qwen list

        # Submit clips in parallel. max_workers matches allow_concurrent_inputs
        # minus one (one slot reserved for VCAP stage-2 follow-ups that arrive
        # immediately after their stage-1 on the same clip).
        n_workers = min(args.qwen_workers, len(qwen_pending))
        if n_workers <= 1:
            # Fall back to sequential for a single clip or --qwen-workers 1
            for clip_work in qwen_pending:
                process_qwen_clip(clip_work)
        else:
            print(f"Qwen: processing {len(qwen_pending)} clip(s) with "
                  f"{n_workers} concurrent worker(s)...")
            with concurrent.futures.ThreadPoolExecutor(
                    max_workers=n_workers) as qwen_pool:
                futures = {
                    qwen_pool.submit(process_qwen_clip, clip_work): clip_work
                    for clip_work in qwen_pending
                }
                for future in concurrent.futures.as_completed(futures):
                    future.result()  # re-raises any exception from that clip

    # Launch both model passes in parallel. ThreadPoolExecutor is used
    # rather than bare threads so exceptions propagate cleanly -- if either
    # pass crashes, the main thread sees the exception after both futures
    # complete (or fail), rather than silently swallowing it.
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        gemini_future = pool.submit(run_gemini_pass)
        qwen_future   = pool.submit(run_qwen_pass)
        # Wait for both and re-raise any exception from either thread.
        for future in concurrent.futures.as_completed(
                [gemini_future, qwen_future]):
            future.result()  # raises if the thread raised

    print(f"\n✅ Testing complete! Nested structure saved to {OUTPUT_JSONL}")


if __name__ == "__main__":
    main()
