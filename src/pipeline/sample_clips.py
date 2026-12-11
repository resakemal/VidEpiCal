"""
Stratified clip sampling for VidEpiCal.

Selects 20 clips from the ARGUS dataset, stratified by duration bucket to
match (roughly) the dataset's own duration distribution -- see the
ArgusBench duration donut chart this allocation was derived from -- while
biasing each bucket's pick toward higher word-count captions, since dense
captions have more propositional content to lose under degradation and are
the more diagnostic pilot candidates (sparse/terse captions risk floor
effects where no behavioral transition is detectable regardless of model).

CLIP DIFFICULTY STRATIFICATION
-------------------------------
Duration alone doesn't capture how *hard* a clip is to describe under
degradation -- two clips of the same length can behave completely
differently (a static, low-texture gondola-against-sky shot vs. a
cluttered, high-motion living-room scene). Since difficulty is only
knowable a priori (no VLM/human captions exist yet for the degraded
levels at sampling time -- this script runs *before* any of that), we
compute four cheap a priori proxies per clip from the pristine video and
its existing reference caption only:

  1. Spatial complexity  -- mean Canny edge density across a few sampled
     frames. Low-texture scenes (clear sky, plain walls) score low;
     cluttered/textured scenes score high.
  2. Motion magnitude    -- mean optical-flow magnitude between
     consecutive sampled frames. Captures static vs. high-motion content.
  3. Subject salience    -- fraction of the frame flagged as salient by
     OpenCV's Spectral Residual saliency algorithm (a real saliency
     model, not a heuristic; see compute_subject_salience). Small/distant
     subjects score low; large/prominent subjects score high.
  4. Reference entity density -- crude noun-phrase-ish token density in
     the existing human_caption (regex-based, not spaCy, to avoid adding
     a heavy NLP dependency to a one-off sampling script -- the real
     pipeline's spaCy-based extraction happens downstream, not here).

Frames for proxies 1-3 are sampled at a rate that SCALES WITH DURATION
(~1 frame per 2.5s, floored/capped -- see frames_for_duration()), not a
fixed count: a fixed count under-samples long clips disproportionately
(6 frames over a 60s clip is under 0.5% of actual frames, risking missing
a transient burst of complexity entirely), and duration buckets extend to
an open-ended "60s+", so a fixed count can't scale to even-longer clips.

These four are z-scored and averaged into a single `difficulty_score`,
then binned into `difficulty_tier` (easy / medium / hard) via tertiles
computed over the *whole candidate pool*, not per-bucket -- so tiers are
comparable across duration buckets.

Sampling then stratifies on duration bucket (as before) AND, within each
bucket's word-count-filtered pool, spreads picks across difficulty tiers
rather than sampling that pool uniformly at random. This guards against
accidentally sampling an all-easy or all-hard pilot set, which would
respectively risk floor effects (no clip ever shows a hallucination) or
ceiling effects (every clip hallucinates regardless of model/quality) --
see VidEpiCal confound #12 in the project notes.

Usage:
    python sample_clips.py \
        --output ./pilot_output/

All outputs are written under --output: video_samples.csv (the selected
clip list), visual_complexity.csv (the step-2 complexity table),
clip_table_cache.csv (the ffprobe/VMAF cache, unless --no-cache), and a
sampled_videos/ subfolder containing a copy of every clip selected in
the final sample.

Requires: pandas, pyarrow (for parquet), opencv-contrib-python (for the
visual difficulty proxies -- specifically for cv2.saliency, which ships
in contrib, not the base opencv-python package), tqdm (progress bars for
the L0 VMAF and visual complexity passes), ffprobe/ffmpeg on PATH (for
duration and frame extraction).
    pip install pandas pyarrow opencv-contrib-python tqdm --break-system-packages
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

# video_degrade.py MUST sit alongside this file (same directory / on
# PYTHONPATH). We import its PROVEN VMAF/encode infrastructure rather than
# re-implementing it here -- see compute_l0_vmaf() below for why this
# matters: it fixes both (a) a hard crash when libvmaf isn't compiled into
# ffmpeg (this file's old _check_libvmaf_available raised instead of
# falling back to SSIM, likely the actual cause of "no clips survived the
# VMAF gate" if your ffmpeg build lacks libvmaf), and (b) a mismatch
# between this script's guessed-at L0 preset and the real pipeline's
# actual P0 encode, which would have silently measured the wrong thing's
# fidelity even when it didn't crash.
import video_degrade as vdg


# CAPTION_PATH = "../argus_data/data/train-00000-of-00001.parquet"
CAPTION_PATH = "argus_data/data/argus_captions.csv"
VIDEO_DIR = "argus_data/videos"

# ---------------------------------------------------------------------------
# Duration buckets and target clip counts.
# ---------------------------------------------------------------------------
# Derived from the ArgusBench video-length donut chart shared earlier in
# this project: bucket edges match the chart's own bucketing. The <=10s
# bucket (0.6% of ARGUS) is deliberately excluded -- negligible share, and
# likely too short to carry 5 meaningful degradation tiers.
# Edges are (min_inclusive, max_exclusive); the last bucket is open-ended.
BUCKET_EDGES = [
    # (label,      min_sec, max_sec)
    ("10-15s",     10,      15),
    ("15-20s",     15,      20),
    ("20-25s",     20,      25),
    ("25-30s",     25,      30),
    ("30-35s",     30,      35),
    ("35-60s",     35,      60),
    ("60s+",       60,      float("inf")),
]

# ArgusBench's own video-length distribution (the donut chart this module's
# allocation is derived from), keyed by the same bucket labels as above.
# The <=10s slice (0.6%) is omitted on purpose -- it has no entry in
# BUCKET_EDGES, so stratify_target_n() renormalizes over the rest.
ARGUS_DURATION_PROPORTIONS = {
    "10-15s": 0.272,
    "15-20s": 0.223,
    "20-25s": 0.145,
    "25-30s": 0.067,
    "30-35s": 0.053,
    "35-60s": 0.115,
    "60s+":   0.119,
}

EXPECTED_COLUMNS = {"clip_name", "human_caption"}

# ---------------------------------------------------------------------------
# Clip difficulty stratification settings.
# ---------------------------------------------------------------------------
# Number of frames sampled per clip for the visual proxies (spatial
# complexity, motion magnitude, subject salience) SCALES WITH DURATION
# rather than being fixed, via frames_for_duration() below.
#
# A fixed frame count regardless of duration under-samples long clips
# disproportionately: 6 frames evenly spread across a 60s clip is one
# frame every ~10s (under 0.5% of actual frames at typical framerates),
# risking temporal aliasing -- a transient burst of motion/clutter can
# fall entirely between two sampled frames and never register, scoring a
# genuinely complex clip as simple. Duration buckets go up to "60s+"
# (open-ended -- see BUCKET_EDGES), so a fixed count can't represent
# proportionally less of an even-longer clip without bound either.
#
# Target ~1 sampled frame every DIFFICULTY_FRAME_INTERVAL_SEC seconds,
# floored at MIN_DIFFICULTY_FRAMES (keeps short clips adequately covered
# -- a 10s clip still gets a reasonable sample, not just 4 frames) and
# capped at MAX_DIFFICULTY_FRAMES (bounds runtime for an unusually long
# clip in the open-ended 60s+ bucket, since this still needs to stay a
# cheap one-off sampling step, not a heavy per-clip analysis).
MIN_DIFFICULTY_FRAMES = 6
MAX_DIFFICULTY_FRAMES = 24
DIFFICULTY_FRAME_INTERVAL_SEC = 2.5


def frames_for_duration(duration_sec: float | None) -> int:
    """How many frames to sample for the visual difficulty proxies, given
    a clip's duration: ~1 frame every DIFFICULTY_FRAME_INTERVAL_SEC
    seconds, clamped to [MIN_DIFFICULTY_FRAMES, MAX_DIFFICULTY_FRAMES].
    Falls back to MIN_DIFFICULTY_FRAMES if duration is missing/invalid
    (e.g. ffprobe failed upstream) rather than raising, consistent with
    this module's "difficulty proxies are best-effort, duration/word-count
    stratification must still work without them" design."""
    if duration_sec is None or duration_sec <= 0:
        return MIN_DIFFICULTY_FRAMES
    target = round(duration_sec / DIFFICULTY_FRAME_INTERVAL_SEC)
    return int(min(MAX_DIFFICULTY_FRAMES, max(MIN_DIFFICULTY_FRAMES, target)))

# Tertile-based difficulty tiers, computed over the whole candidate pool
# (not per duration-bucket) so "hard" means the same thing across buckets.
DIFFICULTY_TIERS = ["easy", "medium", "hard"]

# ---------------------------------------------------------------------------
# L0 (pristine) VMAF quality gate -- v2 addition.
# ---------------------------------------------------------------------------
# Before a candidate clip enters the pool at all, we re-encode it through
# the SAME "L0/pristine" preset the main degradation pipeline
# (video_degrade.py) uses -- its FINAL_HEIGHT, P0_CRF, and encode()
# function, exactly -- and measure quality of that encode against the true
# source via that module's measure_quality(). This catches sources that
# can't actually reach pristine quality even at the least degraded tier
# -- e.g. already-compressed/re-encoded source material, unusual codecs/
# content the P0 preset handles poorly -- which would undermine using
# P0/L0 as the "genuinely pristine" reference anchor for every downstream
# calibration measurement.
#
# Reusing video_degrade.py's functions (rather than this file's old,
# separately-guessed L0_FFMPEG_ENCODE_ARGS + hand-rolled compute_vmaf)
# fixes two real problems:
#   1. GUARANTEED CONSISTENCY: this script's "L0" is now IDENTICAL to
#      whatever the real pipeline will later call "P0" for the same clip
#      -- same encode() call, same FINAL_HEIGHT/P0_CRF constants. The old
#      L0_FFMPEG_ENCODE_ARGS was an unverified guess (different scale
#      filter, different preset, no audio drop) that could have measured
#      the fidelity of the WRONG encode even when it ran without error.
#   2. NO HARD CRASH ON MISSING LIBVMAF: video_degrade.has_libvmaf()
#      + measure_quality() gracefully fall back to SSIM (scaled 0-100)
#      with a warning when libvmaf isn't compiled into ffmpeg, instead of
#      raising. This file's old _check_libvmaf_available() raised a hard
#      RuntimeError on a libvmaf-less ffmpeg build -- if your environment
#      lacks libvmaf (common; many distro ffmpeg packages don't include
#      it), EVERY clip's L0 VMAF computation would fail, get caught as
#      NaN, and then get discarded by the >=90 gate -- exactly the
#      "no clips survived the VMAF gate" failure mode. Check which
#      metric you're actually getting (see l0_metric column) -- if it's
#      "ssim", see the threshold caveat printed by build_clip_table below.
#
# THRESHOLD: >90, not >95. Checked against this project's own real P0
# VMAF distribution (20 pilot clips): mean=95.72, sd=3.09. A 95 threshold
# sits only 0.23 sd below that mean -- i.e. at the CENTER of the normal
# encoding-noise distribution -- and would exclude ~25% of clips (5/20)
# for routine encoding variance, not real problems. A 90 threshold sits
# 1.85 sd below the mean, catching only genuine left-tail outliers (2/20,
# 10%) -- the correct behaviour for an "is this source actually broken"
# QA gate, not a narrow quality-band filter. Re-derive this check against
# your own updated pilot/main-study VMAF distribution if it changes
# meaningfully; don't treat 90 as universal, treat the DERIVATION
# (roughly mean - ~2sd of your own L0 distribution) as the transferable
# part. IMPORTANT: this derivation was done on real VMAF values -- if
# you're on the SSIM fallback (see above), SSIM*100 has a different
# natural distribution/scale than VMAF, and 90 may not be the right cut
# for it. build_clip_table prints a one-time warning if this applies.
MIN_L0_VMAF_DEFAULT = 90.0


def compute_l0_vmaf(source_path: Path) -> tuple[float | None, str]:
    """Encodes `source_path` through the EXACT SAME P0/pristine preset the
    main degradation pipeline uses (video_degrade.FINAL_HEIGHT,
    .P0_CRF, .encode()) and measures its quality against the source via
    that module's .measure_quality() (real VMAF if this ffmpeg build has
    libvmaf, SSIM fallback otherwise -- see module-level comment above).

    Returns (score, metric) where metric is "vmaf" or "ssim" -- ALWAYS
    check which one you got (see the l0_metric column downstream) rather
    than assuming every row is true VMAF.
    """
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        l0_path = Path(tmp.name)
    try:
        vdg.encode(source_path, l0_path, height=vdg.FINAL_HEIGHT, crf=vdg.P0_CRF,
                  seed=0, dry_run=False, threads=None)
        score, metric = vdg.measure_quality(l0_path, source_path)
        return score, metric
    finally:
        l0_path.unlink(missing_ok=True)


def filter_by_l0_vmaf(clip_table: pd.DataFrame, min_vmaf: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Splits clip_table into (kept, discarded) by the l0_vmaf column.
    Returns discarded clips too (not a silent drop) so they can be logged
    -- always worth knowing WHICH clips failed the gate and by how much,
    since a source with an unusually low L0 VMAF is diagnostic information
    in its own right (e.g. it may reveal a batch of already-compressed
    source files worth investigating, not just individually bad clips)."""
    kept = clip_table[clip_table["l0_vmaf"] >= min_vmaf].copy()
    discarded = clip_table[clip_table["l0_vmaf"] < min_vmaf].copy()
    return kept, discarded


class L0VMAFCache:
    """Per-clip on-disk cache of L0 quality measurements, so an
    interrupted/crashed build_clip_table() run resumes without re-encoding
    + re-measuring clips it already scored -- "continue where it left
    off" if the run fails partway through (crash, Ctrl-C, OOM, a killed
    process). ONE JSON file (not one file per clip -- L0 VMAF is a single
    measurement per clip, unlike video_degrade.MeasurementCache, which
    caches many (height, crf) settings during ITS search; same atomic-
    write + source-signature-invalidation pattern, reused here for
    consistency with that proven design).

    Each clip's result is flushed to disk IMMEDIATELY after computing it
    (not batched until the whole loop finishes) -- that immediacy is the
    entire point, since the run being interrupted mid-loop is exactly the
    scenario this exists for. Writes are atomic (temp file + os.replace)
    so a crash mid-write can't leave a corrupt cache.

    Keyed by clip_name, invalidated PER-ENTRY if the video file's (size,
    mtime) signature no longer matches -- replacing a source video file
    forces a fresh measurement for just that one clip, not a wholesale
    cache wipe.

    Only SUCCESSFUL measurements are cached (a real numeric score with
    metric "vmaf" or "ssim"). A clip that errored or returned no score is
    NOT cached as a failure -- it's simply retried on the next run, since
    encode/measurement failures are often transient (disk space, a
    momentarily locked file) rather than a permanent property of that clip.
    """

    def __init__(self, cache_path: Path):
        self.path = cache_path
        self.entries: dict = {}
        self.lock = threading.Lock()  # guards concurrent put()/_flush() when --jobs > 1
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text())
        except (OSError, json.JSONDecodeError):
            print(f"  WARNING: L0 VMAF cache at {self.path} is unreadable/"
                  f"corrupt -- starting fresh (previously-cached "
                  f"measurements will be recomputed).", file=sys.stderr)
            return
        self.entries = data.get("entries", {})
        if self.entries:
            print(f"  L0 VMAF cache: loaded {len(self.entries)} previously-"
                  f"measured clip(s) from {self.path}.", file=sys.stderr)

    def get(self, clip_name: str, video_path: Path) -> tuple[float, str] | None:
        """Returns (l0_vmaf, l0_metric) if cached AND the source file's
        signature still matches, else None (cache miss -- caller should
        (re)compute)."""
        entry = self.entries.get(clip_name)
        if entry is None:
            return None
        try:
            st = video_path.stat()
        except OSError:
            return None
        current_sig = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
        if entry.get("signature") != current_sig:
            return None  # source file changed since caching -- stale, recompute
        return entry["l0_vmaf"], entry["l0_metric"]

    def put(self, clip_name: str, video_path: Path, l0_vmaf: float, l0_metric: str) -> None:
        try:
            st = video_path.stat()
            signature = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
        except OSError:
            signature = {}
        with self.lock:
            self.entries[clip_name] = {
                "signature": signature, "l0_vmaf": l0_vmaf, "l0_metric": l0_metric,
            }
            self._flush()

    def _flush(self) -> None:
        """Caller must hold self.lock. Writes go to a PER-PROCESS-STABLE
        temp filename (not a fresh uuid each call): under --jobs > 1,
        multiple threads calling _flush() concurrently must serialize
        through the same temp path, which the lock in put() already
        ensures -- a random temp name per call would be safe too, but
        gains nothing extra since the lock already fully serializes
        writes, and a fixed name makes any leftover .tmp file after a
        hard crash easy to recognize and clean up."""
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps({"entries": self.entries}, indent=2))
        os.replace(tmp, self.path)

# Crude regex proxy for "entity-bearing" tokens in the existing reference
# caption: capitalized words (proper nouns) + a small set of common
# concrete-noun suffixes/patterns. This is deliberately NOT a real NER
# pass (no spaCy dependency here -- see module docstring); it only needs
# to roughly separate "sparse content" from "dense content" captions for
# stratification, not to produce a measurement that goes into the
# dissertation's actual Detail Density dimension.
_WORD_RE = re.compile(r"[A-Za-z']+")


def stratify_target_n(total_n: int, min_per_bucket: int = 1) -> list[tuple[str, float, float, int]]:
    """
    NOT CALLED by the v2 pipeline (main() builds bucket structure directly
    from BUCKET_EDGES instead -- see main()'s comment). Kept for
    reference/backward compatibility: this was v1's duration-PRIMARY
    allocation (target_n per duration bucket, proportional to
    ARGUS_DURATION_PROPORTIONS). v2 inverted the priority (complexity
    primary, duration secondary -- see sample_by_complexity_then_duration),
    which computes its own duration-bucket sub-allocation inline rather
    than via this function.

    Allocate `total_n` clips across BUCKET_EDGES, proportional to
    ARGUS_DURATION_PROPORTIONS (renormalized to sum to 1 over those
    buckets), so the pilot sample's duration mix tracks the dataset's
    actual distribution at any sample size.

    Every bucket gets at least `min_per_bucket` (default 1), guaranteeing
    presence in the long tail (60s+) even though its raw share would round
    to fewer -- the clearest degradation-sensitivity signal is expected
    there. Remaining counts are assigned by largest-remainder rounding so
    the per-bucket target_n always sums to exactly total_n.

    Returns a list of (label, min_sec, max_sec, target_n) tuples, the
    structure consumed by assign_bucket() and sample_stratified().
    """
    labels = [label for label, _, _ in BUCKET_EDGES]
    edges = {label: (lo, hi) for label, lo, hi in BUCKET_EDGES}

    total_share = sum(ARGUS_DURATION_PROPORTIONS[label] for label in labels)
    if total_n < min_per_bucket * len(labels):
        raise ValueError(
            f"total_n={total_n} is too small to give every one of the "
            f"{len(labels)} buckets at least min_per_bucket={min_per_bucket}."
        )

    remaining_n = total_n - min_per_bucket * len(labels)

    raw = {
        label: remaining_n * (ARGUS_DURATION_PROPORTIONS[label] / total_share)
        for label in labels
    }
    floored = {label: int(raw[label]) for label in labels}
    allocated = sum(floored.values())

    leftover = remaining_n - allocated
    remainders = sorted(labels, key=lambda label: raw[label] - floored[label], reverse=True)
    for label in remainders[:leftover]:
        floored[label] += 1

    return [
        (label, edges[label][0], edges[label][1], min_per_bucket + floored[label])
        for label in labels
    ]


def load_metadata(caption_path: Path) -> pd.DataFrame:
    """Load the ARGUS caption CSV and validate its schema up front."""
    df = pd.read_csv(caption_path)

    missing = EXPECTED_COLUMNS - set(df.columns)
    if missing:
        print(
            f"ERROR: {caption_path} is missing expected column(s): {sorted(missing)}\n"
            f"Actual columns found: {sorted(df.columns)}\n"
            f"Update EXPECTED_COLUMNS / the column references below to match "
            f"your actual schema before re-running.",
            file=sys.stderr,
        )
        sys.exit(1)

    return df


def get_video_duration_seconds(video_path: Path) -> float:
    """Probe a video file's duration in seconds via ffprobe.

    encoding="utf-8", errors="replace": subprocess.run's text-mode
    decoding defaults to the OS locale's preferred encoding when not
    given explicitly -- on Linux/macOS that's already UTF-8, a no-op
    here, but on Windows it's typically a legacy codepage (cp1252 etc.)
    unless the user has opted into Windows' UTF-8 system-locale setting.
    A non-ASCII byte anywhere in ffprobe's output (e.g. from a path with
    an accented character) would otherwise risk a UnicodeDecodeError
    crashing the whole run. errors="replace" additionally ensures a
    truly unexpected byte degrades to a replacement character rather
    than crashing outright -- we only regex/JSON-parse specific fields
    out of this output, not preserve it byte-for-byte."""
    result = subprocess.run(
        [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "json",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    data = json.loads(result.stdout)
    return float(data["format"]["duration"])


def extract_sample_frames(video_path: Path, n_frames: int = MIN_DIFFICULTY_FRAMES) -> list:
    """
    Extract `n_frames` evenly-spaced grayscale frames from a video as a
    list of numpy arrays, via OpenCV. Returns an empty list (with a
    caller-visible warning) if the video can't be opened or has too few
    frames -- callers should treat that as "no difficulty signal
    available" rather than a fatal error, since duration/word-count
    stratification can still proceed without it.
    """
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return []

    n_frames = max(2, min(n_frames, total_frames))
    indices = np.linspace(0, total_frames - 1, n_frames, dtype=int)

    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    cap.release()
    return frames


def compute_spatial_complexity(frames: list) -> float | None:
    """
    Mean Canny edge density across sampled frames: fraction of pixels
    flagged as edges, averaged over frames. Low-texture scenes (clear
    sky, plain walls) score low; cluttered/textured scenes score high.
    Returns None if no frames were available.
    """
    import cv2

    if not frames:
        return None
    densities = []
    for frame in frames:
        edges = cv2.Canny(frame, threshold1=80, threshold2=160)
        densities.append(float(np.mean(edges > 0)))
    return float(np.mean(densities))


def compute_motion_magnitude(frames: list) -> float | None:
    """
    Mean optical-flow magnitude between consecutive sampled frames
    (Farneback dense flow), normalized by frame diagonal so it's roughly
    comparable across different resolutions. Static scenes score low;
    high-motion scenes score high. Returns None if fewer than 2 frames
    were available.
    """
    import cv2

    if len(frames) < 2:
        return None

    h, w = frames[0].shape[:2]
    diag = float(np.hypot(h, w)) or 1.0

    mags = []
    for prev, curr in zip(frames[:-1], frames[1:]):
        flow = cv2.calcOpticalFlowFarneback(
            prev, curr, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
        )
        mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
        mags.append(float(np.mean(mag)) / diag)
    return float(np.mean(mags))


def compute_subject_salience(frames: list) -> float | None:
    """
    Fraction of the frame flagged as salient by OpenCV's Spectral
    Residual saliency algorithm (Hou & Zhang 2007's frequency-domain
    method, `cv2.saliency.StaticSaliencySpectralResidual`), averaged
    across frames. This is a REAL saliency algorithm, not a heuristic --
    it computes a proper per-pixel saliency map from spectral residual
    contrast, not a proxy derived from edge contours.

    The saliency map (float32, ~[0,1]) is converted to 8-bit and
    thresholded via Otsu's method -- the standard binarization approach
    for saliency maps in salient-object-detection benchmarks (e.g.
    MSRA10K) -- to get a "what fraction of the frame is the salient
    region" score, keeping the same semantic meaning the previous
    contour-based proxy targeted (small/salient-fraction-low = harder to
    resolve subject; add_difficulty_score's inversion of this proxy is
    unchanged and still applies).

    Requires `opencv-contrib-python` (the saliency module ships in
    contrib, not the base opencv-python package -- see module docstring's
    install instructions). Returns None if no frames were available or if
    computeSaliency() fails on every frame.
    """
    import cv2

    if not frames:
        return None

    if not hasattr(cv2, "saliency"):
        raise RuntimeError(
            "cv2.saliency is not available -- this requires "
            "opencv-contrib-python (the base opencv-python package does "
            "not include the saliency module). Run: "
            "pip install opencv-contrib-python --break-system-packages "
            "(uninstall opencv-python first if both are installed, since "
            "having both can cause import conflicts)."
        )

    algo = cv2.saliency.StaticSaliencySpectralResidual_create()

    fractions = []
    for frame in frames:
        success, saliency_map = algo.computeSaliency(frame)
        if not success:
            continue
        # computeSaliency returns float32 in ~[0,1]; scale to 8-bit for
        # Otsu thresholding (cv2.threshold's OTSU flag requires 8-bit input).
        sal_8u = np.clip(saliency_map * 255, 0, 255).astype(np.uint8)
        _, binary_map = cv2.threshold(sal_8u, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        fractions.append(float(np.mean(binary_map > 0)))

    if not fractions:
        return None
    return float(np.mean(fractions))


def compute_reference_entity_density(caption) -> float | None:
    """
    Crude proxy for "how much content is packed into the existing
    reference caption": count of capitalized-word and concrete-noun-like
    tokens, normalized by total word count. Deliberately regex-based
    (see module docstring) -- this is a sampling-time heuristic to avoid
    picking clips whose reference caption is already too sparse to carry
    5 meaningful degradation tiers, not a real entity-density measurement
    (that happens downstream via spaCy in compute_dimensions.py).
    Returns None for missing/empty captions.
    """
    if caption is None or (isinstance(caption, float) and np.isnan(caption)):
        return None
    text = str(caption).strip()
    if not text:
        return None

    words = _WORD_RE.findall(text)
    if not words:
        return None

    # Heuristic "entity-bearing" tokens: capitalized mid-sentence words
    # (proper nouns) plus words longer than 6 characters (a cheap stand-in
    # for more specific/descriptive nouns and adjectives vs. short
    # function words). This is intentionally crude -- see docstring.
    entity_like = sum(
        1 for w in words
        if (w[0].isupper() and w.lower() not in ("the", "a", "an"))
        or len(w) > 6
    )
    return entity_like / len(words)


def compute_difficulty_proxies(video_path: Path, caption, duration_sec: float | None = None) -> dict:
    """
    Compute all four a priori difficulty proxies for one clip. Visual
    proxies that fail (unreadable video, too few frames) are returned as
    None rather than raising -- callers should treat missing proxies as
    missing data for that clip (excluded from z-scoring / averaging) and
    proceed, since duration/word-count stratification must still work
    even if OpenCV can't read a particular file.

    `duration_sec` (from ffprobe, computed upstream in build_clip_table)
    determines how many frames are sampled via frames_for_duration() --
    see that function's docstring for why this scales with duration
    rather than using a fixed count.
    """
    n_frames = frames_for_duration(duration_sec)
    frames = extract_sample_frames(video_path, n_frames=n_frames)
    return {
        "spatial_complexity": compute_spatial_complexity(frames),
        "motion_magnitude": compute_motion_magnitude(frames),
        "subject_salience": compute_subject_salience(frames),
        "reference_entity_density": compute_reference_entity_density(caption),
    }


def add_complexity_score(clip_table: pd.DataFrame) -> pd.DataFrame:
    """
    Combine the THREE VIDEO visual-complexity proxy columns (spatial
    complexity, motion magnitude, subject salience) into a single
    z-scored `complexity_score` and a `complexity_tier` (easy/medium/hard
    via tertiles), computed over the WHOLE candidate pool passed in (not
    per duration-bucket), so "hard" means the same thing across buckets.

    v2 CHANGE: reference_entity_density (the caption-word-density proxy)
    is NO LONGER part of this composite -- it's a text-based signal, not a
    video visual-complexity measurement, and v2's sampling is explicitly
    "based on visual complexity and video duration" (see
    sample_by_complexity_then_duration). reference_entity_density and raw
    word_count are still computed and reported as diagnostic columns in
    the output, just no longer folded into complexity_score/tier.

    Rows missing one or more of the 3 proxies (e.g. unreadable video)
    still get a score, averaged over whichever proxies are available;
    rows missing ALL THREE get complexity_score = NaN and
    complexity_tier = "unknown" rather than being dropped, since duration
    alone is still enough to keep them eligible for sampling -- they just
    can't be placed on the complexity axis.

    Subject salience is inverted before averaging (1 - z-score) because,
    unlike the other two proxies, *lower* salience (small/distant
    subject) is the harder/more complex case for this study -- a
    calibrated model should hedge more on a subject it can barely
    resolve.
    """
    proxy_cols = ["spatial_complexity", "motion_magnitude", "subject_salience"]
    clip_table = clip_table.copy()

    z_cols = []
    for col in proxy_cols:
        mean = clip_table[col].mean(skipna=True)
        std = clip_table[col].std(skipna=True)
        z_col = f"_z_{col}"
        if std and std > 0:
            clip_table[z_col] = (clip_table[col] - mean) / std
        else:
            clip_table[z_col] = np.nan
        z_cols.append(z_col)

    # Invert subject salience: low salience (small/distant subject) is
    # the harder/more complex case, so it should contribute positively.
    clip_table["_z_subject_salience"] = -clip_table["_z_subject_salience"]

    clip_table["complexity_score"] = clip_table[z_cols].mean(axis=1, skipna=True)

    has_score = clip_table["complexity_score"].notna()
    clip_table["complexity_tier"] = "unknown"
    if has_score.sum() >= len(DIFFICULTY_TIERS):
        clip_table.loc[has_score, "complexity_tier"] = pd.qcut(
            clip_table.loc[has_score, "complexity_score"],
            q=len(DIFFICULTY_TIERS),
            labels=DIFFICULTY_TIERS,
        ).astype(str)
    elif has_score.any():
        print(
            f"  WARNING: only {has_score.sum()} clip(s) have a complexity "
            f"score -- too few to split into {len(DIFFICULTY_TIERS)} "
            f"tertiles. All scored clips left as complexity_tier='unknown'.",
            file=sys.stderr,
        )

    clip_table = clip_table.drop(columns=z_cols)
    return clip_table


def save_visual_complexity_table(clip_table: pd.DataFrame, output_path: Path) -> None:
    """
    Writes the 3 video visual-complexity proxies (+ the composite score/
    tier, + identifying/diagnostic columns) to CSV or JSONL, format chosen
    by output_path's suffix (".jsonl" -> one JSON object per line,
    anything else -> CSV). This is the standalone artifact from v2's step
    2 -- computing these is the expensive part of this script (frame
    extraction + optical flow + saliency per clip), so saving them
    separately lets you re-run sampling (step 3) with different
    --num-samples or tier/bucket logic without recomputing.
    """
    cols = [
        "clip_name", "duration_sec", "l0_vmaf", "l0_metric",
        "spatial_complexity", "motion_magnitude", "subject_salience",
        "complexity_score", "complexity_tier",
        "word_count", "reference_entity_density",  # diagnostic, not scored
    ]
    cols = [c for c in cols if c in clip_table.columns]
    table = clip_table[cols]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".jsonl":
        with open(output_path, "w") as f:
            for record in table.to_dict(orient="records"):
                f.write(json.dumps(record) + "\n")
    else:
        table.to_csv(output_path, index=False)
    print(f"Wrote visual complexity table ({len(table)} clips) to {output_path}", file=sys.stderr)




def copy_sampled_videos(selected: pd.DataFrame, videos_dir: Path) -> None:
    """Copies every selected clip's video file into `videos_dir` (created
    if needed), named by its original filename, so the final pilot sample
    is a self-contained set of media alongside the CSV describing it."""
    videos_dir.mkdir(parents=True, exist_ok=True)
    for _, row in selected.iterrows():
        src = Path(row["video_path"])
        dst = videos_dir / src.name
        try:
            shutil.copy2(src, dst)
        except OSError as e:
            print(f"  WARNING: could not copy {src} -> {dst}: {e}", file=sys.stderr)


def resolve_video_path(video_dir: Path, clip_name: str) -> Path:
    """
    Resolve a clip_name from the parquet to an actual file on disk.

    Tries the clip_name as-is first, then falls back to searching for it
    with common video extensions, in case the parquet stores names without
    extensions.
    """
    candidate = video_dir / clip_name
    if candidate.exists():
        return candidate

    for ext in (".mp4", ".mkv", ".avi", ".mov", ".webm"):
        candidate = video_dir / f"{clip_name}{ext}"
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        f"Could not find a video file for clip_name='{clip_name}' under {video_dir} "
        f"(tried as-is and with common extensions)."
    )


def _build_one_clip_record(row, video_dir: Path, l0_cache: "L0VMAFCache | None") -> dict | None:
    """Per-clip work for build_clip_table: resolve path, probe duration,
    get/compute L0 quality. Returns None (with a printed warning) if the
    clip should be skipped entirely (unresolvable path, ffprobe failure)
    -- pulled out of build_clip_table so it can be run either in a plain
    loop (--jobs 1) or concurrently via ThreadPoolExecutor (--jobs > 1);
    see build_clip_table for which. Safe to call from multiple threads
    concurrently: the only shared mutable state it touches is l0_cache,
    which guards its own writes with a lock (see L0VMAFCache)."""
    clip_name = getattr(row, "clip_name")
    caption = getattr(row, "human_caption")

    try:
        video_path = resolve_video_path(video_dir, clip_name)
    except FileNotFoundError as e:
        tqdm.write(f"  WARNING: skipping {clip_name!r} -- {e}", file=sys.stderr)
        return None

    try:
        duration = get_video_duration_seconds(video_path)
    except (subprocess.CalledProcessError, KeyError, ValueError) as e:
        tqdm.write(f"  WARNING: skipping {clip_name!r} -- ffprobe failed: {e}", file=sys.stderr)
        return None

    word_count = len(str(caption).split()) if pd.notna(caption) else 0

    cached = l0_cache.get(clip_name, video_path) if l0_cache is not None else None
    cache_hit = cached is not None
    if cache_hit:
        l0_vmaf, l0_metric = cached
    else:
        try:
            l0_vmaf, l0_metric = compute_l0_vmaf(video_path)
            if l0_vmaf is None:
                tqdm.write(f"  WARNING: L0 quality measurement returned no "
                      f"score for {clip_name!r} (ffmpeg ran but the "
                      f"score regex didn't match its output) -- kept "
                      f"with l0_vmaf=NaN, NOT cached (will retry next "
                      f"run).", file=sys.stderr)
                l0_vmaf = float("nan")
            elif l0_cache is not None:
                l0_cache.put(clip_name, video_path, l0_vmaf, l0_metric)
        except Exception as e:
            tqdm.write(f"  WARNING: L0 quality computation failed for {clip_name!r} -- {e} "
                  f"(clip kept with l0_vmaf=NaN, NOT cached -- will "
                  f"retry next run; will FAIL the VMAF gate by "
                  f"default unless you special-case NaN in filtering)",
                  file=sys.stderr)
            l0_vmaf, l0_metric = float("nan"), "error"

    return {
        "clip_name": clip_name, "video_path": str(video_path),
        "duration_sec": duration, "word_count": word_count,
        "l0_vmaf": l0_vmaf, "l0_metric": l0_metric, "human_caption": caption,
        "_cache_hit": cache_hit,
    }


def build_clip_table(df: pd.DataFrame, video_dir: Path,
                     l0_cache: "L0VMAFCache | None" = None, jobs: int = 1) -> pd.DataFrame:
    """
    Build a working table with duration (via ffprobe), word_count (from
    the caption text), and l0_vmaf + l0_metric (via compute_l0_vmaf,
    which reuses video_degrade's proven encode/measure functions) for
    EVERY clip in the metadata.

    `l0_cache`, if given, is consulted before each clip's L0 measurement
    (skipping the encode+measure entirely on a hit) and updated
    immediately after each successful fresh measurement -- so an
    interrupted run resumes from wherever it left off rather than
    recomputing every clip. See L0VMAFCache for the caching semantics.

    `jobs` (default 1, sequential): when > 1, clips are processed
    CONCURRENTLY across a ThreadPoolExecutor -- mirrors video_degrade's
    own proven --jobs pattern for the same reason: each clip's work is an
    ffmpeg subprocess call (encode + measure), which releases the GIL
    while the subprocess runs, so multiple clips' ffmpeg calls genuinely
    overlap rather than contending for a single Python thread. Safe with
    l0_cache under concurrency (see L0VMAFCache's lock). Progress is
    reported via tqdm(as_completed(...)) -- updated only from the main
    thread as futures complete, avoiding the \\r-based progress-bar
    garbling that writing from multiple worker threads directly would
    cause (the same problem video_degrade.ClipReporter solves with a
    sequential/concurrent print-mode switch; tqdm's as_completed pattern
    sidesteps it more simply here since this doesn't need per-clip
    sub-step detail, just one line per completed clip).

    v2 CHANGE: this stage NO LONGER computes the 3 video complexity
    proxies -- those are expensive (frame extraction + optical flow +
    saliency) and should only be spent on clips that survive the L0 VMAF
    quality gate. Call add_complexity_proxies() on the filtered/kept
    subset (see filter_by_l0_vmaf) as a separate step, not here.
    """
    # Check libvmaf availability ONCE up front (not per-clip) so the
    # SSIM-fallback warning appears a single time, clearly, rather than
    # once per clip -- and so you see it before waiting through the whole
    # loop to discover it.
    if not vdg.has_libvmaf():
        print("  WARNING: this ffmpeg build has no libvmaf filter -- L0 "
              "quality will be measured via SSIM (scaled 0-100) instead of "
              "true VMAF. MIN_L0_VMAF_DEFAULT=90 was derived from a REAL "
              "VMAF distribution (see its comment) -- SSIM*100 has a "
              "different natural scale/distribution, so 90 may not be the "
              "right cut for it. Check the l0_metric column and consider "
              "re-deriving the threshold from your own SSIM distribution "
              "if you're on this fallback for real (not just this one "
              "environment). Install an ffmpeg built with --enable-libvmaf "
              "for true VMAF.", file=sys.stderr)

    rows = list(df.itertuples(index=False))
    records = []
    n_cache_hits = 0

    if jobs <= 1:
        for row in tqdm(rows, total=len(rows),
                        desc="Probing duration and L0 VMAF", file=sys.stderr):
            rec = _build_one_clip_record(row, video_dir, l0_cache)
            if rec is not None:
                n_cache_hits += rec.pop("_cache_hit")
                records.append(rec)
    else:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            futures = {pool.submit(_build_one_clip_record, row, video_dir, l0_cache): row
                      for row in rows}
            for future in tqdm(as_completed(futures), total=len(futures),
                               desc=f"Probing duration and L0 VMAF ({jobs} jobs)",
                               file=sys.stderr):
                rec = future.result()
                if rec is not None:
                    n_cache_hits += rec.pop("_cache_hit")
                    records.append(rec)

    if l0_cache is not None and n_cache_hits:
        print(f"  L0 VMAF cache: reused {n_cache_hits}/{len(records)} "
              f"measurement(s) from a previous run.", file=sys.stderr)

    return pd.DataFrame(records)


def _compute_one_clip_proxies(row) -> dict:
    """Per-clip work for add_complexity_proxies. Pulled out for the same
    reason as _build_one_clip_record -- runnable sequentially or via
    ThreadPoolExecutor. No shared mutable state (each call opens its own
    cv2.VideoCapture internally), so this needs no locking, unlike
    L0VMAFCache in the build_clip_table stage. OpenCV's heavier
    operations (video decode, optical flow, Canny) release the GIL for
    their C++ internals, so concurrent clips genuinely overlap here too,
    not just during the ffmpeg-subprocess-bound L0 stage."""
    try:
        return compute_difficulty_proxies(
            Path(row.video_path), row.human_caption, duration_sec=row.duration_sec)
    except Exception as e:
        tqdm.write(f"  WARNING: complexity proxies failed for {row.clip_name!r} -- "
                   f"{e} (left null)", file=sys.stderr)
        return {"spatial_complexity": None, "motion_magnitude": None,
               "subject_salience": None, "reference_entity_density": None}


def add_complexity_proxies(clip_table: pd.DataFrame, jobs: int = 1) -> pd.DataFrame:
    """
    Computes the 3 video visual-complexity proxies (spatial complexity,
    motion magnitude, subject salience) plus the caption-based diagnostic
    (reference_entity_density) for every row in clip_table -- intended to
    be called ONLY on the subset that survived the L0 VMAF gate (see
    filter_by_l0_vmaf), since this is the expensive step (frame
    extraction, optical flow, saliency per clip).

    `jobs` (default 1): same ThreadPoolExecutor-based concurrency as
    build_clip_table -- see that function's docstring. Order of proxy
    rows is preserved (results are collected keyed by original row
    position, not append-as-completed order) so proxy_df's index still
    lines up with clip_table's for the pd.concat below, regardless of
    which clip's thread happens to finish first.
    """
    clip_table = clip_table.copy()
    rows = list(clip_table.itertuples(index=False))

    if jobs <= 1:
        proxy_records = [
            _compute_one_clip_proxies(row)
            for row in tqdm(rows, total=len(rows),
                            desc="Computing visual complexity proxies", file=sys.stderr)
        ]
    else:
        proxy_records = [None] * len(rows)
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            futures = {pool.submit(_compute_one_clip_proxies, row): i
                      for i, row in enumerate(rows)}
            for future in tqdm(as_completed(futures), total=len(futures),
                               desc=f"Computing visual complexity proxies ({jobs} jobs)",
                               file=sys.stderr):
                i = futures[future]
                proxy_records[i] = future.result()

    proxy_df = pd.DataFrame(proxy_records, index=clip_table.index)
    return pd.concat([clip_table, proxy_df], axis=1)


def assign_bucket(duration_sec: float, buckets: list[tuple[str, float, float, int]]) -> str | None:
    """Return the bucket label a duration falls into, or None if it falls
    below the smallest bucket's floor (e.g. the <=10s ARGUS clips, excluded
    by design -- see BUCKET_EDGES comment)."""
    for label, lo, hi, _ in buckets:
        if lo <= duration_sec < hi:
            return label
    return None


def allocate_evenly(n_samples: int, keys: list) -> dict:
    """Largest-remainder allocation of n_samples evenly across `keys`
    (used for the complexity-tier PRIMARY split -- deliberately even,
    not proportional, so the pilot can't end up all-easy or all-hard)."""
    if not keys:
        return {}
    base = n_samples // len(keys)
    remainder = n_samples - base * len(keys)
    alloc = {k: base for k in keys}
    for k in keys[:remainder]:
        alloc[k] += 1
    return alloc


def sample_by_complexity_then_duration(
    clip_table: pd.DataFrame,
    n_samples: int | None,
    seed: int,
    buckets: list[tuple[str, float, float, int]],
    duration_allocation: str = "proportional",
) -> pd.DataFrame:
    """
    v2 sampling: COMPLEXITY TIER IS PRIMARY, DURATION BUCKET IS SECONDARY
    -- the inverse of v1's duration-primary / difficulty-secondary design
    (v1's sample_stratified / sample_within_bucket_by_difficulty have been
    REMOVED, not left alongside this as a second, competing priority
    order in the same file).

    If n_samples is None (the flag is optional -- see module docstring),
    returns ALL clips in clip_table, annotated with tier/bucket, and
    performs NO down-sampling.

    Otherwise:
      1. PRIMARY: allocate n_samples EVENLY across the complexity tiers
         present (easy/medium/hard) via largest-remainder rounding --
         "prioritize visual complexity first". Equal-thirds, not
         proportional, so the pilot can't accidentally end up all-easy or
         all-hard.
      2. SECONDARY: within each tier's target, sub-allocate across
         duration buckets. duration_allocation="proportional" (default)
         uses this script's existing ARGUS_DURATION_PROPORTIONS -- "fair"
         meaning representative of ARGUS's real duration distribution,
         the same meaning "fair" already has elsewhere in this script.
         duration_allocation="even" instead splits equally across the
         duration buckets present, if you'd rather guarantee duration
         coverage over matching real-world proportions -- swap via the
         --duration-allocation CLI flag, no code change needed.
      3. Samples within each (tier, bucket) cell, smallest pool first. A
         cell's shortfall is redistributed WITHIN THE SAME TIER first
         (other duration buckets, largest remaining pool first) so a
         duration shortfall doesn't erode a DIFFERENT tier's allocation
         -- preserving "complexity first". Only if a whole tier can't
         cover its own shortfall does it fall back to borrowing from
         other tiers, as an overall last resort to still hit n_samples.
    """
    clip_table = clip_table.copy()
    clip_table["bucket"] = clip_table["duration_sec"].apply(assign_bucket, buckets=buckets)

    if n_samples is None:
        print(f"No --num-samples given -- returning all {len(clip_table)} "
              f"surviving candidate(s), annotated with tier/bucket "
              f"(no down-sampling performed).", file=sys.stderr)
        return clip_table

    tiers_present = [t for t in DIFFICULTY_TIERS if (clip_table["complexity_tier"] == t).any()]
    if not tiers_present:
        print("WARNING: no clip has a known complexity_tier -- falling back "
              "to plain random sampling over the whole pool.", file=sys.stderr)
        n = min(n_samples, len(clip_table))
        return clip_table.sample(n=n, random_state=seed)

    tier_targets = allocate_evenly(n_samples, tiers_present)
    bucket_labels_all = [label for label, _, _, _ in buckets]
    duration_props = {label: ARGUS_DURATION_PROPORTIONS.get(label, 0.0) for label in bucket_labels_all}

    selected_frames = []
    print("\nComplexity-primary allocation:", file=sys.stderr)
    for tier in tiers_present:
        tier_pool = clip_table[clip_table["complexity_tier"] == tier]
        tier_target = tier_targets[tier]
        buckets_present = [b for b in bucket_labels_all if (tier_pool["bucket"] == b).any()]

        if not buckets_present:
            print(f"  tier={tier:<7}: 0 clips have a known duration bucket "
                  f"(target {tier_target}) -- SKIPPED", file=sys.stderr)
            continue

        if duration_allocation == "even":
            bucket_targets = allocate_evenly(tier_target, buckets_present)
        else:
            total_share = sum(duration_props[b] for b in buckets_present) or 1.0
            raw = {b: tier_target * (duration_props[b] / total_share) for b in buckets_present}
            floored = {b: int(raw[b]) for b in buckets_present}
            leftover = tier_target - sum(floored.values())
            remainders = sorted(buckets_present, key=lambda b: raw[b] - floored[b], reverse=True)
            for b in remainders[:leftover]:
                floored[b] += 1
            bucket_targets = floored

        tier_picked = []
        shortfall = 0
        bucket_pools = {b: tier_pool[tier_pool["bucket"] == b] for b in buckets_present}

        for b in sorted(buckets_present, key=lambda b: len(bucket_pools[b])):
            want = bucket_targets.get(b, 0)
            available = bucket_pools[b]
            n = min(want, len(available))
            if n > 0:
                tier_picked.append(available.sample(n=n, random_state=seed))
            shortfall += want - n

        if shortfall > 0:
            picked_idx = pd.concat(tier_picked).index if tier_picked else pd.Index([])
            for b in sorted(buckets_present, key=lambda b: len(bucket_pools[b]), reverse=True):
                if shortfall <= 0:
                    break
                remaining = bucket_pools[b].drop(index=picked_idx, errors="ignore")
                n = min(shortfall, len(remaining))
                if n > 0:
                    extra = remaining.sample(n=n, random_state=seed)
                    tier_picked.append(extra)
                    picked_idx = picked_idx.union(extra.index)
                    shortfall -= n

        picked_df = pd.concat(tier_picked) if tier_picked else tier_pool.iloc[0:0]
        selected_frames.append(picked_df)

        bucket_summary = ", ".join(f"{b}={(picked_df['bucket'] == b).sum()}" for b in buckets_present)
        status = "" if len(picked_df) == tier_target else f"  (! wanted {tier_target}, got {len(picked_df)})"
        print(f"  tier={tier:<7}: {len(picked_df)}/{tier_target} selected "
              f"(pool={len(tier_pool)}, buckets[{bucket_summary}]){status}", file=sys.stderr)

    total_shortfall = n_samples - sum(len(f) for f in selected_frames)
    if total_shortfall > 0:
        already_idx = pd.concat(selected_frames).index if selected_frames else pd.Index([])
        for tier in sorted(tiers_present,
                           key=lambda t: (clip_table["complexity_tier"] == t).sum(), reverse=True):
            if total_shortfall <= 0:
                break
            remaining = clip_table[clip_table["complexity_tier"] == tier].drop(
                index=already_idx, errors="ignore")
            n = min(total_shortfall, len(remaining))
            if n > 0:
                extra = remaining.sample(n=n, random_state=seed)
                selected_frames.append(extra)
                already_idx = already_idx.union(extra.index)
                total_shortfall -= n
        if total_shortfall > 0:
            print(f"  WARNING: could not fill {total_shortfall} of the "
                  f"requested {n_samples} sample(s) -- pool exhausted.", file=sys.stderr)

    if not selected_frames:
        return clip_table.iloc[0:0]
    return pd.concat(selected_frames).reset_index(drop=True)


def detect_available_cores() -> int:
    """Best-effort detection of the number of CPU cores actually usable by
    this process -- used as the default for --jobs so you don't have to
    hand-tune it on every machine/container.

    Prefers os.sched_getaffinity(0) (Linux-only) over os.cpu_count(),
    because affinity reflects CPU-SET restrictions some container
    runtimes apply (Docker --cpuset-cpus, some Kubernetes CPU manager
    policies) -- os.cpu_count() reports the HOST's total logical CPUs
    regardless of such restrictions, which would OVER-detect in a
    container actually confined to fewer cores.

    IMPORTANT CAVEAT for Modal / most cloud container platforms: neither
    method reliably reflects CFS QUOTA-based limits (e.g. a container
    entitled to "2 vCPUs" via cgroup cpu.max / cpu.cfs_quota_us rather
    than a fixed core affinity mask). This function does NOT parse those
    cgroup files -- and verified empirically in this project's own
    sandbox, doing so would have been actively MISLEADING here: this
    environment's cgroup v1 cpu.cfs_quota_us reads -1 ("unlimited") even
    though the container is actually restricted to a single core (which
    sched_getaffinity correctly reports). So affinity is the safer
    primary signal, but it's still not a universal guarantee -- if
    --jobs auto-detects higher than actually helps (visible as no
    speedup, or contention/slowdown vs. --jobs 1), check your platform's
    real CPU allocation (e.g. Modal's configured cpu= for the function/
    container) and override with an explicit --jobs value rather than
    trusting auto-detection blindly.
    """
    try:
        return len(os.sched_getaffinity(0))  # Linux only; respects CPU-set/affinity restrictions
    except AttributeError:
        return os.cpu_count() or 1  # non-Linux (no sched_getaffinity) fallback


def main():
    parser = argparse.ArgumentParser(description="Pilot clip sampling for VidEpiCal (v2).")
    parser.add_argument("--output", required=True, type=Path,
                        help="Output DIRECTORY for all artifacts: video_samples.csv "
                             "(final selected clip list), visual_complexity.csv "
                             "(step-2 complexity table), clip_table_cache.csv (the "
                             "ffprobe/VMAF cache, unless --no-cache), and a "
                             "sampled_videos/ subfolder with a copy of each "
                             "selected clip. Created if it doesn't exist.")
    parser.add_argument("--visual-complexity-filename", type=str, default="visual_complexity.csv",
                        help="Filename (within --output) for the 3-proxy visual "
                             "complexity table (step 2). Extension chooses format: "
                             "'.jsonl' for JSON Lines, anything else for CSV. "
                             "Written for ALL clips that survive the L0 VMAF gate, "
                             "independent of how many are ultimately sampled.")
    parser.add_argument("--no-cache", action="store_true",
                        help="Disable caching the duration/word-count/L0-VMAF table "
                             "(cached by default as clip_table_cache.csv inside "
                             "--output, so re-runs with a different --min-l0-vmaf, "
                             "--num-samples, or --seed don't re-probe or re-encode "
                             "every clip).")
    parser.add_argument("--no-visual-complexity-cache", action="store_true",
                        help="Disable reusing an existing visual complexity table "
                             "(the file at --output/--visual-complexity-filename). "
                             "By default, if that file already exists and covers "
                             "every clip that survives the L0 VMAF gate, it is "
                             "loaded and step 2 (frame extraction + optical flow + "
                             "saliency -- the expensive part of this script) is "
                             "skipped entirely. If the cached table doesn't cover "
                             "all surviving clips (e.g. --min-l0-vmaf changed), "
                             "step 2 is recomputed for everyone regardless of this "
                             "flag.")
    parser.add_argument("--no-l0-cache", action="store_true",
                        help="Disable the PER-CLIP L0 VMAF resume cache (cached by "
                             "default as l0_vmaf_cache.json inside --output). This "
                             "is separate from --no-cache: --no-cache skips loading/"
                             "writing the WHOLE finished table, while this cache "
                             "writes each clip's L0 score immediately as it's "
                             "measured, so an interrupted/crashed run (partway "
                             "through build_clip_table, before the whole-table "
                             "cache would ever be written) resumes without "
                             "recomputing clips it already scored.")
    parser.add_argument("--min-l0-vmaf", type=float, default=MIN_L0_VMAF_DEFAULT,
                        help=f"Discard candidates whose L0/pristine encode scores "
                             f"below this VMAF against the true source (default "
                             f"{MIN_L0_VMAF_DEFAULT} -- see MIN_L0_VMAF_DEFAULT's "
                             f"comment for why >90 rather than >95).")
    parser.add_argument("--num-samples", type=int, default=None,
                        help="Number of clips to sample (optional). If omitted, ALL "
                             "clips surviving the L0 VMAF gate are used -- no "
                             "down-sampling. Renamed from v1's --num-videos.")
    parser.add_argument("--duration-allocation", choices=["proportional", "even"],
                        # default="proportional",
                        default="even",
                        help="How duration buckets are allocated WITHIN each "
                             "complexity tier (the secondary axis -- complexity "
                             "tier is always primary/equal). 'proportional' "
                             "(default) matches ARGUS's real duration distribution; "
                             "'even' splits equally across duration buckets present.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for sampling (default: 42).")
    parser.add_argument("--jobs", type=int, default=None, metavar="N",
                        help="Number of clips to process concurrently during "
                             "the L0 VMAF stage and the visual complexity stage "
                             "(default: auto-detected via detect_available_cores() "
                             "-- prefers os.sched_getaffinity(0) over os.cpu_count() "
                             "so it respects container CPU-set restrictions where "
                             "possible; see that function's docstring for the "
                             "cgroup-quota caveat on Modal/cloud containers, where "
                             "auto-detection can still be wrong). Each clip's L0 "
                             "work is an ffmpeg subprocess call (encode + measure), "
                             "and the complexity proxies use GIL-releasing OpenCV "
                             "operations, so multiple clips genuinely run "
                             "concurrently rather than contending for one Python "
                             "thread -- mirrors video_degrade.py's own --jobs "
                             "pattern. Pass explicitly to override auto-detection.")
    args = parser.parse_args()

    if args.jobs is None:
        args.jobs = detect_available_cores()
        print(f"--jobs not specified -- auto-detected {args.jobs} available "
              f"core(s) (via os.sched_getaffinity if on Linux, else "
              f"os.cpu_count()). If this doesn't match your actual "
              f"container/VM's real CPU allocation (a known gap on Modal "
              f"and similar quota-based platforms -- see "
              f"detect_available_cores()'s docstring), pass --jobs "
              f"explicitly.", file=sys.stderr)

    output_dir = args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    sample_csv_path = output_dir / "video_samples.csv"
    visual_complexity_path = output_dir / args.visual_complexity_filename
    cache_path = output_dir / "clip_table_cache.csv"
    videos_dir = output_dir / "sampled_videos"

    if not args.no_cache and cache_path.exists():
        print(f"Loading cached clip table from {cache_path} "
              f"(skipping ffprobe/VMAF)...", file=sys.stderr)
        clip_table = pd.read_csv(cache_path)
    else:
        df = load_metadata(Path(CAPTION_PATH))
        l0_cache = None if args.no_l0_cache else L0VMAFCache(output_dir / "l0_vmaf_cache.json")
        clip_table = build_clip_table(df, Path(VIDEO_DIR), l0_cache=l0_cache, jobs=args.jobs)
        if not args.no_cache:
            clip_table.to_csv(cache_path, index=False)
            print(f"Cached clip table to {cache_path}", file=sys.stderr)

    # --- Step 1: L0 VMAF quality gate ---
    kept, discarded = filter_by_l0_vmaf(clip_table, min_vmaf=args.min_l0_vmaf)
    print(f"\nL0 VMAF gate (>= {args.min_l0_vmaf}): kept {len(kept)}/{len(clip_table)} "
          f"candidate(s), discarded {len(discarded)}.", file=sys.stderr)
    if len(discarded) > 0:
        print("Discarded clips (l0_vmaf below threshold):", file=sys.stderr)
        for _, row in discarded.sort_values("l0_vmaf").iterrows():
            print(f"  {row['clip_name']}: l0_vmaf={row['l0_vmaf']:.2f}", file=sys.stderr)
    if len(kept) == 0:
        print("ERROR: no clips survived the L0 VMAF gate -- check --min-l0-vmaf "
              "and L0_FFMPEG_ENCODE_ARGS.", file=sys.stderr)
        sys.exit(1)

    # --- Step 2: visual complexity proxies (survivors only) + save table ---
    complexity_cols = [
        "spatial_complexity", "motion_magnitude", "subject_salience",
        "complexity_score", "complexity_tier",
    ]
    reused_cache = False
    if not args.no_visual_complexity_cache and visual_complexity_path.exists():
        if visual_complexity_path.suffix.lower() == ".jsonl":
            cached_complexity = pd.read_json(visual_complexity_path, lines=True)
        else:
            cached_complexity = pd.read_csv(visual_complexity_path)
        missing = set(kept["clip_name"]) - set(cached_complexity["clip_name"])
        if missing:
            print(f"Visual complexity cache at {visual_complexity_path} is missing "
                  f"{len(missing)} clip(s) that survived the L0 VMAF gate (e.g. "
                  f"--min-l0-vmaf changed since it was written) -- recomputing "
                  f"step 2 for all survivors.", file=sys.stderr)
        else:
            print(f"Loading cached visual complexity table from "
                  f"{visual_complexity_path} (skipping frame extraction/optical "
                  f"flow/saliency)...", file=sys.stderr)
            merge_cols = ["clip_name"] + [c for c in complexity_cols if c in cached_complexity.columns]
            kept = kept.drop(columns=[c for c in complexity_cols if c in kept.columns])
            kept = kept.merge(cached_complexity[merge_cols], on="clip_name", how="left")
            reused_cache = True

    if not reused_cache:
        kept = add_complexity_proxies(kept, jobs=args.jobs)
        kept = add_complexity_score(kept)
        save_visual_complexity_table(kept, visual_complexity_path)

    # --- Step 3: sample, complexity primary / duration secondary ---
    # Bucket STRUCTURE (label, lo, hi) comes directly from BUCKET_EDGES --
    # NOT from stratify_target_n(), which computes a duration-PROPORTIONAL
    # target_n per bucket for v1's (now-removed) duration-primary design.
    # v2's sample_by_complexity_then_duration ignores any such target_n
    # (it derives its own targets from complexity tier first), so calling
    # stratify_target_n() here would be pointless AND could raise
    # spuriously on its own unrelated "total_n large enough for every
    # bucket" validation for small --num-samples values.
    buckets = [(label, lo, hi, 0) for label, lo, hi in BUCKET_EDGES]
    selected = sample_by_complexity_then_duration(
        kept, n_samples=args.num_samples, seed=args.seed, buckets=buckets,
        duration_allocation=args.duration_allocation,
    )

    output_cols = [
        "clip_name", "bucket", "duration_sec", "l0_vmaf", "l0_metric", "word_count",
        "complexity_score", "complexity_tier",
        "spatial_complexity", "motion_magnitude", "subject_salience",
        "reference_entity_density", "video_path",
    ]
    output_cols = [c for c in output_cols if c in selected.columns]
    selected = selected[output_cols].sort_values(
        ["complexity_tier", "bucket", "clip_name"]).reset_index(drop=True)
    selected.to_csv(sample_csv_path, index=False)

    print(f"\nSelected {len(selected)} clip(s) total. Written to {sample_csv_path}", file=sys.stderr)
    if args.num_samples is None:
        print("No --num-samples given -- skipping sampled_videos/ copy (not a "
              "down-sampled pilot set).", file=sys.stderr)
    else:
        copy_sampled_videos(selected, videos_dir)
        print(f"Copied {len(selected)} sampled video(s) to {videos_dir}", file=sys.stderr)
    print(selected.to_string(index=False), file=sys.stderr)


if __name__ == "__main__":
    main()