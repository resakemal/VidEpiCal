#!/usr/bin/env python3
"""
VidEpiCal degradation pipeline -- transmission-time, VMAF-calibrated.

Scope
-----
This pipeline models TRANSMISSION-TIME degradation only: the bundled
resolution + compression drop that occurs in real adaptive-bitrate (ABR)
delivery (YouTube/Netflix-style quality tiers, re-encoding, resharing).
It deliberately does NOT apply blur or noise -- those are capture-time
degradations (surveillance/aerial/phone-sensor regimes) that are (a) out of
scope for a transmission-time study and (b) outside the distribution VMAF was
trained on, which would make the VMAF calibration below unreliable.

Each degraded clip is produced by downscaling to a target height (genuine
detail loss) and re-encoding with libx264 in CRF mode (genuine compression
loss), then upscaling back to a common final height so every output shares the
same pixel grid -- only information content varies, not frame dimensions. This
is the standard full-screen ABR assumption: lower rungs carry both fewer pixels
and more compression artifacts.

VMAF calibration (the core idea)
--------------------------------
Levels P0..P9 are NOT defined by hand-picked encoder settings. They are
defined by TARGET VMAF scores spaced ~1 Just-Noticeable-Difference apart
(Netflix: ~6 VMAF points = 1 JND; we space wider for clear behavioural
separation). For each clip and each target, the pipeline measures a sparse
PROBE of settings (to learn that clip's quality curve), then brackets each
target and refines with a few interpolated encodes until the achieved VMAF is
within tolerance (< 1 JND). So "P3" means the same PERCEPTUAL quality drop on
every clip, even though the encoder settings that achieve it differ per clip
(content-dependent compressibility). The manifest records target vs. achieved
VMAF for every output -- that table is also your calibration-validation data.

Default target ladder (VMAF):
    P0 ~ 98  (pristine anchor, near-transparent)
    P1 ~ 90  (first noticeable degradation)
    P2 ~ 82   P3 ~ 74   P4 ~ 66   P5 ~ 58
    P6 ~ 50   P7 ~ 40   P8 ~ 30
    P9 ~ 20  (severe floor; below this -> ceiling effect, every claim drops)

Quality metric: libvmaf if the local ffmpeg has it; otherwise SSIM (scaled
0-100) with a loud warning. SSIM is a usable relative proxy but is NOT true
VMAF -- install an ffmpeg built with --enable-libvmaf for the real metric.

Requires FFmpeg (and ffprobe) on PATH.

Usage:
    # Calibrated P0-P9 ladder (auto-search per clip):
    python video_degrade.py --input clips/ --output degraded/

    # Coarser/finer ladder, or a custom target set:
    python video_degrade.py --input clips/ --output out/ --targets 95 80 60 40 20

    # Measure-only (don't search): use fixed res+CRF rungs, just report VMAF:
    python video_degrade.py --input clips/ --output out/ --no-search

    # Parallelise across clips:
    python video_degrade.py --input clips/ --output out/ --jobs 4
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v"}


def _fmt_time(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m{s:02d}s"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def _bar(frac: float, width: int = 20) -> str:
    frac = max(0.0, min(1.0, frac))
    filled = int(round(width * frac))
    return "#" * filled + "-" * (width - filled)


class ClipReporter:
    """Per-clip step/elapsed-time reporter. When `sequential` (--jobs 1), steps
    overwrite a single live-updating line via \\r. Under multiple worker
    threads, \\r updates from different clips would interleave and garble the
    terminal, so each step is printed as its own full line instead."""

    def __init__(self, stem: str, sequential: bool):
        self.stem = stem
        self.sequential = sequential
        self.start = time.time()
        self._last_len = 0

    def step(self, msg: str) -> None:
        elapsed = time.time() - self.start
        line = f"[{self.stem}] {msg} (elapsed {_fmt_time(elapsed)})"
        if self.sequential:
            pad = line.ljust(self._last_len)
            self._last_len = len(line)
            sys.stderr.write("\r" + pad)
            sys.stderr.flush()
        else:
            print(line, file=sys.stderr)

    def break_line(self) -> None:
        """End the live \\r line (if any) so a plain print() doesn't collide
        with it. Safe to call repeatedly."""
        if self.sequential and self._last_len:
            sys.stderr.write("\n")
            sys.stderr.flush()
            self._last_len = 0

    def done(self) -> None:
        self.break_line()


class OverallProgress:
    """Thread-safe cross-clip progress bar with ETA, printed as a fresh line
    each time a clip finishes (safe under concurrent worker threads)."""

    def __init__(self, total_clips: int):
        self.total = total_clips
        self.done_count = 0
        self.start = time.time()
        self.lock = threading.Lock()

    def clip_done(self, stem: str, clip_elapsed: float) -> None:
        with self.lock:
            self.done_count += 1
            done, total = self.done_count, self.total
        elapsed = time.time() - self.start
        avg = elapsed / done
        eta = avg * (total - done)
        frac = done / total
        print(f"[{done}/{total}] |{_bar(frac)}| {frac * 100:.0f}%  "
              f"'{stem}' done in {_fmt_time(clip_elapsed)}  "
              f"elapsed {_fmt_time(elapsed)}  ETA {_fmt_time(eta)}",
              file=sys.stderr)


class MeasurementCache:
    """Per-clip on-disk cache of (height, crf) -> measured score, so an
    interrupted run resumes without re-encoding + re-measuring settings it has
    already evaluated. One JSON file per clip (keyed by stem) under `cache_dir`;
    per-clip isolation means concurrent clip workers never contend for or
    corrupt each other's file. Writes are atomic (temp + os.replace) so a crash
    mid-write can't leave a half-written cache.

    The cache is keyed purely by (height, crf), which fully determines the
    encoded pixels for a given source (preset, final height and filter graph
    are all fixed) -- so it stays valid even if you change --targets between
    runs (the same probe/refine encodes get reused). It is invalidated
    automatically if the source file's size/mtime changes, or if the metric
    differs (real VMAF vs the SSIM fallback)."""

    def __init__(self, cache_dir: Path, stem: str, src: Path, metric: str):
        self.path = cache_dir / f"{stem}.json"
        self.src = src
        self.metric = metric
        self.lock = threading.Lock()
        self.entries: dict = {}     # (height, crf) -> score
        try:
            st = src.stat()
            self.signature = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
        except OSError:
            self.signature = {}
        self._load()

    def _load(self) -> None:
        try:
            data = json.loads(self.path.read_text())
        except (OSError, json.JSONDecodeError):
            return
        if data.get("metric") != self.metric:
            return  # different metric -> scores not comparable, ignore
        if data.get("signature") != self.signature:
            return  # source changed -> stale, ignore
        for e in data.get("measurements", []):
            self.entries[(int(e["height"]), int(e["crf"]))] = float(e["vmaf"])

    def get(self, height: int, crf: int) -> Optional[float]:
        return self.entries.get((height, crf))

    def put(self, height: int, crf: int, score: float) -> None:
        with self.lock:
            self.entries[(height, crf)] = score
            self._flush()

    def _flush(self) -> None:
        data = {
            "source": str(self.src),
            "metric": self.metric,
            "signature": self.signature,
            "measurements": [
                {"height": h, "crf": c, "vmaf": v}
                for (h, c), v in sorted(self.entries.items())
            ],
        }
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(data, indent=2))
        os.replace(tmp, self.path)


# Final common output height -- every clip (including the pristine anchor) is
# upscaled back to this so all outputs share one pixel grid.
FINAL_HEIGHT = 1080

# Pristine-anchor encode. P0 is effectively transparent: full final height,
# near-lossless CRF. We do NOT search for P0 -- it's the reference.
P0_CRF = 18

# Default VMAF target ladder, ~1-1.5 JND apart (see module docstring).
# DEFAULT_TARGETS = [98, 90, 82, 74, 66, 58, 50, 40, 30, 20]
DEFAULT_TARGETS = [98, 90, 82, 74, 66, 60, 50, 40, 30, 20]

# Main-study level remapping, as agreed: L0=P0, L1=P5, L2=P7, L3=P9.
# SINGLE SOURCE OF TRUTH for which pilot (P0-P9) indices become the main
# study's L0-L3 -- both --mode actual's search targets AND its fixed
# ladder derive from this same list, so they can't drift out of sync with
# each other or with the pilot's own DEFAULT_TARGETS/FIXED_LADDER (no
# separately-hardcoded "actual" numbers to keep in sync by hand).
# ACTUAL_LEVEL_INDICES = [0, 5, 7, 9]
ACTUAL_LEVEL_INDICES = [5, 7, 9] # Skip L0

# --- Coarse-probe search configuration --------------------------------------
# Rather than brute-forcing a dense height x CRF grid, we first encode a SPARSE
# PROBE: a handful of (height, crf) points walking down the natural ABR
# diagonal (drop resolution + raise CRF together), spanning near-lossless to
# heavily degraded. We measure VMAF on these per clip, which reveals THIS
# clip's quality curve. Then each target is bracketed between two probe points
# and refined with a few interpolated encodes. This stays clip-adaptive (the
# curve is measured, not assumed) while costing far fewer encodes than a full
# grid. See module docstring + PROBE_DIAGONAL below.
#
# Each probe point is (height, crf). Ordered from highest to lowest quality.
PROBE_DIAGONAL: List[Tuple[int, int]] = [
    (1080, 20),
    (720, 26),
    (540, 30),
    (480, 34),
    (360, 38),
    (288, 41),
    (240, 44),
]

# Candidate heights/CRFs that refinement is allowed to choose from when
# interpolating within a bracket (the refinement won't invent arbitrary
# heights; it snaps to these standard rungs and to integer CRFs).
REFINE_HEIGHTS = [1080, 900, 720, 600, 540, 480, 420, 360, 312, 288, 264, 240, 216, 180]
REFINE_CRF_MIN, REFINE_CRF_MAX = 18, 51

# Refinement stops once achieved VMAF is within this many points of target.
# MUST be < 6 (1 JND) so adjacent levels stay perceptually distinct; 3 keeps a
# comfortable margin inside the JND.
VMAF_TOLERANCE = 3.0

# Max refinement encodes per target before accepting the closest so far. Caps
# the worst-case cost so a stubborn target can't balloon the encode count.
MAX_REFINE_STEPS = 3


# ----------------------------------------------------------------------------
# FFmpeg / ffprobe helpers
# ----------------------------------------------------------------------------

def check_ffmpeg() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            sys.exit(f"ERROR: {tool} not found on PATH. Install FFmpeg and retry.")


_LIBVMAF_AVAILABLE: Optional[bool] = None


def has_libvmaf() -> bool:
    """True if this ffmpeg build exposes the full libvmaf filter (real 0-100
    VMAF). Cached. Falls back to SSIM elsewhere if False."""
    global _LIBVMAF_AVAILABLE
    if _LIBVMAF_AVAILABLE is not None:
        return _LIBVMAF_AVAILABLE
    try:
        # encoding/errors explicit: subprocess text-decoding defaults to the
        # OS locale's preferred encoding, which is typically NOT UTF-8 on
        # Windows (unlike Linux/macOS, where this is a no-op) -- a stray
        # non-ASCII byte in ffmpeg's banner/filter-list output would
        # otherwise risk a UnicodeDecodeError. errors="replace" degrades
        # gracefully rather than crashing since we only regex-search this
        # output, not preserve it byte-for-byte.
        out = subprocess.run(["ffmpeg", "-hide_banner", "-filters"],
                             capture_output=True, text=True,
                             encoding="utf-8", errors="replace", check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        _LIBVMAF_AVAILABLE = False
        return False
    _LIBVMAF_AVAILABLE = bool(re.search(r"\blibvmaf\b", out))
    return _LIBVMAF_AVAILABLE


def get_height(path: Path) -> Optional[int]:
    """Source video height via ffprobe, or None if unknown."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=height", "-of", "json", str(path)],
            capture_output=True, text=True,
            encoding="utf-8", errors="replace", check=True).stdout
        return int(json.loads(out)["streams"][0]["height"])
    except Exception:
        return None


def get_fps(path: Path) -> float:
    """Average fps via ffprobe; 25.0 if unknown (used to frame-align metrics)."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=avg_frame_rate", "-of", "json", str(path)],
            capture_output=True, text=True,
            encoding="utf-8", errors="replace", check=True).stdout
        rate = json.loads(out)["streams"][0]["avg_frame_rate"]
        num, den = rate.split("/")
        return float(num) / float(den) if float(den) else 25.0
    except Exception:
        return 25.0


def degrade_filter(height: int, final_height: int = FINAL_HEIGHT) -> str:
    """Resolution-degradation filter: downscale to `height` (real detail loss),
    then upscale back to `final_height` (shared output grid). No blur/noise."""
    parts = [f"scale=-2:{min(final_height, height)}"]
    if min(final_height, height) != final_height:
        parts.append(f"scale=-2:{final_height}")
    return ",".join(parts)


def run_ffmpeg(cmd: List[str], dry_run: bool) -> str:
    printable = " ".join(cmd)
    if dry_run:
        print("  $", printable)
        return printable
    result = subprocess.run(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace")
    if result.returncode != 0:
        print(result.stdout)
        raise RuntimeError(f"ffmpeg failed (exit {result.returncode})")
    return printable


def encode(src: Path, dst: Path, height: int, crf: int, seed: int,
           dry_run: bool, threads: Optional[int] = None,
           final_height: int = FINAL_HEIGHT) -> str:
    """Re-encode src -> dst at the given degradation height and CRF
    (resolution + compression only)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-i", str(src),
        "-vf", degrade_filter(height, final_height),
        "-c:v", "libx264", "-crf", str(crf),
        "-preset", "medium", "-pix_fmt", "yuv420p",
        "-metadata", f"comment=vidipical_seed={seed}",
        "-an",  # drop audio: transmission-degradation study is visual-only
    ]
    if threads is not None:
        cmd += ["-threads", str(threads)]
    cmd.append(str(dst))
    return run_ffmpeg(cmd, dry_run)


# ----------------------------------------------------------------------------
# Quality measurement (libvmaf, SSIM fallback)
# ----------------------------------------------------------------------------

def _metric_lavfi(metric: str, fps: float) -> str:
    """Frame-aligned comparison graph. Degraded clips can differ from the
    source in frame count (if fps ever changes) and in exact WxH (scale -2
    rounding), both of which the ssim/libvmaf filters reject. Normalise both
    inputs to a common fps + timebase, then scale2ref the degraded stream to
    the reference's exact dimensions before comparison."""
    fps_i = max(1, round(fps))
    norm = f"fps={fps_i},settb=AVTB,setpts=N/({fps_i}*TB)"
    return (f"[0:v]{norm}[d0];[1:v]{norm}[r0];"
            f"[d0][r0]scale2ref[deg][ref];[deg][ref]{metric}")


def measure_quality(degraded: Path, reference: Path) -> Tuple[Optional[float], str]:
    """Return (score 0-100, metric_name). Uses libvmaf if available, else SSIM
    scaled to 0-100. Higher = closer to reference. Score is None on failure.

    n_threads: libvmaf's own per-frame computation defaults to n_threads=0
    (effectively single-threaded) if left unset in the filter string --
    leaving every other CPU core idle during an otherwise embarrassingly
    parallel per-frame metric. This is a SEPARATE thing from ffmpeg's
    general -threads option (which governs decode/filter-graph threading,
    not libvmaf's internal computation) -- unset, it silently costs a
    meaningful fraction of wall-clock across the many measurements a
    per-clip VMAF search performs. Explicitly parallelised across all
    available cores; this changes only speed, not the computed score."""
    fps = get_fps(reference)
    if has_libvmaf():
        n_threads = os.cpu_count() or 1
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-i", str(degraded), "-i", str(reference),
             "-lavfi", _metric_lavfi(f"libvmaf=n_threads={n_threads}", fps), "-f", "null", "-"],
            capture_output=True, text=True, encoding="utf-8", errors="replace")
        m = re.search(r"VMAF score:\s*([0-9.]+)", proc.stderr)
        return (float(m.group(1)) if m else None, "vmaf")
    else:
        # SSIM has no n_threads concept -- unaffected.
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-i", str(degraded), "-i", str(reference),
             "-lavfi", _metric_lavfi("ssim", fps), "-f", "null", "-"],
            capture_output=True, text=True, encoding="utf-8", errors="replace")
        m = re.search(r"All:\s*([0-9.]+)", proc.stderr)
        return (float(m.group(1)) * 100.0 if m else None, "ssim")


def _encode_measure(src: Path, height: int, crf: int, seed: int,
                    threads: Optional[int], workdir: Path,
                    cache: Optional["MeasurementCache"]) -> Optional[float]:
    """Encode (height, crf) to a scratch file, measure VMAF/SSIM, delete the
    scratch file, and return the score. Consults `cache` first -- on a cache hit
    nothing is encoded -- so an interrupted run resumes without redoing settings
    it already measured. Each fresh result is written to the cache immediately
    (atomic) for crash-safety. Never used in dry-run."""
    if cache is not None:
        hit = cache.get(height, crf)
        if hit is not None:
            return hit
    scratch = workdir / f"measure_h{height}_c{crf}.mp4"
    encode(src, scratch, height, crf, seed, False, threads)
    score, _ = measure_quality(scratch, src)
    try:
        scratch.unlink()
    except OSError:
        pass
    if cache is not None and score is not None:
        cache.put(height, crf, score)
    return score


# ----------------------------------------------------------------------------
# Per-clip VMAF-calibrated level search
# ----------------------------------------------------------------------------

@dataclass
class LevelResult:
    index: int                 # 0..n-1  (P0..Pn-1)
    target_vmaf: float
    height: int
    crf: int
    achieved_vmaf: Optional[float]
    metric: str                # "vmaf" | "ssim"
    off_target: bool           # True if |achieved-target| > VMAF_TOLERANCE
    output: str = ""


def _probe_points(src_height: Optional[int]) -> List[Tuple[int, int]]:
    """The coarse probe diagonal, skipping any rung that would upscale beyond
    the source height (no point probing 1080p on a 720p source)."""
    pts = [(h, c) for (h, c) in PROBE_DIAGONAL
           if src_height is None or h <= src_height]
    if not pts:
        pts = [min(PROBE_DIAGONAL, key=lambda hc: hc[0])]
    return pts


def _interp_setting(
    lo: Tuple[int, int, float], hi: Tuple[int, int, float], target: float,
) -> Tuple[int, int]:
    """Linearly interpolate a (height, crf) setting for `target` between two
    measured points lo=(h,c,vmaf) and hi=(h,c,vmaf) that bracket it (lo is the
    LOWER-quality/lower-VMAF point, hi the higher). Snaps height to the nearest
    REFINE_HEIGHTS rung and CRF to an integer in range. Because quality is
    monotonic along the ABR diagonal, interpolating both knobs together tracks
    the curve well enough for one-shot refinement."""
    lo_h, lo_c, lo_v = lo
    hi_h, hi_c, hi_v = hi
    span = (hi_v - lo_v)
    frac = 0.5 if abs(span) < 1e-6 else (target - lo_v) / span
    frac = max(0.0, min(1.0, frac))
    raw_h = hi_h + (lo_h - hi_h) * (1 - frac)   # toward lo_h as target drops
    raw_c = hi_c + (lo_c - hi_c) * (1 - frac)
    height = min(REFINE_HEIGHTS, key=lambda h: abs(h - raw_h))
    crf = int(round(max(REFINE_CRF_MIN, min(REFINE_CRF_MAX, raw_c))))
    return height, crf


def search_levels_for_clip(
    src: Path, targets: List[float], seed: int, dry_run: bool,
    threads: Optional[int], workdir: Path,
    reporter: Optional["ClipReporter"] = None,
    verbose: bool = False,
    cache: Optional["MeasurementCache"] = None,
) -> List[LevelResult]:
    """Coarse-probe + interpolated-refinement VMAF calibration, per clip.

    P0 (the first target / pristine anchor) is NOT searched -- it is encoded at
    FINAL_HEIGHT / P0_CRF and measured for the record.

    For the remaining targets:
      1. Encode the sparse PROBE_DIAGONAL once and measure VMAF -> this clip's
         quality curve (clip-adaptive: measured, not assumed).
      2. For each target, find the two probe points that bracket it, linearly
         interpolate a (height, crf), encode + measure that, and repeat up to
         MAX_REFINE_STEPS times until within VMAF_TOLERANCE (< 1 JND).
      3. Assign the target to the closest measurement seen (probe or refine).
    Refinement measurements are pooled, so a refine encode done for one target
    also improves the bracket for nearby targets. Cost is ~|probe| + a few per
    target, far below the full grid.
    """
    results: List[LevelResult] = []
    metric_default = "vmaf" if has_libvmaf() else "ssim"

    # --- P0 anchor (index 0) -------------------------------------------------
    metric = metric_default
    if reporter:
        reporter.step("encoding P0 anchor")
    if dry_run:
        encode(src, workdir / "P0_probe.mp4", FINAL_HEIGHT, P0_CRF, seed, dry_run, threads)
        p0_vmaf = None
    else:
        p0_vmaf = _encode_measure(src, FINAL_HEIGHT, P0_CRF, seed, threads, workdir, cache)
    results.append(LevelResult(
        index=0, target_vmaf=targets[0], height=FINAL_HEIGHT, crf=P0_CRF,
        achieved_vmaf=p0_vmaf, metric=metric,
        off_target=(p0_vmaf is not None and abs(p0_vmaf - targets[0]) > VMAF_TOLERANCE),
    ))

    if dry_run:
        # Can't measure; emit nominal probe-diagonal points so structure shows.
        pts = _probe_points(get_height(src))
        for i, tgt in enumerate(targets[1:], start=1):
            h, c = pts[min(len(pts) - 1, int((1 - tgt / 100) * len(pts)))]
            results.append(LevelResult(i, tgt, h, c, None, metric_default, False))
        return results

    src_height = get_height(src)

    # --- 1. Coarse probe -----------------------------------------------------
    # measured: list of (height, crf, vmaf), kept sorted by vmaf descending.
    measured: List[Tuple[int, int, float]] = []
    seen_settings = set()
    for (h, c) in _probe_points(src_height):
        if reporter:
            reporter.step(f"probe h={h} crf={c}")
        v = _encode_measure(src, h, c, seed, threads, workdir, cache)
        seen_settings.add((h, c))
        if v is not None:
            measured.append((h, c, v))
        if verbose:
            print(f"  [{src.stem}] probe h={h} crf={c} -> "
                  + (f"{metric}={v:.1f}" if v is not None else "n/a"), file=sys.stderr)

    def _measure_setting(h: int, c: int) -> Optional[float]:
        """Encode+measure a refinement setting (deduped), pooling into measured."""
        if (h, c) in seen_settings:
            for mh, mc, mv in measured:
                if (mh, mc) == (h, c):
                    return mv
            return None
        seen_settings.add((h, c))
        v = _encode_measure(src, h, c, seed, threads, workdir, cache)
        if v is not None:
            measured.append((h, c, v))
        return v

    # --- 2 & 3. Refine + assign each remaining target ------------------------
    # for i, tgt in enumerate(targets[1:], start=1):
    for i, tgt in enumerate(targets, start=1):
        if not measured:
            results.append(LevelResult(i, tgt, min(h for h, _ in PROBE_DIAGONAL),
                                       REFINE_CRF_MAX, None, metric, True))
            continue

        for _ in range(MAX_REFINE_STEPS):
            best = min(measured, key=lambda hcv: abs(hcv[2] - tgt))
            if abs(best[2] - tgt) <= VMAF_TOLERANCE:
                break  # already within tolerance, no need to refine further

            # Bracket the target between the closest point above and below it.
            above = [m for m in measured if m[2] >= tgt]   # higher quality
            below = [m for m in measured if m[2] < tgt]    # lower quality
            if above and below:
                hi = min(above, key=lambda m: m[2])        # just above target
                lo = max(below, key=lambda m: m[2])        # just below target
            elif above:                                    # target below all -> push down
                hi = min(above, key=lambda m: m[2])
                lo = (min(REFINE_HEIGHTS), REFINE_CRF_MAX, max(0.0, hi[2] - 20))
            else:                                          # target above all -> push up
                lo = max(below, key=lambda m: m[2])
                hi = (FINAL_HEIGHT, REFINE_CRF_MIN, min(100.0, lo[2] + 20))

            h, c = _interp_setting(lo, hi, tgt)
            if reporter:
                reporter.step(f"refine P{i} (target {tgt:g}) h={h} crf={c}")
            v = _measure_setting(h, c)
            if verbose and v is not None:
                print(f"  [{src.stem}] refine P{i} (target {tgt:g}): "
                      f"h={h} crf={c} -> {metric}={v:.1f}", file=sys.stderr)
            if v is None:
                break

        h, c, v = min(measured, key=lambda hcv: abs(hcv[2] - tgt))
        results.append(LevelResult(
            index=i, target_vmaf=tgt, height=h, crf=c, achieved_vmaf=v,
            metric=metric, off_target=abs(v - tgt) > VMAF_TOLERANCE,
        ))

    return results


# ----------------------------------------------------------------------------
# Fixed (no-search) ladder: nominal res+CRF rungs, measure-and-report only
# ----------------------------------------------------------------------------

# Used with --no-search: a hand-set resolution+CRF ladder spanning pristine to
# severe. VMAF is still measured and logged (so you can hand-tune), but no
# search is performed. Ten rungs to match the default 10 targets.
FIXED_LADDER: List[Tuple[int, int]] = [
    (1080, 18), (1080, 26), (720, 28), (720, 32), (540, 32),
    (480, 34), (360, 36), (360, 40), (288, 42), (240, 44),
]


def fixed_levels_for_clip(src: Path, seed: int, dry_run: bool,
                          threads: Optional[int], workdir: Path,
                          reporter: Optional["ClipReporter"] = None,
                          cache: Optional["MeasurementCache"] = None,
                          ladder: Optional[List[Tuple[int, int]]] = None) -> List[LevelResult]:
    """Encode the fixed ladder and measure VMAF for each rung (no search).
    `ladder` defaults to the full 10-rung pilot FIXED_LADDER; pass the
    ACTUAL_LEVEL_INDICES subset for --mode actual (see process())."""
    ladder = FIXED_LADDER if ladder is None else ladder
    results = []
    metric = "vmaf" if has_libvmaf() else "ssim"
    for i, (h, c) in enumerate(ladder):
        if reporter:
            reporter.step(f"P{i} h={h} crf={c}")
        if dry_run:
            encode(src, workdir / f"fixed_P{i}.mp4", h, c, seed, dry_run, threads)
            v = None
        else:
            v = _encode_measure(src, h, c, seed, threads, workdir, cache)
        results.append(LevelResult(i, float("nan"), h, c, v, metric, False))
    return results


# ----------------------------------------------------------------------------
# Main processing
# ----------------------------------------------------------------------------

def list_inputs(input_path: Path) -> List[Path]:
    if input_path.is_file():
        return [input_path]
    return sorted(p for p in input_path.rglob("*") if p.suffix.lower() in VIDEO_EXTS)


def process(args) -> None:
    check_ffmpeg()

    if not has_libvmaf():
        print("  WARNING: this ffmpeg build has no libvmaf filter -- calibration "
              "will use SSIM (scaled 0-100) as a fallback proxy. Install an "
              "ffmpeg built with --enable-libvmaf for true VMAF.", file=sys.stderr)

    inputs = list_inputs(Path(args.input))
    if not inputs:
        sys.exit(f"No video files found in {args.input}")

    # --mode actual reuses the EXACT pilot settings at indices
    # ACTUAL_LEVEL_INDICES (L0=P0, L1=P5, L2=P7, L3=P9) -- not new,
    # separately-tuned numbers -- so results at a shared level (e.g. L1
    # and pilot P5) are directly comparable, not just similarly named.
    # An explicit --targets always overrides regardless of mode (manual
    # override wins, matching the pre-existing --targets-vs-DEFAULT_TARGETS
    # precedence).
    if args.targets:
        targets = args.targets
    elif args.mode == "actual":
        targets = [DEFAULT_TARGETS[i] for i in ACTUAL_LEVEL_INDICES]
    else:
        targets = DEFAULT_TARGETS

    active_ladder = ([FIXED_LADDER[i] for i in ACTUAL_LEVEL_INDICES]
                     if args.mode == "actual" else FIXED_LADDER)
    level_prefix = "L" if args.mode == "actual" else "P"

    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)

    n_jobs = max(1, args.jobs)
    threads_per_job = args.threads_per_job
    if threads_per_job is None and n_jobs > 1:
        threads_per_job = max(1, (os.cpu_count() or 4) // n_jobs)

    metric_default = "vmaf" if has_libvmaf() else "ssim"
    cache_dir: Optional[Path] = None
    if not args.no_cache and not args.dry_run:
        cache_dir = Path(args.cache_dir) if args.cache_dir else (out_root / "_cache")
        cache_dir.mkdir(parents=True, exist_ok=True)

    mode = "fixed ladder (no search)" if args.no_search else "VMAF auto-search"
    n_levels = len(active_ladder) if args.no_search else len(targets)
    ladder_desc = (f"{len(active_ladder)} fixed rungs" if args.no_search
                   else "targets: " + " ".join(map(str, targets)))
    print(f"Found {len(inputs)} clip(s). Mode: {mode} [{args.mode}, "
          f"{level_prefix}0-{level_prefix}{n_levels - 1}]. {ladder_desc}.")
    print(f"Output -> {out_root}. Workers: {n_jobs}"
          + (f", {threads_per_job} ffmpeg thread(s) each" if threads_per_job else ""))
    if cache_dir:
        print(f"Resume cache: {cache_dir}  (re-running skips already-measured "
              "encodes; delete it or pass --no-cache for a clean run).")

    manifest_lock = threading.Lock()
    all_records: List[dict] = []
    overall = OverallProgress(len(inputs))

    def process_clip(src: Path) -> None:
        stem = src.stem
        t0 = time.time()
        reporter = ClipReporter(stem, sequential=(n_jobs == 1))
        cache = (MeasurementCache(cache_dir, stem, src, metric_default)
                 if cache_dir else None)
        if cache is not None and cache.entries:
            reporter.step(f"resuming from cache "
                          f"({len(cache.entries)} measurement(s) reused)")
        with tempfile.TemporaryDirectory() as td:
            workdir = Path(td)
            if args.no_search:
                levels = fixed_levels_for_clip(src, args.seed, args.dry_run,
                                               threads_per_job, workdir,
                                               reporter=reporter, cache=cache,
                                               ladder=active_ladder)
            else:
                levels = search_levels_for_clip(
                    src, targets, args.seed, args.dry_run,
                    threads_per_job, workdir,
                    reporter=reporter, verbose=args.verbose, cache=cache)

        # Encode the final chosen levels to their permanent output paths.
        records = []
        for lvl in levels:
            reporter.step(f"encoding final {level_prefix}{lvl.index}")
            dst = out_root / f"{level_prefix}{lvl.index}" / f"{stem}.mp4"
            encode(src, dst, lvl.height, lvl.crf, args.seed, args.dry_run,
                   threads_per_job)
            lvl.output = str(dst)
            flag = "  WARNING off-target" if lvl.off_target else ""
            if lvl.index == 0:
                tgt = f"{level_prefix}0/anchor"
            elif lvl.target_vmaf != lvl.target_vmaf:  # NaN (fixed mode)
                tgt = "fixed"
            else:
                tgt = f"target {lvl.target_vmaf:g}"
            ach = f"{lvl.achieved_vmaf:.1f}" if lvl.achieved_vmaf is not None else "n/a"
            reporter.break_line()
            print(f"  [{stem}] {level_prefix}{lvl.index}: h={lvl.height} crf={lvl.crf} "
                  f"({tgt}) -> {lvl.metric}={ach}{flag}")
            records.append({
                "clip": stem, "level": f"{level_prefix}{lvl.index}",
                "target_vmaf": (None if lvl.target_vmaf != lvl.target_vmaf else lvl.target_vmaf),
                "achieved_vmaf": lvl.achieved_vmaf, "metric": lvl.metric,
                "height": lvl.height, "crf": lvl.crf,
                "off_target": lvl.off_target, "output": lvl.output,
            })

        reporter.done()
        with manifest_lock:
            all_records.extend(records)
        overall.clip_done(stem, time.time() - t0)

    if n_jobs == 1:
        for src in inputs:
            process_clip(src)
    else:
        with ThreadPoolExecutor(max_workers=n_jobs) as pool:
            list(pool.map(process_clip, inputs))

    manifest_path = out_root / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump({
            "mode": args.mode,
            "seed": args.seed,
            "scope": "transmission-time (resolution + compression only)",
            "metric": "vmaf" if has_libvmaf() else "ssim_fallback",
            "targets": (None if args.no_search else targets),
            "final_height": FINAL_HEIGHT,
            "records": sorted(all_records, key=lambda r: (r["clip"], r["level"])),
        }, f, indent=2)

    # Calibration summary: how close did achieved VMAF land to target, per level?
    if not args.dry_run and not args.no_search:
        print("\nCalibration summary (achieved VMAF per level, across clips):", file=sys.stderr)
        by_level: dict = {}
        for r in all_records:
            if r["achieved_vmaf"] is not None:
                by_level.setdefault(r["level"], []).append(r["achieved_vmaf"])
        for level in sorted(by_level.keys(), key=lambda s: int(s[1:])):
            vals = by_level[level]
            mean = sum(vals) / len(vals)
            spread = max(vals) - min(vals)
            print(f"  {level}: mean {mean:.1f}, range {min(vals):.1f}-{max(vals):.1f} "
                  f"(spread {spread:.1f}, n={len(vals)})", file=sys.stderr)

    print(f"\nDone. {len(all_records)} output(s). Manifest: {manifest_path}")


def parse_args():
    p = argparse.ArgumentParser(
        description="VidEpiCal transmission-time, VMAF-calibrated degradation pipeline "
                    "(resolution + compression only).")
    p.add_argument("--input", required=True,
                   help="Source clip file or directory of clips.")
    p.add_argument("--output", required=True, help="Output root directory.")
    p.add_argument("--mode", choices=["pilot", "actual"], default="actual",
                   help="'pilot' (default): full 10-level P0-P9 ladder, "
                        f"DEFAULT_TARGETS={DEFAULT_TARGETS} / all 10 "
                        "FIXED_LADDER rungs -- unchanged existing behaviour. "
                        "'actual': the agreed 4-level main-study ladder, "
                        "L0-L3, reusing the EXACT pilot settings at indices "
                        f"{ACTUAL_LEVEL_INDICES} (L0=P0, L1=P5, L2=P7, L3=P9) "
                        "-- not new, separately-tuned numbers -- so a level "
                        "shared with the pilot (e.g. L1 vs pilot P5) is "
                        "directly comparable, not just similarly named. "
                        "An explicit --targets always overrides this "
                        "regardless of --mode.")
    p.add_argument("--targets", type=float, nargs="+", default=None, metavar="V",
                   help="VMAF target ladder (first value = pristine anchor). "
                        "Overrides --mode's default target list entirely if "
                        f"given. Pilot mode default: {DEFAULT_TARGETS}; "
                        "actual mode default: the "
                        f"{len(ACTUAL_LEVEL_INDICES)}-value subset at indices "
                        f"{ACTUAL_LEVEL_INDICES}. The first value is the "
                        "pristine anchor and is encoded at the near-lossless "
                        "P0/L0 settings rather than searched.")
    p.add_argument("--no-search", action="store_true",
                   help="Skip the per-clip VMAF search; use the fixed nominal "
                        "resolution+CRF ladder instead. VMAF is still measured "
                        "and logged so you can hand-tune.")
    p.add_argument("--seed", type=int, default=1234,
                   help="Seed recorded in output metadata for reproducibility.")
    p.add_argument("--dry-run", action="store_true",
                   help="Print actions without executing ffmpeg.")
    p.add_argument("--jobs", type=int, default=4, metavar="N",
                   help="Number of clips to process concurrently (default: 1). "
                        "The per-clip search is the expensive part; parallelise "
                        "across clips. Try 4 on a 10-core/16-thread machine.")
    p.add_argument("--threads-per-job", type=int, default=None, metavar="N",
                   help="libx264 -threads per ffmpeg process. Default: auto-split "
                        "os.cpu_count() // jobs when --jobs>1.")
    p.add_argument("--verbose", action="store_true",
                   help="Print each grid candidate's measured VMAF during search.")
    p.add_argument("--cache-dir", default=None, metavar="DIR",
                   help="Directory for per-clip resume caches of measured VMAF "
                        "scores (one JSON per clip). Default: <output>/_cache. An "
                        "interrupted run resumes from here, skipping any encode "
                        "whose VMAF was already measured. Safe across --targets "
                        "changes (caches are keyed by height+crf, not by level).")
    p.add_argument("--no-cache", action="store_true",
                   help="Disable the resume cache: never read or write measured "
                        "VMAF scores, so every run measures from scratch.")
    return p.parse_args()


if __name__ == "__main__":
    process(parse_args())