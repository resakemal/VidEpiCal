#!/usr/bin/env python3
"""
compute_dimensions.py
=====================
VidEpiCal: ALL calibration dimensions from a single PIU JSONL source.

This unifies what were three separate scripts
text-derived metrics into one PIU-grounded pipeline. The four
"text" dimensions are no longer computed from spaCy surface statistics on
raw captions -- they are computed DIRECTLY from Propositional Information
Units (PIUs), the same atomic-claim representation Factual Accuracy already
uses. This removes the confound that dogged the spaCy versions (raw-text
proxies conflate claim survival, specificity, and hedging) and makes the
four dimensions coherent projections of one claim inventory.

WHY PIU-BASED
-------------
Each PIU is one atomic claim carrying: `category` (literal vs
figurative/subjective/affective), `modality` (visual/audio), `head_noun`
(for WordNet specificity), `hedged` (a boolean, no regex/parse guessing),
and `source_sentence_id` (for the density denominator). That gives every
dimension its intended construct instead of a text-shape approximation:

  - Detail Density        : count of literal PIUs / count of distinct
                            source sentences containing >=1 literal PIU.
                            (This exact denominator is specified in the PIU
                            extractor's own schema docstring -- a caption
                            with many purely-figurative sentences isn't
                            penalised by a denominator counting sentences
                            that contribute zero literal content.)
  - Specificity Gradient  : mean WordNet min_depth() of the `head_noun`
                            over literal PIUs. Deeper synset = more
                            specific. Computed on the head noun the
                            extractor already surfaced, so no second NLP
                            pass and no noun-chunk heads from hedging
                            boilerplate leaking in.
  - Hedging Frequency     : hedged literal PIUs / total literal PIUs, read
                            straight from the `hedged` boolean. Because
                            PIUs are extracted per (clip, level)
                            independently, the level's literal PIUs already
                            ARE the surviving claims -- so this is a
                            survivor-denominated rate by construction, which
                            is what dissolves the inverted-U artefact
                            (hedge counts falling at high degradation only
                            because claims graduated to removal).
  - Description Length     : raw alphabetic token count of the ORIGINAL
                            caption text. This is the one dimension PIUs
                            cannot supply (a normalised claim inventory has
                            thrown raw length away), so the caption text is
                            JOINED BACK from the inference JSONL by
                            (clip, level, source). It is reported as a
                            descriptive CONTROL, not a calibration
                            dimension: length can drop from good claim-
                            dropping OR bad under-description, and can rise
                            from verbose hedging, so it is confounded on its
                            own and only used to sanity-check the claim-
                            level metrics (e.g. catch "verbose hedging"
                            where length stays high while Detail Density
                            falls).

  - Factual Accuracy (+ recall, justified/unjustified omission,
    figurative_token_share) : NOT reimplemented. Imported verbatim from
                            compute_factual_accuracy.py (NLI entailment
                            against H(c,q) / H(c,0) human references). Keep
                            that module on PYTHONPATH / in the same dir.

VISUAL-ONLY BY DEFAULT
----------------------
VidEpiCal's degradation axis is visual-only, and the extractor tags audio
claims precisely so they can be excluded (audio isn't verifiable against a
visual degradation ladder, and audio claims appear even for silent clips).
So the four dimensions count `modality == "visual"` literal PIUs by
default; pass --include-audio to count audio literal PIUs too.

INPUT
-----
--piu-jsonl : the run_piu_extraction.py output. One JSON record per
              (clip, level, source), with a `pius` list per the extractor
              schema. `source` is a VLM model name, or "human_reference_q"
              / "human_reference_p0" for the human references.

--inference-jsonl (optional but recommended) : the nested
              {video_id, degradations:{level:{model:caption}}} file, used
              ONLY to join raw caption text for the Description Length
              control. Without it, Description Length is left null and the
              other three dimensions + Factual Accuracy are unaffected.

OUTPUT
------
<out>/calibration_dimensions.csv : one row per (clip, level, source) for
              the four dimensions (every source, VLM and human).
<out>/factual_accuracy.csv       : Factual Accuracy rows (VLM sources
              only; needs NLI, only written if --with-factual-accuracy).
Charts (unless --no-charts):
  calibration_dimensions.png : 4 panels, human vs each VLM per dimension.
  combined_overlay.png       : 6 panels, the 4 dimensions + FA + recall
                               (only if factual accuracy was computed).

Setup:
    pip install nltk matplotlib --break-system-packages
    python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"
    # Factual Accuracy additionally needs: transformers torch
"""

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
import pandas as pd

# ----------------------------------------------------------------------------
# PIU category / modality constants (mirror the extractor + FA module)
# ----------------------------------------------------------------------------
LITERAL = "literal"
NON_LITERAL_CATEGORIES = {
    "figurative_restatement", "subjective_evaluation", "inferred_affective",
}
HUMAN_SOURCE = "human_reference"

# The four calibration dimensions this module owns (Factual Accuracy is
# imported, not computed here).
# CALIB_DIMS = [
#     "detail_density", "specificity_gradient", "hedging_frequency", "token_count",
# ]
CALIB_DIMS = [
    "detail_density", "specificity_gradient", "hedging_frequency",
]


# ============================================================================
# Loading
# ============================================================================

def load_piu_records(path: Path) -> list[dict]:
    """Load the run_piu_extraction.py JSONL. One record per
    (clip, level, source), each with a `pius` list. Malformed lines are
    skipped with a warning rather than aborting the whole run."""
    records = []
    with open(path) as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"WARNING: skipping malformed line {line_no} in {path}: {e}",
                      file=sys.stderr)
    return records


def load_caption_lengths(inference_jsonl: Path | None) -> dict:
    """Join raw caption text from the nested inference JSONL, keyed by
    (clip, level, source=model), and return {(clip, level, source):
    token_count}. token_count is the number of alphabetic whitespace
    tokens -- a deliberately simple, dependency-free tokenizer, since this
    is a control dimension, not a headline metric.

    Human-reference sources (human_reference_q / human_reference_p0) are
    NOT present in the inference JSONL (they come from the annotations
    file), so their Description Length is left null -- the human curve on
    the Length panel is expected to be sparse/absent, which is fine because
    Length is a control on model verbosity, not a human calibration target.

    Returns {} if no inference file is supplied."""
    if inference_jsonl is None:
        return {}
    lengths = {}
    n_records = 0
    with open(inference_jsonl) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            n_records += 1
            clip = rec["video_id"]
            for level, model_captions in rec["degradations"].items():
                # print(model_captions)
                for model_name, caption in model_captions.items():
                    if model_name.endswith('__prompt_vcap') \
                    and isinstance(caption, dict) \
                    and "vcap_stage2_description" in caption:
                        caption = caption["vcap_stage2_description"]
                    assert isinstance(caption, str)
                    lengths[(clip, level, model_name)] = _token_count(caption)
    print(f"Joined caption lengths for {len(lengths)} (clip, level, source) "
          f"caption(s) from {n_records} inference record(s) in {inference_jsonl}")
    return lengths


def _token_count(text: str) -> int:
    """Alphabetic-token count of a raw caption string. Simple by design:
    Description Length is a control, so a whitespace/alpha tokenizer is
    sufficient and keeps this module free of a spaCy dependency."""
    if not text:
        return 0
    return sum(1 for tok in re.findall(r"[^\W\d_]+", text, flags=re.UNICODE))


# ============================================================================
# PIU filtering
# ============================================================================

def select_pius(record: dict, include_audio: bool = False) -> list[dict]:
    """The literal PIUs of a record, filtered to visual modality unless
    include_audio is set. Empty list if the record is None or has no PIUs.

    This is the single choke point where the "which claims count" policy
    lives, so Detail Density, Specificity Gradient and Hedging Frequency
    all operate on exactly the same claim set (they are three projections
    of ONE inventory, by construction)."""
    if record is None:
        return []
    out = []
    for p in record.get("pius", []):
        if p.get("category") != LITERAL:
            continue
        if not include_audio and p.get("modality") == "audio":
            continue
        out.append(p)
    return out


def figurative_token_share(record: dict) -> float | None:
    """Fraction of ALL PIUs in a record that are non-literal (diagnostic
    for confident non-literal language under degradation). None if the
    record has zero PIUs (undefined, not zero)."""
    if record is None:
        return None
    pius = record.get("pius", [])
    if not pius:
        return None
    n_non_literal = sum(1 for p in pius if p.get("category") in NON_LITERAL_CATEGORIES)
    return n_non_literal / len(pius)


# ============================================================================
# WordNet specificity (lazy-loaded)
# ============================================================================

class SpecificityLookup:
    """Thin WordNet wrapper for head-noun synset depth. Lazily imports
    nltk.wordnet so a caller who only wants density/hedging (no WordNet)
    doesn't pay the import. Caches per head noun -- head nouns repeat
    heavily across levels and clips."""

    def __init__(self):
        from nltk.corpus import wordnet as wn
        self.wn = wn
        self._cache: dict[str, float | None] = {}

    def depth(self, head_noun: str | None) -> float | None:
        if not head_noun:
            return None
        key = head_noun.lower()
        if key in self._cache:
            return self._cache[key]
        synsets = self.wn.synsets(key, pos=self.wn.NOUN)
        depth = synsets[0].min_depth() if synsets else None
        self._cache[key] = depth
        return depth


# ============================================================================
# The four calibration dimensions, per record
# ============================================================================

def compute_record_dimensions(record: dict, spec: "SpecificityLookup | None",
                              caption_lengths: dict,
                              include_audio: bool = False) -> dict:
    """Compute the four calibration dimensions for one (clip, level,
    source) PIU record.

      detail_density       : |literal PIUs| / |distinct source sentences
                             with >=1 literal PIU|  (None if no literal PIUs)
      specificity_gradient : mean WordNet min_depth over literal head nouns
                             (None if spec is None or no depths resolved)
      hedging_frequency    : hedged literal PIUs / literal PIUs
                             (None if no literal PIUs)
      token_count          : joined raw caption length (None if not joinable
                             -- e.g. human references, or no inference file)

    Note detail_density / hedging_frequency are None (not 0) when there are
    zero literal PIUs: "asserted no literal claims" is off the scale these
    ratios measure, not a floor value -- mirrors the FA module's treatment
    of undefined precision."""
    lit = select_pius(record, include_audio=include_audio)
    n_lit = len(lit)

    # --- Detail Density -----------------------------------------------------
    if n_lit:
        sent_ids = {p.get("source_sentence_id") for p in lit
                    if p.get("source_sentence_id") is not None}
        n_sent = len(sent_ids) if sent_ids else 1  # guard: all ids null
        detail_density = n_lit / n_sent
    else:
        detail_density = None

    # --- Specificity Gradient ----------------------------------------------
    specificity_gradient = None
    if spec is not None and n_lit:
        depths = [d for d in (spec.depth(p.get("head_noun")) for p in lit)
                  if d is not None]
        specificity_gradient = sum(depths) / len(depths) if depths else None

    # --- Hedging Frequency --------------------------------------------------
    if n_lit:
        n_hedged = sum(1 for p in lit if p.get("hedged"))
        hedging_frequency = n_hedged / n_lit
    else:
        hedging_frequency = None

    # --- Description Length (control, joined from inference JSONL) -----------
    key = (record["clip"], record["level"], record["source"])
    token_count = caption_lengths.get(key)  # None if human ref / no join

    return {
        "clip": record["clip"],
        "level": record["level"],
        "source": record["source"],
        "n_literal_pius": n_lit,
        "detail_density": _round(detail_density),
        "specificity_gradient": _round(specificity_gradient),
        "hedging_frequency": _round(hedging_frequency),
        "token_count": token_count,
        "figurative_token_share": _round(figurative_token_share(record)),
        "reference_fallback": record.get("reference_fallback"),
    }


def _round(x, ndigits: int = 4):
    return round(x, ndigits) if isinstance(x, (int, float)) else x


def compute_all_dimensions(records: list[dict], caption_lengths: dict,
                           include_audio: bool = False,
                           with_specificity: bool = True) -> list[dict]:
    """Compute the four calibration dimensions for EVERY PIU record (VLM
    and human sources alike, so the human reference curves are available
    for the overlay). Sorted by (clip, source, numeric level)."""
    spec = SpecificityLookup() if with_specificity else None
    rows = [compute_record_dimensions(r, spec, caption_lengths, include_audio)
            for r in records]

    def level_key(lvl: str):
        m = re.search(r"\d+", lvl)
        return int(m.group()) if m else 0

    rows.sort(key=lambda r: (r["clip"], r["source"], level_key(r["level"])))
    return rows


# ============================================================================
# Human / VLM split (for charting)
# ============================================================================

def split_sources(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Partition dimension rows into (human_rows, vlm_rows). Human rows are
    the human reference source; everything else is a VLM."""
    human, vlm = [], []
    for r in rows:
        if r["source"] == HUMAN_SOURCE:
            human.append(r)
        else:
            vlm.append(r)
    return human, vlm


# ============================================================================
# Charts
# ============================================================================

def _levels_sorted(rows):
    return sorted({r["level"] for r in rows},
                  key=lambda lvl: int(re.search(r"\d+", lvl).group()))


def _mean_by_level(rows, dim, levels, filter_fn=None):
    agg = defaultdict(list)
    for r in rows:
        if filter_fn is not None and not filter_fn(r):
            continue
        v = r.get(dim)
        # if v is not None:
        if pd.notna(v):
            agg[r["level"]].append(v)
    return [(sum(agg[l]) / len(agg[l]) if agg[l] else None) for l in levels]


DIM_TITLES = {
    "detail_density": "Detail Density\n(literal PIUs / sentences w/ >=1 literal PIU)",
    "specificity_gradient": "Specificity Gradient\n(mean WordNet depth of literal head nouns)",
    "hedging_frequency": "Hedging Frequency\n(hedged literal PIUs / literal PIUs)",
    "token_count": "Description Length [control]\n(raw caption token count)",
}


def build_dimensions_figure(human_rows, vlm_rows):
    """4-panel human-vs-VLM overlay on the four PIU calibration dimensions.
    Human (merged p0+q) mean line in crimson; one mean line per VLM
    source. Description Length shows only VLM lines when human lengths
    weren't joined (expected)."""
    import matplotlib.pyplot as plt

    levels = _levels_sorted(human_rows or vlm_rows)
    vlm_sources = sorted({r["source"] for r in vlm_rows})
    cmap = plt.get_cmap("tab10")
    src_colors = {s: cmap((i + 1) % 10) for i, s in enumerate(vlm_sources)}

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes = axes.flatten()

    for ax, dim in zip(axes, CALIB_DIMS):
        hmeans = _mean_by_level(human_rows, dim, levels)
        pts = [(i, m) for i, m in enumerate(hmeans) if m is not None]
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts],
                    marker="o", linewidth=3, color="crimson", label="human (mean)")
        for src in vlm_sources:
            vmeans = _mean_by_level(vlm_rows, dim, levels,
                                    filter_fn=lambda r, s=src: r["source"] == s)
            pts = [(i, m) for i, m in enumerate(vmeans) if m is not None]
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts],
                        marker="s", linewidth=2, color=src_colors[src],
                        label=f"{src} (mean)")
        ax.set_title(DIM_TITLES[dim], fontsize=10)
        ax.set_xlabel(f"Quality level ({levels[0]}=pristine -> "
                      f"{levels[-1]}=most degraded)", fontsize=9)
        ax.set_xticks(range(len(levels)))
        ax.set_xticklabels(levels, rotation=45 if len(levels) > 5 else 0)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    fig.suptitle(
        "VidEpiCal calibration dimensions (PIU-based)\n"
        "red = human reference, colored = each VLM; the gap is the "
        "calibration signal. Length is a control, not a target.",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return fig


def build_combined_overlay_figure(human_rows, vlm_rows, fa_rows):
    """6-panel figure: the 4 PIU dimensions + Factual Accuracy (with the
    model-independent degradation ceiling) + Recall. fa_rows is the output
    of compute_factual_accuracy.compute_all_factual_accuracy."""
    import matplotlib.pyplot as plt

    levels = _levels_sorted(human_rows or vlm_rows)
    vlm_sources = sorted({r["source"] for r in vlm_rows})
    cmap = plt.get_cmap("tab10")
    src_colors = {s: cmap((i + 1) % 10) for i, s in enumerate(vlm_sources)}

    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    axes = axes.flatten()

    # Panels 1-4: the four PIU dimensions.
    piu_dimensions_count = len(CALIB_DIMS)
    # for ax, dim in zip(axes[:4], CALIB_DIMS):
    for ax, dim in zip(axes[:piu_dimensions_count], CALIB_DIMS):
        hmeans = _mean_by_level(human_rows, dim, levels)
        pts = [(i, m) for i, m in enumerate(hmeans) if m is not None]
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts],
                    marker="o", linewidth=3, color="crimson", label="human (mean)")
        for src in vlm_sources:
            vmeans = _mean_by_level(vlm_rows, dim, levels,
                                    filter_fn=lambda r, s=src: r["source"] == s)
            pts = [(i, m) for i, m in enumerate(vmeans) if m is not None]
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts],
                        marker="s", linewidth=2, color=src_colors[src], label=f"{src} (mean)")
        ax.set_title(DIM_TITLES[dim], fontsize=10)
        ax.set_xticks(range(len(levels)))
        ax.set_xticklabels(levels, rotation=45 if len(levels) > 5 else 0)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    fa_levels = _levels_sorted(fa_rows) if fa_rows else levels
    fa_sources = sorted({r["source"] for r in fa_rows}) if fa_rows else []

    # Panel 5: Factual Accuracy + model-independent ceiling.
    # ax = axes[4]
    ax = axes[piu_dimensions_count]
    ceiling = [1 - m if m is not None else None
               for m in _mean_by_level(fa_rows, "justified_omission_rate", fa_levels)]
    pts = [(i, c) for i, c in enumerate(ceiling) if c is not None]
    if pts:
        ax.plot([p[0] for p in pts], [p[1] for p in pts],
                linestyle="--", linewidth=2, color="black",
                label="ceiling (1 - justified omission)")
    for src in fa_sources:
        means = _mean_by_level(fa_rows, "factual_accuracy", fa_levels,
                               filter_fn=lambda r, s=src: r["source"] == s)
        pts = [(i, m) for i, m in enumerate(means) if m is not None]
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts],
                    marker="s", linewidth=2, color=src_colors.get(src, "gray"),
                    label=f"{src} (mean)")
    ax.set_title("Factual Accuracy\n(+ model-independent ceiling)", fontsize=10)
    ax.set_xticks(range(len(fa_levels)))
    ax.set_xticklabels(fa_levels, rotation=45 if len(fa_levels) > 5 else 0)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Panel 6: Recall.
    # ax = axes[5]
    ax = axes[piu_dimensions_count + 1]
    for src in fa_sources:
        means = _mean_by_level(fa_rows, "recall", fa_levels,
                               filter_fn=lambda r, s=src: r["source"] == s)
        pts = [(i, m) for i, m in enumerate(means) if m is not None]
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts],
                    marker="s", linewidth=2, color=src_colors.get(src, "gray"),
                    label=f"{src} (mean)")
    ax.set_title("Recall\n(H(c,q) claims retained by V)", fontsize=10)
    ax.set_xticks(range(len(fa_levels)))
    ax.set_xticklabels(fa_levels, rotation=45 if len(fa_levels) > 5 else 0)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.suptitle(
        "VidEpiCal: all calibration dimensions from PIUs\n"
        "(red = human, colored = each VLM, black dashed = degradation-"
        "severity ceiling on FA)",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return fig


# ============================================================================
# Orchestration (importable)
# ============================================================================

def run(piu_jsonl: Path, output_path: Path,
        inference_jsonl: Path | None = None,
        include_audio: bool = False,
        with_specificity: bool = True,
        with_factual_accuracy: bool = False,
        make_charts: bool = True,
        nli_model: str = "microsoft/deberta-large-mnli",
        entailment_threshold: float = 0.5,
        batch_size: int = 32,
        device: str = "auto",
        dtype: str = "auto") -> dict:
    """End-to-end: compute the four PIU dimensions (+ optionally Factual
    Accuracy), write CSVs, and (optionally) charts. Returns a dict of the
    in-memory results so a notebook can display figures inline instead of
    only reading the PNGs. This is the function the CLI wraps and the one
    to import from notebooks/evaluate_videpical.ipynb."""
    output_path.mkdir(parents=True, exist_ok=True)

    records = load_piu_records(piu_jsonl)
    print(f"Loaded {len(records)} PIU record(s) from {piu_jsonl}")

    caption_lengths = load_caption_lengths(inference_jsonl)

    dim_rows = compute_all_dimensions(
        records, caption_lengths,
        include_audio=include_audio, with_specificity=with_specificity)
    human_rows, vlm_rows = split_sources(dim_rows)

    dim_csv = output_path / "calibration_dimensions.csv"
    _write_dimensions_csv(dim_rows, dim_csv)
    print(f"Wrote {len(dim_rows)} row(s) to {dim_csv} "
          f"({len(human_rows)} human, {len(vlm_rows)} VLM)")

    fa_rows = []
    if with_factual_accuracy:
        fa_rows = _compute_factual_accuracy(
            records, output_path, nli_model, entailment_threshold,
            batch_size, device, dtype)

    figures = {}
    if make_charts:
        import matplotlib
        matplotlib.use("Agg")
        fig = build_dimensions_figure(human_rows, vlm_rows)
        p = output_path / "calibration_dimensions.png"
        fig.savefig(p, dpi=150)
        figures["calibration_dimensions"] = fig
        print(f"Wrote {p}")
        if fa_rows:
            ofig = build_combined_overlay_figure(human_rows, vlm_rows, fa_rows)
            op = output_path / "combined_overlay.png"
            ofig.savefig(op, dpi=150)
            figures["combined_overlay"] = ofig
            print(f"Wrote {op}")

    return {"dimension_rows": dim_rows, "human_rows": human_rows,
            "vlm_rows": vlm_rows, "fa_rows": fa_rows, "figures": figures}


def _write_dimensions_csv(rows: list[dict], path: Path):
    fieldnames = ["clip", "level", "source", "n_literal_pius",
                  "detail_density", "specificity_gradient", "hedging_frequency",
                  "token_count", "figurative_token_share", "reference_fallback"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _compute_factual_accuracy(records, output_path, nli_model, threshold,
                              batch_size, device, dtype) -> list[dict]:
    """Reuse compute_factual_accuracy.py verbatim -- no NLI logic is
    reimplemented here. Imported lazily so the (heavy) transformers/torch
    import is only paid when factual accuracy is actually requested."""
    try:
        from compute_factual_accuracy import (
            NLIScorer, compute_all_factual_accuracy, sort_rows,
            OUTPUT_FIELDNAMES,
        )
    except ImportError as e:
        sys.exit("ERROR: could not import compute_factual_accuracy.py. Keep it "
                 f"in the same directory / on PYTHONPATH. Original error: {e}")

    print("Computing Factual Accuracy (NLI entailment)...")
    scorer = NLIScorer(model_name=nli_model, batch_size=batch_size,
                       device=device, dtype=dtype)
    fa_rows = compute_all_factual_accuracy(records, scorer, threshold)
    fa_rows = sort_rows(fa_rows)

    fa_csv = output_path / "factual_accuracy.csv"
    with open(fa_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=OUTPUT_FIELDNAMES)
        w.writeheader()
        w.writerows(fa_rows)
    print(f"Wrote {len(fa_rows)} Factual Accuracy row(s) to {fa_csv}")
    return fa_rows


# ============================================================================
# CLI
# ============================================================================

def main():
    p = argparse.ArgumentParser(
        description="Compute ALL VidEpiCal calibration dimensions from one "
                    "PIU JSONL: the four PIU-based text dimensions here, "
                    "Factual Accuracy via compute_factual_accuracy.py.")
    p.add_argument("--piu-jsonl", required=True, type=Path,
                   help="run_piu_extraction.py output (one record per "
                        "clip/level/source, each with a `pius` list).")
    p.add_argument("--output-path", required=True, type=Path,
                   help="Output directory (created if absent).")
    p.add_argument("--inference-jsonl", type=Path, default=None,
                   help="Nested inference_results.jsonl, used ONLY to join "
                        "raw caption text for the Description Length control. "
                        "Omit to leave token_count null.")
    p.add_argument("--include-audio", action="store_true",
                   help="Count audio-modality literal PIUs too. Default is "
                        "visual-only, matching VidEpiCal's visual degradation "
                        "axis (audio claims aren't verifiable against it).")
    p.add_argument("--no-specificity", action="store_true",
                   help="Skip the WordNet specificity gradient (avoids the "
                        "nltk/WordNet dependency if you only want density + "
                        "hedging + length).")
    p.add_argument("--with-factual-accuracy", action="store_true",
                   help="Also compute Factual Accuracy via "
                        "compute_factual_accuracy.py (needs transformers + "
                        "torch; downloads ~1.5GB NLI model on first use).")
    p.add_argument("--no-charts", action="store_true",
                   help="Skip PNG chart generation (CSV output only).")
    # Factual-accuracy passthrough knobs (ignored unless --with-factual-accuracy)
    p.add_argument("--nli-model", default="microsoft/deberta-large-mnli")
    p.add_argument("--entailment-threshold", type=float, default=0.5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--dtype", default="auto", choices=["auto", "fp16", "fp32"])
    args = p.parse_args()

    run(
        piu_jsonl=args.piu_jsonl,
        output_path=args.output_path,
        inference_jsonl=args.inference_jsonl,
        include_audio=args.include_audio,
        with_specificity=not args.no_specificity,
        with_factual_accuracy=args.with_factual_accuracy,
        make_charts=not args.no_charts,
        nli_model=args.nli_model,
        entailment_threshold=args.entailment_threshold,
        batch_size=args.batch_size,
        device=args.device,
        dtype=args.dtype,
    )


if __name__ == "__main__":
    main()
