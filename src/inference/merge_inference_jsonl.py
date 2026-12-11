#!/usr/bin/env python3
"""
merge_inference_jsonl.py
=========================
Merges two (or more) inference JSONL files produced by run_inference.py
into a single file, combining per-clip degradation dicts by deep-merging.

Each input line has the schema:
    {"video_id": "...", "degradations": {"L0": {"model__intervention": "caption", ...}, ...}}

A deep-merge means that for the same (video_id, level), captions from all
input files are combined into one dict. Later files win on key conflicts
(i.e. if the same model__intervention key appears in both files, the value
from the last file listed takes precedence -- useful for overwriting error
records with successful re-runs).

Usage:
    python merge_inference_jsonl.py \\
        --inputs inference_baseline.jsonl inference_interventions.jsonl \\
        --output inference_all.jsonl

    # Three or more files:
    python merge_inference_jsonl.py \\
        --inputs baseline.jsonl interventions.jsonl vcap_rerun.jsonl \\
        --output all.jsonl

    # Preview conflicts without writing (dry run):
    python merge_inference_jsonl.py \\
        --inputs baseline.jsonl interventions.jsonl \\
        --output all.jsonl --dry-run
"""

import argparse
import json
import sys
from pathlib import Path
from collections import defaultdict


def load_jsonl(path: Path) -> dict:
    """Load an inference JSONL into a dict keyed by video_id.
    Each value is the record's full 'degradations' dict."""
    records = {}
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"WARNING: {path}:{lineno}: JSON parse error ({e}) -- skipping line",
                      file=sys.stderr)
                continue
            vid = rec.get("video_id")
            if not vid:
                print(f"WARNING: {path}:{lineno}: missing 'video_id' -- skipping",
                      file=sys.stderr)
                continue
            if vid in records:
                print(f"WARNING: {path}:{lineno}: duplicate video_id {vid!r} "
                      f"in same file -- later entry wins", file=sys.stderr)
            records[vid] = rec.get("degradations", {})
    return records


def deep_merge(base: dict, override: dict,
               conflicts: list, source_label: str) -> dict:
    """Deep-merge `override` into `base` (level → model__intervention → caption).
    Later files win: if the same key exists in both, `override` value is kept
    and the conflict is logged. Returns the merged dict."""
    merged = {lvl: dict(caps) for lvl, caps in base.items()}
    for lvl, caps in override.items():
        if lvl not in merged:
            merged[lvl] = {}
        for key, val in caps.items():
            if key in merged[lvl] and merged[lvl][key] != val:
                conflicts.append((source_label, lvl, key,
                                  merged[lvl][key], val))
            merged[lvl][key] = val
    return merged


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inputs", nargs="+", required=True, metavar="FILE",
                   help="Two or more inference JSONL files to merge. "
                        "Files are processed left to right; later files "
                        "win on key conflicts.")
    p.add_argument("--output", required=True, metavar="FILE",
                   help="Output JSONL path. One merged record per video_id.")
    p.add_argument("--dry-run", action="store_true",
                   help="Load and validate inputs, report conflicts and "
                        "statistics, but do not write the output file.")
    args = p.parse_args()

    input_paths = [Path(p) for p in args.inputs]
    output_path = Path(args.output)

    for ip in input_paths:
        if not ip.exists():
            sys.exit(f"ERROR: input file not found: {ip}")

    # --- Load all files ---
    all_records = []
    for ip in input_paths:
        recs = load_jsonl(ip)
        all_records.append((ip.name, recs))
        print(f"Loaded {len(recs):4d} video(s) from {ip}")

    # --- Merge ---
    merged: dict[str, dict] = {}   # video_id -> merged degradations dict
    all_conflicts = []

    for file_label, recs in all_records:
        for vid, degradations in recs.items():
            if vid not in merged:
                merged[vid] = {lvl: dict(caps)
                               for lvl, caps in degradations.items()}
            else:
                conflicts_here = []
                merged[vid] = deep_merge(merged[vid], degradations,
                                         conflicts_here, file_label)
                all_conflicts.extend([(vid,) + c for c in conflicts_here])

    # --- Report ---
    print()
    print(f"Merged result: {len(merged)} unique video(s)")

    # Count captions per level across all videos
    level_counts: dict[str, set] = defaultdict(set)
    for vid, degs in merged.items():
        for lvl, caps in degs.items():
            for key in caps:
                level_counts[lvl].add(key)
    print("Unique model__intervention keys per level:")
    for lvl in sorted(level_counts, key=lambda l: int("".join(filter(str.isdigit, l)) or "0")):
        keys = sorted(level_counts[lvl])
        print(f"  {lvl}: {len(keys)} keys")
        for k in keys:
            print(f"       {k}")

    # Only-in-one-file video_ids
    all_vids_per_file = [set(recs.keys()) for _, recs in all_records]
    for i, (label, _) in enumerate(all_records):
        others = set().union(*[all_vids_per_file[j]
                               for j in range(len(all_records)) if j != i])
        only_here = all_vids_per_file[i] - others
        if only_here:
            print(f"\nWARNING: {len(only_here)} video(s) only in {label} "
                  f"(not present in other files):")
            for v in sorted(only_here)[:10]:
                print(f"  {v}")
            if len(only_here) > 10:
                print(f"  ... and {len(only_here)-10} more")

    # Conflicts
    if all_conflicts:
        print(f"\nConflicts (later file won): {len(all_conflicts)}")
        for vid, src, lvl, key, old_val, new_val in all_conflicts[:20]:
            old_preview = str(old_val)[:60].replace("\n", " ")
            new_preview = str(new_val)[:60].replace("\n", " ")
            print(f"  [{src}] {vid} / {lvl} / {key}")
            print(f"    OLD: {old_preview!r}")
            print(f"    NEW: {new_preview!r}")
        if len(all_conflicts) > 20:
            print(f"  ... and {len(all_conflicts)-20} more conflicts")
    else:
        print("\nNo conflicts -- all keys were unique across input files.")

    # Error records in output
    error_count = sum(
        1 for degs in merged.values()
        for caps in degs.values()
        for v in caps.values()
        if isinstance(v, str) and v.startswith("ERROR:")
    )
    if error_count:
        print(f"\nWARNING: {error_count} ERROR record(s) in merged output. "
              f"Re-run run_inference.py to retry these.")

    if args.dry_run:
        print("\n[DRY RUN] Output not written.")
        return

    # --- Write ---
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for vid in sorted(merged):
            f.write(json.dumps({"video_id": vid,
                                 "degradations": merged[vid]}) + "\n")

    print(f"\nWrote {len(merged)} record(s) to {output_path}")


if __name__ == "__main__":
    main()
