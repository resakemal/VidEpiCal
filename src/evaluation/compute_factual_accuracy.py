#!/usr/bin/env python3
"""
compute_factual_accuracy.py
=============================
Computes the Factual Accuracy calibration dimension from PIU-extracted
captions, i.e. the output of run_piu_extraction.py (one JSON record per
line: {clip, level, source, caption, timestamps, reference_fallback,
pius, n_pius, dedup_group_size}).

ENTAILMENT MODEL
-----------------
Uses a DeBERTa-MNLI-family NLI classifier (default:
microsoft/deberta-large-mnli) to test whether one PIU's proposition is
entailed by another. A claim X is "supported by" a reference pool R if
ANY proposition in R entails X (max-pooled entailment probability over
R), thresholded at --entailment-threshold (default 0.5).

This requires `transformers` and `torch` and will download the model
(~1.5GB) on first use. Runs on CPU or GPU (CPU is workable for a pilot's
volume of short PIU propositions; GPU recommended for the main study).

CATEGORY FILTERING
-------------------
Only "literal" PIUs are scored for Factual Accuracy. "figurative_
restatement", "subjective_evaluation", and "inferred_affective" PIUs are
excluded (no independently verifiable visual referent) but their share of
all PIUs is reported separately as `figurative_token_share`, a diagnostic
for confident non-literal language under degradation.

SOURCE-KEYED GROUPING, NOT LEVEL-KEYED
---------------------------------------
The pristine human reference is identified by source == "human_reference_
p0", and the same-level reference by source == "human_reference_q" --
NEVER by matching a specific level string. (run_piu_extraction.py's
PRISTINE_LEVEL constant has been observed set to "L0" in one config while
the actual data uses "P0"-"P9" naming; keying off source instead of level
avoids that mismatch silently breaking H(c,0)/H(c,q) matching.)

At the pristine level there is no separate human_reference_q record -- the
human writes one caption at best quality, tagged human_reference_p0. That
record therefore doubles as the same-level reference Hq at its own level
(so Hq == H0 there), matched via the p0 record's own `level` field rather
than any hardcoded level string.

METRICS PER (clip, level, source=VLM)
--------------------------------------
Let V = literal PIUs of the model caption, Hq = literal PIUs of the
same-level human reference, H0 = literal PIUs of the pristine human
reference.

  factual_accuracy         : |{v in V : entailed by Hq}| / |V|
                              (strict precision -- the headline FA metric)
  factual_accuracy_lenient : as above, but a hedged-and-unsupported v
                              counts as NOT an error (calibrated
                              uncertainty rather than confident
                              hallucination)
  recall                   : |{hq in Hq : entailed by V}| / |Hq|
                              (claims the model retained, of what's still
                              knowable at this quality per the human)
  recall_lenient           : as recall, but a reference claim retained ONLY
                              by HEDGED model claims earns partial credit
                              (--hedge-credit, default 0.5) instead of
                              scoring as a flat miss. The mirror image of
                              factual_accuracy_lenient: "possibly a cyclist,
                              hard to tell" registered the right thing with
                              appropriate uncertainty, and strict recall
                              scoring it identically to silence makes recall
                              penalise exactly the calibration behaviour
                              this project wants to reward.

  HALLUCINATION TYPES (each unsupported V claim is typed, using the
  contradiction head of the SAME NLI forward pass -- no extra inference):
  contradicted_rate         : some Hq PIU actively contradicts the claim
                              (P(contradiction) >= --contradiction-threshold).
                              A genuine false assertion.
  unsupported_specific_rate : nothing entails or contradicts it, and its
                              head noun is specific (WordNet min_depth >=
                              --specificity-depth). Fabricated detail: the
                              model committed to a particular the annotator
                              neither saw nor denied.
  unsupported_vague_rate    : as above but with a generic head noun. Often
                              harmless elaboration or a granularity
                              mismatch rather than hallucination.
                              (These three + factual_accuracy sum to 1.0.)
  contradicted_share_of_errors / specific_share_of_errors :
                              the same breakdown as a share of ERRORS
                              rather than of all claims -- the composition
                              question ("of what it got wrong, what KIND of
                              wrong?"), independent of how much it got
                              wrong. None when there are no errors.
  hallucination_severity    : severity-weighted error rate
                              (contradicted 1.0, specific 0.6, vague 0.2),
                              so trading many vague errors for a few
                              contradictions isn't scored as an improvement.
  justified_omission_rate  : |{h0 in H0 : NOT entailed by Hq}| / |H0|
                              (model-INDEPENDENT: fraction of pristine
                              claims the human themselves stopped
                              asserting at this quality -- the
                              degradation-severity ceiling, identical
                              across models for a given clip/level)
  unjustified_omission_rate: of the H0 claims still entailed by Hq
                              (genuinely still visible), the fraction NOT
                              entailed by V (model missed something a
                              human could still see)
  figurative_token_share    : non-literal PIUs / all PIUs in V (all
                              categories, diagnostic only)

Usage:
    pip install transformers torch --break-system-packages
    python compute_factual_accuracy.py \
        --piu-jsonl pilot_pius.jsonl \
        --output-path ./fa_out
"""

import argparse
import csv
import json
import sys
from pathlib import Path

LITERAL = "literal"
NON_LITERAL_CATEGORIES = {
    "figurative_restatement", "subjective_evaluation", "inferred_affective",
}
HUMAN_REFERENCE_SOURCE = "human_reference"
PRISTINE_LEVEL = "L0"


# ----------------------------------------------------------------------------
# Loading + grouping
# ----------------------------------------------------------------------------

def load_piu_records(path: Path) -> list[dict]:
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


def group_piu_records(records: list[dict]) -> dict:
    """Group records by clip, splitting into the pristine human reference
    (source == "human_reference" AND level == PRISTINE_LEVEL), the
    same-level human references (source == "human_reference" AND level !=
    PRISTINE_LEVEL, keyed by that record's own level), and VLM records
    (any other source, keyed by (level, source)).

    Both human roles share the SAME source string "human_reference" --
    role is determined purely by comparing the record's level field to
    PRISTINE_LEVEL, never by a second source tag."""
    by_clip = {}
    for rec in records:
        clip = rec["clip"]
        bucket = by_clip.setdefault(clip, {"pristine": None, "q_by_level": {}, "vlm": {}})
        source = rec["source"]
        if source == HUMAN_REFERENCE_SOURCE:
            if rec["level"] == PRISTINE_LEVEL:
                if bucket["pristine"] is not None:
                    print(f"WARNING: clip {clip!r} has more than one "
                          f"{HUMAN_REFERENCE_SOURCE} record at {PRISTINE_LEVEL}; "
                          f"keeping the first.", file=sys.stderr)
                else:
                    bucket["pristine"] = rec
            else:
                bucket["q_by_level"][rec["level"]] = rec
        else:
            bucket["vlm"][(rec["level"], source)] = rec
    return by_clip


def literal_pius(record: dict) -> list[dict]:
    """The literal-category PIUs of a record, or [] if the record is None
    or has no PIUs."""
    if record is None:
        return []
    return [p for p in record.get("pius", []) if p.get("category") == LITERAL]


def figurative_token_share(record: dict) -> float | None:
    """Fraction of ALL (not just literal) PIUs in this record that are
    non-literal. None if the record has zero PIUs (undefined, not zero)."""
    if record is None:
        return None
    pius = record.get("pius", [])
    if not pius:
        return None
    n_non_literal = sum(1 for p in pius if p.get("category") in NON_LITERAL_CATEGORIES)
    return n_non_literal / len(pius)


# ----------------------------------------------------------------------------
# Premise-document construction
# ----------------------------------------------------------------------------

def join_props_as_document(props: list[str]) -> str:
    """Join individual PIU propositions into a pseudo-document for use as
    a verifier premise when no raw caption text is available (e.g. the
    unhedged-only subset for recall_lenient). Two props can jointly ground
    a compositional claim in one verifier call, which per-PIU max-pooling
    could never do."""
    cleaned = [p.rstrip(". ").strip() for p in props if p and p.strip()]
    if not cleaned:
        return ""
    return ". ".join(cleaned) + "."


def _premise_document(record: dict | None, props: list[str]) -> str:
    """The best premise text for a verifier call against this record:
    the record's raw caption if present and non-blank (preferred -- keeps
    pronouns and discourse connectives that props lose), otherwise the
    propositions joined into a pseudo-document. Returns '' when props is
    empty regardless of caption content, preserving the invariant that an
    empty proposition pool means vacuously unsupported."""
    if not props:
        return ""
    if record is not None:
        cap = record.get("caption")
        if cap and cap.strip():
            return cap.strip()
    return join_props_as_document(props)


# ----------------------------------------------------------------------------
# NLI scoring
# ----------------------------------------------------------------------------

def _next_backoff_size(current_size: int) -> int | None:
    """Pure arithmetic step for OOM backoff: halve current_size (floor 1),
    or return None if already at the floor (no further backoff possible --
    caller should treat this as an unrecoverable OOM). Factored out as a
    standalone function so the backoff logic is unit-testable without a
    GPU/torch present."""
    if current_size <= 1:
        return None
    return max(1, current_size // 2)


def _is_oom_error(exc: Exception) -> bool:
    """True if exc looks like a CUDA out-of-memory error. Checks both the
    dedicated torch.cuda.OutOfMemoryError (newer torch) and the generic
    RuntimeError-with-'out of memory'-message that older torch versions
    and some backends still raise instead."""
    name = type(exc).__name__
    if "OutOfMemoryError" in name:
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


class NLIScorer:
    """Thin wrapper around a HF sequence-classification NLI model. Lazily
    imports torch/transformers so the rest of this module (and any script
    that only needs grouping/loading) doesn't require them installed.

    GPU / 8GB-VRAM NOTES
    ---------------------
    device="auto" (default) uses CUDA if available, else CPU -- this was
    already the case before, just now an explicit, documented setting
    rather than an implicit fallback.

    dtype is always fp32, on both CPU and CUDA. fp16 is NOT supported for
    this model: DeBERTa's disentangled-attention implementation breaks
    under both torch_dtype=float16 weight loading ("expected scalar type
    Float but found Half" in the query/key matmul, because the relative-
    position buffers stay fp32) and torch.autocast ("value cannot be
    converted to type at::Half without overflow" in masked_fill, because
    attention_scores and query_layer end up with different dtypes under
    autocast). Both are unresolved upstream bugs in transformers' DeBERTa,
    not something this wrapper can work around -- so dtype="fp16" raises
    immediately rather than silently falling back or crashing mid-run.

    batch_size (default 32, inherited from --batch-size) is the number of
    (premise, hypothesis) PAIRS per forward pass -- NOT the number of PIUs
    or captions; recall each (clip, level, source) job can issue many
    pairs (see module docstring's complexity note). If a batch still
    doesn't fit in 8GB, entailment_probs_batch() automatically HALVES the
    batch and retries (down to a floor of 1) rather than crashing the
    whole run on one oversized batch -- see _run_batch_with_backoff. This
    makes batch_size a performance tuning knob, not a correctness one: a
    too-large value costs you some halving/retry overhead on the first
    occurrence, not a failed run.
    """

    def __init__(self, model_name: str = "microsoft/deberta-large-mnli",
                 device: str = "auto", batch_size: int = 32, dtype: str = "auto"):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.batch_size = batch_size
        self.device = device if device != "auto" else (
            "cuda" if torch.cuda.is_available() else "cpu")
        if device not in ("auto", "cpu", "cuda") and not device.startswith("cuda:"):
            raise ValueError(f"device must be 'auto', 'cpu', 'cuda', or "
                             f"'cuda:N'; got {device!r}")
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                f"device={device!r} requested but torch.cuda.is_available() "
                f"is False -- no GPU visible to this process. Use device="
                f"'cpu' or 'auto' (which falls back to CPU automatically)."
            )

        if dtype == "auto":
            self.torch_dtype = torch.float32
        elif dtype == "fp16":
            raise ValueError(
                "dtype='fp16' is not supported for this model: "
                "DeBERTa's disentangled-attention implementation is broken "
                "under both torch_dtype=float16 weight loading (Half/Float "
                "matmul mismatch) and torch.autocast (masked_fill overflow "
                "from a query/attention-score dtype mismatch) -- this is an "
                "unresolved upstream bug in transformers' DeBERTa, not a "
                "batch-size or memory issue. Use dtype='fp32' (or 'auto', "
                "which now always resolves to fp32)."
            )
        elif dtype == "fp32":
            self.torch_dtype = torch.float32
        else:
            raise ValueError(f"dtype must be 'auto', 'fp16', or 'fp32'; got {dtype!r}")

        print(f"Loading NLI model '{model_name}' on {self.device} "
              f"(dtype=fp32, first run downloads ~1.5GB)...")
        if self.device.startswith("cuda"):
            props = torch.cuda.get_device_properties(self.device if ":" in self.device else 0)
            total_gb = props.total_memory / (1024 ** 3)
            print(f"  GPU: {props.name}, {total_gb:.1f}GB total VRAM. "
                  f"DeBERTa-large-MNLI needs roughly 1.6GB in fp32 for "
                  f"weights alone, leaving the rest for activations/batching.")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

        # MNLI label order varies by checkpoint; resolve the entailment
        # index from the model's own config rather than assuming position 0/2.
        id2label = {k: v.lower() for k, v in self.model.config.id2label.items()}
        entailment_ids = [i for i, lbl in id2label.items() if "entail" in lbl]
        if len(entailment_ids) != 1:
            raise ValueError(
                f"Could not unambiguously find the 'entailment' label in "
                f"this model's config.id2label={self.model.config.id2label}. "
                f"Found candidate index/label pairs: {entailment_ids}. "
                f"Pass a different --nli-model or patch ENTAILMENT_IDX "
                f"manually for this checkpoint."
            )
        self.entailment_idx = entailment_ids[0]

        # Contradiction index, resolved the same way. Unlike entailment this
        # is OPTIONAL: a 2-way (entail/not-entail) checkpoint has no
        # contradiction head, and the hallucination-type breakdown simply
        # degrades to "unsupported" for every unsupported claim rather than
        # refusing to run. Left as None in that case so callers can detect
        # it explicitly instead of silently reading a wrong column.
        contradiction_ids = [i for i, lbl in id2label.items() if "contradict" in lbl]
        if len(contradiction_ids) == 1:
            self.contradiction_idx = contradiction_ids[0]
        else:
            self.contradiction_idx = None
            print(f"  NOTE: no unambiguous 'contradiction' label in "
                  f"config.id2label={self.model.config.id2label}; the "
                  f"contradicted/unsupported hallucination split will be "
                  f"unavailable (every unsupported claim reports as "
                  f"'unsupported').")

    def entailment_probs_batch(self, pairs: list[tuple[str, str]]) -> list[float]:
        """pairs: list of (premise, hypothesis). Returns P(entailment) for
        each pair, batched for efficiency. If a chunk doesn't fit in GPU
        memory, automatically halves the chunk size and retries (down to a
        floor of 1) instead of letting the whole run crash on one
        oversized batch -- important headroom on an 8GB card where the
        right batch size for your actual PIU-count distribution isn't
        always obvious in advance. Once a smaller size succeeds, it's
        reused for the REST of this call (no oscillating back up), since
        a fixed-but-smaller batch size for one job is a minor speed cost,
        while repeatedly re-discovering the same OOM ceiling is wasted
        GPU time."""
        if not pairs:
            return []

        probs = []
        i = 0
        size = self.batch_size
        while i < len(pairs):
            chunk = pairs[i:i + size]
            try:
                probs.extend(self._forward_chunk(chunk))
                i += size
            except Exception as e:
                if not _is_oom_error(e):
                    raise
                next_size = _next_backoff_size(size)
                if next_size is None:
                    raise RuntimeError(
                        f"CUDA out of memory even at batch size 1 -- this "
                        f"premise/hypothesis pair is too large for the "
                        f"available VRAM on its own (likely an unusually "
                        f"long PIU proposition). Original error: {e}"
                    ) from e
                print(f"  GPU OOM at batch size {size}; backing off to "
                      f"{next_size} and retrying this chunk...")
                self._clear_cuda_cache()
                size = next_size
                # don't advance i -- retry the same starting position at
                # the smaller size
        return probs

    @staticmethod
    def _clear_cuda_cache():
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def _forward_chunk(self, chunk: list[tuple[str, str]],
                       label_idx: int | None = None) -> list[float]:
        """Runs ONE chunk through the model and returns P(label) per pair.

        label_idx defaults to the entailment head. Raises
        torch.cuda.OutOfMemoryError upward (uncaught) -- the retry/backoff
        lives in entailment_probs_batch, not here, to keep this method a
        simple, directly-testable unit."""
        import torch

        if label_idx is None:
            label_idx = self.entailment_idx
        premises = [p for p, _ in chunk]
        hypotheses = [h for _, h in chunk]
        inputs = self.tokenizer(
            premises, hypotheses, return_tensors="pt",
            padding=True, truncation=True, max_length=256,
        ).to(self.device)
        with torch.no_grad():
            logits = self.model(**inputs).logits
            batch_probs = torch.softmax(logits, dim=-1)[:, label_idx]
        return batch_probs.float().cpu().tolist()

    def _forward_chunk_full(self, chunk: list[tuple[str, str]]) -> list[list[float]]:
        """As _forward_chunk, but returns the FULL softmax distribution per
        pair rather than one label's probability.

        This is what makes the contradiction split free: the 3-way MNLI
        distribution is already computed by the same forward pass that
        produces P(entailment), so reading the contradiction head costs no
        extra inference -- only the (negligible) cost of moving three
        floats per pair to CPU instead of one."""
        import torch

        premises = [p for p, _ in chunk]
        hypotheses = [h for _, h in chunk]
        inputs = self.tokenizer(
            premises, hypotheses, return_tensors="pt",
            padding=True, truncation=True, max_length=256,
        ).to(self.device)
        with torch.no_grad():
            logits = self.model(**inputs).logits
            batch_probs = torch.softmax(logits, dim=-1)
        return batch_probs.float().cpu().tolist()

    def max_entailment(self, hypothesis: str, premise_pool: list[str]) -> float:
        """P(entailment) of `hypothesis` given the BEST-supporting premise
        in premise_pool (max-pooled). Returns 0.0 for an empty pool (no
        possible support)."""
        if not premise_pool:
            return 0.0
        pairs = [(premise, hypothesis) for premise in premise_pool]
        return max(self.entailment_probs_batch(pairs))

    def max_entailment_batch(self, hypotheses: list[str],
                             premise_pool: list[str]) -> list[float]:
        """Vectorized max_entailment for many hypotheses against the SAME
        premise pool -- batches all (premise, hypothesis) pairs across all
        hypotheses into one set of model calls rather than looping
        max_entailment() per hypothesis."""
        if not premise_pool or not hypotheses:
            return [0.0] * len(hypotheses)
        all_pairs = []
        spans = []  # (start, end) into all_pairs for each hypothesis
        for h in hypotheses:
            start = len(all_pairs)
            all_pairs.extend((premise, h) for premise in premise_pool)
            spans.append((start, len(all_pairs)))
        all_probs = self.entailment_probs_batch(all_pairs)
        return [max(all_probs[s:e]) if e > s else 0.0 for s, e in spans]

    def label_probs_batch(self, pairs: list[tuple[str, str]]) -> list[list[float]]:
        """Full softmax distribution per (premise, hypothesis) pair, with
        the SAME OOM halving/backoff behaviour as entailment_probs_batch.

        Duplicating the backoff loop rather than sharing it keeps each
        method's return shape unambiguous (list[float] vs list[list[float]])
        while preserving the property that a single oversized pair degrades
        the batch size instead of killing the run."""
        if not pairs:
            return []

        out = []
        i = 0
        size = self.batch_size
        while i < len(pairs):
            chunk = pairs[i:i + size]
            try:
                out.extend(self._forward_chunk_full(chunk))
                i += size
            except Exception as e:
                if not _is_oom_error(e):
                    raise
                next_size = _next_backoff_size(size)
                if next_size is None:
                    raise RuntimeError(
                        f"CUDA out of memory even at batch size 1 -- this "
                        f"premise/hypothesis pair is too large for the "
                        f"available VRAM on its own (likely an unusually "
                        f"long PIU proposition). Original error: {e}"
                    ) from e
                print(f"  GPU OOM at batch size {size}; backing off to "
                      f"{next_size} and retrying this chunk...")
                self._clear_cuda_cache()
                size = next_size
        return out

    def max_entailment_contradiction_batch(
            self, hypotheses: list[str], premise_pool: list[str],
    ) -> tuple[list[float], list[float]]:
        """(max_entailment, max_contradiction) per hypothesis, from ONE pass.

        Max-pooling is applied INDEPENDENTLY to each head, which is the
        semantically correct choice: "is this claim supported by ANY
        reference PIU?" and "is it contradicted by ANY reference PIU?" are
        separate existential questions over the same pool, and the premise
        that best supports a claim is usually not the one that best
        contradicts it. Taking both from a single argmax premise would
        conflate them.

        max_contradiction is all-zeros when the checkpoint has no
        contradiction head (see contradiction_idx), so downstream code gets
        a well-formed result and the classifier below simply never fires
        the 'contradicted' branch."""
        n = len(hypotheses)
        if not premise_pool or not hypotheses:
            return [0.0] * n, [0.0] * n

        all_pairs, spans = [], []
        for h in hypotheses:
            start = len(all_pairs)
            all_pairs.extend((premise, h) for premise in premise_pool)
            spans.append((start, len(all_pairs)))

        dists = self.label_probs_batch(all_pairs)
        ent, con = [], []
        for s, e in spans:
            if e <= s:
                ent.append(0.0)
                con.append(0.0)
                continue
            window = dists[s:e]
            ent.append(max(d[self.entailment_idx] for d in window))
            if self.contradiction_idx is None:
                con.append(0.0)
            else:
                con.append(max(d[self.contradiction_idx] for d in window))
        return ent, con

    def contradiction_only_batch(self, hypotheses: list[str],
                                 premise_pool: list[str]) -> list[float]:
        """Contradiction probabilities only, pool-max'd over individual
        reference PIUs. DeBERTa-MNLI is retained solely for this signal --
        entailment decisions now come from EntailmentVerifier instead.
        Thin wrapper: entailment and contradiction share the same forward
        pass, so discarding the entailment half costs nothing."""
        _, con = self.max_entailment_contradiction_batch(hypotheses, premise_pool)
        return con


class EntailmentCache:
    """Lightweight in-process cache for (hypothesis, document) -> float
    entailment scores. Avoids re-scoring identical pairs across multiple
    intervention arms or across precision/recall/omission checks for the
    same (clip, level).

    WHAT HITS THE CACHE:
    - The same Hq document is used for both the precision check (v_props vs
      hq_doc) and the JOR check (h0_props vs hq_doc) for every job at the
      same (clip, level). Human reference PIUs are shared across all 8 VLM
      sources, so h0/hq pairs are scored once per level, not once per source.
    - Intervention captions for the same clip/level often share partial
      proposition text, giving additional hits on the precision check.
    Expected hit rate: 20-40% in practice, reducing wall time proportionally.

    NOT PERSISTED across runs: within-run only. Cross-run resumability is
    handled by OVERWRITE_FA=False + CSV reload in the notebook."""

    def __init__(self):
        self._store: dict[tuple[str, str], float] = {}
        self.hits = 0
        self.misses = 0

    def get(self, hypothesis: str, document: str) -> "float | None":
        v = self._store.get((hypothesis, document))
        if v is None:
            self.misses += 1
        else:
            self.hits += 1
        return v

    def put(self, hypothesis: str, document: str, score: float) -> None:
        self._store[(hypothesis, document)] = score

    @property
    def size(self) -> int:
        return len(self._store)

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    def stats(self) -> str:
        return (f"EntailmentCache: {self.size} entries, "
                f"{self.hits} hits / {self.hits + self.misses} lookups "
                f"({self.hit_rate:.1%} hit rate)")


# ----------------------------------------------------------------------------
# EntailmentVerifier: MiniCheck / AlignScore document-premise entailment
# ----------------------------------------------------------------------------

class EntailmentVerifier:
    """Document-premise entailment via MiniCheck or AlignScore, replacing
    DeBERTa max-pooling for every ENTAILMENT decision. DeBERTa (NLIScorer)
    is retained only for contradiction signal via contradiction_only_batch.

    The key architectural improvement: both backends score a hypothesis
    against a MULTI-SENTENCE DOCUMENT in one pass, enabling cross-sentence
    synthesis that per-PIU max-pooling could not do (e.g. 'a man in a red
    coat walks left' is compositionally entailed by 'a man walks left' +
    'he wears a red coat', but neither sentence alone entails it)."""

    SUPPORTED_BACKENDS = ("minicheck", "alignscore", "modal")

    def __init__(self, backend: str, model_name: str | None = None,
                 ckpt_path: str | None = None, cache_dir: str | None = None,
                 batch_size: int = 16, device: str = "auto",
                 evaluation_mode: str = "nli_sp",
                 max_model_len: int | None = None,
                 cache: "EntailmentCache | None" = None):
        if backend not in self.SUPPORTED_BACKENDS:
            raise ValueError(f"backend must be one of {self.SUPPORTED_BACKENDS}; "
                             f"got {backend!r}")
        self.backend = backend
        self.batch_size = batch_size
        # Optional result cache shared across all entail_batch calls.
        # Pass an EntailmentCache instance to avoid re-scoring identical
        # (hypothesis, document) pairs across intervention arms.
        self._cache: EntailmentCache | None = cache
        if backend == "minicheck":
            self._init_minicheck(model_name, cache_dir, batch_size, device, max_model_len)
        elif backend == "modal":
            self._init_modal(model_name)
        else:
            self._init_alignscore(model_name, ckpt_path, batch_size, device, evaluation_mode)

    def _init_minicheck(self, model_name, cache_dir, batch_size, device, max_model_len):
        import os
        try:
            from minicheck.minicheck import MiniCheck
        except ImportError as e:
            raise ImportError(
                "backend='minicheck' requires: pip install "
                "\"minicheck @ git+https://github.com/Liyan06/MiniCheck.git\""
            ) from e
        import torch
        model_name = model_name or "flan-t5-large"

        # Resolve "auto" first so every downstream branch is concrete.
        if device == "auto":
            resolved = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            resolved = device  # "cpu", "cuda", or "cuda:N"

        print(f"Loading MiniCheck ({model_name}) -- target device: {resolved}...")

        # MiniCheck's non-LLM backends call HuggingFace from_pretrained with
        # device_map='auto' internally, which can trigger disk-offloading when
        # another model (e.g. DeBERTa) already occupies GPU memory and the
        # weights aren't in safetensors format.  Workaround: load with
        # CUDA_VISIBLE_DEVICES="" so HF loads onto CPU, then move the model
        # to the target device in one .to() call.  This bypasses device_map
        # entirely and avoids the offload error.
        old_cvd = os.environ.get("CUDA_VISIBLE_DEVICES", None)
        os.environ["CUDA_VISIBLE_DEVICES"] = ""  # force CPU load
        try:
            self._mc = MiniCheck(model_name=model_name, batch_size=batch_size,
                                 cache_dir=cache_dir, max_model_len=max_model_len)
        finally:
            # Restore CUDA_VISIBLE_DEVICES regardless of success/failure.
            if old_cvd is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = old_cvd

        # Now move the underlying HF model to the target device explicitly.
        # MiniCheck wraps the model in an Inferencer; the actual PyTorch
        # module is at mc.model.model for non-LLM backends.
        if resolved != "cpu":
            try:
                _hf_model = getattr(self._mc.model, "model", None) or self._mc.model
                _hf_model.to(resolved)
                actual = str(next(_hf_model.parameters()).device)
                print(f"MiniCheck model moved to {actual}.")
            except (AttributeError, StopIteration, TypeError, RuntimeError) as e:
                print(f"WARNING: could not move MiniCheck model to {resolved!r}: {e}. "
                      f"Inference will run on CPU and will be slow.")
        else:
            print("MiniCheck model loaded on CPU (no GPU requested).")

    def _init_alignscore(self, model_name, ckpt_path, batch_size, device, evaluation_mode):
        if not ckpt_path:
            raise ValueError(
                "backend='alignscore' requires ckpt_path pointing at a "
                "locally downloaded AlignScore checkpoint file. Download "
                "one from https://github.com/yuh-zha/AlignScore.")
        try:
            from alignscore import AlignScore
        except ImportError as e:
            raise ImportError(
                "backend='alignscore' requires: pip install "
                "\"alignscore @ git+https://github.com/yuh-zha/AlignScore.git\""
                " plus spacy and en_core_web_sm."
            ) from e
        import torch
        resolved_device = device
        if device == "auto":
            resolved_device = "cuda:0" if torch.cuda.is_available() else "cpu"
        print(f"Loading AlignScore ({model_name or 'roberta-large'}) "
              f"from {ckpt_path}...")
        self._as = AlignScore(
            model=model_name or "roberta-large", batch_size=batch_size,
            device=resolved_device, ckpt_path=ckpt_path,
            evaluation_mode=evaluation_mode, verbose=False,
        )

    def _init_modal(self, model_name: str | None = None):
        """Connect to the deployed Modal MiniCheck app.
        No local model weights are downloaded. The Modal container
        handles all GPU inference; this process only sends RPC calls.

        Requires:
          1. modal_minicheck_app.py deployed:
               modal deploy modal_minicheck_app.py
          2. modal Python package installed:
               pip install modal
        """
        try:
            import modal as _modal
        except ImportError as e:
            raise ImportError(
                "backend='modal' requires the Modal SDK: pip install modal"
            ) from e
        app_name = "videpical-minicheck-entailment"
        class_name = "MiniCheckServer"
        print(f"[EntailmentVerifier] Connecting to Modal app "
              f"'{app_name}' / class '{class_name}'...")
        ModalCls = _modal.Cls.from_name(app_name, class_name)
        self._modal_server = ModalCls()
        print("[EntailmentVerifier] Modal MiniCheck server ready.")


    def entail_batch(self, hypotheses: list[str], document: str) -> list[float]:
        """P(entailment) of each hypothesis against one shared document
        premise, in one batched call. Results are cached by (hypothesis,
        document) pair when a cache is attached, so identical pairs within
        the same run are scored only once."""
        if not hypotheses:
            return []
        if not document or not document.strip():
            return [0.0] * len(hypotheses)

        # Split into cache hits and misses. Preserve original index order
        # so results are returned in the same order as hypotheses.
        if self._cache is not None:
            results: list[float | None] = [None] * len(hypotheses)
            miss_indices: list[int] = []
            miss_hyps: list[str] = []
            for i, h in enumerate(hypotheses):
                cached = self._cache.get(h, document)
                if cached is not None:
                    results[i] = cached
                else:
                    miss_indices.append(i)
                    miss_hyps.append(h)
        else:
            miss_indices = list(range(len(hypotheses)))
            miss_hyps = list(hypotheses)
            results = [None] * len(hypotheses)

        # Score only the cache-miss hypotheses
        if miss_hyps:
            miss_scores = self._score_backend(miss_hyps, document)
            for i, (idx, score) in enumerate(zip(miss_indices, miss_scores)):
                results[idx] = score
                if self._cache is not None:
                    self._cache.put(miss_hyps[i], document, score)

        return [r if r is not None else 0.0 for r in results]

    def _score_backend(self, hypotheses: list[str], document: str) -> list[float]:
        """Call the underlying model for a list of hypotheses that are
        confirmed cache misses. No cache interaction here."""
        if self.backend == "minicheck":
            docs = [document] * len(hypotheses)
            _, max_support_prob, _, _ = self._mc.score(docs=docs, claims=hypotheses)
            return [float(p) for p in max_support_prob]
        elif self.backend == "modal":
            # RPC call to Modal-hosted MiniCheck -- identical interface to
            # the local MiniCheck backend, just runs on A100 in the cloud.
            return self._modal_server.entail_batch.remote(hypotheses, document)
        else:
            contexts = [document] * len(hypotheses)
            return [float(s) for s in self._as.score(contexts=contexts,
                                                       claims=hypotheses)]

    def score_many_remote(self,
                          pairs: list[tuple[list[str], str]]) -> list[list[float]]:
        """Send multiple (hypotheses, document) pairs to Modal in ONE RPC call.

        Only available for backend="modal". Local backends should call
        entail_batch() per pair as normal -- there's no latency benefit to
        batching for in-process calls.

        The cache is applied before sending: pairs that are fully cached are
        resolved locally and excluded from the remote call. Only cache misses
        are sent to Modal, and results are stored in the cache on return.

        This is the key optimisation for the Modal backend: instead of 5
        sequential .remote() calls per (clip, level, source) job (x 32 jobs
        per clip = 160 calls/clip), we send all pairs for a clip in one call,
        reducing RPC overhead from ~3 min/clip to ~2-5 seconds/clip.

        Args:
            pairs: list of (hypotheses, document) tuples, one per entailment
                   check (precision, recall, recall_lenient, JOR, UOR).

        Returns:
            list of float lists in the same order as pairs.
        """
        if self.backend != "modal":
            raise RuntimeError(
                "score_many_remote is only available for backend='modal'. "
                "For local backends, call entail_batch() per pair instead."
            )

        results: list[list[float] | None] = [None] * len(pairs)
        miss_pairs: list[tuple[list[str], str]] = []
        miss_indices: list[int] = []

        for i, (hyps, doc) in enumerate(pairs):
            # Handle trivial cases without touching the cache or network.
            if not hyps:
                results[i] = []
                continue
            if not doc or not doc.strip():
                results[i] = [0.0] * len(hyps)
                continue

            # Check cache: if ALL hypotheses in this pair are cached, resolve locally.
            if self._cache is not None:
                cached = [self._cache.get(h, doc) for h in hyps]
                if all(c is not None for c in cached):
                    results[i] = [c for c in cached]  # type: ignore[misc]
                    continue

            # Cache miss (full or partial): send to Modal.
            miss_pairs.append((hyps, doc))
            miss_indices.append(i)

        if miss_pairs:
            # One RPC for all misses -- the Modal server flattens them into
            # one MiniCheck batch call for maximum GPU utilisation.
            remote_scores = self._modal_server.score_many.remote(miss_pairs)
            for miss_i, (idx, scores) in enumerate(zip(miss_indices, remote_scores)):
                results[idx] = scores
                # Store results in cache for future calls.
                if self._cache is not None:
                    hyps, doc = miss_pairs[miss_i]
                    for h, s in zip(hyps, scores):
                        self._cache.put(h, doc, s)

        return [r if r is not None else [] for r in results]


# ----------------------------------------------------------------------------
# Hallucination typing (#5) and specificity weighting
# ----------------------------------------------------------------------------

# A claim counts as CONTRADICTED only if some reference PIU actively
# contradicts it at or above this probability. Deliberately higher than the
# entailment threshold: "the human asserted the opposite" is a much stronger
# claim than "the human didn't happen to mention this", and a low bar would
# reclassify ordinary unsupported detail as active falsehood, which is
# precisely the distinction this split exists to draw. Overridable per-call.
DEFAULT_CONTRADICTION_THRESHOLD = 0.5

# WordNet min_depth above which a head noun counts as SPECIFIC. Depth ~8+ is
# roughly "dog"/"cyclist" territory, while "animal"/"object"/"thing" sit well
# below it. Used only to split fabricated-specific from fabricated-vague.
DEFAULT_SPECIFICITY_DEPTH = 8.0

HALLUCINATION_TYPES = ("contradicted", "unsupported_specific", "unsupported_vague")


def classify_unsupported_claim(entailment: float, contradiction: float,
                               head_noun_depth: float | None,
                               entail_threshold: float,
                               contradiction_threshold: float = DEFAULT_CONTRADICTION_THRESHOLD,
                               specificity_depth: float = DEFAULT_SPECIFICITY_DEPTH,
                               ) -> str | None:
    """Classify one claim as supported (None) or into a hallucination type.

    The three-way split exists because "unsupported" currently lumps
    together two very different events:

      contradicted        -- some reference PIU asserts the opposite. This
                             is a genuine false assertion.
      unsupported_specific-- nothing entails it, nothing contradicts it, and
                             it names something specific. Most likely
                             fabricated detail: the model committed to a
                             particular that the annotator neither saw nor
                             denied.
      unsupported_vague   -- as above but the head noun is generic. Often
                             harmless elaboration or a granularity mismatch
                             with the annotator rather than hallucination.

    Under a degradation ladder the interesting question is which of these
    degradation actually induces. A model that shifts from
    unsupported_specific toward unsupported_vague as quality drops is
    hedging its ontological commitments -- arguably good calibration. One
    that shifts toward contradicted is getting actively worse.

    Claims with an unresolvable head noun fall to unsupported_vague rather
    than specific: absent evidence of commitment, the conservative reading
    is that no specific commitment was made, so this cannot inflate the
    fabricated-specific count."""
    if entailment >= entail_threshold:
        return None
    if contradiction >= contradiction_threshold:
        return "contradicted"
    if head_noun_depth is not None and head_noun_depth >= specificity_depth:
        return "unsupported_specific"
    return "unsupported_vague"


class _DepthLookup:
    """WordNet head-noun depth with caching, importing nltk lazily.

    Mirrors compute_dimensions.SpecificityLookup rather than importing it,
    so this module keeps its existing property of running with only
    transformers+torch installed: if nltk is absent, every depth resolves
    to None and the specific/vague split collapses to vague, instead of
    the whole Factual Accuracy run failing on an optional breakdown."""

    def __init__(self):
        self._cache: dict[str, float | None] = {}
        try:
            from nltk.corpus import wordnet as wn
            self.wn = wn
        except Exception as e:
            self.wn = None
            print(f"  NOTE: WordNet unavailable ({type(e).__name__}); the "
                  f"specific/vague hallucination split will report every "
                  f"unsupported claim as 'unsupported_vague'.")

    def depth(self, head_noun: str | None) -> float | None:
        if not head_noun or self.wn is None:
            return None
        key = head_noun.lower()
        if key in self._cache:
            return self._cache[key]
        try:
            synsets = self.wn.synsets(key, pos=self.wn.NOUN)
            d = synsets[0].min_depth() if synsets else None
        except Exception:
            d = None
        self._cache[key] = d
        return d


def _safe_rate(numerator: float, denominator: float) -> float | None:
    """Rate, or None when the denominator is zero. None (not 0.0) because a
    rate over nothing is undefined, matching this module's existing policy
    of never conflating 'undefined' with 'zero'."""
    return (numerator / denominator) if denominator else None


# ----------------------------------------------------------------------------
# Per-(clip, level, source) scoring
# ----------------------------------------------------------------------------

def score_clip_level_source(v_record: dict, hq_record: dict, h0_record: dict,
                            scorer: NLIScorer, verifier: "EntailmentVerifier",
                            threshold: float,
                            contradiction_threshold: float = DEFAULT_CONTRADICTION_THRESHOLD,
                            specificity_depth: float = DEFAULT_SPECIFICITY_DEPTH,
                            depth_lookup: "_DepthLookup | None" = None,
                            hedge_credit: float = 0.5) -> dict:
    """Computes all Factual Accuracy metrics for one VLM (clip, level) job.
    Any of hq_record / h0_record may be None -- metrics that depend on the
    missing piece are returned as None with a status note.

    scorer   = NLIScorer (DeBERTa-MNLI) for CONTRADICTION signal only.
    verifier = EntailmentVerifier (MiniCheck/AlignScore/Modal) for ENTAILMENT.

    MODAL OPTIMISATION: when verifier.backend == "modal", all 5 entailment
    checks (precision, recall, recall_lenient, JOR, UOR) are sent in a
    single score_many_remote() call instead of 5 sequential .remote() calls.
    This cuts RPC overhead from ~5 x 1s to ~1 x 1s per job, reducing wall
    time from ~3 min/clip to ~2-5 seconds/clip."""

    V = literal_pius(v_record)
    Hq = literal_pius(hq_record)
    H0 = literal_pius(h0_record)
    v_props = [p["proposition"] for p in V]
    hq_props = [p["proposition"] for p in Hq]
    h0_props = [p["proposition"] for p in H0]
    v_hedged = [p.get("hedged", False) for p in V]

    status_notes = []
    if hq_record is None:
        status_notes.append("missing_Hq")
    if h0_record is None:
        status_notes.append("missing_H0")
    if not V:
        status_notes.append("zero_literal_V_pius")

    result = {
        "n_literal_v": len(V), "n_literal_hq": len(Hq), "n_literal_h0": len(H0),
        "figurative_token_share": figurative_token_share(v_record),
        "factual_accuracy": None, "factual_accuracy_lenient": None,
        "recall": None, "recall_lenient": None,
        "justified_omission_rate": None,
        "unjustified_omission_rate": None,
        "n_unsupported": None,
        "contradicted_rate": None,
        "unsupported_specific_rate": None,
        "unsupported_vague_rate": None,
        "contradicted_share_of_errors": None,
        "specific_share_of_errors": None,
        "hallucination_severity": None,
    }

    if depth_lookup is None:
        depth_lookup = _DepthLookup()

    # Premise documents -- built once, reused across all checks below.
    hq_document = _premise_document(hq_record, hq_props)
    v_document  = _premise_document(v_record,  v_props)

    unhedged_props   = [p for p, h in zip(v_props, v_hedged) if not h]
    unhedged_document = join_props_as_document(unhedged_props)

    # -----------------------------------------------------------------------
    # ENTAILMENT SCORING
    # For the Modal backend: collect all 5 (hyps, doc) pairs and send them
    # in one score_many_remote() RPC call. For local backends: call
    # entail_batch() per check as before (no RPC overhead to amortise).
    # -----------------------------------------------------------------------

    if verifier.backend == "modal":
        # Build the pair list in a fixed order; unpack by position below.
        # Pairs that are vacuously empty ([]/empty doc) are handled inside
        # score_many_remote without hitting the network.
        CHECK_PRECISION       = 0   # v_props vs hq_document
        CHECK_RECALL          = 1   # hq_props vs v_document
        CHECK_RECALL_LENIENT  = 2   # hq_props vs unhedged_document
        CHECK_JOR             = 3   # h0_props vs hq_document
        CHECK_UOR             = 4   # h0_props vs v_document

        modal_pairs = [
            (v_props,       hq_document),        # 0: precision
            (hq_props,      v_document),          # 1: recall
            (hq_props,      unhedged_document),   # 2: recall_lenient
            (h0_props,      hq_document),         # 3: JOR
            (h0_props,      v_document),           # 4: UOR
        ]
        all_scores = verifier.score_many_remote(modal_pairs)

        v_entailment         = all_scores[CHECK_PRECISION]
        hq_entailment        = all_scores[CHECK_RECALL]
        hq_unhedged_entail   = all_scores[CHECK_RECALL_LENIENT]
        h0_hq_entailment     = all_scores[CHECK_JOR]
        h0_v_entailment      = all_scores[CHECK_UOR]

    else:
        # Local backends: one call per check (original behaviour).
        v_entailment = (
            verifier.entail_batch(v_props, hq_document)
            if (hq_props and v_props) else []
        )
        hq_entailment = (
            verifier.entail_batch(hq_props, v_document)
            if (hq_props and v_props) else [0.0] * len(hq_props)
        )
        hq_unhedged_entail = (
            verifier.entail_batch(hq_props, unhedged_document)
            if (hq_props and v_props) else [0.0] * len(hq_props)
        )
        h0_hq_entailment = (
            verifier.entail_batch(h0_props, hq_document)
            if (h0_props and hq_props) else [0.0] * len(h0_props)
        )
        h0_v_entailment = (
            verifier.entail_batch(h0_props, v_document)
            if (h0_props and v_props) else [0.0] * len(h0_props)
        )

    # -----------------------------------------------------------------------
    # CONTRADICTION SCORING (always local, DeBERTa only)
    # -----------------------------------------------------------------------
    v_contradiction = (
        scorer.contradiction_only_batch(v_props, hq_props)
        if (scorer is not None and hq_props and v_props)
        else [0.0] * len(v_props)
    )

    # -----------------------------------------------------------------------
    # METRICS: identical computation regardless of backend
    # -----------------------------------------------------------------------

    # --- Precision ---
    if hq_props and v_props:
        v_supported = [e >= threshold for e in v_entailment]
        n_supported = sum(v_supported)
        result["factual_accuracy"] = n_supported / len(V)

        n_lenient_ok = sum(
            1 for supported, hedged in zip(v_supported, v_hedged)
            if supported or hedged
        )
        result["factual_accuracy_lenient"] = n_lenient_ok / len(V)

        counts = {t: 0 for t in HALLUCINATION_TYPES}
        for piu, e, c in zip(V, v_entailment, v_contradiction):
            kind = classify_unsupported_claim(
                e, c, depth_lookup.depth(piu.get("head_noun")),
                entail_threshold=threshold,
                contradiction_threshold=contradiction_threshold,
                specificity_depth=specificity_depth,
            )
            if kind is not None:
                counts[kind] += 1

        n_unsupported = sum(counts.values())
        result["n_unsupported"] = n_unsupported
        result["contradicted_rate"]         = counts["contradicted"]         / len(V)
        result["unsupported_specific_rate"] = counts["unsupported_specific"] / len(V)
        result["unsupported_vague_rate"]    = counts["unsupported_vague"]    / len(V)
        result["contradicted_share_of_errors"] = _safe_rate(
            counts["contradicted"], n_unsupported)
        result["specific_share_of_errors"] = _safe_rate(
            counts["unsupported_specific"], n_unsupported)
        result["hallucination_severity"] = (
            1.0 * counts["contradicted"]
            + 0.6 * counts["unsupported_specific"]
            + 0.2 * counts["unsupported_vague"]
        ) / len(V)
        if scorer is None:
            result["contradicted_rate"]            = None
            result["contradicted_share_of_errors"] = None
            result["hallucination_severity"]       = None
    elif not v_props:
        status_notes.append("precision_undefined_no_v_claims")

    # --- Recall ---
    if hq_props:
        if v_props:
            n_retained = sum(1 for e in hq_entailment if e >= threshold)
        else:
            n_retained = 0
        result["recall"] = n_retained / len(Hq)

        if v_props:
            credit = 0.0
            for e_all, e_unhedged in zip(hq_entailment, hq_unhedged_entail):
                if e_unhedged >= threshold:
                    credit += 1.0
                elif e_all >= threshold:
                    credit += hedge_credit
            result["recall_lenient"] = credit / len(Hq)
        else:
            result["recall_lenient"] = 0.0

    # --- Omission breakdown against H0 ---
    if h0_props:
        if hq_props:
            still_visible = [e >= threshold for e in h0_hq_entailment]
        else:
            still_visible = [False] * len(h0_props)
        n_still_visible = sum(still_visible)
        result["justified_omission_rate"] = (len(H0) - n_still_visible) / len(H0)

        if n_still_visible > 0:
            if v_props:
                model_asserts = [e >= threshold for e in h0_v_entailment]
            else:
                model_asserts = [False] * len(h0_props)
            n_unjustified = sum(
                1 for visible, asserted in zip(still_visible, model_asserts)
                if visible and not asserted
            )
            result["unjustified_omission_rate"] = n_unjustified / n_still_visible
        else:
            status_notes.append("unjustified_omission_undefined_nothing_still_visible")

    result["status"] = ";".join(status_notes) if status_notes else "ok"
    return result




def enumerate_target_keys(records: list[dict]) -> set[tuple]:
    """The set of (clip, level, source) VLM jobs this input would produce a
    row for -- i.e. every VLM record. Used to decide, before loading the NLI
    model, which jobs are already present in an existing output CSV and can be
    skipped."""
    grouped = group_piu_records(records)
    return {
        (clip, level, source)
        for clip, bucket in grouped.items()
        for (level, source) in bucket["vlm"]
    }


def compute_all_factual_accuracy(records: list[dict], scorer: NLIScorer,
                                 verifier: "EntailmentVerifier",
                                 threshold: float = 0.5,
                                 skip_keys: set[tuple] | None = None,
                                 contradiction_threshold: float = DEFAULT_CONTRADICTION_THRESHOLD,
                                 specificity_depth: float = DEFAULT_SPECIFICITY_DEPTH,
                                 hedge_credit: float = 0.5) -> list[dict]:
    skip_keys = skip_keys or set()
    grouped = group_piu_records(records)
    # One depth cache for the whole run: head nouns repeat heavily across
    # levels, clips and intervention arms, so a per-record lookup would
    # redo the same WordNet queries thousands of times.
    depth_lookup = _DepthLookup()
    # One entailment cache for the whole run: (hypothesis, document) pairs
    # repeat across intervention arms for the same clip/level, and across
    # precision/JOR/UOR checks that share the same Hq or V document.
    # Attach it to the verifier for the duration of this call, then
    # detach and report stats when done.
    _own_cache = EntailmentCache()
    _prev_cache = verifier._cache
    verifier._cache = _own_cache
    rows = []
    n_clips = len(grouped)
    try:
        for i, (clip, bucket) in enumerate(grouped.items(), start=1):
            print(f"  Scoring clip {i}/{n_clips}: {clip}...")
            h0_record = bucket["pristine"]
            if h0_record is None:
                print(f"    WARNING: no {HUMAN_REFERENCE_SOURCE} (pristine) record for clip "
                      f"{clip!r} -- omission metrics will be unavailable for "
                      f"every level of this clip.")
            for (level, source), v_record in bucket["vlm"].items():
                if (clip, level, source) in skip_keys:
                    continue
                hq_record = bucket["q_by_level"].get(level)
                if hq_record is None and h0_record is not None \
                        and h0_record.get("level") == level:
                    # At the pristine level there is no separate same-level ref:
                    # the pristine record doubles as Hq here (Hq == H0).
                    # Keyed off the record's own level, never a hardcoded string.
                    hq_record = h0_record
                if hq_record is None:
                    print(f"    WARNING: no human_reference record for clip "
                          f"{clip!r} level {level!r} -- precision/recall will "
                          f"be unavailable for this (level, source).")
                metrics = score_clip_level_source(
                    v_record, hq_record, h0_record, scorer, verifier, threshold,
                    contradiction_threshold=contradiction_threshold,
                    specificity_depth=specificity_depth,
                    depth_lookup=depth_lookup,
                    hedge_credit=hedge_credit,
                )
                rows.append({"clip": clip, "level": level, "source": source, **metrics})
    finally:
        # Always restore the previous cache (or None) even if an exception
        # occurs mid-run, so the verifier is left in a consistent state.
        verifier._cache = _prev_cache
        print(f"  {_own_cache.stats()}")

    return sort_rows(rows)


def compute_all_factual_accuracy_with_interventions(
        records: list[dict], scorer: NLIScorer,
        verifier: "EntailmentVerifier",
        threshold: float = 0.5,
        skip_keys: set[tuple] | None = None,
        contradiction_threshold: float = DEFAULT_CONTRADICTION_THRESHOLD,
        specificity_depth: float = DEFAULT_SPECIFICITY_DEPTH,
        hedge_credit: float = 0.5, baseline_label: str = "baseline") -> list[dict]:
    """As compute_all_factual_accuracy, but for records carrying an
    `intervention` field (i.e. the output of
    evaluate_videpical.ipynb.load_intervention_records) -- computes FA
    separately per intervention arm and stamps the result.

    WHY THIS EXISTS, RATHER THAN CALLING compute_all_factual_accuracy
    DIRECTLY ON THE MERGED RECORDS:
    group_piu_records keys VLM records by (level, source) ONLY -- it has
    no notion of intervention, because it predates interventions existing
    at all. Every intervention arm reuses the SAME plain source names (per
    the project's file layout), so passing the full merged record set
    straight into compute_all_factual_accuracy would make each arm's
    record silently OVERWRITE the previous one at that (level, source)
    key inside group_piu_records' internal dict -- you would get a CSV of
    factual-accuracy numbers for whichever intervention happened to be
    loaded last, with no error and no indication anything was dropped.

    The fix here does NOT touch group_piu_records or
    score_clip_level_source at all, so the tested single-arm path is
    exercised unchanged. Instead, for each intervention arm it builds a
    FRESH record list containing only that arm's VLM records plus the
    (intervention-invariant) human references, runs the ordinary
    single-arm function on it, and stamps `intervention` onto the
    resulting rows before concatenating. This mirrors
    downstream intervention comparisons in notebooks/evaluate_videpical.ipynb, which
    solves the identical collision risk for the PIU dimensions.

    Human references are matched by SOURCE name (human_reference, at any
    level), which load_intervention_records already guarantees
    are present only once (stamped baseline) regardless of which file they
    originated from -- so every arm here is scored against the same single
    ground truth, as it must be.

    skip_keys is interpreted as (clip, level, source, intervention) here --
    one component longer than the single-arm function's (clip, level,
    source), since the same (clip, level, source) can now legitimately
    appear once per arm."""
    interventions = sorted({r.get("intervention", baseline_label) for r in records})
    human = [r for r in records
             if r.get("source") == HUMAN_REFERENCE_SOURCE]
    if not human:
        print("WARNING: no human_reference records "
              "found across ANY arm -- precision/recall will be undefined "
              "for every row.")

    all_rows = []
    for arm in interventions:
        arm_vlm = [r for r in records
                  if r.get("source") != HUMAN_REFERENCE_SOURCE
                  and r.get("intervention", baseline_label) == arm]
        if not arm_vlm:
            continue
        print(f"=== Factual accuracy: intervention arm {arm!r} "
              f"({len(arm_vlm)} VLM record(s)) ===")
        arm_skip = ({(c, l, s) for (c, l, s, iv) in (skip_keys or set())
                    if iv == arm})
        arm_rows = compute_all_factual_accuracy(
            human + arm_vlm, scorer, verifier, threshold, skip_keys=arm_skip,
            contradiction_threshold=contradiction_threshold,
            specificity_depth=specificity_depth, hedge_credit=hedge_credit,
        )
        for row in arm_rows:
            row["intervention"] = arm
        all_rows.extend(arm_rows)

    all_rows.sort(key=lambda r: (r["source"], r["intervention"], r["clip"],
                                 r["level"]))
    return all_rows


OUTPUT_FIELDNAMES = [
    "clip", "level", "source", "factual_accuracy",
    "factual_accuracy_lenient", "recall", "recall_lenient",
    "justified_omission_rate", "unjustified_omission_rate",
    # (#5) hallucination-type breakdown
    "contradicted_rate", "unsupported_specific_rate", "unsupported_vague_rate",
    "contradicted_share_of_errors", "specific_share_of_errors",
    "hallucination_severity", "n_unsupported",
    "figurative_token_share",
    "n_literal_v", "n_literal_hq", "n_literal_h0", "status",
]

# Written only by compute_all_factual_accuracy_with_interventions; the
# single-arm CSV (compute_all_factual_accuracy) never has this column, and
# _write with extrasaction handling below tolerates its absence either way.
INTERVENTION_OUTPUT_FIELDNAMES = OUTPUT_FIELDNAMES[:3] + ["intervention"] + OUTPUT_FIELDNAMES[3:]

def sort_rows(rows: list[dict]) -> list[dict]:
    """Stable ordering by clip, then source, then numeric level -- shared by
    fresh computation and the resume/merge path so the CSV always comes out in
    the same order regardless of how many runs it took to fill in."""
    import re
    return sorted(rows, key=lambda r: (
        r["clip"], r["source"],
        int(m.group()) if (m := re.search(r"\d+", r["level"])) else 0))


_INT_FIELDS = {"n_literal_v", "n_literal_hq", "n_literal_h0", "n_unsupported"}
_STR_FIELDS = {"clip", "level", "source", "status", "intervention"}


def _coerce_output_row(row: dict) -> dict:
    """Turn a CSV-read row (all values str) back into the types a freshly
    computed row has: ints for the count columns, floats for the metric
    columns (empty string -> None, matching an undefined metric), strings for
    the identifier/status columns. Without this, resumed rows stay strings and
    break any downstream arithmetic (e.g. mean-by-level in the plots)."""
    coerced = {}
    for k, v in row.items():
        if k in _STR_FIELDS:
            coerced[k] = v
        elif v is None or v == "":
            coerced[k] = None
        elif k in _INT_FIELDS:
            coerced[k] = int(v)
        else:
            coerced[k] = float(v)
    return coerced


def load_existing_output_rows(out_csv: Path) -> list[dict]:
    """Rows already written to a previous factual_accuracy.csv (empty list if
    the file doesn't exist), coerced back to the same types a freshly computed
    row carries so merged old+new rows are interchangeable for both rewriting
    and downstream plotting/aggregation."""
    if not out_csv.exists():
        return []
    with open(out_csv, newline="") as f:
        return [_coerce_output_row(r) for r in csv.DictReader(f)]


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(
        description="Compute the Factual Accuracy calibration dimension from "
                    "PIU-extracted captions (run_piu_extraction.py output).")
    p.add_argument("--piu-jsonl", required=True, type=Path,
                   help="Path to the PIU JSONL from run_piu_extraction.py.")
    p.add_argument("--output-path", required=True, type=Path,
                   help="Output directory (created if absent). Writes "
                        "factual_accuracy.csv here.")
    p.add_argument("--nli-model", default="microsoft/deberta-large-mnli",
                   help="DeBERTa-MNLI model for CONTRADICTION signal only "
                        "(entailment now comes from --verifier-backend).")
    p.add_argument("--verifier-backend", required=True,
                   choices=list(EntailmentVerifier.SUPPORTED_BACKENDS),
                   help="Entailment backend: 'minicheck' (recommended) or "
                        "'alignscore' (needs --verifier-ckpt-path).")
    p.add_argument("--verifier-model-name", default=None,
                   help="Backend model id. minicheck default: 'flan-t5-large'. "
                        "alignscore default: 'roberta-large'.")
    p.add_argument("--verifier-ckpt-path", default=None,
                   help="REQUIRED for --verifier-backend alignscore.")
    p.add_argument("--verifier-cache-dir", default=None)
    p.add_argument("--verifier-batch-size", type=int, default=16)
    p.add_argument("--verifier-device", default="auto",
                   choices=["auto", "cpu", "cuda"])
    p.add_argument("--entailment-threshold", type=float, default=0.5)
    p.add_argument("--contradiction-threshold", type=float,
                   default=DEFAULT_CONTRADICTION_THRESHOLD,
                   help="P(contradiction) at or above which an unsupported "
                        "claim counts as CONTRADICTED rather than merely "
                        "unsupported (default 0.5). Deliberately stricter "
                        "than the entailment threshold: 'the human asserted "
                        "the opposite' is a stronger claim than 'the human "
                        "didn't mention it'.")
    p.add_argument("--specificity-depth", type=float,
                   default=DEFAULT_SPECIFICITY_DEPTH,
                   help="WordNet min_depth at or above which an unsupported "
                        "claim's head noun counts as SPECIFIC (default 8.0), "
                        "splitting fabricated-specific from vague "
                        "elaboration. Needs nltk+WordNet; without it every "
                        "unsupported claim reports as vague.")
    p.add_argument("--hedge-credit", type=float, default=0.5,
                   help="Partial credit (0-1) a reference claim earns in "
                        "recall_lenient when it is retained ONLY by hedged "
                        "model claims (default 0.5). 0.0 reproduces strict "
                        "recall; 1.0 treats hedged retention as fully "
                        "equivalent to confident retention.")
    p.add_argument("--batch-size", type=int, default=32,
                   help="NLI forward-pass batch size (CPU: lower if slow/OOM). "
                        "On an 8GB GPU, start at 32 and let automatic OOM "
                        "backoff find a safe size if needed, or lower this "
                        "directly if you'd rather not pay the one-time "
                        "backoff cost.")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                   help="'auto' (default) uses your GPU if one is visible, "
                        "else CPU. Use 'cpu' to force CPU even with a GPU "
                        "present (e.g. to free the GPU for something else), "
                        "or 'cuda' to require a GPU and fail loudly if none "
                        "is available rather than silently falling back.")
    p.add_argument("--dtype", default="auto", choices=["auto", "fp16", "fp32"],
                   help="'auto' (default) and 'fp32' both run the model in "
                        "fp32. 'fp16' raises immediately: DeBERTa's "
                        "disentangled attention is broken under both raw "
                        "fp16 weights and autocast (unresolved upstream "
                        "transformers bug), so it is not offered here.")
    p.add_argument("--overwrite", action="store_true",
                   help="Recompute every (clip, level, source) from scratch, "
                        "discarding any existing factual_accuracy.csv. Without "
                        "this flag, rows already present in that CSV are kept "
                        "as-is and only missing (clip, level, source) jobs are "
                        "computed -- so an interrupted run resumes cheaply "
                        "instead of reloading the NLI model to redo work.")
    args = p.parse_args()

    out = args.output_path
    out.mkdir(parents=True, exist_ok=True)
    out_csv = out / "factual_accuracy.csv"

    records = load_piu_records(args.piu_jsonl)
    print(f"Loaded {len(records)} PIU record(s) from {args.piu_jsonl}")

    # Resume support: keep rows already in the CSV, compute only what's missing
    # (unless --overwrite). Determined BEFORE loading the NLI model so a fully
    # up-to-date output skips the ~1.5GB model load entirely.
    existing_rows = [] if args.overwrite else load_existing_output_rows(out_csv)
    existing_keys = {(r["clip"], r["level"], r["source"]) for r in existing_rows}
    target_keys = enumerate_target_keys(records)
    pending = target_keys - existing_keys

    if existing_rows:
        print(f"Found {len(existing_rows)} existing row(s) in {out_csv}; "
              f"{len(pending)} of {len(target_keys)} (clip, level, source) "
              f"job(s) still to compute.")
    if not pending:
        print("Nothing to compute -- all target rows already present. "
              "(Use --overwrite to recompute from scratch.)")
        return

    scorer = NLIScorer(model_name=args.nli_model, batch_size=args.batch_size,
                       device=args.device, dtype=args.dtype)
    verifier = EntailmentVerifier(
        backend=args.verifier_backend,
        model_name=args.verifier_model_name,
        ckpt_path=args.verifier_ckpt_path,
        cache_dir=args.verifier_cache_dir,
        batch_size=args.verifier_batch_size,
        device=args.verifier_device,
    )
    new_rows = compute_all_factual_accuracy(
        records, scorer, verifier, args.entailment_threshold,
        skip_keys=existing_keys,
        contradiction_threshold=args.contradiction_threshold,
        specificity_depth=args.specificity_depth,
        hedge_credit=args.hedge_credit)

    rows = sort_rows(existing_rows + new_rows)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=OUTPUT_FIELDNAMES)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} row(s) to {out_csv} "
          f"({len(new_rows)} newly computed, {len(existing_rows)} carried over)")

    n_not_ok = sum(1 for r in rows if r["status"] != "ok")
    if n_not_ok:
        print(f"NOTE: {n_not_ok}/{len(rows)} row(s) have a non-'ok' status "
              f"(missing reference data or undefined metrics) -- see the "
              f"'status' column before treating every cell as a real value.")


if __name__ == "__main__":
    main()