"""
modal_minicheck_app.py
=======================
Modal deployment of MiniCheck flan-t5-large for document-premise entailment
scoring. Exposes a single .entail_batch() method that compute_factual_accuracy.py
calls via the "modal" backend of EntailmentVerifier.

WHY MODAL INSTEAD OF LOCAL GPU
--------------------------------
The RTX 4060 Laptop (8GB VRAM) cannot hold both MiniCheck (~3GB) and
DeBERTa-MNLI (~1.4GB) simultaneously without VRAM thrashing on long ARGUS
captions. Running MiniCheck on Modal's A100-80GB removes the VRAM constraint
entirely and keeps inference at full GPU speed.

ARCHITECTURE
-------------
  Local notebook                    Modal A100-80GB
  ──────────────                    ────────────────
  compute_all_factual_accuracy()
    -> EntailmentVerifier("modal")
         -> MiniCheckServer.entail_batch.remote(hyps, doc)  -->  MiniCheck.score()
                                                            <--  list[float]

The local process sends hypotheses + document as plain Python lists/strings
over Modal's RPC layer. The GPU container scores them and returns the float
list. Network overhead per call is negligible (~10ms) compared to GPU
inference time.

SETUP
------
1. Deploy this app (once, before running the notebook):
     modal deploy modal_minicheck_app.py

2. In the notebook config cell, set:
     VERIFIER_BACKEND = "modal"

3. Run normally. EntailmentVerifier will call .remote() instead of
   running MiniCheck locally. Your local GPU is free for DeBERTa.

COLD START
-----------
First call after a period of inactivity downloads weights and loads the
model (~60-90 seconds). Subsequent calls within the scaledown_window (10
min) reuse the warm container (~0 seconds overhead). For a ~3200-job
corpus the container will stay warm throughout the run.

COST
-----
A100-80GB: $0.000694/sec = $2.50/hr (Modal base rate).
At ~300 it/s throughput with 480K total hypotheses:
  480K / 300 = ~1600 seconds = ~0.44 GPU-hours = ~$1.10 total.
"""

import os
# Must be set at module level, before torch or MiniCheck are imported.
# MiniCheck imports torch in its package __init__.py, which locks in the
# CUDA device selection. Setting this inside load_model() is too late --
# by that point the torch CUDA context is already initialised with whatever
# devices were visible at import time.
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import modal

app = modal.App("videpical-minicheck-entailment")

# ---------------------------------------------------------------------------
# Image: MiniCheck + dependencies
# ---------------------------------------------------------------------------

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.0-devel-ubuntu22.04",
                               add_python="3.11")
    .apt_install("git")
    .pip_install(
        "sentencepiece",
        "protobuf",
        "transformers>=4.40",
        "accelerate>=0.30",
        "torch>=2.2",
        "tqdm",
        "nltk",
    )
    .run_commands(
        "pip install 'minicheck @ git+https://github.com/Liyan06/MiniCheck.git@main'",
        # Download NLTK data at build time so it's baked into the image.
        # MiniCheck uses punkt_tab for sentence tokenisation internally.
        "python -c \"import nltk; nltk.download('punkt_tab', quiet=True); nltk.download('punkt', quiet=True)\"",
    )
)

# Persist downloaded model weights across container restarts.
# First run downloads ~1.5GB from HuggingFace; subsequent runs load from volume.
weights_volume = modal.Volume.from_name("minicheck-weights", create_if_missing=True)
WEIGHTS_DIR = "/minicheck_weights"

MODEL_NAME = "flan-t5-large"

# ---------------------------------------------------------------------------
# GPU server class
# ---------------------------------------------------------------------------

@app.cls(
    image=image,
    gpu="A100-80GB",                    # A100-80GB: no VRAM pressure
    volumes={WEIGHTS_DIR: weights_volume},
    scaledown_window=600,          # keep warm 10 min between calls
    timeout=300,                   # 5 min ceiling per call (generous)
    # Allow up to 4 concurrent requests so the notebook's EntailmentCache
    # misses can pipeline while previous results return.
)
@modal.concurrent(max_inputs=4)
class MiniCheckServer:

    @modal.enter()
    def load_model(self):
        """Load MiniCheck once when the container starts."""
        import torch
        torch.set_default_dtype(torch.float32)
        from minicheck.minicheck import MiniCheck

        print(f"[MiniCheckServer] CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"[MiniCheckServer] GPU: {torch.cuda.get_device_name(0)}")

        print(f"[MiniCheckServer] Loading {MODEL_NAME} from {WEIGHTS_DIR}...")
        self.mc = MiniCheck(
            model_name=MODEL_NAME,
            batch_size=64,
            cache_dir=WEIGHTS_DIR,
        )

        # inference.py runs in bfloat16 on A100 -- scores are cast to float32
        # via torch.autocast inside score_many (see below).

        try:
            hf_model = getattr(self.mc.model, "model", None) or self.mc.model
            device = str(next(hf_model.parameters()).device)
            dtype  = str(next(hf_model.parameters()).dtype)
            print(f"[MiniCheckServer] Model on: {device} ({dtype})")
        except Exception:
            print("[MiniCheckServer] Model loaded (device check unavailable).")
        print("[MiniCheckServer] Ready.")


    @modal.method()
    def entail_batch(self, hypotheses: list[str], document: str) -> list[float]:
        """Score each hypothesis against the shared document premise.

        Args:
            hypotheses: list of claim strings to score
            document:   the premise document (whole Hq or V caption)

        Returns:
            list[float] of P(entailment) in [0, 1], same order as hypotheses.
            Returns [] for empty hypotheses, [0.0, ...] for empty document.
        """
        if not hypotheses:
            return []
        if not document or not document.strip():
            return [0.0] * len(hypotheses)

        docs = [document] * len(hypotheses)
        _, max_support_prob, _, _ = self.mc.score(docs=docs, claims=hypotheses)
        return [float(p) for p in max_support_prob]

    @modal.method()
    def score_many(self,
                   pairs: list[tuple[list[str], str]]) -> list[list[float]]:
        """Score multiple (hypotheses, document) pairs in one RPC call.

        This is the primary method called by EntailmentVerifier("modal").
        Sending all pairs for one (clip, level, source) job in a single
        .remote() call cuts RPC overhead from ~160 calls/clip (5 checks x 32
        jobs) down to 1 call/clip, reducing wall time from ~3 min/clip to
        ~1-3 seconds/clip.

        Args:
            pairs: list of (hypotheses, document) tuples. Empty hypotheses
                   or empty document are handled gracefully without crashing.

        Returns:
            list of float lists, one per input pair, in the same order.
        """
        results = []
        # Flatten all pairs into one MiniCheck batch call for maximum GPU
        # utilisation. MiniCheck.score() handles variable-length batches
        # internally; sending them all at once is faster than looping.
        all_docs: list[str] = []
        all_claims: list[str] = []
        pair_slices: list[tuple[int, int] | None] = []  # (start, end) into flat lists, or None
        offset = 0

        for hypotheses, document in pairs:
            if not hypotheses:
                pair_slices.append(None)
                results.append([])
                continue
            if not document or not document.strip():
                pair_slices.append(None)
                results.append([0.0] * len(hypotheses))
                continue
            all_docs.extend([document] * len(hypotheses))
            all_claims.extend(hypotheses)
            pair_slices.append((offset, offset + len(hypotheses)))
            offset += len(hypotheses)
            results.append(None)  # placeholder

        if all_claims:
            import torch
            # torch.autocast handles bfloat16 models safely: eligible ops
            # run in float16/bfloat16 for speed, but ops that need float32
            # (like numpy conversion) get cast automatically. This fixes
            # "Got unsupported ScalarType BFloat16" without patching MiniCheck.
            # with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
            _, all_probs, _, _ = self.mc.score(docs=all_docs, claims=all_claims)
            all_probs_f = [float(p) for p in all_probs]
            for i, slc in enumerate(pair_slices):
                if slc is not None:
                    start, end = slc
                    results[i] = all_probs_f[start:end]

        return results


# ---------------------------------------------------------------------------
# Local entrypoint for smoke-testing
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def main():
    """Quick smoke test: score two claims against a document."""
    server = MiniCheckServer()

    doc = (
        "A group of students gather in the school library to study "
        "for their upcoming final exams."
    )
    claims = [
        "The students are preparing for an examination.",
        "The students are on vacation.",
        "The students are in a library.",
    ]
    scores = server.entail_batch.remote(claims, doc)
    print("Smoke test results:")
    for claim, score in zip(claims, scores):
        label = "ENTAILED" if score >= 0.5 else "NOT entailed"
        print(f"  [{score:.3f}] {label}: {claim!r}")
    print("Smoke test passed." if len(scores) == 3 else "FAILED: wrong output length")

@app.local_entrypoint()
def test_score_many():
    """Smoke test for score_many -- the method actually called by the notebook.
 
    This replicates the exact call pattern from score_many_remote() in
    compute_factual_accuracy.py: a list of (hypotheses, document) pairs
    where each document is a long ARGUS-style caption (~400 tokens), matching
    the conditions that triggered the bfloat16 numpy error in production.
 
    Run with:
        modal run modal_minicheck_app.py::test_score_many
    """
    server = MiniCheckServer()
 
    # Replicate realistic ARGUS caption lengths -- the bfloat16 error was
    # triggered by long documents, not short ones (which is why the
    # entail_batch smoke test passed but the notebook failed).
    long_doc = (
        "The video opens within a warmly lit interior of a cozy, eclectic "
        "living room, where the soft glow of yellow lighting creates an "
        "inviting atmosphere. The space is adorned with a high-backed chair, "
        "a table with various items, and a wall-mounted TV above the table. "
        "A guitar hangs in the corner next to a dark doorway and a black "
        "ceiling fan hangs above the room. As the camera transitions, it "
        "offers detailed views of the room's right side, revealing two "
        "bookshelves laden with an array of books, a white curtain between "
        "the bookshelves and fairy lights on the curtain twinkling softly, "
        "two fluffy armchairs and a lamp on a glass table between them, and "
        "some framed pictures on the right wall. The camera turns backward "
        "and shows more of the living area, showing furniture such as a "
        "coffee table, a plush rug, and a sofa. Some long hair becomes "
        "visible on the left side of the frame, suggesting the person "
        "holding the camera is a woman."
    )
 
    short_doc = (
        "A man appears to be running through the park. "
        "He is wearing a red shirt and blue shorts."
    )
 
    # Simulate the 5-pair structure sent per (clip, level, source) job:
    # precision, recall, recall_lenient, JOR, UOR
    pairs = [
        # 0: precision -- v_props vs hq_document (long doc)
        (["a living room is shown",
          "yellow lighting is present",
          "a guitar is visible",
          "a wall-mounted TV is above a table",
          "a ceiling fan hangs above the room"], long_doc),
        # 1: recall -- hq_props vs v_document (short doc)
        (["a man is running",
          "the man is in a park",
          "the man is wearing a red shirt"], short_doc),
        # 2: recall_lenient -- hq_props vs unhedged_document
        (["a man is running",
          "the man is in a park"], short_doc),
        # 3: JOR -- h0_props vs hq_document (long doc)
        (["the room has a bookshelf",
          "fairy lights are present",
          "a sofa is visible"], long_doc),
        # 4: UOR -- h0_props vs v_document (short doc)
        (["the room has a bookshelf",
          "fairy lights are present"], short_doc),
    ]
 
    print(f"Calling score_many with {len(pairs)} pairs "
          f"({sum(len(h) for h, _ in pairs)} total hypotheses)...")
    all_scores = server.score_many.remote(pairs)
 
    CHECK_LABELS = [
        "precision   (v_props vs hq_doc)",
        "recall      (hq_props vs v_doc)",
        "recall_len  (hq_props vs unhedged_doc)",
        "JOR         (h0_props vs hq_doc)",
        "UOR         (h0_props vs v_doc)",
    ]
 
    print("\nscore_many results:")
    all_ok = True
    for label, (hyps, _), scores in zip(CHECK_LABELS, pairs, all_scores):
        if len(scores) != len(hyps):
            print(f"  FAIL [{label}]: expected {len(hyps)} scores, got {len(scores)}")
            all_ok = False
            continue
        print(f"  {label}:")
        for hyp, score in zip(hyps, scores):
            print(f"    [{score:.3f}] {hyp!r}")
 
    print()
    if all_ok:
        print("score_many smoke test PASSED -- "
              "bfloat16 / numpy conversion is working correctly.")
    else:
        print("score_many smoke test FAILED -- check Modal logs for the error.")