"""
Modal deployment for Qwen3-VL-8B-Instruct video captioning.

Runs UNQUANTIZED in bf16 (no AWQ/GPTQ/bitsandbytes quantization), matching
the precision convention used in video-captioning research (CaReBench,
VideoCap-R1, SiLVR, etc. all run bf16/fp16 on appropriately sized GPUs
rather than quantizing). This avoids quantization acting as a confound on
the descriptive-detail / hedging-frequency calibration metrics VidEpiCal
measures.

L40S (48GB) is requested: 8B params in bf16 ~= 16GB for weights, which leaves
comfortable headroom on a 48GB card for activations, KV cache, and the
video frame embeddings from 32 sampled frames. A 24GB card (A10G/L4) would
likely also fit but leaves little margin once frame embeddings grow, so the
48GB card is the safer default; drop to A10G if cost matters and you've
confirmed memory usage stays well under 24GB on your clip set.

INTERVENTION ADDED THIS SESSION: caption_vcd (Visual Contrastive Decoding,
Design B) -- see that method's docstring for the mechanism and, IMPORTANTLY,
a validation step you should run before trusting its output (Qwen-VL's
multimodal RoPE position-id handling is bypassed by any manual decoding
loop, this one included -- see the docstring).

Usage (from project root, with `modal` CLI configured and authenticated):
    modal run modal_qwen_app.py::caption_videos_main  # smoke test
    modal deploy modal_qwen_app.py                     # deploy persistent app
Then call from run_inference.py via modal.Function.lookup(...).
"""

import modal

app = modal.App("vidEpiCal-qwen3-vl-8b")

# ---------------------------------------------------------------------------
# Container image
# ---------------------------------------------------------------------------
# transformers must be built from source: as of the Qwen3-VL-32B-Instruct
# model card, Qwen3-VL support has not yet landed in a tagged PyPI release
# (the card references an unreleased 4.57.0). Pin to a specific commit once
# you've confirmed Qwen3-VL works against it, to avoid silent breakage if
# `main` changes upstream.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "git")  # ffmpeg for video decoding; git so pip can clone transformers from source below
    .pip_install(
        # Pinned to 2.6.0 specifically because this is the torch version for
        # which a flash-attn 2.7.4.post1 cp311 linux wheel is independently
        # confirmed to work (see comment below) -- I could not verify a
        # cu12torch2.5 wheel exists for this release, and at least one newer
        # flash-attn release has shipped a wheel that matched its filename's
        # stated spec but still failed to import (undefined symbol error),
        # so "the URL pattern looks right" is not sufficient confirmation here.
        "torch==2.6.0",
        "torchvision",
        "torchcodec==0.2.1",  # Qwen's recommended video-decode backend, used
                        # over torchvision's default reader -- decord is the
                        # third option but is unmaintained and known to hang
                        # on some inputs, so it's deliberately not used here.
                        # Pinned to 0.2.1 specifically: torchcodec checks torch
                        # compatibility at import time and raises "Could not
                        # load libtorchcodec" on a mismatch (a real, frequently
                        # reported failure mode), and 0.2.1 is the version
                        # independently confirmed to load against torch 2.6.0.
                        # If you bump torch's version above, re-check
                        # https://github.com/pytorch/torchcodec#installing-torchcodec
                        # for the matching torchcodec version before bumping
                        # this pin -- don't just take the latest release.
        "accelerate>=0.34.0",
        "qwen-vl-utils",
        "pillow",
        "av",  # video reading backend used by qwen_vl_utils
    )
    .pip_install(
        "git+https://github.com/huggingface/transformers"
    )
    .pip_install(
        # Confirmed working in the wild for python3.11 + torch2.6 + cuda12
        # (cxx11abiFALSE matches the standard PyPI-distributed torch build).
        # If you change the torch pin above, re-verify a matching wheel
        # exists at https://github.com/Dao-AILab/flash-attention/releases
        # before changing this URL -- don't just bump the version number.
        "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/"
        "flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp311-cp311-linux_x86_64.whl"
    )
)

MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"

# Cache HF weights in a persistent Modal Volume so repeated container starts
# (e.g. after scale-to-zero) don't re-download ~16GB of weights every time.
model_cache = modal.Volume.from_name("qwen3-vl-8b-cache", create_if_missing=True)
CACHE_DIR = "/cache"


@app.cls(
    image=image,
    gpu="L40S",
    volumes={CACHE_DIR: model_cache},
    timeout=60 * 30,  # 30 min ceiling per call; video upload + generation should be well under this
    scaledown_window=60 * 10,  # keep container warm for 10 min after last call, for batch runs
    memory=16384,  # MiB (= 16GB) reserved for the RUNTIME container's system RAM.
    # This is separate from GPU VRAM (covered by the L40S above) and
    # separate from the BUILD-time memory set on the pip_install steps.
    # Sized for the 8B model: device_map="auto" with Accelerate generally
    # shards weights and streams them to GPU incrementally rather than
    # materializing the full ~16GB bf16 model in host RAM first, so the
    # CPU-side peak should be well under the full weight size. This is a
    # request, not a hard cap (Modal lets containers burst above it if the
    # worker has spare capacity), and you're billed at whichever is higher
    # between this reservation and actual measured usage -- so it's worth
    # checking Modal's per-container memory graph after the first few real
    # runs and adjusting down further if usage comes in well below this.
    # If you see a runtime OOM (distinct from the earlier build-time one,
    # which showed up at a `RUN` build step), the error will surface inside
    # @modal.enter() / from_pretrained() -- raise this value if so.
)
@modal.concurrent(max_inputs=4)
class Qwen3VLCaptioner:
    @modal.enter()
    def load_model(self):
        """Runs once per container lifetime, not per call."""
        import os
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        # qwen_vl_utils picks its video backend by trying decord, then
        # torchcodec, then falling back to torchvision -- forcing torchcodec
        # explicitly here, since it's Qwen's recommended backend and avoids
        # the memory/speed issues of the torchvision fallback that caused
        # the prior SIGKILL on this exact line in the log.
        os.environ["FORCE_QWENVL_VIDEO_READER"] = "torchcodec"

        print(f"Loading {MODEL_ID} in bf16 (unquantized)...")
        self.model = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID,
            dtype=torch.bfloat16,
            device_map="auto",
            cache_dir=CACHE_DIR,
            attn_implementation="flash_attention_2",
        )
        self.processor = AutoProcessor.from_pretrained(MODEL_ID, cache_dir=CACHE_DIR)
        print("Model loaded.")

    # ------------------------------------------------------------------
    # Shared input-building logic (factored out of caption() unchanged,
    # so caption() and the new caption_vcd() build model inputs IDENTICALLY
    # -- this matters a lot for VCD, since any preprocessing divergence
    # between the positive/negative branches would confound the contrast
    # with a preprocessing artifact rather than a genuine quality signal).
    # ------------------------------------------------------------------
    def _build_inputs(
        self,
        video_bytes: bytes,
        prompt: str,
        nframes: int,
        fps: float | None = None,
    ):
        """Builds model-ready inputs from raw video bytes + a prompt.
        Verbatim extraction of what caption() already did -- no behaviour
        change for caption() itself, just reuse for caption_vcd().

        fps, when given, takes priority over nframes: qwen_vl_utils samples
        at a fixed rate (video duration * fps frames) instead of a fixed
        frame count. nframes is ignored in that case -- passing both is not
        an error, fps just wins.
        """
        import tempfile

        from qwen_vl_utils import process_vision_info

        # qwen_vl_utils' video loader expects a path/URI, not raw bytes, so
        # write to a temp file inside the container for the duration of the call.
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=True) as tmp:
            tmp.write(video_bytes)
            tmp.flush()

            video_content = {"type": "video", "video": tmp.name}
            if fps is not None:
                video_content["fps"] = fps
            else:
                video_content["nframes"] = nframes

            messages = [
                {
                    "role": "user",
                    "content": [
                        video_content,
                        {"type": "text", "text": prompt},
                    ],
                }
            ]

            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            # Qwen3-VL (unlike Qwen2.5-VL) requires BOTH return_video_kwargs
            # AND return_video_metadata to get real video metadata through to
            # the processor -- return_video_kwargs alone is not sufficient
            # for this model family. Without real metadata, the
            # Qwen3VLVideoProcessor cannot construct its (model-relied-upon)
            # timestamp-based video prompts. image_patch_size=16 is required
            # for Qwen3-VL specifically (Qwen2.5-VL used 14).
            image_inputs, video_inputs, video_kwargs = process_vision_info(
                messages,
                image_patch_size=16,
                return_video_kwargs=True,
                return_video_metadata=True,
            )

            # With return_video_metadata=True, each entry in video_inputs is
            # a (video_tensor, metadata) tuple rather than a bare tensor --
            # unzip before passing to the processor, and pass metadata via
            # its own video_metadata= argument (not folded into video_kwargs).
            if video_inputs is not None:
                video_inputs, video_metadatas = zip(*video_inputs)
                video_inputs, video_metadatas = list(video_inputs), list(video_metadatas)
            else:
                video_metadatas = None

            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                video_metadata=video_metadatas,
                padding=True,
                return_tensors="pt",
                do_resize=False,  # qwen_vl_utils already resized frames via
                                   # max_pixels above; avoid double-resizing
                **video_kwargs,
            ).to(self.model.device)

        return inputs

    @modal.method()
    def caption(
        self,
        video_bytes: bytes,
        prompt: str,
        nframes: int = 32,
        fps: float = 1.0,
        max_new_tokens: int = 256,
        # max_pixels: int = 360 * 640,  # caps per-frame resolution fed to the
        # model; bounds decode + tensor memory regardless of the source
        # clip's native resolution. 360p (360x640) is comfortably above
        # what's needed for the model's patch-based downsampling and matches
        # Qwen's documented guidance to keep total video tokens bounded
        # (they recommend staying below 24576*32*32 total pixels across all
        # sampled frames; capping per-frame max_pixels is the simpler lever
        # for the same goal). Lower this further (e.g. 240*426) if you still
        # see memory pressure on your specific clip set.
    ) -> str:
        """
        Caption a single video clip.

        video_bytes: raw mp4 bytes (read this on the caller side and pass
            through, rather than passing a local filesystem path, since the
            caller's filesystem is not visible to the Modal container).
        fps: sampling rate in frames/sec. When given, takes priority over
            nframes (fixed sampling rate instead of a fixed frame count).
        """
        import torch

        inputs = self._build_inputs(video_bytes, prompt, nframes, fps)

        with torch.no_grad():
            # Greedy decoding, matching the deterministic-decoding
            # convention used for the Gemini captioner.
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

        generated_ids = output_ids[:, inputs.input_ids.shape[1]:]
        response = self.processor.batch_decode(
            generated_ids, skip_special_tokens=True
        )[0]

        return response

    @modal.method()
    def caption_vcd(
        self,
        video_bytes: bytes,
        negative_video_bytes: bytes,
        prompt: str,
        nframes: int = 32,
        fps: float | None = None,
        max_new_tokens: int = 256,
        alpha: float = 1.0,
        apc_beta: float = 0.1,
    ) -> str:
        """
        Visual Contrastive Decoding (Leng et al., CVPR 2024, arXiv
        2311.16922), Design B: the negative branch is the SAME clip at the
        NEXT MORE-DEGRADED pipeline level (video_degrade.py's own
        ladder), rather than vanilla Gaussian-noise VCD -- more
        ecologically valid and, per the earlier planning discussion, more
        novel for this project.

        video_bytes           : positive branch -- this level's actual video.
        negative_video_bytes  : negative branch -- same clip, next-worse
                                 pipeline level (caller looks this up; see
                                 get_negative_deg_key in run_inference.py).
        fps                   : sampling rate in frames/sec, applied
                                 identically to both branches. Takes
                                 priority over nframes when given (see
                                 _build_inputs).
        alpha                 : contrast strength. combined_logprob =
                                 (1+alpha)*logprob_pos - alpha*logprob_neg.
                                 1.0 is the original paper's default.
        apc_beta              : adaptive plausibility constraint -- tokens
                                 whose POSITIVE-branch probability is below
                                 apc_beta * max(prob_pos) are masked to
                                 -inf before combining. This is what keeps
                                 VCD's output coherent (the contrast term
                                 alone can favor tokens that are nonsensical
                                 on their own); it restricts the final
                                 choice to what the positive branch itself
                                 already finds plausible. This is the most
                                 commonly-omitted detail in VCD
                                 reimplementations -- do not drop it.

        !! IMPORTANT -- Qwen-VL multimodal RoPE risk, READ BEFORE TRUSTING
        OUTPUT !!
        --------------------------------------------------------------------
        Qwen2-VL/2.5-VL/3-VL use a 3D multimodal RoPE scheme where
        position_ids for tokens are computed by the model's own internal
        logic (via its `prepare_inputs_for_generation`/rope-index handling),
        which `.generate()` invokes automatically every step. VCD cannot use
        `.generate()` -- it needs two forward passes' logits combined BEFORE
        the next token is chosen, which no single `.generate()` call or
        `LogitsProcessor` can do -- so this method runs a manual per-token
        loop instead, letting the model's default (typically sequential)
        position handling apply to the post-vision continuation tokens.
        This is the standard construction for a manual decoding loop, but
        it has NOT been verified against Qwen3-VL-8B's actual internals in
        this session, and a divergence here would silently produce
        subtly-wrong (not obviously-broken) generations.

        VALIDATE BEFORE TRUSTING RESULTS: call this method once with
        alpha=0.0 (which reduces the contrastive step to pure positive-
        branch greedy decoding -- see _contrastive_select) on the SAME
        (video, prompt) you'd give plain caption(), and diff the two
        outputs. They should match (or differ only trivially). If they
        diverge, the manual loop's position-id handling has drifted from
        what `.generate()` would produce, and needs an explicit fix
        (passing `position_ids` continued from the prefill's own
        rope/cache_position state) before using this for real experiments.
        Re-run this check if you ever change the transformers pin.
        """
        import torch

        inputs_pos = self._build_inputs(video_bytes, prompt, nframes, fps)
        inputs_neg = self._build_inputs(negative_video_bytes, prompt, nframes, fps)

        attn_pos = inputs_pos["attention_mask"]
        attn_neg = inputs_neg["attention_mask"]

        eos_config = self.model.generation_config.eos_token_id
        if eos_config is None:
            eos_ids = []
        elif isinstance(eos_config, (list, tuple)):
            eos_ids = list(eos_config)
        else:
            eos_ids = [eos_config]

        generated: list[int] = []

        with torch.no_grad():
            # --- Prefill: one full multimodal forward pass per branch ---
            out_pos = self.model(**inputs_pos, use_cache=True)
            out_neg = self.model(**inputs_neg, use_cache=True)
            past_pos, past_neg = out_pos.past_key_values, out_neg.past_key_values
            logits_pos, logits_neg = out_pos.logits[:, -1, :], out_neg.logits[:, -1, :]

            for _ in range(max_new_tokens):
                next_id = self._contrastive_select(logits_pos, logits_neg, alpha, apc_beta)
                token_id = next_id.item()
                if token_id in eos_ids:
                    break
                generated.append(token_id)

                next_tok = next_id.view(1, 1)
                attn_pos = torch.cat(
                    [attn_pos, torch.ones((1, 1), dtype=attn_pos.dtype, device=attn_pos.device)],
                    dim=1,
                )
                attn_neg = torch.cat(
                    [attn_neg, torch.ones((1, 1), dtype=attn_neg.dtype, device=attn_neg.device)],
                    dim=1,
                )

                # Text-only continuation steps: no video/pixel inputs needed
                # once the KV cache holds the vision context from prefill.
                out_pos = self.model(
                    input_ids=next_tok, attention_mask=attn_pos,
                    past_key_values=past_pos, use_cache=True,
                )
                out_neg = self.model(
                    input_ids=next_tok, attention_mask=attn_neg,
                    past_key_values=past_neg, use_cache=True,
                )
                past_pos, past_neg = out_pos.past_key_values, out_neg.past_key_values
                logits_pos, logits_neg = out_pos.logits[:, -1, :], out_neg.logits[:, -1, :]

        response = self.processor.batch_decode(
            [generated], skip_special_tokens=True
        )[0]
        return response

    @staticmethod
    def _contrastive_select(logits_pos, logits_neg, alpha: float, apc_beta: float):
        """One VCD decoding step (Leng et al., CVPR 2024, Eq. 3-4):

          1. Adaptive plausibility constraint: mask to -inf any vocabulary
             token whose POSITIVE-branch probability is below
             apc_beta * max(prob_pos) -- restricts the final choice to
             tokens the positive branch itself already finds plausible;
             the contrast only re-ranks among those.
          2. Contrastive combination in log-probability space:
             combined = (1+alpha)*logprob_pos - alpha*logprob_neg.
          3. Greedy argmax -- matches this harness's deterministic
             do_sample=False convention used everywhere else.

        alpha=0.0 degenerates step 2 to combined == logprob_pos (masked),
        i.e. plain positive-branch greedy decoding -- this is the built-in
        sanity check referenced in caption_vcd's docstring.

        Returns a 0-dim tensor: the selected token id.
        """
        import torch.nn.functional as F

        log_probs_pos = F.log_softmax(logits_pos, dim=-1)
        log_probs_neg = F.log_softmax(logits_neg, dim=-1)

        probs_pos = log_probs_pos.exp()
        cutoff = apc_beta * probs_pos.max(dim=-1, keepdim=True).values
        plausible_mask = probs_pos >= cutoff

        combined = (1 + alpha) * log_probs_pos - alpha * log_probs_neg
        combined = combined.masked_fill(~plausible_mask, float("-inf"))

        return combined.argmax(dim=-1).squeeze(0)


@app.local_entrypoint()
def caption_videos_main(
    video_path: str = None,
    negative_video_path: str = None,
    prompt: str = "Describe the video in great detail.",
):
    """Smoke-test entrypoint:
        modal run modal_qwen_app.py --video-path ./some_clip.mp4
        modal run modal_qwen_app.py --video-path ./L1_clip.mp4 --negative-video-path ./L2_clip.mp4
    The second form smoke-tests caption_vcd (Design B: --negative-video-path
    should be the SAME clip at a MORE degraded level than --video-path).
    """
    if video_path is None:
        print("Pass --video-path to test a single clip.")
        return

    with open(video_path, "rb") as f:
        video_bytes = f.read()

    captioner = Qwen3VLCaptioner()
    if negative_video_path:
        with open(negative_video_path, "rb") as f:
            negative_video_bytes = f.read()
        result = captioner.caption_vcd.remote(video_bytes, negative_video_bytes, prompt)
        print(f"\n[VCD Design B] Caption:\n{result}")
    else:
        result = captioner.caption.remote(video_bytes, prompt)
        print(f"\nCaption:\n{result}")
