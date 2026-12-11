# VidEpiCal: Measuring Epistemic Calibration in Video-Language Models Under Visual Degradation

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Dissertation PDF](https://img.shields.io/badge/Paper-MSc%20Dissertation-green.svg)](paper/s2879727_Dissertation.pdf)

Official code, anonymized annotations, extracted Primitive Information Units (PIUs), and evaluation artifacts for the University of Edinburgh MSc Artificial Intelligence dissertation:

> **Do Video-Language Models Know What They Cannot See? Measuring Epistemic Calibration Under Video Quality Degradation**  
> Resa Kemal Saharso — School of Informatics, University of Edinburgh (2026)

---

## Overview

Vision-language models (VLMs) are trained almost exclusively on clean, high-quality captions, meaning they rarely encounter linguistic examples of visual uncertainty. **VidEpiCal** tests the **language supervision bottleneck hypothesis** in the video domain: whether VLMs adjust their confidence, specificity, hedging, and omission as input video quality degrades.

The evaluation pipeline:
1. **Stratified Sampling:** Samples 100 clips from the [ARGUS](https://arxiv.org/abs/2503.07906) video-captioning benchmark spanning three visual complexity tiers (*Easy*, *Medium*, *Hard*) derived from spatial edge density, optical-flow motion magnitude, and spectral-residual saliency.
2. **VMAF-Calibrated Degradation Ladder:** Degrades each clip across four perceptual quality levels using FFmpeg + `libvmaf` targeting VMAF scores of **90 (L0 Pristine)**, **60 (L1 Light)**, **40 (L2 Moderate)**, and **20 (L3 Severe)**, then restores original frame resolution so quality loss cannot be inferred from pixel dimensions.
3. **Multi-Model, Multi-Arm Inference:** Generates captions from **Gemini Flash Lite** (Vertex AI) and **Qwen3-VL-8B-Instruct** (Modal A100) across four prompting arms: **Baseline**, **Agnostic Notice**, **Ordinal Label**, and **VCAP** (two-stage Visual Confidence-Aware Prompting), yielding **3,198 scored VLM records**.
4. **PIU Extraction & Bidirectional Entailment:** Decomposes every human and model caption into atomic **Primitive Information Units (PIUs)** via the DeepSeek V4 Flash API, then scores bidirectional entailment using **MiniCheck** (`flan-t5-large` on Modal A100) to compute:
   - **Factual Accuracy (Precision)** & **Recall**
   - **Justified Omission Rate (JOR)** (model-independent human calibration target)
   - **Hedging Frequency (HF)**, **Detail Density** (PIUs/sentence), and **Specificity** (WordNet head-noun depth)

---

## Key Findings

![Hedging Frequency by Intervention vs. Human Baseline](results/figures/hedging_frequency_deep_dive.png)

* **Flat baseline accuracy vs. rising human caution:** Baseline factual accuracy is low (~0.41) and essentially flat across L0–L3 for both Gemini Flash Lite and Qwen3-VL-8B (range = `0.026`), while human **Justified Omission Rate (JOR)** rises **+16.1 percentage points** from L0 to L3 (Spearman $\rho = 0.377, p < 10^{-13}$).
* **Baseline hedging fails to track degradation:** Human hedging frequency increases significantly with degradation ($\rho = 0.194, p_{\text{BH}} = 0.001$), whereas neither model shows a significant baseline trend (Gemini $\rho = 0.038, p_{\text{BH}} = 0.588$; Qwen $\rho = 0.099, p_{\text{BH}} = 0.152$). The human–Gemini hedging gap widens from negligible at L0 ($d = 0.072$) to a medium effect at L3 ($d = 0.578$).
* **Prompted hedging is decoupled from correctness:** Across 27 Benjamini-Hochberg-significant intervention effects, every prompt that significantly increases hedging simultaneously **reduces factual accuracy**, and high-hedging captions are not more accurate than low-hedging ones (Mann-Whitney $U$, $p = 0.234$).
* **Specificity is the one calibration-consistent exception:** Explicitly stating an ordinal quality label significantly reduces WordNet head-noun depth at severe degradation for both models (Gemini: `-0.322` at L3; Qwen: `-0.260` at L2, `-0.278` at L3, $p_{\text{BH}} < 0.001$) without sacrificing accuracy.

| Model / Source | L0 Factual Acc. | L3 Factual Acc. | L0 → L3 Hedging Freq. | L0 → L3 Recall / Human JOR |
| :--- | :---: | :---: | :---: | :---: |
| **Human Reference** | — | — | `0.027 → 0.062` ($p_{\text{BH}} = 0.001$) | JOR: `0.018 → 0.179` (`+16.1pp`) |
| **Gemini Flash Lite** | `0.413` | `0.387` | `0.023 → 0.024` (n.s.) | Recall: `0.518 → 0.528` (`+1.0pp`) |
| **Qwen3-VL-8B** | `0.411` | `0.388` | `0.029 → 0.047` (n.s.) | Recall: `0.595 → 0.538` (`-5.7pp`) |

---

## Repository Structure

```text
VidEpiCal/
├── paper/
│   └── s2879727_Dissertation.pdf          # Complete MSc dissertation PDF
├── src/
│   ├── pipeline/
│   │   ├── sample_clips.py                # Stage 1: Stratified complexity & duration sampling
│   │   ├── video_degrade.py               # Stage 2: FFmpeg + libvmaf L0-L3 degradation ladder
│   │   └── run_piu_extraction.py          # Stage 4: DeepSeek V4 Flash API PIU extraction
│   ├── inference/
│   │   ├── modal_qwen_app.py              # Modal A100 deployment for Qwen3-VL-8B-Instruct
│   │   ├── run_inference.py               # Stage 3: Gemini Flash Lite & Qwen3-VL-8B inference
│   │   └── merge_inference_jsonl.py       # Deep-merge utility for multi-arm inference outputs
│   ├── evaluation/
│   │   ├── modal_minicheck_app.py         # Modal A100 deployment for MiniCheck entailment
│   │   ├── compute_factual_accuracy.py    # Stage 5a: Bidirectional entailment & JOR scoring
│   │   ├── compute_dimensions.py          # Stage 5b: Detail density, specificity & hedging
│   │   └── compute_iaa_piu.py             # PIU-level entailment inter-annotator agreement (0.776)
│   └── utils/
│       └── caption_normalize.py           # Shared caption formatting/normalization
├── notebooks/
│   └── evaluate_videpical.ipynb           # Full statistical analysis, tables & figure generation
├── annotation_app/                        # Streamlit multi-annotator web app (Supabase + GCS)
│   ├── app.py                             # Main annotator interface (Streamlit Community Cloud)
│   ├── admin_dashboard.py                 # Progress monitoring dashboard
│   ├── db.py                              # Postgres / Supabase access layer
│   ├── schema.sql                         # Database schema (annotators, clips, assignments, annotations)
│   ├── examples.py                        # Worked annotation examples shown to annotators
│   ├── assign_round1.py                   # Round 1 (L0 de-figuration) & IAA overlap assignment
│   ├── assign_round2.py                   # Round 2 (L1–L3 degraded) cross-annotator assignment
│   ├── gcs_upload_videos.py               # Upload clips to GCS and populate manifest URLs
│   ├── export_annotations.py              # Export annotations table to CSV
│   ├── requirements.txt                   # Streamlit Cloud runtime dependencies
│   ├── requirements-tools.txt             # Local CLI script dependencies (GCS + Postgres)
│   └── README.md                          # Deployment & database setup guide
├── tools/
│   ├── video_annotator.py                 # Local Tkinter GUI for offline video annotation
│   └── video_caption_viewer.py            # Local Tkinter GUI for qualitative caption inspection
├── data/
│   ├── metadata/
│   │   ├── video_samples.csv              # 100 sampled ARGUS clips
│   │   ├── visual_complexity.csv          # Spatial, motion, saliency scores & Easy/Medium/Hard tiers
│   │   ├── upload_clips_manifest.csv      # Full 400-clip (L0–L3) annotation upload manifest
│   │   ├── l0_vmaf_cache.json             # Baseline L0 VMAF reference cache
│   │   └── degradation_manifest.json      # Per-clip FFmpeg/VMAF parameters for L0-L3
│   ├── annotations/
│   │   ├── annotations.csv                # Anonymized human reference captions (Annotator A-E)
│   │   └── iaa_overlap.csv                # Double-annotated overlap subset for IAA
│   └── processed/
│       ├── inference_results_all.jsonl    # Merged VLM captions (3,198 records)
│       └── extracted_pius_all.jsonl       # Merged PIU extractions (3,598 records)
├── results/                               # Scored CSVs, statistical test outputs & LaTeX tables
│   └── figures/                           # Dissertation & diagnostic plots (PNG)
├── requirements.txt
├── .env.example
├── .gitignore
└── LICENSE
```

> **Note on raw video files:** Raw and degraded ARGUS video clips are excluded from this repository due to file size and upstream dataset licensing. To regenerate the degraded clips, download the ARGUS clips listed in `data/metadata/video_samples.csv` and run `src/pipeline/video_degrade.py` with the parameters recorded in `data/metadata/degradation_manifest.json`.

---

## Setup

### 1. Environment & Python Dependencies

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"
```

### 2. System Requirements (for Video Degradation only)

* **FFmpeg** compiled with **`libvmaf`** support (`ffmpeg -filters | grep libvmaf`).

### 3. API & Cloud Credentials (for Running Inference / Extraction / Scoring)

Copy `.env.example` to `.env` and populate your credentials:
* **Vertex AI / Gemini:** `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION` (or `GEMINI_API_KEY`)
* **DeepSeek API:** `DEEPSEEK_API_KEY`
* **Modal:** Run `modal token new` to deploy `modal_qwen_app.py` and `modal_minicheck_app.py`.

---

## Reproducing Results

### Option A: Reproduce All Tables, Statistical Tests & Figures (No GPU / APIs Required)

All pre-computed captions, PIUs, and evaluation CSVs are included in `data/processed/` and `results/`. Open and run:

```bash
jupyter notebook notebooks/evaluate_videpical.ipynb
```

### Option B: Run the Full Pipeline End-to-End

1. **Sample & Degrade Clips:**
   ```bash
   python src/pipeline/sample_clips.py --help
   python src/pipeline/video_degrade.py --input data/raw_videos/ --output data/degraded_videos/
   ```
2. **Deploy Qwen3-VL-8B & Run Inference:**
   ```bash
   modal deploy src/inference/modal_qwen_app.py
   python src/inference/run_inference.py --help
   python src/inference/merge_inference_jsonl.py --inputs <arm1.jsonl> <arm2.jsonl> --output data/processed/inference_results_all.jsonl
   ```
3. **Extract PIUs (DeepSeek V4 Flash API):**
   ```bash
   python src/pipeline/run_piu_extraction.py --help
   ```
4. **Deploy MiniCheck & Score Entailment / IAA:**
   ```bash
   modal deploy src/evaluation/modal_minicheck_app.py
   python src/evaluation/compute_factual_accuracy.py --help
   python src/evaluation/compute_iaa_piu.py --help
   ```
5. **Run Statistical Evaluation:**
   Execute `notebooks/evaluate_videpical.ipynb` to regenerate all CSVs and plots under `results/`.

---

### Option C: Deploy the Multi-Annotator Web App (Streamlit)

The human reference captions in `data/annotations/annotations.csv` were collected using the Streamlit web app in `annotation_app/` (backed by Supabase Postgres and Google Cloud Storage):

```bash
cd annotation_app
pip install -r requirements.txt
streamlit run app.py
```

See [`annotation_app/README.md`](annotation_app/README.md) for the full database schema setup (`schema.sql`), GCS upload script (`gcs_upload_videos.py`), two-round cross-annotator assignment (`assign_round1.py`, `assign_round2.py`), and Streamlit Community Cloud deployment instructions.

---

## Ethics & Anonymization

Human annotation data collection received approval from the University of Edinburgh School of Informatics Research Ethics Committee (**Ethics Application #715519**, approved 2026-07-23). All annotator identifiers in `data/annotations/annotations.csv` and `data/annotations/iaa_overlap.csv` are fully anonymized (`Annotator A`–`Annotator E`), and no personally identifiable information is stored in this repository.

---

## Citation

If you use VidEpiCal's pipeline, PIU schema, or evaluation dataset in your research, please cite:

```bibtex
@mastersthesis{saharso2026videpical,
  author  = {Resa Kemal Saharso},
  title   = {Do Video-Language Models Know What They Cannot See? Measuring Epistemic Calibration Under Video Quality Degradation},
  school  = {School of Informatics, University of Edinburgh},
  year    = {2026}
}
```
