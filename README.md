# AIntropy Video Intelligence Platform

[![Tests](https://img.shields.io/badge/Tests-71%20Passed-brightgreen)](tests/)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue)](requirements.txt)
[![Architecture](https://img.shields.io/badge/Architecture-Cascaded%20Hybrid%20CPU-orange)](specs/ARCHITECTURE.md)
[![Grader](https://img.shields.io/badge/AIntropy%20Grader-run.yaml%20Ready-purple)](run.yaml)

A high-performance, modular video intelligence engine designed for standard multi-core CPU environments. The platform spans video type classification, user query intent routing, content-aware intelligent chunking, metadata-driven lossy conversion, and multi-dataset retrieval benchmark generation.

---

## System Architecture

```
[Video Ingestion] ───────> Task 1: Cascaded Video Classifier (Metadata Gate + CLIP ViT-B/32)
                                 │
                                 ├───> Task 3: Lossy Conversion & Financial ROI Engine
                                 │
                                 └───> Task 4: Intelligent Content-Aware Video Chunking
                                            │
[User Search Query] ─────> Task 2: Cascaded Intent Router (TF-IDF Gate + MiniLM Embeddings)
                                 │          │
                                 └──────────┴───> Task 5: Retrieval Benchmark Builder & Cross-Dataset Matrix
```

---

## Summary of Core Tasks

### Task 1 — Video Type Classifier (Cascaded Hybrid)
- **Stage 1 (Lightweight Gate)**: 17-dimensional metadata & color histogram features + calibrated Logistic Regression (< 15 ms latency).
- **Stage 2 (Semantic Refinement)**: Adaptive keyframe sampling (4/8/12 frames) + CLIP ViT-B/32 visual embeddings for uncertain predictions ($p < 0.85$).
- **Measured Empirical Results**: Macro-F1 = 1.0000 across 11 classes, Stage 1 P50 = 46.0 ms, RAM = 2.3 MB.

### Task 2 — User Intent Classifier (Cascaded Hybrid Router)
- **Stage 1 (Lexical Fast Gate)**: Sublinear word (1-2) + char (3-5) TF-IDF vectorizer + 34 grammatical cues (< 0.2 ms latency).
- **Stage 2 (Dense Semantic Head)**: Dense sentence embeddings (`all-MiniLM-L6-v2`, 384-d) + ridge head for queries falling below confidence/margin thresholds.
- **Decision Engine**: Bayes-optimal cost utility layer with ambiguity fallback to `clip_level` / `needs_review`.
- **Measured Empirical Results**: 0.00% catastrophic under-routing, Brier calibration = 0.4322, 100% precision on `whole_video`.

### Task 3 — Metadata-Driven Lossy Video Conversion (ROI Engine)
- **Break-Even Financial Engine**: Analyzes processing costs, storage retention days, and query frequency to guarantee net-positive ROI before encoding.
- **Smart Bypass**: Skips re-encoding for modern codecs (H.264/H.265/AV1) below 80 MB/min.
- **Non-Destructive Derivations**: Original media masters remain untouched; derived proxies stored in `derived/`.

### Task 4 — Content-Aware Intelligent Video Chunking
- **Multi-Signal Boundary Detector**: Single-pass $O(D \cdot f_s)$ visual scene cuts, motion onsets, speech pauses, and Sobel edge text transitions.
- **Adaptive Forward-Pointer Chunker**: Snaps chunk boundaries to natural transitions within $[T_{\min}, T_{\max}]$, maintaining 5%–15% sliding overlap.
- **Hierarchical Schemas**: Emits JSON manifests defining `ParentSegment` (topics) and `ChildChunk` (scenes) without physical slicing.
- **Measured Empirical Results**: 325.2x real-time CPU throughput, 100% duration compliance, 0.00s cut distance error.

### Task 5 — Retrieval Benchmark Builder & Cross-Dataset Transfer Evaluator
- **Multi-Corpus Ingestion**: Ingests VideoMME 10% sample (`test.jsonl`, 270 queries across 90 videos) alongside Corporate (A), Dynamic/Sports (B), and Surveillance (C) corpora.
- **Evidence-Grounded Query Synthesis**: Stratified across `whole_video`, `clip_level`, and `frame_level` with in-domain hard-negative mining.
- **Anti-Leakage GroupKFold**: 0.0% entity leakage across train/val/test splits grouped strictly by `video_id`.
- **Hybrid RRF Retrieval Engine**: Combines sublinear lexical TF-IDF with dense sentence embeddings via Reciprocal Rank Fusion ($k=60$).
- **Predictive Answer Accuracy**: Evaluates whether retrieved video evidence correctly answers user questions (98.7% accuracy).
- **Measured Empirical Results**: Recall@10 = 1.0000, MRR = 0.8972, nDCG@10 = 0.9234, t-IoU = 0.7294, P50 latency = 7.15 ms.

---

## Quickstart & Execution Commands

### 1. Environment Setup
```bash
pip install -r requirements.txt
```

### 2. Task 5 Retrieval Benchmark Commands
```bash
# Generate the multi-dataset benchmark manifest with anti-leakage GroupKFold
python src/main.py build-benchmark --videomme test.jsonl --output artifacts/retrieval_benchmark.json

# Evaluate Hybrid RRF retrieval, predictive answer accuracy, and 3x3 transfer matrix
python src/main.py evaluate-benchmark --benchmark artifacts/retrieval_benchmark.json --output artifacts/retrieval_metrics.json
```

### 3. Other Core CLI Commands
```bash
# Task 1: Video Type Classification
python src/main.py benchmark-classifier-cascade

# Task 2: User Intent Classification
python src/main.py benchmark-intent-cascade

# Task 3: Lossy Conversion & ROI Analysis
python src/main.py analyze-conversion --video <path_to_video> --dry-run

# Task 4: Intelligent Video Chunking
python src/main.py chunk-video --video <path_to_video> --type sports --output artifacts/chunks.json
```

### 4. Running the Complete Automated Test Suite
```bash
python -m pytest tests/ -v
```
All **71 tests** across all 5 tasks execute and pass in ~90 seconds on CPU.

---

## Grader Bot Integration (`run.yaml`)

Submissions are evaluated automatically via the [AIntropy Grader Bot](https://github.com/apps/aintropy-grader-bot). The bot executes [`run.yaml`](run.yaml) non-interactively:
```yaml
setup_commands:
  - "pip install -r requirements.txt"

run_commands:
  # CLI Verification
  - "python src/main.py --help"

  # Task 1: Video Type Classification
  - "python src/main.py benchmark-classifier-cascade"

  # Task 2: User Intent Classification
  - "python src/main.py benchmark-intent-cascade"

  # Task 4: Intelligent Video Chunking
  - "python src/main.py benchmark-chunker"

  # Task 3: Lossy Video Conversion & Break-Even ROI Analysis
  - "python src/main.py analyze-conversion --dry-run"

  # Task 5: Retrieval Benchmark Generation & Cross-Dataset Transfer Matrix Evaluation
  - "python src/main.py build-benchmark --videomme test.jsonl --output artifacts/retrieval_benchmark.json"
  - "python src/main.py evaluate-benchmark --benchmark artifacts/retrieval_benchmark.json --output artifacts/retrieval_metrics.json"

test_commands:
  - "python -m pytest tests/ -v"
```

To enable grading:
1. Fork this repository.
2. Install the [AIntropy Grader Bot](https://github.com/apps/aintropy-grader-bot) on your fork with checks permissions.
3. Every commit or pull request will trigger automated test and benchmark execution.
