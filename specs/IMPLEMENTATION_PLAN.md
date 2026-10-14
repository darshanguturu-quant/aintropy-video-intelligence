# Phased Implementation Plan & Execution Roadmap
## AIntropy Video Intelligence Platform

| Document Attribute | Details |
|---|---|
| **Project** | AIntropy Video Intelligence Engine & Evaluation Suite |
| **Document Version** | 1.1.0-HYBRID-SPEC |
| **Author** | Senior ML Engineer & Software Architect |
| **Status** | Approved Specification Layer (Pre-Implementation) |
| **Execution Mandate** | Strict Dependency Sequencing, Verification Gates, Zero Early Coding |

---

## 1. Roadmap Overview & Dependency Graph

The implementation is broken into six distinct, testable phases. To avoid technical debt and regressions, no phase may begin until the preceding phase passes its **Verification Gate**.

```mermaid
flowchart TD
    P0["Phase 0: Environment Scaffolding & Grader Configuration"] --> P1["Phase 1: Task 1 - Cascaded Hybrid Video Classifier & Baselines"]
    P0 --> P2["Phase 2: Task 2 - User Intent Classifier & Bayes Router"]
    P1 --> P3["Phase 3: Task 3 - Metadata Lossy Conversion & ROI Engine"]
    P1 --> P4["Phase 4: Task 4 - Intelligent Content-Aware Chunker"]
    P2 & P4 --> P5["Phase 5: Task 5 - Retrieval Benchmark Builder & Cross-Dataset Suite"]
    P1 & P2 & P3 & P4 & P5 --> P6["Phase 6: run.yaml Harmonization, Docs & Grader Pre-Flight"]
```

---

## 2. Phase Breakdown & Milestones

### Phase 0: Environment Setup, Scaffolding & Governance
- **Objectives**: Establish repository layout, lock dependencies, configure testing frameworks, and set up the AIntropy Grader Bot permissions.
- **Tasks**:
  1. Initialize clean git repository structure with standard directories:
     - `src/` (implementation source code)
     - `docs/` (technical writeups and design specifications)
     - `tests/` (unit and integration tests)
     - `specs/` (system specification layer)
     - `run.yaml` (grader entrypoint)
  2. Author pinned `requirements.txt` based on `specs/TECH_STACK.md` (including `open-clip-torch`, `torch`, `scikit-learn`, `ffmpeg-python`).
  3. Validate external requirements: verify `ffmpeg` and `ffprobe` availability on `$PATH`.
  4. Verify manual requirement: Document installation of the **AIntropy Grader Bot** GitHub App (`https://github.com/apps/aintropy-grader-bot`) with read/write access to repository checks.
- **Verification Gate G-0**:
  - `python -m pytest` executes and succeeds on an initial sanity test.
  - `ffprobe -version` returns successfully.
  - Directory structure matches the standard problem set layout.

---

### Phase 1: Task 1 — Cascaded Hybrid Video Type Classifier & Baseline Suite
- **Dependencies**: Phase 0.
- **Objectives**: Build the media probing pipeline, implement the two-stage Cascaded Hybrid Classifier with adaptive frame sampling, and benchmark against metadata-only, MobileNetV3-only, and CLIP-only baselines.
- **Tasks**:
  1. Implement `src/profiler.py`: Subprocess-based `ffprobe` wrapper extracting duration, streams, bitrates, dimensions, and codecs with error-safe fallbacks.
  2. Implement Stage 1 (`src/classifier/stage1.py`):
     - Fast extraction of normalized metadata + coarse color histogram mean/std and pixel differences over 2–4 fast keyframes.
     - Fast classifier: Calibrated `HistGradientBoostingClassifier` / Logistic Regression.
  3. Implement Stage 2 (`src/classifier/stage2.py`):
     - **Adaptive Frame Sampler**: Dynamically samples 4, 8, or 12 frames based on duration ($\le 5$ min, 5–30 min, $> 30$ min) and scene entropy.
     - Visual Feature Extractor: Pretrained CLIP (`ViT-B/32` or compact `RN50`).
     - Classification Head: Calibrated linear softmax head over mean-pooled CLIP embeddings.
  4. Implement Cascade Router (`src/classifier/cascade.py`):
     - Evaluates Stage 1 confidence $p_1$. If $p_1 \ge \theta_{\text{escalate}}$ (e.g. 0.85), return prediction; otherwise escalate to Stage 2.
     - Tracks and logs **escalation rate** and per-stage latency.
  5. Implement Baseline Comparison Suite (`src/classifier/baselines.py`):
     - Metadata-only classifier.
     - MobileNetV3-only classifier (fixed 8 frames).
     - CLIP-only classifier (unconditional 100% CLIP inference).
  6. CLI verbs in `src/main.py`:
     - `python src/main.py train-classifier --manifest <labels.csv>`
     - `python src/main.py predict-type --video <path>`
     - `python src/main.py benchmark-classifier-cascade --manifest <test.csv>`
  7. Add unit tests in `tests/test_classifier.py`.
- **Verification Gate G-1 (Provisional Acceptance Targets)**:
  - Cascaded Macro-F1 $\ge 0.80$ on held-out test split.
  - Escalation rate $\le 25\%$ (at least 75% of videos resolved at Stage 1).
  - Effective P50 latency $< 50$ ms on 4-core CPU.
  - Outperforms metadata-only baseline by $\ge 8\%$ Macro-F1 and matches CLIP-only within $2\%$ at $4\times$ lower compute cost.
  - Unit tests achieve > 85% code coverage for Phase 1 modules.

---

### Phase 2: Task 2 — Cascaded Hybrid User Intent Classifier & Bayes Router
- **Dependencies**: Phase 0.
- **Objectives**: Build the two-stage Cascaded Hybrid Intent Router (`whole_video`, `frame_level`, `clip_level`), implement lexical gating + sentence embedding refinement, establish ambiguity handling with Bayes-optimal regret minimization, and benchmark against the complete suite of alternatives.
- **Tasks**:
  1. Ingest and parse reference labels: VideoMME 10% sample (`aintropy-ai/video-mme-sample10`) gold intent annotations across 270 questions (`whole_video`, `frame_level`, `clip_level`).
  2. Implement `src/intent/features.py`:
     - Text normalizer (NFKC normalization, lowercase standardizing, punctuation handling, whitespace collapse).
     - 34 handcrafted regex cue extractors (temporal anchors like `\b\d{1,2}:\d{2}\b` or "at 14:20", WH-interrogatives, frame OCR markers, clip action verbs, whole-video synopsis tokens, length features).
     - Word unigram/bigram and character 3-5 gram sublinear TF-IDF vectorizer.
  3. Implement Stage 1 (`src/intent/stage1.py`):
     - Calibrated Multinomial Logistic Regression model with Platt scaling / temperature scaling ($T_1$).
     - Probability margin and confidence calculator.
     - Gating condition: $p_{\max}^{(1)} \ge \theta_{\text{escalate\_intent}}$ (provisional 0.82) AND $m^{(1)} \ge \Delta_{\text{margin}}$ (provisional 0.30) for sub-millisecond early exit.
  4. Implement Stage 2 (`src/intent/stage2.py`):
     - Sentence embedding feature extractor using `all-MiniLM-L6-v2` (384-dimensional dense semantic vector).
     - Calibrated lightweight classification head (class-balanced Logistic Regression or 2-layer MLP head with temperature scaling $T_2$).
     - Feature concatenation (384-d embeddings + normalized Stage 1 posteriors + dense cues) and posterior blending ($\mathbf{p}_{\text{final}} = \alpha \mathbf{p}_2 + (1-\alpha)\mathbf{p}_1$).
  5. Implement Cascade Router & Ambiguity Layer (`src/intent/cascade.py`):
     - Confidence and probability margin gating logic.
     - Ambiguity fallback: routes to `clip_level` when $\max(\mathbf{p}_{\text{final}}) < \theta_{\text{ambiguity}}$ (provisional 0.45).
     - Cost-sensitive Bayes decision utility layer minimizing routing regret:
       $$\hat{r} = \arg\max_r \sum_t p_{\text{final}}(t|q) \cdot U(t, r)$$
       preventing catastrophic under-routing ($whole\_video \to frame\_level$).
     - Escalation rate tracking ($\rho_{\text{intent}} = N_{\text{escalated}} / N_{\text{total}}$).
  6. Implement Standalone Runtime (`src/intent/route.py`):
     - Zero-dependency runtime module for sub-millisecond production inference.
  7. Implement Baseline Comparison Suite (`src/intent/baselines.py`):
     - Rule-Based Regex / Keyword matching baseline.
     - TF-IDF + Logistic Regression alone (unconditional Stage 1).
     - Sentence-Embedding alone (`all-MiniLM-L6-v2` unconditional Stage 2).
     - Compact Transformer baseline (DistilBERT-base sequence classifier).
     - Zero-Shot NLI baseline (DeBERTa-v3-small NLI).
     - Cloud LLM mock baseline (GPT-4o-mini format).
     - Cascaded Hybrid evaluation harness.
  8. Augment training with 450+ synthetic query templates covering all domain genres; validate against 100 held-out OOD test queries.
  9. CLI verbs in `src/main.py`:
     - `python src/main.py train-intent --manifest <queries.csv> --model-dir <dir>`
     - `python src/main.py route-query --query "<text>"`
     - `python src/main.py benchmark-intent-cascade --manifest <test.csv>`
  10. Add unit and integration tests in `tests/test_intent.py`.
- **Verification Gate G-2 (Provisional Acceptance Targets)**:
  - In-domain Macro-F1 $\ge 0.75$; OOD Macro-F1 $\ge 0.90$.
  - Per-class precision and recall $\ge 0.70$ across all 3 intents (`whole_video`, `frame_level`, `clip_level`).
  - Expected Calibration Error (ECE) $\le 0.06$ after temperature scaling.
  - P50 latency $< 0.3$ ms, P95 latency $< 19$ ms per query on 4-core standard CPU.
  - Escalation rate $\rho_{\text{intent}}$ strictly between 10% and 20% on standard query workloads.
  - Catastrophic error rate ($whole\_video \to frame\_level$) $\le 1.0\%$.
  - Total on-disk artifact size $< 90.2$ MB; peak memory $< 120$ MB RAM.
  - Unit tests achieve > 85% code coverage for Phase 2 modules.

---

### Phase 3: Task 3 — Metadata-Driven Lossy Conversion & ROI Engine
- **Dependencies**: Phase 0, Phase 1 (Profiler).
- **Objectives**: Create the metadata-based conversion decision engine, break-even calculator, and safe FFmpeg transcode pipeline.
- **Tasks**:
  1. Implement `src/transcoder/analyzer.py`:
     - Ingestion metadata parsing (MB/minute, duration, codec family).
     - Modern codec threshold filtering (< 80 MB/min for H.264/H.265 passthrough).
     - Analytical break-even and financial ROI formula implementation:
       $$S \cdot (1 - r) \cdot (c_s \cdot m + p \cdot c_{\text{read}}) > \frac{D}{v} \cdot c_{\text{compute}}$$
  2. Implement `src/transcoder/engine.py`:
     - Parameterized FFmpeg command generator (H.264 CRF 23 `veryfast` baseline; H.265 CRF 26 storage profile).
     - Non-destructive execution writing to derivative target paths (`derived/<video_id>.mp4`).
  3. Add Qwen3-VL caption fidelity validation harness:
     - Compare caption BLEU/ROUGE/semantic similarity between original and compressed clips.
  4. Implement CLI verbs in `src/main.py`:
     - `python src/main.py analyze-conversion <video_path> --passes <N>`
     - `python src/main.py transcode <video_path> --profile <h264|h265> --output <dir>`
  5. Add unit tests in `tests/test_transcoder.py`.
- **Verification Gate G-3 (Provisional Acceptance Targets)**:
  - Mathematical ROI outputs match exact theoretical values across synthetic edge cases.
  - Generated FFmpeg commands execute cleanly without error, maintaining audio sync and valid timestamps.
  - Passthrough rule correctly flags already-efficient videos without executing transcoding.

---

### Phase 4: Task 4 — Intelligent Video Chunking Engine
- **Dependencies**: Phase 0, Phase 1 (Video Type Taxonomy).
- **Objectives**: Build the content-aware temporal chunking engine supporting all 8+ video categories with strict $O(D)$ linear complexity.
- **Tasks**:
  1. Implement `src/chunker/signals.py`:
     - Single-pass visual scene-cut candidate extractor (frame difference histogram peaks).
     - Audio activity candidate extractor (VAD / speech turn markers).
     - Slide change and motion onset detectors.
  2. Implement `src/chunker/policies.py`:
     - Policy matrix defining base window, overlap, tolerance, and anchor cues for Meetings, Surveillance, Sports, Concerts, Gameplay, Egocentric, Wildlife, and Unknown.
  3. Implement `src/chunker/engine.py`:
     - Forward-pointer candidate matching algorithm (linear-time scan).
     - Boundary alignment within tolerance $\tau$; fallback to base window when no candidate exists.
     - Overlap constraint (5% – 15%) and min/max window enforcement.
     - Parent-child multi-level interval manifest generator.
  4. Implement CLI verbs in `src/main.py`:
     - `python src/main.py chunk-video --video <path> --type <category> --output <manifest.json>`
  5. Add unit tests in `tests/test_chunker.py`.
- **Verification Gate G-4 (Provisional Acceptance Targets)**:
  - Processing throughput $> 15\times$ real-time on CPU.
  - Overlap ratio strictly between 5% and 15%.
  - Zero quadratic comparisons; memory usage remains constant regardless of video length.

---

### Phase 5: Task 5 — Retrieval Benchmark Builder & Cross-Dataset Suite
- **Dependencies**: Phase 0, Phase 2 (Query Schema), Phase 4 (Chunk Schema).
- **Objectives**: Develop the CLI for building stratified benchmarks across three real-world datasets and evaluating retrieval quality and generalization.
- **Tasks**:
  1. Implement `src/benchmark/builder.py`:
     - Ingest video manifests across Dataset A, Dataset B, Dataset C, and VideoMME.
     - Stratified sampling across duration buckets, categories, difficulty, and query intent.
     - Evidence anchor timestamp formulation and hard-negative distractor pairing.
     - Group-aware split partitioning preventing video entity leakage between train and test.
  2. Implement `src/benchmark/evaluator.py`:
     - Vectorized evaluation metrics: Recall@1, Recall@5, Recall@10, Recall@20, MRR, nDCG@K, Context Precision, and Evidence Temporal IoU.
     - Support for three evaluation modes:
       - Mode A: In-domain evaluation.
       - Mode B: Cross-domain zero-shot transfer (train on A+B $\to$ test on C).
       - Mode C: Mixed-corpus retrieval with global distractors.
  3. Implement CLI verbs in `src/main.py`:
     - `python src/main.py build-benchmark --manifest <videos.json> --output <benchmark.json>`
     - `python src/main.py evaluate-benchmark --benchmark <benchmark.json> --predictions <preds.json> --output <scorecard.json>`
  4. Add unit tests in `tests/test_benchmark.py`.
- **Verification Gate G-5 (Provisional Acceptance Targets)**:
  - Split generator proves 0% entity overlap between train and test splits.
  - Metric calculations match verified mathematical reference cases.
  - Generates comprehensive markdown scorecard summarizing in-domain vs transfer performance.

---

### Phase 6: System Integration, `run.yaml` Harmonization & Final Pre-Flight
- **Dependencies**: Phases 1 through 5.
- **Objectives**: Unify all submodules into a cohesive CLI, document exact operations in `run.yaml`, populate `docs/`, and perform end-to-end grader simulation.
- **Tasks**:
  1. Assemble unified CLI dispatcher in `src/main.py` routing all assignment actions.
  2. Finalize `run.yaml` in repository root with idempotent, non-interactive setup and run commands:
     ```yaml
     setup_commands:
       - "pip install -r requirements.txt"
     run_commands:
       - "python src/main.py --help"
       - "python src/main.py test-all"
     test_commands:
       - "python -m pytest tests/ -v"
     notes: "Lightweight CPU execution; no GPU required. Pretrained CLIP weights cached locally upon first run."
     ```
  3. Generate complete technical write-up in `docs/README.md` and `docs/WRITEUP.md` summarizing architecture, empirical results, cost models, and deployment recommendations.
  4. Conduct end-to-end clean-environment trial run.
- **Verification Gate G-6**:
  - `run.yaml` commands execute from a blank virtual environment without errors or manual prompts.
  - All unit and integration tests pass with 100% green status.
  - Final grader pre-flight checklist completed.

---

## 3. Milestones & Delivery Schedule

| Milestone | Target Scope | Key Verification Gate |
|---|---|---|
| **M-0: Scaffolding** | Repo structure, requirements, grader setup documentation | Gate G-0 passed |
| **M-1: Cascaded Classifier** | Profiler, Stage 1 GBDT, Stage 2 CLIP + Adaptive Sampler, Baselines | Gate G-1 passed (Provisional) |
| **M-2: Cascaded Intent Router** | Stage 1 TF-IDF+LR, Stage 2 MiniLM Embeddings, Cascade router, Bayes regret, Baselines suite | Gate G-2 passed (Provisional) |
| **M-3: Lossy Conversion** | Metadata ROI analyzer, break-even calculator, FFmpeg runner | Gate G-3 passed (Provisional) |
| **M-4: Intelligent Chunking**| Content-aware chunking engine, 8+ policies, parent-child schema | Gate G-4 passed (Provisional) |
| **M-5: Benchmark Builder** | Stratified query generator, cross-dataset evaluator, scorecard reporter | Gate G-5 passed (Provisional) |
| **M-6: Release & Validation**| Unified CLI, `run.yaml`, docs writeup, automated grader pre-flight | Gate G-6 passed |
