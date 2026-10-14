# AIntropy Video Intelligence Assignment: Authoritative Problem Reference

| Attribute | Details |
|---|---|
| **Document** | Master Problem Statement & Task Specification Reference |
| **System** | AIntropy Video Intelligence Platform |
| **Target Audience** | Implementation Agents, ML Engineers, Evaluators & Grader Bot |
| **Primary Status** | Authoritative Master Reference (`problem.md`) |
| **Specification Layer** | [`specs/PRD.md`](file:///c:/Users/sreej/Downloads/aintropy-video-intelligence/specs/PRD.md), [`specs/ARCHITECTURE.md`](file:///c:/Users/sreej/Downloads/aintropy-video-intelligence/specs/ARCHITECTURE.md), [`specs/EVALUATION.md`](file:///c:/Users/sreej/Downloads/aintropy-video-intelligence/specs/EVALUATION.md), [`specs/RULES.md`](file:///c:/Users/sreej/Downloads/aintropy-video-intelligence/specs/RULES.md), [`specs/PROGRESS.md`](file:///c:/Users/sreej/Downloads/aintropy-video-intelligence/specs/PROGRESS.md) |
| **Grader Integration** | [AIntropy Grader Bot](https://github.com/apps/aintropy-grader-bot) via [`run.yaml`](file:///c:/Users/sreej/Downloads/aintropy-video-intelligence/run.yaml) |
| **Reference Dataset** | [VideoMME 10% Sample](https://huggingface.co/datasets/aintropy-ai/video-mme-sample10) |

---

## 1. Executive Overview & Agent Collaboration Protocol

This document serves as the **authoritative, single source of truth** for the **AIntropy Video Intelligence Assignment**. It formally captures the objectives, core requirements, expected deliverables, and operational constraints across all five assignment tasks.

### 1.1 Mandatory Agent Collaboration Protocol
All implementation agents collaborating on this codebase must adhere strictly to the following operating protocol:
1. **Mandatory Pre-Reading**: Every implementation agent must thoroughly read this file (`problem.md`) and the corresponding task-specific specification under [`specs/`](file:///c:/Users/sreej/Downloads/aintropy-video-intelligence/specs/) before writing or modifying code.
2. **Task Isolation & Non-Interference**: Agents are assigned to specific tasks or subsystems. Never modify modules belonging to an unrelated task without explicit instructions.
3. **Interface & Contract Preservation**: Adhere to shared interfaces (such as container metadata from [`src/profiler.py`](file:///c:/Users/sreej/Downloads/aintropy-video-intelligence/src/profiler.py), category schemas in [`data/video_type_mapping.json`](file:///c:/Users/sreej/Downloads/aintropy-video-intelligence/data/video_type_mapping.json), and shared CLI dispatch in [`src/main.py`](file:///c:/Users/sreej/Downloads/aintropy-video-intelligence/src/main.py)). Never break downstream contracts.
4. **No Overwrites**: Never overwrite or delete another agent's work, write-up, or passing tests. Coordinate via git branches and modular task directories.
5. **No Early Implementation Without Specifications**: Follow the approved phased roadmap in [`specs/IMPLEMENTATION_PLAN.md`](file:///c:/Users/sreej/Downloads/aintropy-video-intelligence/specs/IMPLEMENTATION_PLAN.md).

---

## 2. Core Assignment Tasks

The assignment comprises five modular, interrelated tasks covering the full lifecycle of an intelligent video retrieval and understanding pipeline:

```
[Ingestion] ───────> Task 1: Video Type Classifier (Cascaded Hybrid)
                          │
                          ├───> Task 3: Metadata-Driven Lossy Video Conversion (ROI Engine)
                          │
                          └───> Task 4: Intelligent Video Chunking (Content-Aware Segmentation)
                                     │
[Query Time] ──────> Task 2: User Intent Classifier (Cascaded Hybrid Router)
                          │          │
                          └──────────┴───> Task 5: Retrieval Benchmark Builder (Cross-Dataset Matrix)
```

---

### Task 1: Video Classifier
- **Upstream Repository**: [https://github.com/ain-problem-set/problem-1-1-video-classifier](https://github.com/ain-problem-set/problem-1-1-video-classifier)
- **Objective**: Automatically infer the dominant video genre/format upon ingestion to select the optimal downstream chunking and compression policies while minimizing computational overhead.
- **Core Requirements**:
  1. **Two-Stage Cascaded Hybrid Architecture**:
     - **Stage 1 (Lightweight Gate)**: Fast classification using container metadata (duration, resolution, bitrate, audio streams) and coarse keyframe color statistics. Operates at < 15 ms CPU latency. If prediction confidence $p_1 \ge \theta_{\text{escalate}}$ (provisional threshold: 0.85), output immediately.
     - **Stage 2 (High-Capacity Semantic Refinement)**: Triggered conditionally *only* when Stage 1 confidence falls below $\theta_{\text{escalate}}$. Employs **adaptive frame sampling** (4 frames for short $\le 5$ min, 8 frames for medium 5–30 min, 12 frames for long $> 30$ min) coupled with a pretrained visual encoder (CLIP ViT-B/32 or compact RN50) and a calibrated classification head.
  2. **11-Class Taxonomy**:
     - `gameplay` $\to$ `state_change_and_event`
     - `egocentric` $\to$ `activity_and_temporal`
     - `podcast` $\to$ `speech_turn_and_topic`
     - `wildlife` $\to$ `scene_and_activity`
     - `sports` $\to$ `event_and_play`
     - `news_lecture` $\to$ `topic_and_slide`
     - `meetings` $\to$ `speaker_turn_and_slide`
     - `surveillance` $\to$ `activity_and_time_window`
     - `concert` $\to$ `music_segment_and_performance`
     - `film_animation` $\to$ `scene_and_shot`
     - `general` $\to$ `adaptive_scene_and_semantic` (fallback for low confidence)
  3. **Comparative Baseline Suite**: Rigorously benchmark against:
     - *Metadata-Only Baseline* (HistGradientBoosting on container metadata)
     - *MobileNetV3-Only Baseline* (Uniform 8 frames + MobileNetV3-Small)
     - *CLIP-Only Baseline* (Unconditional heavy visual inference across 100% of videos)
     - *Cascaded Hybrid* (Proposed two-stage architecture)
  4. **Escalation Rate Monitoring**: Track and log escalation rate ($\rho = N_{\text{escalated}} / N_{\text{total}}$), targeting 15%–25% on standard traffic.
- **Expected Deliverables**:
  - Profiling utility: [`src/profiler.py`](file:///c:/Users/sreej/Downloads/aintropy-video-intelligence/src/profiler.py)
  - Classifier modules: `src/classifier/stage1.py`, `src/classifier/stage2.py`, `src/classifier/cascade.py`, `src/classifier/baselines.py`
  - CLI commands in [`src/main.py`](file:///c:/Users/sreej/Downloads/aintropy-video-intelligence/src/main.py): `train-classifier`, `predict-type`, `benchmark-classifier-cascade`
  - Technical write-up under `docs/`
  - Grader runner configuration in [`run.yaml`](file:///c:/Users/sreej/Downloads/aintropy-video-intelligence/run.yaml)
- **Relevant Constraints**:
  - 100% CPU-compatible execution without mandatory GPU requirement.
  - Blind unconditional invocation of CLIP is strictly prohibited in production serving.
  - Process working memory must remain < 600 MB RAM; Stage 1 weights < 2 MB, Stage 2 < 150 MB.

---

### Task 2: User Intent Classifier
- **Upstream Repository**: [https://github.com/ain-problem-set/problem-1-2-user-intent-classifier](https://github.com/ain-problem-set/problem-1-2-user-intent-classifier)
- **Objective**: Classify incoming natural-language retrieval queries into the minimum sufficient temporal granularity (`whole_video`, `frame_level`, `clip_level`) using a two-stage cascaded hybrid router, eliminating catastrophic answer loss ("routing regret") within sub-millisecond CPU budgets.
- **Core Requirements**:
  1. **Intent Taxonomy (Retrieval Granularities)**:
     - `whole_video`: Holistic queries requiring full-video understanding (summaries, overarching topics, global sentiment). Downstream target: whole-video summary index or long-context VLM synopsis.
     - `frame_level`: Pinpoint visual/OCR queries seeking exact single-instant information, specific objects, text on screen, HUD counters, slide text (e.g., "what is written on the whiteboard at 04:12?"). Downstream target: keyframe/image embedding and OCR index.
     - `clip_level`: Temporal event or action queries spanning continuous intervals (e.g., "show me the penalty kick", "where does the speaker explain backpropagation?"). Downstream target: temporal segment/chunk index.
  2. **Two-Stage Cascaded Hybrid Architecture**:
     - **Stage 1 (Lightweight Lexical Gate)**: Word (1-2) and character (3-5) n-gram TF-IDF vectorizer + 34 dense handcrafted grammatical cues (temporal anchors, visual markers, interrogatives, query length) + calibrated Logistic Regression head (< 0.2 ms CPU). Resolves unambiguous queries immediately when confidence $p_{\max}^{(1)} \ge \theta_{\text{escalate\_intent}}$ (provisional: 0.82) and margin $m^{(1)} \ge \Delta_{\text{margin}}$ (provisional: 0.30).
     - **Stage 2 (High-Capacity Semantic Refinement)**: Triggered conditionally for uncertain queries (~10%–20%). Extracts dense sentence embeddings (`all-MiniLM-L6-v2`, 384-d) combined with Stage 1 prior probabilities and grammatical cue vectors, fed to a calibrated classification head with temperature scaling.
  3. **Bayes-Optimal Decision Layer & Regret Minimization**:
     - Route queries via expected utility $\hat{r} = \arg\max_r \sum_t p_{\text{final}}(t|q) \cdot U(t, r)$, where $U(t, r) = A(t, r) - \lambda C(r)$.
     - Asymmetric penalties: Catastrophic under-routing ($whole\_video \to frame\_level$) is assigned zero utility ($A = 0.0$), penalizing answer loss heavily, while over-routing ($frame\_level \to clip\_level$) retains partial utility ($A = 0.75$).
     - Ambiguity fallback: When $\max(\mathbf{p}_{\text{final}}) < \theta_{\text{ambiguity}}$ (provisional: 0.45), safely fall back to `clip_level` (the median-granularity safe middle ground).
  4. **Comparative Baseline Suite**: Evaluate against 6 alternatives: Rule-Based Heuristic Matcher, TF-IDF alone, Sentence-Embedding alone, Compact Transformer (DistilBERT), Zero-Shot NLI (DeBERTa-v3), and Cloud LLM reference.
- **Expected Deliverables**:
  - Pipeline modules: `src/intent/stage1.py`, `src/intent/stage2.py`, `src/intent/cascade.py`, `src/intent/route.py`, `src/intent/baselines.py`
  - CLI commands in [`src/main.py`](file:///c:/Users/sreej/Downloads/aintropy-video-intelligence/src/main.py): `train-intent`, `route-query`, `benchmark-intent-cascade`
  - Standalone zero-dependency runtime script: `src/intent/route.py`
  - Technical write-up under `docs/`
- **Relevant Constraints**:
  - Sub-millisecond effective CPU latency: Cascaded P50 < 0.3 ms, P95 < 19 ms.
  - Catastrophic misroute rate held strictly $\le 1.0\%$.
  - Expected Calibration Error (ECE) $\le 0.06$.
  - Memory footprint: Stage 1 < 200 KB weights / < 40 MB RAM; Stage 2 < 90 MB weights / < 100 MB RAM.

---

### Task 3: Lossy Conversion
- **Upstream Repository**: [https://github.com/ain-problem-set/problem-1-3-lossy-conversion](https://github.com/ain-problem-set/problem-1-3-lossy-conversion)
- **Objective**: Determine whether an incoming video should be converted into an optimized secondary representation for downstream VLM captioning and retrieval, calculate the break-even ROI, and specify exact codec parameters.
- **Core Requirements**:
  1. **Analytical Decision Engine**:
     - Evaluate original file size $S$, duration $D$, compression ratio $r$, encoding speed $v$, and expected downstream VLM query passes $p$.
     - Time break-even criterion: $S \cdot (1 - r) \cdot t_{\text{io}} \cdot p > D / v$.
     - Financial break-even criterion: $S \cdot (1 - r) \cdot (c_s \cdot m + p \cdot c_{\text{read}}) > \frac{D}{v} \cdot c_{\text{compute}}$.
     - Smart bypass: Skip conversion if bitrate < 80 MB/min and video is already in a modern, efficient codec.
  2. **Safe Codec Profiles**:
     - *H.264 / AVC Baseline*: CRF 23, `preset=fast`, audio AAC 128k (guaranteed compatibility across all inference servers).
     - *H.265 / HEVC Storage Profile*: CRF 26, `preset=medium` (maximum storage savings for archival media).
  3. **Non-Destructive Storage**:
     - Original uploaded media files are immutable masters and must never be overwritten or deleted. Derived videos are saved into a dedicated `derived/` directory.
  4. **Quality Preservation**:
     - Validate that compression preserves downstream visual perception, OCR readability, and VLM caption semantic fidelity ($\text{Sim}_{\text{semantic}} \ge 0.95$).
- **Expected Deliverables**:
  - Transcoding analyzer and wrapper modules under `src/transcoder/`
  - CLI command in [`src/main.py`](file:///c:/Users/sreej/Downloads/aintropy-video-intelligence/src/main.py): `analyze-conversion`
  - Technical write-up under `docs/`
- **Relevant Constraints**:
  - Subprocess safety: All external FFmpeg/ffprobe calls must pass argument lists (never `shell=True`) and enforce strict 30-second timeouts.
  - Zero corruption on derived media.

---

### Task 4: Intelligent Video Chunking
- **Upstream Repository**: [https://github.com/ain-problem-set/problem-1-4-intelligent-video-chunking](https://github.com/ain-problem-set/problem-1-4-intelligent-video-chunking)
- **Objective**: Partition continuous video streams into semantically coherent, variable-duration chunks tuned to specific video genres rather than naive, arbitrary fixed-length windows.
- **Core Requirements**:
  1. **Content-Aware Multi-Signal Segmentation**:
     - Single-pass, linear-time forward scan $O(D \cdot f_s)$ evaluating visual scene cuts, speech turn pauses, and dynamic motion onset boundaries.
  2. **Domain-Specific Chunking Policies**:
     - Tailored segment durations across 8+ domain categories:
       - *Meetings / Lectures*: 60s target, 75s max (aligned with speaker turns and slide transitions).
       - *Surveillance*: 30s target (bounded by motion onset and quiet intervals).
       - *Sports*: 20s target (aligned with plays, whistles, and camera cuts).
       - *Gameplay*: 20s target (aligned with state changes and HUD events).
       - *Egocentric / Field*: 15s target (bounded by camera pans and activity shifts).
       - *Wildlife*: 20s target (animal entrance/exit and scene changes).
       - *General / Default*: 30s target.
  3. **Temporal Overlap Constraint**:
     - Maintain a 5% to 15% sliding overlap between adjacent chunks to prevent cutting off critical boundary events or mid-sentence dialogue.
  4. **Parent-Child Hierarchical Interval Schemas**:
     - Emit structured JSON manifests defining parent intervals (coarse topics) and child intervals (fine-grained scenes) referencing millisecond timestamps and deterministic UUIDs without physically copying video media.
- **Expected Deliverables**:
  - Chunking engine: `src/chunker.py`
  - CLI command in [`src/main.py`](file:///c:/Users/sreej/Downloads/aintropy-video-intelligence/src/main.py): `chunk-video`
  - Deterministic JSON chunk manifests
  - Technical write-up under `docs/`
- **Relevant Constraints**:
  - Processing throughput $> 15\times$ real-time on a standard 4-core CPU.
  - Boundary F1 $\ge 0.80$ within $\pm 2.0$-second tolerance against ground truth cuts.

---

### Task 5: Retrieval Benchmark Builder
- **Upstream Repository**: [https://github.com/ain-problem-set/problem-1-5-retrieval-benchmark-builder](https://github.com/ain-problem-set/problem-1-5-retrieval-benchmark-builder)
- **Objective**: Build a standardized, auditable benchmarking suite that generates stratified query manifests and evaluates multimodal video retrieval performance across heterogeneous datasets.
- **Core Requirements**:
  1. **Cross-Dataset Benchmark Generation**:
     - Synthesize query manifests across three heterogeneous production datasets (Structured Dialogue/Corporate, High-Motion Dynamic, Ambient Surveillance) and the reference VideoMME benchmark.
     - Stratify query shells across genre, duration, difficulty, and query granularity (`whole_video`, `frame_level`, `clip_level`).
  2. **Anti-Leakage GroupKFold Splitting**:
     - Partition queries strictly by `video_id`. Zero percent entity leakage: queries originating from Video X can never appear in train if Video X is assigned to test.
  3. **Standardized Retrieval Ranking Metrics**:
     - Recall@K for $K \in \{1, 5, 10, 20\}$
     - Mean Reciprocal Rank (MRR)
     - Normalized Discounted Cumulative Gain (nDCG@K)
     - Context Precision
     - Evidence Temporal Intersection over Union (t-IoU)
  4. **3x3 Cross-Dataset Transfer Matrix**:
     - Evaluate In-Domain, Zero-Shot Cross-Domain Transfer (train on A+B, evaluate on unseen C), and Mixed-Corpus generalization gaps ($\le 10\%$ degradation target).
- **Expected Deliverables**:
  - Benchmark generator and evaluator modules under `src/benchmark/`
  - CLI commands in [`src/main.py`](file:///c:/Users/sreej/Downloads/aintropy-video-intelligence/src/main.py): `build-benchmark`, `evaluate-benchmark`
  - Standardized JSON scorecard output (`metrics.json`) and Markdown summaries
  - Technical write-up under `docs/`
- **Relevant Constraints**:
  - Zero split leakage.
  - Deterministic, reproducible scoring given a fixed random seed.

---

## 3. Shared Assignment Requirements & Governance

All tasks share a common execution environment, engineering standard, and evaluation protocol:

### 3.1 Repository Layout & Packaging Conventions
Submissions must conform to the official repository structure:
- `src/`: All runnable source code and module implementations.
- `docs/`: Technical write-ups, architecture notes, notebooks, or slide decks (no more than 2 pages / 3 slides equivalent).
- `specs/`: System requirements, architectural diagrams, metrics formulas, and rules.
- `tests/`: Automated unit and integration test suites.
- `run.yaml`: Evaluator entrypoint executed automatically by the grading infrastructure.

### 3.2 Grader Bot Integration & `run.yaml` Execution
- **GitHub App**: Submissions are evaluated automatically via the [AIntropy Grader Bot](https://github.com/apps/aintropy-grader-bot). The bot must be installed on your fork with checks access.
- **Strict Execution Rules**: The grader bot checks out a fresh copy of your repository and runs the commands in [`run.yaml`](file:///c:/Users/sreej/Downloads/aintropy-video-intelligence/run.yaml) **literally, sequentially, and non-interactively**:
  - `setup_commands`: Environment installation (e.g., `pip install -r requirements.txt`). Must be idempotent.
  - `run_commands`: The real command(s) that execute the solution (e.g., `python src/main.py benchmark-classifier-cascade`).
  - `test_commands`: Automated test suite (e.g., `python -m pytest tests/ -v`).
  - `notes`: Relevant runtime considerations (e.g., execution time, CPU hardware profile).
- **Zero Prompts**: Commands must never prompt for user input, open GUI windows, or hang.

### 3.3 Reference Benchmark Dataset: VideoMME 10% Sample
- **Hugging Face Repository**: [aintropy-ai/video-mme-sample10](https://huggingface.co/datasets/aintropy-ai/video-mme-sample10)
- **Local Mirror**: [`test.jsonl`](file:///c:/Users/sreej/Downloads/aintropy-video-intelligence/test.jsonl) (contains 270 multiple-choice QA pairs across 90 unique videos).
- **Critical Reality Check (VideoMME Labels)**:
  > [!WARNING]
  > VideoMME contains academic fields (`domain`, `sub_category`, `task_type`), but **does not provide native video-type routing labels** matching the chunking taxonomy (`gameplay`, `egocentric`, `podcast`, `wildlife`, `sports`, `meetings`, `surveillance`, etc.).
  > Do not assume VideoMME can be used out-of-the-box for Task 1 ground-truth evaluation without an auditable mapping manifest ([`data/video_type_mapping.json`](file:///c:/Users/sreej/Downloads/aintropy-video-intelligence/data/video_type_mapping.json)) or verified gold annotations.

### 3.4 Lightweight, Fast & Scalable Architecture
- **CPU-First Discipline**: The platform is architected for standard multi-core CPU environments. No GPU is required for default evaluation.
- **Cascaded Tiered Routing**: Use fast metadata and lexical models first; invoke heavier deep visual/language models conditionally *only* on uncertain items.
- **Resource Footprint**:
  - Total RAM usage must remain < 1.5 GB.
  - Dependencies must remain minimal, pinned in [`requirements.txt`](file:///c:/Users/sreej/Downloads/aintropy-video-intelligence/requirements.txt), and headless (`opencv-python-headless`).

### 3.5 Multi-Dimensional Evaluation & Anti-Fabrication Mandate
- Systems must be evaluated across multiple dimensions:
  1. **Accuracy**: Macro-F1, per-class F1, boundary F1, Recall@K, nDCG@10.
  2. **Latency**: Stage 1 P50/P95, Stage 2 P50/P95, effective cascaded P50/P95 in milliseconds.
  3. **Model Size & Memory**: Disk storage in MB, resident memory (RAM) in MB.
  4. **Cost & Efficiency**: Escalation rates ($\rho$), break-even ROI, throughput multiples.
- **Never Fabricate Results**:
  > [!IMPORTANT]
  > Never invent benchmark accuracies, dataset sizes, compute costs, or test results. Always distinguish explicitly between:
  > - **Measured Empirical Results**: Numbers gathered from verified code execution on actual data.
  > - **Analytical Estimates**: Equations and theoretical calculations based on hardware profiles.
  > - **Provisional Targets / Assumptions**: Unmeasured engineering design goals clearly flagged as pending empirical validation.

---

## 4. Verification Status & Source Attribution

| Source Inspected | Type | Findings & Status |
|---|---|---|
| [`ain-problem-set/problem-1-1-video-classifier`](https://github.com/ain-problem-set/problem-1-1-video-classifier) | Upstream Repo | Verified template README with standard submission instructions, `run.yaml`, `docs/`, `src/`. |
| [`ain-problem-set/problem-1-2-user-intent-classifier`](https://github.com/ain-problem-set/problem-1-2-user-intent-classifier) | Upstream Repo | Verified template README with standard submission instructions, `run.yaml`, `docs/`, `src/`. |
| [`ain-problem-set/problem-1-3-lossy-conversion`](https://github.com/ain-problem-set/problem-1-3-lossy-conversion) | Upstream Repo | Verified template README with standard submission instructions, `run.yaml`, `docs/`, `src/`. |
| [`ain-problem-set/problem-1-4-intelligent-video-chunking`](https://github.com/ain-problem-set/problem-1-4-intelligent-video-chunking) | Upstream Repo | Verified template README with standard submission instructions, `run.yaml`, `docs/`, `src/`. |
| [`ain-problem-set/problem-1-5-retrieval-benchmark-builder`](https://github.com/ain-problem-set/problem-1-5-retrieval-benchmark-builder) | Upstream Repo | Verified template README with standard submission instructions, `run.yaml`, `docs/`, `src/`. |
| [`aintropy-grader-bot`](https://github.com/apps/aintropy-grader-bot) | Grader App | Verified official evaluation bot URL and non-interactive `run.yaml` mandate. |
| [`aintropy-ai/video-mme-sample10`](https://huggingface.co/datasets/aintropy-ai/video-mme-sample10) | Benchmark Dataset | Verified dataset structure via local [`test.jsonl`](file:///c:/Users/sreej/Downloads/aintropy-video-intelligence/test.jsonl); confirmed label mismatch limitation. |
| Local Specification Layer ([`specs/`](file:///c:/Users/sreej/Downloads/aintropy-video-intelligence/specs/)) | Local Repo | Full architectural, mathematical, and procedural specifications for Tasks 1–5 approved. |

### Unverified Requirements & External Inputs Notice
1. **Production Video Corpora (Datasets A, B, C)**: Concrete video file paths and proprietary data for Datasets A (Corporate), B (Dynamic/Sports), and C (Surveillance) are external inputs provided via runtime configurations or sample mounts; dummy manifests and synthetic fallbacks must be supported for standalone CI evaluation.
2. **Upstream Task Prompts**: The five upstream GitHub repositories contain generic template README files directing authors to `run.yaml` and `docs/`. Detailed domain specifications, mathematical formulas, and architectural trade-offs are authoritatively defined within this repository's [`specs/`](file:///c:/Users/sreej/Downloads/aintropy-video-intelligence/specs/) directory.
