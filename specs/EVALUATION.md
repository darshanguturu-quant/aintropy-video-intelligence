# Evaluation, Benchmarking & Dataset Strategy Specification
## AIntropy Video Intelligence Platform

| Document Attribute | Details |
|---|---|
| **System** | Model Evaluation, Benchmarking Methodology & Metric Protocol |
| **Document Version** | 1.1.0-HYBRID-SPEC |
| **Author** | Senior ML Engineer & Software Architect |
| **Status** | Approved Specification Layer (Pre-Implementation) |
| **Core Principle** | No Fabricated Metrics, Strict Leakage Isolation, Calibrated Decision Theory |

---

## 1. Dataset Strategy & Reality Check

### 1.1 Critical Correction: VideoMME Dataset Labels
> [!WARNING]
> **VideoMME Does NOT Contain Out-of-the-Box Video-Type Routing Labels.**
> A common invalid assumption is that the VideoMME benchmark provides ready-made labels for video type classification. In reality, the VideoMME dataset (`aintropy-ai/video-mme-sample10`) contains only high-level academic fields:
> - `domain`: Broad categories (e.g., *Knowledge*, *Film & Television*, *Sports Competition*).
> - `sub_category`: Granular genre tags (e.g., *Science*, *Documentary*, *Animation*, *Basketball*).
> - `task_type`: Task cognitive skill requirements (e.g., *Information Synopsis*, *Action Reasoning*, *OCR*).
>
> These labels describe the cognitive skill tested by a QA pair or a broad media genre, NOT the video ingestion format needed to route a video to a chunking policy (e.g. *Meeting with screen share*, *Surveillance with motion*, *Gameplay HUD events*).
>
> **Ground-Truth Protocol for Task 1**:
> - We will **not** fabricate label availability or pretend VideoMME provides out-of-the-box routing labels.
> - An auditable domain-to-taxonomy mapping specification (`data/video_type_mapping.json`) will be defined.
> - Training and evaluation manifests (`src/labels.csv` and `data/video_type_gold.csv`) must be explicitly constructed from verified sources with manually checked labels.

### 1.2 The Reference Baseline: VideoMME 10% Sample
- **Source**: `https://huggingface.co/datasets/aintropy-ai/video-mme-sample10`
- **Volume & Content**: 90 videos, 270 multiple-choice questions, and 78 subtitle files.
- **Role in Platform**: Reference baseline for Task 2 intent queries (where gold labels are verified via smallest-evidence unit tests) and Task 5 smoke-testing.

### 1.3 The Three Real-World Production Datasets (Datasets A, B, C)
The assignment requires benchmarking cross-dataset generalization across three heterogeneous video datasets:
- **Dataset A (Structured Dialogue / Corporate / Academic)**: Meetings, earnings calls, slides, lectures (20–120 mins).
- **Dataset B (High-Motion Dynamic Video)**: Sports broadcasts, competitive gameplay, wildlife sequences (5–45 mins).
- **Dataset C (Ambient, Unconstrained Video)**: Surveillance CCTV, egocentric field footage (10 mins–12 hours).

*Status*: Their filepaths and manifests are external inputs configured in `examples/videos.json` and `run.yaml`. Their identities are preserved as domain datasets without inventing fake external datasets.

---

## 2. Train/Test Separation & Anti-Leakage Protocol

```
+-----------------------------------------------------------------------------+
| LEAKAGE PREVENTION RULE: GroupKFold by Video ID                             |
+-----------------------------------------------------------------------------+
| ALL queries, chunks, or derived frames belonging to Video X MUST be         |
| assigned exclusively to EITHER the training split OR the test split.       |
|                                                                             |
| Random split over queries is STRICTLY FORBIDDEN: queries for the same video |
| share entity names, scene vocabulary, and visual features, leading to       |
| artificially inflated benchmark performance.                               |
+-----------------------------------------------------------------------------+
```

### Partitioning Rules:
1. **Video Identifier Grouping**: Splitting is executed via `GroupKFold(n_splits=5)` using `video_id` as the grouping key.
2. **Cluster Bootstrapping**: Confidence intervals are computed using a 95% cluster bootstrap over video clusters rather than independent query draws.
3. **Temporal Holdout**: For streaming surveillance datasets, holdout splits must be strictly chronological (past $\to$ train, future $\to$ test) to evaluate temporal drift.

---

## 3. Evaluation Baselines Across All Tasks

### 3.1 Task 1: Video Type Classifier Baseline Suite
To rigorously validate the **Cascaded Hybrid Classifier**, it is benchmarked against three distinct baselines on the same held-out test split:

```
+----------------------------------------------------------------------------------------+
| Task 1 Baseline 1: Metadata-Only Classifier                                            |
|   - Inputs: Duration, FPS, width, height, aspect ratio, bitrate, audio presence        |
|   - Model: HistGradientBoostingClassifier                                              |
|   - Purpose: Establishes lower bound on accuracy with minimum latency (~10 ms)        |
+----------------------------------------------------------------------------------------+
| Task 1 Baseline 2: MobileNetV3-Only Classifier                                         |
|   - Inputs: Fixed 8 uniformly sampled frames -> MobileNetV3-Small embeddings + LR     |
|   - Purpose: Measures single-stage lightweight visual performance (~45 ms latency)     |
+----------------------------------------------------------------------------------------+
| Task 1 Baseline 3: CLIP-Only Classifier                                                |
|   - Inputs: Fixed 8 frames -> CLIP (ViT-B/32) visual embeddings + Linear Head          |
|   - Purpose: Establishes upper bound on semantic accuracy (~165 ms latency)           |
+----------------------------------------------------------------------------------------+
| Task 1 PROPOSED: Cascaded Hybrid Classifier                                            |
|   - Stage 1: Metadata + coarse color histogram gate (p1 >= 0.85 -> early exit)         |
|   - Stage 2: Adaptive frame sampling (4/8/12 frames) + CLIP ViT-B/32 for uncertain    |
|   - Purpose: Matches CLIP accuracy within 2% while achieving 4x lower compute cost    |
+----------------------------------------------------------------------------------------+
```

### 3.2 Task 2: User Intent Classifier Baseline Suite
To rigorously benchmark the **Cascaded Hybrid Intent Router**, it is evaluated alongside six alternatives across in-domain and OOD queries:

```
+----------------------------------------------------------------------------------------+
| Task 2 Baseline 1: Rule-Based Heuristic Matcher                                        |
|   - Inputs: Handcrafted regular expressions, timestamp extractors, keyword sets        |
|   - Purpose: Measures baseline lexical lookup speed (0.05 ms) vs rigidity/fragility   |
+----------------------------------------------------------------------------------------+
| Task 2 Baseline 2: TF-IDF + Logistic Regression (Stage 1 Alone)                        |
|   - Inputs: Sublinear TF-IDF (word 1-2, char 3-5) + 34 grammatical cues                |
|   - Model: Calibrated Multinomial Logistic Regression (unconditional)                  |
|   - Purpose: Establishes speed-optimized linear lower bound (~0.15 ms latency)         |
+----------------------------------------------------------------------------------------+
| Task 2 Baseline 3: Sentence-Embedding Classifier (Stage 2 Alone)                       |
|   - Inputs: Pretrained all-MiniLM-L6-v2 dense embeddings (384-d) + Linear Head         |
|   - Purpose: Measures unconditional dense semantic accuracy (~18.5 ms latency)         |
+----------------------------------------------------------------------------------------+
| Task 2 Baseline 4: Compact Transformer Sequence Classifier                             |
|   - Inputs: DistilBERT-base fine-tuned on intent labels (66.4M params)                 |
|   - Purpose: Evaluates full self-attention sequence modeling (~42 ms latency)          |
+----------------------------------------------------------------------------------------+
| Task 2 Baseline 5: Zero-Shot NLI Classifier                                            |
|   - Inputs: DeBERTa-v3-small NLI evaluated against hypothesis templates                |
|   - Purpose: Measures prompt-based zero-shot transfer without fine-tuning (~160 ms)    |
+----------------------------------------------------------------------------------------+
| Task 2 Baseline 6: Cloud LLM API Reference (GPT-4o-mini format)                         |
|   - Inputs: Zero-shot prompt with taxonomy definitions via API call                    |
|   - Purpose: Reference upper bound (external latency ~450 ms; disqualified from CI)    |
+----------------------------------------------------------------------------------------+
| Task 2 PROPOSED: Cascaded Hybrid Intent Router                                         |
|   - Stage 1: TF-IDF + grammatical cues gate (p1 >= 0.82 & margin >= 0.30 -> early exit)|
|   - Stage 2: all-MiniLM-L6-v2 embeddings + lightweight head for uncertain queries      |
|   - Decision: Bayes-optimal utility layer minimizing catastrophic routing regret       |
|   - Purpose: Matches transformer accuracy with sub-millisecond effective CPU latency   |
+----------------------------------------------------------------------------------------+
```

### 3.3 Baselines for Tasks 3 through 5
- **Task 3**: Always re-encode baseline, Never re-encode baseline vs. Metadata Break-Even Gate.
- **Task 4**: Uniform fixed 30-second windows baseline, Blind scene-cut split baseline vs. Content-Aware Adaptive Chunker.
- **Task 5**: Random ranking baseline, BM25 text-only baseline vs. Multimodal Retrieval Pipeline.

---

## 4. Metrics & Mathematical Formulations

> [!NOTE]
> All target metrics below are **provisional engineering targets**. Exact numbers will be reported only after empirical measurement on the verified held-out splits. Never fabricate results.

### 4.1 Task 1 Cascaded Classifier Metrics
1. **Macro-Averaged F1 Score**:
   $$\text{Macro-F1} = \frac{1}{C} \sum_{c=1}^C \frac{2 \cdot P_c \cdot R_c}{P_c + R_c}$$
   *(Provisional Target: $\ge 0.80$ on held-out test split).*
2. **Per-Class Precision & Recall**: Reported across all 11 taxonomy classes.
3. **P50 and P95 Latency**:
   - Stage 1 P50 latency (target < 15 ms).
   - Stage 2 P50 latency (target < 160 ms).
   - Effective Cascaded P50 latency:
     $$\bar{L} = (1 - \rho) \cdot L_{\text{Stage1}} + \rho \cdot (L_{\text{Stage1}} + L_{\text{Stage2}})$$
     *(Provisional Target: $< 50$ ms effective P50).*
4. **Working Memory Footprint**: Peak RAM in MB (target < 600 MB).
5. **Model Artifact Size**: On-disk size in MB (target < 150 MB total).
6. **Escalation Rate ($\rho$)**:
   $$\rho = \frac{N_{\text{escalated}}}{N_{\text{total}}} \times 100\%$$
   *(Provisional Target: $15\% \le \rho \le 25\%$).*

### 4.2 Task 2 Cascaded Intent Router Metrics
1. **Macro-Averaged F1 Score**:
   $$\text{Macro-F1}_{\text{intent}} = \frac{1}{3} \left( \text{F1}_{\text{whole\_video}} + \text{F1}_{\text{frame\_level}} + \text{F1}_{\text{clip\_level}} \right)$$
   *(Provisional Targets: In-domain Macro-F1 $\ge 0.75$; Out-of-Domain Macro-F1 $\ge 0.90$).*
2. **Per-Class Precision, Recall, and F1**:
   Reported individually for `whole_video`, `frame_level`, and `clip_level` (provisional target $\ge 0.70$ each).
3. **Probability Calibration Metrics**:
   - **Expected Calibration Error (ECE)**:
     $$\text{ECE} = \sum_{m=1}^M \frac{|B_m|}{N} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|$$
     evaluated with $M=10$ equal-width confidence bins *(Provisional Target: $\text{ECE} \le 0.06$).*
   - **Brier Multi-Class Score**:
     $$\text{BS} = \frac{1}{N} \sum_{i=1}^N \sum_{c=1}^3 (p_{ic} - y_{ic})^2$$
   - **Temperature Scaling ($T$)**: Calibrated temperature parameter fit on validation fold to ensure emitted posteriors reflect true empirical accuracy.
4. **Latency Across Stages**:
   - Stage 1 P50 latency (target < 0.2 ms, P95 < 0.5 ms).
   - Stage 2 P50 latency (target < 18.5 ms, P95 < 35 ms).
   - Effective Cascaded P50 latency:
     $$\bar{L}_{\text{intent}} = (1 - \rho_{\text{intent}}) \cdot L_1 + \rho_{\text{intent}} \cdot (L_1 + L_2)$$
     *(Provisional Target: $\bar{L}_{\text{intent}} < 0.3$ ms).*
5. **Memory & Storage Footprint**:
   - Stage 1 Model: < 200 KB on-disk, < 40 MB RAM.
   - Stage 2 Model: < 90 MB on-disk (`all-MiniLM-L6-v2`), < 100 MB RAM.
   - Total Process Footprint: < 90.2 MB weights, < 120 MB peak RAM.
6. **Escalation Rate ($\rho_{\text{intent}}$)**:
   $$\rho_{\text{intent}} = \frac{N_{\text{escalated}}}{N_{\text{total}}} \times 100\%$$
   *(Provisional Target: $10\% \le \rho_{\text{intent}} \le 20\%$).*
7. **Routing Utility & Regret**:
   - Utility: $U(t, r) = A(t, r) - \lambda \cdot \frac{C(r)}{\max(\mathbf{C})}$ where compute costs $\mathbf{C} = [1, 3, 10]$ for `frame_level`, `clip_level`, `whole_video`.
   - Routing Regret: $\text{Regret}(q) = U(t, t) - U(t, \hat{r})$ *(Provisional Target: mean regret $< 0.08$).*
   - Catastrophic Under-Routing Rate ($t=\text{whole\_video} \to \hat{r}=\text{frame\_level}$): *(Provisional Target: $\le 1.0\%$).*

### 4.3 Task 3 Transcoding & Break-Even Metrics
- Size Compression Ratio: $r = S_{\text{out}} / S_{\text{in}}$.
- Encoding Throughput: $v = D_{\text{media}} / T_{\text{wall}}$ (media-sec / wall-sec).
- Time Break-Even: $S_{\text{in}} \cdot (1 - r) \cdot t_{\text{io}} \cdot p > D_{\text{media}} / v$.
- Caption Fidelity: $\text{Sim}_{\text{semantic}}(\text{Caption}_{\text{orig}}, \text{Caption}_{\text{comp}}) \ge 0.95$.

### 4.4 Task 4 Chunking Performance Metrics
- Boundary F1 ($\pm 2$s tolerance): Target $\ge 0.80$.
- Overlap Ratio: Target $5\% \le \text{OverlapRatio} \le 15\%$.
- Throughput: Target $> 15\times$ real-time on CPU.

### 4.5 Task 5 Retrieval Ranking Metrics
- Recall@K ($K \in \{1, 5, 10, 20\}$): Target Recall@10 $\ge 0.75$.
- Mean Reciprocal Rank (MRR): Target $\ge 0.60$.
- Normalized Discounted Cumulative Gain (nDCG@10): Target $\ge 0.70$.
- Evidence Temporal IoU: Target $\ge 0.50$.

---

## 5. Cross-Dataset Generalization Methodology

Task 5 implements a **3x3 Cross-Dataset Transfer Matrix** across Datasets A, B, and C:

```
+-------------------------------------------------------------------------+
|                  TRAINING & TUNING CORPUS                               |
|                  Dataset A        Dataset B        Dataset C            |
| EVALUATION  +----------------+----------------+----------------+        |
| Dataset A   | In-Domain A    | Transfer B->A  | Transfer C->A  |        |
| Dataset B   | Transfer A->B  | In-Domain B    | Transfer C->B  |        |
| Dataset C   | Transfer A->C  | Transfer B->C  | In-Domain C    |        |
+-------------------------------------------------------------------------+
```

### Transfer Protocol:
1. **In-Domain Score**: Model trained and evaluated on distinct video splits of the same dataset.
2. **Zero-Shot Domain Transfer Score**: Model tuned on Datasets A + B and evaluated on held-out Dataset C without seeing Dataset C labels.
3. **Generalization Gap**:
   $$\Delta_{\text{transfer}} = \text{Metric}_{\text{In-Domain}} - \text{Metric}_{\text{Zero-Shot Transfer}}$$
   A transfer degradation $\le 10\%$ indicates robust feature invariance.

---

## 6. Standardized Scorecard Format

The benchmark suite generates a deterministic JSON scorecard (`metrics.json`) and Markdown summary:

```json
{
  "system_version": "1.1.0-hybrid",
  "evaluation_timestamp": "2026-10-15T00:00:00Z",
  "random_seed": 42,
  "status": "provisional_targets_pending_validation",
  "tasks": {
    "task_1_cascaded_classifier": {
      "macro_f1": "PENDING_MEASUREMENT",
      "escalation_rate": "PENDING_MEASUREMENT",
      "p50_latency_ms": "PENDING_MEASUREMENT",
      "p95_latency_ms": "PENDING_MEASUREMENT",
      "memory_mb": "PENDING_MEASUREMENT",
      "model_size_mb": "PENDING_MEASUREMENT",
      "baselines": {
        "metadata_only_macro_f1": "PENDING_MEASUREMENT",
        "mobilenet_v3_macro_f1": "PENDING_MEASUREMENT",
        "clip_only_macro_f1": "PENDING_MEASUREMENT"
      }
    },
    "task_2_intent_classifier": {
      "in_domain_macro_f1": "PENDING_MEASUREMENT",
      "ood_macro_f1": "PENDING_MEASUREMENT",
      "per_class": {
        "whole_video": {"precision": "PENDING_MEASUREMENT", "recall": "PENDING_MEASUREMENT", "f1": "PENDING_MEASUREMENT"},
        "frame_level": {"precision": "PENDING_MEASUREMENT", "recall": "PENDING_MEASUREMENT", "f1": "PENDING_MEASUREMENT"},
        "clip_level": {"precision": "PENDING_MEASUREMENT", "recall": "PENDING_MEASUREMENT", "f1": "PENDING_MEASUREMENT"}
      },
      "expected_calibration_error": "PENDING_MEASUREMENT",
      "brier_score": "PENDING_MEASUREMENT",
      "stage1_p50_latency_ms": "PENDING_MEASUREMENT",
      "stage2_p50_latency_ms": "PENDING_MEASUREMENT",
      "cascaded_p50_latency_ms": "PENDING_MEASUREMENT",
      "cascaded_p95_latency_ms": "PENDING_MEASUREMENT",
      "escalation_rate": "PENDING_MEASUREMENT",
      "memory_mb": "PENDING_MEASUREMENT",
      "model_size_mb": "PENDING_MEASUREMENT",
      "routing_regret": "PENDING_MEASUREMENT",
      "catastrophic_error_rate": "PENDING_MEASUREMENT",
      "baselines": {
        "rule_based_macro_f1": "PENDING_MEASUREMENT",
        "tfidf_only_macro_f1": "PENDING_MEASUREMENT",
        "sentence_embedding_only_macro_f1": "PENDING_MEASUREMENT",
        "compact_transformer_macro_f1": "PENDING_MEASUREMENT",
        "zero_shot_nli_macro_f1": "PENDING_MEASUREMENT"
      }
    },
    "task_3_lossy_conversion": {
      "avg_compression_ratio": "PENDING_MEASUREMENT",
      "avg_encode_speed_x": "PENDING_MEASUREMENT"
    },
    "task_4_intelligent_chunking": {
      "boundary_f1_2s": "PENDING_MEASUREMENT",
      "overlap_ratio": "PENDING_MEASUREMENT"
    },
    "task_5_retrieval_benchmark": {
      "in_domain_recall_at_10": "PENDING_MEASUREMENT",
      "transfer_recall_at_10": "PENDING_MEASUREMENT"
    }
  }
}
```
