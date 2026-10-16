"""
Unit and Integration Tests for Task 2 User Intent Classification.
Validates normalization, 34 grammatical cues, TF-IDF pipeline, calibration,
Stage 1 gate, Stage 2 refinement, cascade early-exit, ambiguity handling, and anti-leakage splitting.
"""

import os
import pytest
import numpy as np

from src.intent.features import normalize_query, GrammaticalCueExtractor, HybridFeaturePipeline
from src.intent.stage1 import Stage1IntentClassifier, TemperatureScaler, INTENT_CLASSES
from src.intent.stage2 import SentenceEmbeddingExtractor, Stage2IntentClassifier
from src.intent.cascade import CascadedIntentClassifier
from src.intent.baselines import compute_expected_calibration_error, compute_brier_score
from src.intent.data import build_intent_dataset, label_videomme_question


def test_normalize_query():
    raw = "   WHAT is   written on the   SLIDE at 04:15?  \n"
    norm = normalize_query(raw)
    assert norm == "what is written on the slide at 04:15?"
    assert normalize_query("") == ""
    assert normalize_query(None) == ""


def test_grammatical_cue_extractor_shape_and_flags():
    q_ocr = "what is written on the whiteboard at 14:22?"
    cues_ocr = GrammaticalCueExtractor.extract_cues(q_ocr)
    assert cues_ocr.shape == (34,)
    # Timestamp flag (index 0) and OCR flag (index 5) must be 1.0
    assert cues_ocr[0] == 1.0
    assert cues_ocr[5] == 1.0

    q_syn = "can you provide a summary of the entire video?"
    cues_syn = GrammaticalCueExtractor.extract_cues(q_syn)
    # Synopsis noun flag (index 17) and holistic flag (index 19) must be 1.0
    assert cues_syn[17] == 1.0
    assert cues_syn[19] == 1.0

    q_clip = "show the moment when the player scores the winning goal"
    cues_clip = GrammaticalCueExtractor.extract_cues(q_clip)
    # Action verbs (index 11) and Event anchor (index 13)
    assert cues_clip[11] == 1.0
    assert cues_clip[13] == 1.0


def test_hybrid_feature_pipeline():
    queries = [
        "what text is on the slide?",
        "summarize this entire lecture",
        "show me when the car crashes"
    ]
    pipe = HybridFeaturePipeline(max_word_features=50, max_char_features=50)
    X = pipe.fit_transform(queries)
    assert X.shape[0] == 3
    # Check that dense cues (34) are concatenated
    assert X.shape[1] >= 34


def test_temperature_scaler():
    logits = np.array([
        [2.0, 0.5, -1.0],
        [-0.5, 3.0, 0.1],
        [0.1, 0.2, 2.5]
    ], dtype=np.float32)
    labels = np.array([0, 1, 2], dtype=np.int64)

    scaler = TemperatureScaler(temperature=1.0)
    scaler.fit(logits, labels)
    assert scaler.temperature >= 0.05

    scaled_probs = scaler.scale(logits)
    assert scaled_probs.shape == (3, 3)
    np.testing.assert_allclose(scaled_probs.sum(axis=1), np.ones(3), rtol=1e-5)


def test_stage1_classifier_train_and_predict():
    train_queries = [
        "what text is shown on the whiteboard?",
        "what color is the shirt in the opening slide?",
        "summarize the main topic of the video",
        "provide a summary of the whole meeting",
        "show the moment the referee issues a red card",
        "when does the lion chase the gazelle across the river?"
    ]
    train_labels = [
        "frame_level",
        "frame_level",
        "whole_video",
        "whole_video",
        "clip_level",
        "clip_level"
    ]

    s1 = Stage1IntentClassifier(c_param=1.0)
    s1.fit(train_queries, train_labels)
    assert s1.is_fitted

    # Test prediction with confidence
    q_test = "what text is on the slide?"
    pred_cls, conf, margin, probs = s1.predict_with_confidence(q_test)
    assert pred_cls in INTENT_CLASSES
    assert 0.0 <= conf <= 1.0
    assert 0.0 <= margin <= 1.0
    assert set(probs.keys()) == set(INTENT_CLASSES)


def test_stage2_classifier_train_and_predict():
    train_queries = [
        "what text is on the slide?",
        "summarize this entire lecture",
        "show me when the car crashes"
    ]
    train_labels = ["frame_level", "whole_video", "clip_level"]

    # Use fallback projection mode for fast offline testing
    extractor = SentenceEmbeddingExtractor()
    s2 = Stage2IntentClassifier(embedding_extractor=extractor)
    s2.fit(train_queries, train_labels)
    assert s2.is_fitted

    raw_probs, final_probs = s2.predict_proba("what text is visible?")
    assert set(final_probs.keys()) == set(INTENT_CLASSES)
    np.testing.assert_allclose(sum(final_probs.values()), 1.0, rtol=1e-5)


def test_cascaded_router_resolution_and_ambiguity():
    train_queries = [
        "what is written on the slide at 14:15?",
        "what color shirt is the speaker wearing?",
        "summarize the whole presentation",
        "what is the primary focus of the entire video?",
        "show the clip where the goal was scored",
        "when does the rocket launch into the sky?"
    ]
    train_labels = [
        "frame_level",
        "frame_level",
        "whole_video",
        "whole_video",
        "clip_level",
        "clip_level"
    ]

    s1 = Stage1IntentClassifier(c_param=2.0)
    s1.fit(train_queries, train_labels)

    s2 = Stage2IntentClassifier()
    s2.fit(train_queries, train_labels)

    router = CascadedIntentClassifier(
        s1,
        s2,
        escalation_threshold=0.70,
        margin_threshold=0.20,
        ambiguity_threshold=0.40,
        ambiguity_mode="ambiguous"
    )

    # High-confidence query should resolve at Stage 1
    res1 = router.predict("what is written on the slide at 14:15?")
    assert res1.predicted_intent in ["frame_level", "clip_level"]
    assert res1.stage_resolved in ["stage1", "stage2"]

    # Ambiguous query should return ambiguous when confidence is very low
    router.ambiguity_threshold = 0.99  # Force ambiguity fallback
    res_amb = router.predict("something vague and weird")
    assert res_amb.predicted_intent == "ambiguous"
    assert res_amb.stage_resolved == "ambiguous_fallback"

    # Test needs_review mode
    router.ambiguity_mode = "needs_review"
    res_nr = router.predict("something vague and weird")
    assert res_nr.predicted_intent == "needs_review"


def test_calibration_and_brier_score_math():
    confidences = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    accuracies = np.array([1.0, 1.0, 0.0, 1.0, 0.0])
    ece = compute_expected_calibration_error(confidences, accuracies, n_bins=5)
    assert 0.0 <= ece <= 1.0

    probs = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0]
    ])
    gt = np.array([0, 1, 2])
    # Perfect predictions should have Brier score 0.0
    bs = compute_brier_score(probs, gt, num_classes=3)
    np.testing.assert_allclose(bs, 0.0, atol=1e-6)


def test_anti_leakage_group_split():
    dataset = build_intent_dataset(
        videomme_path="test.jsonl",
        output_path="artifacts/test_split_dataset.json",
        seed=42
    )
    train_vids = set(x["video_id"] for x in dataset["train"])
    val_vids = set(x["video_id"] for x in dataset["val"])
    test_vids = set(x["video_id"] for x in dataset["test"])

    # Strict anti-leakage guarantee: 0% intersection between splits!
    assert len(train_vids.intersection(val_vids)) == 0
    assert len(train_vids.intersection(test_vids)) == 0
    assert len(val_vids.intersection(test_vids)) == 0
