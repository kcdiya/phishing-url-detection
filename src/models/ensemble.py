"""
Lightweight ensemble classifier (Sec 3 of the project specification,
"Phase 3: INT8-Quantised Ensemble Classifier"):

    weighted_input = 0.60 * CNN_features + 0.25 * CAE_anomaly_score + 0.15 * lexical_features

A Gradient Boosting meta-classifier is trained on the GA-selected subset of
this weighted, concatenated feature space. The trained sklearn pipeline is
then wrapped for INT8 post-training quantisation via TFLite (see
src/models/quantization.py) for sub-50ms inference.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler


def build_weighted_feature_matrix(cnn_features: np.ndarray, cae_scores: np.ndarray,
                                   lexical_features: np.ndarray, cnn_weight: float,
                                   cae_weight: float, lexical_weight: float) -> np.ndarray:
    """Scales each feature block to zero-mean/unit-variance independently,
    applies the specified importance weights, and concatenates the blocks
    into a single feature matrix ready for GA selection / ensemble training."""
    cae_scores = cae_scores.reshape(-1, 1)

    cnn_scaled = StandardScaler().fit_transform(cnn_features) * cnn_weight
    cae_scaled = StandardScaler().fit_transform(cae_scores) * cae_weight
    lexical_scaled = StandardScaler().fit_transform(lexical_features) * lexical_weight

    return np.concatenate([cnn_scaled, cae_scaled, lexical_scaled], axis=1)


def build_meta_classifier(seed: int = 42) -> GradientBoostingClassifier:
    return GradientBoostingClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05, random_state=seed
    )


class EnsembleBundle:
    """Serialisable bundle holding everything needed to reproduce a
    prediction at inference time: scalers, GA-selected feature indices and
    the trained meta-classifier. This is what api/main.py loads."""

    def __init__(self, meta_classifier, selected_indices: np.ndarray,
                 cnn_weight: float, cae_weight: float, lexical_weight: float,
                 scalers: dict):
        self.meta_classifier = meta_classifier
        self.selected_indices = selected_indices
        self.cnn_weight = cnn_weight
        self.cae_weight = cae_weight
        self.lexical_weight = lexical_weight
        self.scalers = scalers  # {"cnn": StandardScaler, "cae": ..., "lexical": ...}

    def transform(self, cnn_features: np.ndarray, cae_scores: np.ndarray,
                  lexical_features: np.ndarray) -> np.ndarray:
        cae_scores = cae_scores.reshape(-1, 1)
        cnn_scaled = self.scalers["cnn"].transform(cnn_features) * self.cnn_weight
        cae_scaled = self.scalers["cae"].transform(cae_scores) * self.cae_weight
        lexical_scaled = self.scalers["lexical"].transform(lexical_features) * self.lexical_weight
        full = np.concatenate([cnn_scaled, cae_scaled, lexical_scaled], axis=1)
        return full[:, self.selected_indices]

    def predict_proba(self, cnn_features: np.ndarray, cae_scores: np.ndarray,
                       lexical_features: np.ndarray) -> np.ndarray:
        X = self.transform(cnn_features, cae_scores, lexical_features)
        return self.meta_classifier.predict_proba(X)[:, 1]
