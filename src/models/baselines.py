"""Classical ML baselines used for comparison against the hybrid model
(Sec 3.2 / 3.5): Random Forest, SVM (RBF), and a standard fully-connected
DNN, all trained on the lexical feature set."""
from __future__ import annotations

import tensorflow as tf
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from tensorflow.keras import layers, models


def build_random_forest(n_estimators: int = 300, max_depth: int = 20, seed: int = 42) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth, random_state=seed, n_jobs=-1, class_weight="balanced"
    )


def build_svm(kernel: str = "rbf", C: float = 1.0, gamma="scale", seed: int = 42) -> SVC:
    return SVC(kernel=kernel, C=C, gamma=gamma, probability=True, random_state=seed, class_weight="balanced")


def build_dnn(input_dim: int, hidden_units=(256, 128, 64), dropout: float = 0.3) -> tf.keras.Model:
    inputs = layers.Input(shape=(input_dim,))
    x = inputs
    for units in hidden_units:
        x = layers.Dense(units, activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    return models.Model(inputs, outputs, name="standard_dnn")


def compile_dnn(model: tf.keras.Model, learning_rate: float = 1e-3) -> tf.keras.Model:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    return model
