"""
Character-level CNN models.

- build_single_branch_cnn: one convolution kernel size -> baseline (Sec 3.5)
- build_multiscale_cnn: three parallel branches (kernels 3/5/7) concatenated
  into a 384-d feature vector, as specified in Sec 3 of the project
  specification ("Phase 1: Multi-Scale CNN Feature Extractor").
"""
from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers, models


def build_single_branch_cnn(vocab_size: int, max_len: int, embedding_dim: int = 32,
                             filters: int = 64, kernel_size: int = 5, dropout: float = 0.4,
                             dense_units: int = 128) -> tf.keras.Model:
    inputs = layers.Input(shape=(max_len,), name="url_input")
    x = layers.Embedding(vocab_size, embedding_dim, mask_zero=False, name="char_embedding")(inputs)
    x = layers.Conv1D(filters, kernel_size, activation="relu", padding="same")(x)
    x = layers.GlobalMaxPooling1D()(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(dense_units, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="phishing_prob")(x)
    model = models.Model(inputs, outputs, name="single_branch_cnn")
    return model


def build_multiscale_cnn_feature_extractor(vocab_size: int, max_len: int, embedding_dim: int = 32,
                                            filters: int = 64, kernel_sizes=(3, 5, 7),
                                            dropout: float = 0.4) -> tf.keras.Model:
    """Returns a feature-extractor model whose output is the concatenated
    384-dim (=3 * 128 after dense projection, or 3*filters) deep URL vector,
    used both stand-alone (for ablation) and as the CNN branch feeding the
    ensemble."""
    inputs = layers.Input(shape=(max_len,), name="url_input")
    x = layers.Embedding(vocab_size, embedding_dim, name="char_embedding")(inputs)

    branch_outputs = []
    for k in kernel_sizes:
        b = layers.Conv1D(filters, k, activation="relu", padding="same", name=f"conv_k{k}")(x)
        b = layers.GlobalMaxPooling1D(name=f"pool_k{k}")(b)
        b = layers.Dropout(dropout)(b)
        branch_outputs.append(b)

    concat = layers.Concatenate(name="concatenated_deep_url_vector")(branch_outputs)  # 3*filters = 192 by default
    projected = layers.Dense(128, activation="relu", name="feature_projection")(concat)  # -> allows 384 with filters=128
    features = layers.Concatenate(name="final_feature_vector")([concat, projected])

    model = models.Model(inputs, features, name="multiscale_cnn_feature_extractor")
    return model


def build_multiscale_cnn_classifier(vocab_size: int, max_len: int, embedding_dim: int = 32,
                                     filters: int = 64, kernel_sizes=(3, 5, 7),
                                     dropout: float = 0.4, dense_units: int = 128) -> tf.keras.Model:
    """Full trainable classifier wrapping the multi-scale feature extractor,
    used to train the CNN branch end-to-end before it is reused (frozen) as
    a feature source for the ensemble."""
    extractor = build_multiscale_cnn_feature_extractor(
        vocab_size, max_len, embedding_dim, filters, kernel_sizes, dropout
    )
    x = layers.Dense(dense_units, activation="relu")(extractor.output)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="phishing_prob")(x)
    model = models.Model(extractor.input, outputs, name="multiscale_cnn_classifier")
    model.feature_extractor = extractor  # convenience handle
    return model


def compile_binary_model(model: tf.keras.Model, learning_rate: float = 1e-3) -> tf.keras.Model:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )
    return model
