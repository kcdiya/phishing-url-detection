"""
Convolutional Autoencoder (CAE) trained ONLY on benign URLs (Sec 2.4 / 3.5,
following Bu & Cho, 2021). At inference time the per-URL reconstruction
error is used as a zero-day phishing anomaly score, without needing labelled
phishing samples for this component.
"""
from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers, models


def build_conv_autoencoder(vocab_size: int, max_len: int, embedding_dim: int = 32,
                            encoder_filters=(64, 32), kernel_size: int = 5,
                            latent_dim: int = 32, dropout: float = 0.2) -> tf.keras.Model:
    inputs = layers.Input(shape=(max_len,), name="url_input")
    x = layers.Embedding(vocab_size, embedding_dim, name="char_embedding")(inputs)

    # --- encoder ---
    for f in encoder_filters:
        x = layers.Conv1D(f, kernel_size, activation="relu", padding="same")(x)
        x = layers.MaxPooling1D(2, padding="same")(x)
        x = layers.Dropout(dropout)(x)

    shape_before_flatten = x.shape[1:]  # (seq_reduced, channels)
    x = layers.Flatten()(x)
    latent = layers.Dense(latent_dim, activation="relu", name="latent_bottleneck")(x)

    # --- decoder ---
    flat_dim = shape_before_flatten[0] * shape_before_flatten[1]
    x = layers.Dense(flat_dim, activation="relu")(latent)
    x = layers.Reshape(shape_before_flatten)(x)

    for f in reversed(encoder_filters):
        x = layers.UpSampling1D(2)(x)
        x = layers.Conv1D(f, kernel_size, activation="relu", padding="same")(x)
        x = layers.Dropout(dropout)(x)

    # crop/pad back to max_len then project to embedding_dim to reconstruct embeddings.
    # Computed from the static (Python-level) shape at build time and applied with
    # standard Cropping1D/ZeroPadding1D layers -- avoids a Lambda layer so the model
    # can be safely serialised/deserialised with Keras 3's default safe-mode loading.
    current_len = x.shape[1]
    if current_len is not None and current_len > max_len:
        x = layers.Cropping1D((0, current_len - max_len), name="crop_to_maxlen")(x)
    elif current_len is not None and current_len < max_len:
        x = layers.ZeroPadding1D((0, max_len - current_len), name="pad_to_maxlen")(x)

    outputs = layers.Conv1D(embedding_dim, kernel_size, activation="linear", padding="same",
                             name="reconstructed_embedding")(x)

    autoencoder = models.Model(inputs, outputs, name="convolutional_autoencoder")
    encoder = models.Model(inputs, latent, name="cae_encoder")
    autoencoder.encoder = encoder
    return autoencoder


def compile_autoencoder(model: tf.keras.Model, learning_rate: float = 1e-3) -> tf.keras.Model:
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate), loss="mse")
    return model


def reconstruction_error(model: tf.keras.Model, embedding_layer: tf.keras.layers.Layer,
                          token_ids, batch_size: int = 256):
    """Computes per-sample MSE between the true char embeddings and the
    CAE's reconstruction -- this is the anomaly score fed into the ensemble
    and used for zero-day detection."""
    import numpy as np

    true_embeddings = embedding_layer(token_ids).numpy()
    reconstructed = model.predict(token_ids, batch_size=batch_size, verbose=0)
    mse = np.mean((true_embeddings - reconstructed) ** 2, axis=(1, 2))
    return mse
