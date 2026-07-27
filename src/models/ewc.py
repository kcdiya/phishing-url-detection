"""
Elastic Weight Consolidation (EWC) -- Sec 3 "Phase 4" of the project
specification and the contingency plan in Sec 4.5 of the interim report
("This risk pertains to the time it takes to implement EWC... assess
CNN/CAE/GA at a minimum, mark a report for EWC where appropriate").

This module is a fully working implementation, wired in as an OPTIONAL
fine-tuning stage (see --ewc flag in src/training/train_ensemble.py /
train_cnn.py) so the core hybrid model is never blocked on it.
"""
from __future__ import annotations

import numpy as np
import tensorflow as tf


class EWC:
    def __init__(self, model: tf.keras.Model, lambda_ewc: float = 400.0):
        self.model = model
        self.lambda_ewc = lambda_ewc
        self.fisher = None
        self.star_vars = None

    def compute_fisher(self, X: np.ndarray, y: np.ndarray, num_samples: int = 200, batch_size: int = 1):
        """Empirical Fisher information: E[(d log p(y|x)/d theta)^2],
        estimated from a sample of the *previous* task's data (here: the
        original training distribution) before adapting to new data."""
        n = min(num_samples, len(X))
        idx = np.random.choice(len(X), n, replace=False)
        fisher_accum = [tf.zeros_like(v) for v in self.model.trainable_variables]

        for i in idx:
            x_i = X[i : i + 1]
            y_i = y[i : i + 1].astype(np.float32)
            with tf.GradientTape() as tape:
                preds = self.model(x_i, training=False)
                loss = tf.keras.losses.binary_crossentropy(y_i, preds)
            grads = tape.gradient(loss, self.model.trainable_variables)
            for j, g in enumerate(grads):
                if g is not None:
                    fisher_accum[j] += tf.square(g)

        self.fisher = [f / n for f in fisher_accum]
        self.star_vars = [tf.identity(v) for v in self.model.trainable_variables]

    def penalty(self) -> tf.Tensor:
        if self.fisher is None:
            return tf.constant(0.0)
        loss = 0.0
        for f, v, v_star in zip(self.fisher, self.model.trainable_variables, self.star_vars):
            loss += tf.reduce_sum(f * tf.square(v - v_star))
        return (self.lambda_ewc / 2.0) * loss

    def ewc_train_step(self, X_new: np.ndarray, y_new: np.ndarray, optimizer: tf.keras.optimizers.Optimizer,
                        batch_size: int = 32, epochs: int = 3):
        """Fine-tunes self.model on new (e.g. drifted / newly-collected
        phishing campaign) data while penalising deviation from parameters
        important for the original task, to mitigate catastrophic
        forgetting."""
        n = len(X_new)
        for epoch in range(epochs):
            perm = np.random.permutation(n)
            for start in range(0, n, batch_size):
                batch_idx = perm[start : start + batch_size]
                xb, yb = X_new[batch_idx], y_new[batch_idx].astype(np.float32)
                with tf.GradientTape() as tape:
                    preds = self.model(xb, training=True)
                    base_loss = tf.reduce_mean(tf.keras.losses.binary_crossentropy(yb, preds))
                    total_loss = base_loss + self.penalty()
                grads = tape.gradient(total_loss, self.model.trainable_variables)
                optimizer.apply_gradients(zip(grads, self.model.trainable_variables))
        return self.model
