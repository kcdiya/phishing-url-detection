"""
INT8 post-training quantisation (Sec 3 of the project specification,
"Phase 3... apply INT8 post-training quantisation and get sub-50ms
inference on consumer hardware").

The Keras CNN feature extractor is converted to a quantised TFLite model.
The Gradient-Boosting meta-classifier used by the ensemble (see
src/models/ensemble.py) is a tree ensemble, which is already lightweight;
its "quantisation" equivalent here is float64->float32 weight/threshold
downcasting, handled in train_ensemble.py.
"""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np
import tensorflow as tf


def representative_dataset_gen(sample_inputs: np.ndarray, num_samples: int = 200):
    """Yields calibration batches matching the exported model's input
    signature. The CNN's `Input` layer defaults to float32 (Keras casts the
    integer token ids to float32 internally before the embedding lookup),
    so calibration data must be float32 too or the TFLite calibrator
    rejects it with a dtype mismatch."""
    n = min(num_samples, len(sample_inputs))
    for i in range(n):
        yield [sample_inputs[i : i + 1].astype(np.float32)]


def quantize_keras_model_to_int8_tflite(model: tf.keras.Model, representative_inputs: np.ndarray,
                                          output_path: str) -> str:
    """Converts a Keras 3 model to an INT8-quantised TFLite model.

    `TFLiteConverter.from_keras_model` cannot trace Keras-3-native models
    directly under TF 2.16 (see https://github.com/tensorflow/tensorflow/issues/
    -- 'NoneType is not callable' during call-context tracing), so the model
    is first exported to the TF SavedModel format via Keras 3's `.export()`
    API and converted from that on-disk artefact instead, which is the
    officially recommended path for Keras 3 -> TFLite conversion.
    """
    tmp_dir = tempfile.mkdtemp(prefix="savedmodel_export_")
    try:
        model.export(tmp_dir)  # Keras 3 SavedModel export for inference/serving

        converter = tf.lite.TFLiteConverter.from_saved_model(tmp_dir)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = lambda: representative_dataset_gen(representative_inputs)
        # Full-integer quantisation where supported; falls back gracefully for
        # ops without an integer kernel (e.g. embedding lookup).
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS_INT8,
            tf.lite.OpsSet.TFLITE_BUILTINS,
        ]
        tflite_model = converter.convert()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(tflite_model)
    return output_path


def load_tflite_interpreter(tflite_path: str) -> tf.lite.Interpreter:
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    return interpreter


def tflite_predict(interpreter: tf.lite.Interpreter, input_array: np.ndarray) -> np.ndarray:
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    outputs = []
    for row in input_array:
        interpreter.set_tensor(input_details[0]["index"], row[np.newaxis, ...].astype(input_details[0]["dtype"]))
        interpreter.invoke()
        outputs.append(interpreter.get_tensor(output_details[0]["index"]).copy())
    return np.concatenate(outputs, axis=0)
