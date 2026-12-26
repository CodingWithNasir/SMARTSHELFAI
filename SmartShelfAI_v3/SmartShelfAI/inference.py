import hashlib
import json
import cv2
import numpy as np
from core import validate_meta, decision, LABELS


def load_run(folder):
    meta = validate_meta(json.loads((folder / "metadata.json").read_text()))
    path = folder / "shelf.keras"
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["digest"]:
        raise ValueError("Weights do not match frozen metadata.")
    from tensorflow import keras
    model = keras.models.load_model(path, compile=False)
    if model.input_shape != (None, 224, 224, 3) or model.output_shape != (None, 3):
        raise ValueError("Unexpected model shape.")
    return model, meta


def predict(model, rgb, cutoff):
    scores = np.asarray(model(rgb[None], training=False))[0].astype(float)
    if scores.shape != (3,) or not np.isclose(scores.sum(), 1) or scores.min() < 0 or scores.max() > 1:
        raise ValueError("Invalid model scores.")
    return (*decision(scores.tolist(), cutoff), scores.tolist())


def gradcam(model, rgb, index):
    import tensorflow as tf
    # Frozen MobileNetV2 ends immediately before the pooling layer.
    extractor = tf.keras.Model(model.inputs[0], model.layers[-3].input)
    features = extractor(rgb[None], training=False)
    with tf.GradientTape() as tape:
        tape.watch(features)
        pooled = model.layers[-3](features)
        score = tf.matmul(pooled, model.layers[-1].kernel)[:, index]
    gradients = tape.gradient(score, features)
    weights = tf.reduce_mean(gradients, axis=(0, 1, 2))
    heat = tf.nn.relu(tf.reduce_sum(features[0] * weights, axis=-1)).numpy()
    if heat.max() <= 0:
        return None
    heat = cv2.resize(heat / heat.max(), (224, 224))
    color = cv2.applyColorMap((heat * 255).astype("uint8"), cv2.COLORMAP_INFERNO)
    return cv2.addWeighted(rgb, .6, color[:, :, ::-1], .4, 0)
