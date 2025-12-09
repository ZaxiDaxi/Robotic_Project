import tensorflow as tf
import tf2onnx
import onnx

# -----------------------------
# Config
# -----------------------------
# Change this to "hazard_mobilenet_v2.h5" or "best_hazard_mobilenet_v2.h5"
MODEL_H5_PATH = "best_hazard_mobilenet_v2_1.h5"
ONNX_OUTPUT_PATH = "hazard_mobilenet_v2_1.onnx"

IMG_SIZE = (224, 224)  # same as in your training script

print(">>> Loading Keras model...")
model = tf.keras.models.load_model(MODEL_H5_PATH, compile=False)
model.summary()

# -----------------------------
# Convert to ONNX
# -----------------------------
print(">>> Converting to ONNX...")

# Define input signature (batch, height, width, channels)
spec = (tf.TensorSpec(shape=(None, IMG_SIZE[0], IMG_SIZE[1], 3),
                      dtype=tf.float32,
                      name="input"),)

model_proto, _ = tf2onnx.convert.from_keras(
    model,
    input_signature=spec,
    opset=13,              # you can change opset if needed (13 is usually safe)
)

onnx.save(model_proto, ONNX_OUTPUT_PATH)

print(f">>> Saved ONNX model to: {ONNX_OUTPUT_PATH}")
