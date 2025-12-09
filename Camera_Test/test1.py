import cv2
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

MODEL_PATH = "hazard_mobilenet_v2.h5"   # or "hazard_mobilenet_v2.h5"
LABELS_PATH = "labels.json"
IMG_SIZE = (224, 224)
CONF_THRESHOLD = 0.6    # below this = "Unknown"

# Color per class (BGR)
CLASS_COLORS = {
    "Expired_Cosmetics": (255, 0, 255),  # pink/purple
    "Expired_Tablets":   (255, 255, 0),  # cyan
    "Syringe":           (0, 0, 255),    # red
    "Used_Battery":      (0, 255, 0),    # green
}

# -----------------------------
# Load model and labels
# -----------------------------
print(">>> Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)

with open(LABELS_PATH, "r") as f:
    idx_to_class = json.load(f)   # keys are strings: "0", "1", ...

print("Label mapping:", idx_to_class)

# -----------------------------
# Open webcam
# -----------------------------
cap = cv2.VideoCapture(1)   # 0 = default camera
if not cap.isOpened():
    print("Error: Cannot open camera")
    exit()

print(">>> Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    # --- Preprocess for model ---
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(frame_rgb, IMG_SIZE)
    x = img_resized.astype("float32")
    x = np.expand_dims(x, axis=0)   # (1, 224, 224, 3)
    x = preprocess_input(x)

    # --- Run prediction ---
    preds = model.predict(x, verbose=0)
    probs = preds[0]
    top_idx = int(np.argmax(probs))
    top_prob = float(probs[top_idx])

    if top_prob >= CONF_THRESHOLD:
        label = idx_to_class[str(top_idx)]
        text = f"{label}: {top_prob:.2f}"
    else:
        label = "Unknown"
        text = f"{label}: {top_prob:.2f}"

    # --- Draw label text ---
    cv2.putText(
        frame,
        text,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    # --- Draw rectangle around central region *only when confident* ---
    h, w, _ = frame.shape
    box_size = min(h, w) // 2
    x1 = (w - box_size) // 2
    y1 = (h - box_size) // 2
    x2 = x1 + box_size
    y2 = y1 + box_size

    if label != "Unknown":
        # choose color based on predicted class
        color = CLASS_COLORS.get(label, (0, 255, 0))
        thickness = 3
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

    # If you want *always* to show the box (even when unknown), uncomment:
    # else:
    #     cv2.rectangle(frame, (x1, y1), (x2, y2), (200, 200, 200), 1)

    cv2.imshow("HazardCam - press q to quit", frame)

    # Quit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(">>> Done")