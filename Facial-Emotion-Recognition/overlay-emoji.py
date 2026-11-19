import collections
import cv2
import numpy as np
from hsemotion_onnx.facial_emotions import HSEmotionRecognizer

# Alphabetical order, matching the 8-class AffectNet models. 7 class models exclude surprise
LABELS = [
    "anger", "contempt", "disgust", "fear",
    "happiness", "neutral", "sadness", "surprise"
]

print(LABELS)

SMOOTHING_FRAMES = 10     # average over the last N frames to reduce flicker
NEUTRAL_WEIGHT = 0.7      # <1 makes the emoji less "stuck" on neutral
PAD = 0.15                # extra margin around the detected face
EMOJI_SIZE = (300, 300)
X_OFFSET, Y_OFFSET = 300, 100

fer = HSEmotionRecognizer(model_name="enet_b0_8_best_afew")
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

emojis_text = {
    "anger": "😡",
    "contempt": "😑",
    "disgust": "🥴",
    "fear": "🫣",
    "happiness": "😄",
    "neutral": "😶",
    "sadness": "😔",
    "surprise": "😮",
}


def prepare_overlay(path, size):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)

    if img.ndim == 2:
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        alpha = np.ones(size, dtype=np.float32)
    elif img.shape[2] == 4:
        bgr = img[:, :, :3].astype(np.float32)
        alpha = (img[:, :, 3].astype(np.float32) / 255.0)
    else:
        bgr = img[:, :, :3].astype(np.float32)
        alpha = np.ones(size, dtype=np.float32)

    return bgr, alpha


overlays = {}
for name in LABELS:
    prepared = prepare_overlay(f"emojis/{name}.png", EMOJI_SIZE)
    if prepared is not None:
        overlays[name] = prepared
    else:
        print(f"Warning: missing or unreadable emojis/{name}.png")


def overlay_transparent(frame, bgr, alpha, x_pos, y_pos):
    fh, fw = frame.shape[:2]
    oh, ow = bgr.shape[:2]

    if x_pos >= fw or y_pos >= fh or x_pos + ow <= 0 or y_pos + oh <= 0:
        return frame

    # Clip coordinates if the emoji extends past the frame edge
    x1_f = max(0, x_pos)
    y1_f = max(0, y_pos)
    x2_f = min(fw, x_pos + ow)
    y2_f = min(fh, y_pos + oh)

    x1_o = x1_f - x_pos
    y1_o = y1_f - y_pos
    x2_o = x1_o + (x2_f - x1_f)
    y2_o = y1_o + (y2_f - y1_f)

    roi = frame[y1_f:y2_f, x1_f:x2_f].astype(np.float32)
    sub_bgr = bgr[y1_o:y2_o, x1_o:x2_o]
    sub_alpha = alpha[y1_o:y2_o, x1_o:x2_o][:, :, np.newaxis]

    blended = sub_alpha * sub_bgr + (1.0 - sub_alpha) * roi
    frame[y1_f:y2_f, x1_f:x2_f] = np.clip(blended, 0, 255).astype(np.uint8)
    return frame


history = collections.deque(maxlen=SMOOTHING_FRAMES)
cap = cv2.VideoCapture(0)

while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame = cv2.flip(frame, 1)
    fh, fw = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80)
    )
    label = None

    if len(faces) > 0:
        x, y, bw, bh = max(faces, key=lambda f: f[2] * f[3])
        px, py = int(bw * PAD), int(bh * PAD)
        x1, y1 = max(0, x - px), max(0, y - py)
        x2, y2 = min(fw, x + bw + px), min(fh, y + bh + py)
        face = rgb[y1:y2, x1:x2]

        if face.size > 0:
            _, scores = fer.predict_emotions(face, logits=False)
            scores = np.array(scores, dtype=float)
            scores[LABELS.index("neutral")] *= NEUTRAL_WEIGHT
            history.append(scores)

            avg = np.mean(history, axis=0)
            label = LABELS[int(np.argmax(avg))]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"{label} {avg.max() / avg.sum():.0%} {emojis_text[label]}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )
    else:
        history.clear()

    if label in overlays:
        bgr, alpha = overlays[label]
        frame = overlay_transparent(frame, bgr, alpha, X_OFFSET, Y_OFFSET)

    cv2.imshow("Camera", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()