import urllib.request
import collections
import cv2
import numpy as np
import mediapipe as mp
from hsemotion_onnx.facial_emotions import HSEmotionRecognizer

# Alphabetical order, matching the 8-class AffectNet models
LABELS = ["anger", "contempt", "disgust", "fear",
          "happiness", "neutral", "sadness", "surprise"]

SMOOTHING_FRAMES = 10     # average over the last N frames to reduce flicker
NEUTRAL_WEIGHT = 0.7      # <1 makes the emoji less "stuck" on neutral
PAD = 0.15                # extra margin around the detected face

fer = HSEmotionRecognizer(model_name="enet_b0_8_best_afew")
detector = mp.solutions.face_detection.FaceDetection(
    model_selection=0, min_detection_confidence=0.6)

emojis = {}
for name in LABELS:
    print(name)
    #img = cv2.imread(f"emojis/{name}.png")
    # if img is not None:
    #     emojis[name] = cv2.resize(img, (300, 300))

history = collections.deque(maxlen=SMOOTHING_FRAMES)
cap = cv2.VideoCapture(0)

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)  # mirror view feels more natural
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = detector.process(rgb)
    label = "no face"

    if result.detections:
        box = result.detections[0].location_data.relative_bounding_box
        x, y = int(box.xmin * w), int(box.ymin * h)
        bw, bh = int(box.width * w), int(box.height * h)
        px, py = int(bw * PAD), int(bh * PAD)
        x1, y1 = max(0, x - px), max(0, y - py)
        x2, y2 = min(w, x + bw + px), min(h, y + bh + py)
        face = rgb[y1:y2, x1:x2]

        if face.size > 0:
            _, scores = fer.predict_emotions(face, logits=False)
            scores = np.array(scores, dtype=float)
            scores[LABELS.index("neutral")] *= NEUTRAL_WEIGHT
            history.append(scores)

            avg = np.mean(history, axis=0)
            label = LABELS[int(np.argmax(avg))]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{label} {avg.max()/avg.sum():.0%}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    else:
        history.clear()

    cv2.imshow("Camera", frame)
    if label in emojis:
        cv2.imshow("Emoji", emojis[label])

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()