import urllib.request
import collections
import cv2
import numpy as np
from hsemotion_onnx.facial_emotions import HSEmotionRecognizer

# Alphabetical order, matching the 8-class AffectNet models. 7 class models exclude surprise
LABELS = ["anger", "contempt", "disgust", "fear",
          "happiness", "neutral", "sadness", "surprise"]

SMOOTHING_FRAMES = 10     # average over the last N frames to reduce flicker
NEUTRAL_WEIGHT = 0.7      # <1 makes the emoji less "stuck" on neutral
PAD = 0.15                # extra margin around the detected face

fer = HSEmotionRecognizer(model_name="enet_b0_8_best_afew")
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

emojis_text = {
    "anger": "😡", 
    "contempt": "😑", 
    "disgust": "🥴", 
    "fear": "🫣",
    "happiness": "😄", 
    "neutral": "😶", 
    "sadness": "😔", 
    "surprise": "😮"
}

emojis = {
    "anger": None, 
    "contempt": None, 
    "disgust": None, 
    "fear": None,
    "happiness": None, 
    "neutral": None, 
    "sadness": None, 
    "surprise": None
}
for name in LABELS: #loads and resizes emoji PNGs
    img = cv2.imread(f"emojis/{name}.png", cv2.IMREAD_UNCHANGED)
    if img is not None:
        emojis[name] = cv2.resize(img, (300, 300))

print(LABELS)

#separate BGR color channels and alpha mask (normalized 0.0 - 1.0)
overlay_bgr = img[:, :, :3]
alpha_mask = img[:, :, 3] / 255.0
alpha_inv = 1.0 - alpha_mask

# where the emoji will be placed
x_offset, y_offset = 300, 100 
h, w = overlay_bgr.shape[:2]

history = collections.deque(maxlen=SMOOTHING_FRAMES)
cap = cv2.VideoCapture(0) #webcam

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)  # mirror view feels more natural
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    roi = frame[y_offset:y_offset+h, x_offset:x_offset+w]

    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
    label = "no face"

    if len(faces) > 0:
        # use the largest face in the frame
        x, y, bw, bh = max(faces, key=lambda f: f[2] * f[3])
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
            cv2.putText(frame, f"{label} {avg.max()/avg.sum():.0%} {emojis_text[label]}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    else:
        history.clear()
            
    #blend PNG and ROI across all three color channels
    for c in range(3):
        roi[:, :, c] = (alpha_mask * overlay_bgr[:, :, c] +
                        alpha_inv * roi[:, :, c])
    
    frame[y_offset:y_offset+h, x_offset:x_offset+w] = roi

    cv2.imshow("Camera", frame)
    # if label in emojis:
    #     cv2.imshow("Emoji", emojis[label])

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()