import sys
from ultralytics import YOLO
from collections import deque
import cv2

model = YOLO("runs/detect/runs/fire_smoke_full-3/weights/best.pt")
print("Classes:", model.names)  # confirms {0: 'smoke', 1: 'fire'}

FIRE_THRESH = 0.5
SMOKE_THRESH = 0.4
CONFIRM_FRAMES = 5
history = deque(maxlen=CONFIRM_FRAMES)

VIDEO_PATH = sys.argv[1] if len(sys.argv) > 1 else "test_videos/fire_clip.mp4"
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print(f"ERROR: could not open {VIDEO_PATH}")
    exit()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, verbose=False)[0]
    frame_flags = set()

    for box in results.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        label = model.names[cls_id]  # correctly resolves 0->smoke, 1->fire
        thresh = FIRE_THRESH if label == "fire" else SMOKE_THRESH
        if conf >= thresh:
            frame_flags.add(label)

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        color = (0, 0, 255) if label == "fire" else (0, 165, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    history.append(frame_flags)

    fire_count = sum(1 for f in history if "fire" in f)
    smoke_count = sum(1 for f in history if "smoke" in f)

    if fire_count >= CONFIRM_FRAMES // 2 + 1:
        cv2.putText(frame, "ALERT: FIRE", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    if smoke_count >= CONFIRM_FRAMES // 2 + 1:
        cv2.putText(frame, "ALERT: SMOKE", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 2)

    cv2.imshow("Fire/Smoke Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()