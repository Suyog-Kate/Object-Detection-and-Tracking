import cv2
import numpy as np
from ultralytics import YOLO
from sort import Sort

# -----------------------------
# Load YOLOv8 pre-trained model
# -----------------------------
model = YOLO("yolov8n.pt")  


tracker = Sort()


cap = cv2.VideoCapture(0)   

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)

    detections = []

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            conf = box.conf[0]
            cls = int(box.cls[0])

            if conf > 0.5:  
                detections.append([
                    int(x1), int(y1), int(x2), int(y2), float(conf)
                ])

    detections = np.array(detections)


    if len(detections) > 0:
        tracked_objects = tracker.update(detections)
    else:
        tracked_objects = tracker.update(np.empty((0, 5)))

    
    for obj in tracked_objects:
        x1, y1, x2, y2, track_id = map(int, obj)

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"ID: {track_id}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 2)

    cv2.imshow("Object Detection & Tracking", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
