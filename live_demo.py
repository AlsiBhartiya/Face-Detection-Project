import cv2
from ultralytics import YOLO
import numpy as np

# Load Both Models
face_detector = YOLO('runs/detect/train_50_epochs8/weights/best.pt')
pose_estimator = YOLO('yolov8n-pose.pt')

cap = cv2.VideoCapture(0)

# --- NEW: Create a resizable window before the loop ---
window_name = "Final Resizable Demo"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

# --- Main Loop ---
while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # Run both models
    face_results = face_detector(frame, verbose=False)
    pose_results = pose_estimator(frame, verbose=False)

    # Draw the clean skeleton
    annotated_frame = pose_results[0].plot(boxes=False)

    if len(face_results[0].boxes) > 0:
        confidences = face_results[0].boxes.conf.cpu().numpy()
        all_boxes = face_results[0].boxes.xyxy.cpu().numpy()
        best_box_index = np.argmax(confidences)
        best_box = all_boxes[best_box_index]
        x1, y1, x2, y2 = [int(coord) for coord in best_box]
        best_conf = confidences[best_box_index]
        
        box_height = y2 - y1
        scaling_factor = 0.80 
        new_width = int(box_height * scaling_factor)
        
        x_center = x1 + (x2 - x1) / 2
        new_x1 = int(x_center - new_width / 2)
        new_x2 = int(x_center + new_width / 2)

        cv2.rectangle(annotated_frame, (new_x1, y1), (new_x2, y2), (255, 0, 0), 2)
        label = f'face {best_conf:.2f}'
        cv2.putText(annotated_frame, label, (new_x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

    # Display the Final Frame in our new resizable window
    cv2.imshow(window_name, annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# --- Cleanup ---
cap.release()
cv2.destroyAllWindows()