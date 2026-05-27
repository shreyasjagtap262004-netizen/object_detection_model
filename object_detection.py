import cv2
from ultralytics import YOLO

# 1. Load the YOLO11 model
model = YOLO("yolo11n.pt")

# 2. Open a connection to your webcam
# '0' is laptop camera
cap = cv2.VideoCapture(0)

# Check if the webcam opened correctly
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("Press 'q' to quit the video stream.")

while True:
    # Capture frame-by-frame
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to grab frame.")
        break

    # 3. Run YOLO11 inference on the frame
    results = model(frame, stream=True)

    # 4. Visualize the results on the frame
    for r in results:
        # This draws the bounding boxes and labels directly onto the frame
        annotated_frame = r.plot()

    # 5. Display the resulting frame in a window
    cv2.imshow("YOLO11 Live Object Detection", annotated_frame)

    # Break the loop if the 'q' key is pressed
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# 6. Clean up and close everything down when done
cap.release()
cv2.destroyAllWindows()
