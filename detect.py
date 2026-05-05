import cv2
from ultralytics import YOLO

def run_detection():
    # Load the pre-trained YOLOv8 model
    # Note: 'yolov8n.pt' is the nano version, optimized for speed
    print("Loading YOLOv8 model...")
    model = YOLO('yolov8n.pt')

    # Open webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Starting detection. Press 'q' to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Run inference
        results = model(frame, stream=True)

        # Plot results on the frame
        for r in results:
            annotated_frame = r.plot()

        # Display the frame
        cv2.imshow("YOLOv8 Real-Time Detection", annotated_frame)

        # Break on 'q' key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_detection()
