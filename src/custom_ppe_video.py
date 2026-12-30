import cv2
from ultralytics import YOLO
from pathlib import Path

MODEL_PATH = "runs/detect/runs/detect/ppe_train_30ep/weights/best.pt"
VIDEO_PATH = "src/test_video.mp4.mp4"
OUTPUT_PATH = "runs/custom_ppe/custom_ppe_video.mp4"

COLORS = {
    "Coverall": (0, 165, 255),
    "Gloves": (0, 200, 0),
    "Goggles": (255, 0, 0),
    "Mask": (0, 0, 255),
}

CONFIDENCE = 0.40
IMAGE_SIZE = 640

def main():
    model = YOLO(MODEL_PATH)

    video = cv2.VideoCapture(VIDEO_PATH)

    if not video.isOpened():
        print("ERROR: Cannot open video.")
        return

    fps = video.get(cv2.CAP_PROP_FPS)
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

    Path("runs/custom_ppe").mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(
        OUTPUT_PATH,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps if fps > 0 else 25,
        (width, height)
    )

    if not writer.isOpened():
        print("ERROR: Cannot create output video.")
        video.release()
        return

    frame_count = 0

    print("Custom PPE video detection started...")

    while True:
        success, frame = video.read()

        if not success:
            break

        results = model.predict(
            frame,
            conf=CONFIDENCE,
            imgsz=IMAGE_SIZE,
            device="cpu",
            verbose=False
        )

        for box in results[0].boxes:
            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            confidence = float(box.conf[0])

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            color = COLORS[class_name]

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            label = f"{class_name} {confidence:.0%}"

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2
            )

        writer.write(frame)
        frame_count += 1

        if frame_count % 100 == 0:
            print("Processed frames:", frame_count)

    video.release()
    writer.release()

    print("Video detection completed!")
    print("Total frames:", frame_count)
    print("Output:", OUTPUT_PATH)

if __name__ == "__main__":
    main()