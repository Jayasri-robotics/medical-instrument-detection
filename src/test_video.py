
import cv2
from ultralytics import YOLO
from pathlib import Path

MODEL_PATH = (
    "runs/detect/runs/detect/"
    "dataset_test/weights/best.pt"
)

VIDEO_PATH = "src/test_video.mp4.mp4"

def main():
    model = YOLO(MODEL_PATH)

    video = cv2.VideoCapture(VIDEO_PATH)

    if not video.isOpened():
        print("ERROR: Cannot open video:", VIDEO_PATH)
        return

    fps = video.get(cv2.CAP_PROP_FPS)
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

    output_path = "runs/detect/video_test_output.mp4"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        output_path,
        fourcc,
        fps if fps > 0 else 25,
        (width, height)
    )

    print("Video testing started...")

    while True:
        success, frame = video.read()

        if not success:
            break

        results = model.predict(
            frame,
            conf=0.10,
            imgsz=800,
            device="cpu",
            verbose=False
        )

        annotated_frame = results[0].plot()
        writer.write(annotated_frame)

    video.release()
    writer.release()

    print("Video testing completed!")
    print("Output:", output_path)


if __name__ == "__main__":
    main()
