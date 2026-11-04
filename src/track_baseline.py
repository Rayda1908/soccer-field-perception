from ultralytics import YOLO

def run_tracking():

    model = YOLO("models/yolo11m.pt")

    video_source = "data/vid1.mp4"

    results = model.track(
        source=video_source,
        conf=0.25,
        iou=0.5,
        classes=[0, 32],       # class 0: person, class 32: sports ball
        tracker="bytetrack.yaml",
        device=0,              # Runs on your RTX 3060 GPU
        show=True,             # Live playback preview
        save=True,             # Saves rendered output video
        project="output",
        name="vid1_tracked"
    )

if __name__ == "__main__":
    run_tracking()    