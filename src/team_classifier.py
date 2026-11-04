import cv2
import numpy as np
from sklearn.cluster import KMeans
from ultralytics import YOLO

class TeamClassifier:
    def __init__(self):
        self.team_colors = {}
        self.kmeans = KMeans(n_clusters=2, init="k-means++", n_init=10, random_state=42)
        self.fitted = False

    def extract_jersey_color(self, frame, bbox):
        x1, y1, x2, y2 = map(int, bbox)
        w = max(1, x2 - x1)
        h = max(1, y2 - y1)

        # Focus strictly on the upper torso (20% to 50% height, middle 60% width)
        # Avoids head/hair, grass underneath, shorts, and socks
        torso_y1 = y1 + int(h * 0.20)
        torso_y2 = y1 + int(h * 0.50)
        torso_x1 = x1 + int(w * 0.20)
        torso_x2 = x2 - int(w * 0.20)

        crop = frame[torso_y1:torso_y2, torso_x1:torso_x2]
        if crop.size == 0 or crop.shape[0] < 5 or crop.shape[1] < 5:
            return np.array([0, 0, 0])

        # Convert to HSV to separate field green from shirt fabric
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        lower_green = np.array([35, 40, 40])
        upper_green = np.array([85, 255, 255])
        grass_mask = cv2.inRange(hsv, lower_green, upper_green)
        non_grass_mask = cv2.bitwise_not(grass_mask)

        jersey_pixels = crop[non_grass_mask > 0]
        if len(jersey_pixels) < 20:
            jersey_pixels = crop.reshape(-1, 3)

        # Get the dominant color of the cropped jersey
        mini_km = KMeans(n_clusters=1, n_init=5, random_state=42)
        mini_km.fit(jersey_pixels)
        return mini_km.cluster_centers_[0]

    def fit_teams(self, sample_colors):
        if len(sample_colors) < 4:
            return
        self.kmeans.fit(sample_colors)
        self.team_colors[0] = tuple(map(int, self.kmeans.cluster_centers_[0]))
        self.team_colors[1] = tuple(map(int, self.kmeans.cluster_centers_[1]))
        self.fitted = True

    def predict_team(self, color):
        if not self.fitted:
            return 0
        return int(self.kmeans.predict([color])[0])


def process_video_teams():
    model = YOLO("models/yolo11m.pt")
    cap = cv2.VideoCapture("data/vid1.mp4")
    classifier = TeamClassifier()

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25

    out = cv2.VideoWriter(
        "output/vid1_teams.mp4",
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    print("[*] Calibrating team colors on opening frames...")
    sampled_colors = []
    frame_count = 0

    # Warm-up pass to collect jersey color distributions across early frames
    while cap.isOpened() and frame_count < 30:
        ret, frame = cap.read()
        if not ret:
            break
        results = model.track(frame, classes=[0], conf=0.35, persist=True, device=0, verbose=False)
        boxes = results[0].boxes
        if boxes.id is not None:
            for box in boxes.xyxy.cpu().numpy():
                c = classifier.extract_jersey_color(frame, box)
                if np.any(c > 0):
                    sampled_colors.append(c)
        frame_count += 1

    classifier.fit_teams(sampled_colors)
    print(f"[*] Calibration finished! Team 0 BGR: {classifier.team_colors.get(0)}, Team 1 BGR: {classifier.team_colors.get(1)}")

    # Reset video reader to frame 0 and annotate full footage
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model.track(frame, classes=[0, 32], conf=0.3, persist=True, device=0, verbose=False)
        boxes = results[0].boxes

        if boxes.id is not None:
            track_ids = boxes.id.cpu().numpy().astype(int)
            xyxys = boxes.xyxy.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)

            for box, track_id, cls_id in zip(xyxys, track_ids, clss):
                x1, y1, x2, y2 = map(int, box)

                if cls_id == 32:  # Sports Ball
                    cv2.circle(frame, ((x1 + x2) // 2, (y1 + y2) // 2), 6, (0, 255, 255), -1)
                    cv2.putText(frame, "Ball", (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                else:  # Player
                    color = classifier.extract_jersey_color(frame, box)
                    team_id = classifier.predict_team(color)
                    box_color = (0, 0, 255) if team_id == 0 else (255, 120, 0)  # Red vs Blue

                    cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
                    label = f"T{team_id} #{track_id}"
                    cv2.putText(frame, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)

        out.write(frame)
        idx += 1
        if idx % 50 == 0:
            print(f"Processed frame {idx}...")

    cap.release()
    out.release()
    print("[*] Completed! Annotated video saved to output/vid1_teams.mp4")

if __name__ == "__main__":
    process_video_teams()