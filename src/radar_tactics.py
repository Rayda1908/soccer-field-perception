import cv2
import numpy as np
from ultralytics import YOLO
from team_classifier import TeamClassifier

# Standard normalized soccer pitch dimensions for tactical radar
PITCH_W = 320
PITCH_H = 200

def draw_2d_pitch():
    """Draws a standard green tactical radar pitch."""
    pitch = np.full((PITCH_H, PITCH_W, 3), (34, 120, 34), dtype=np.uint8)
    # Outer boundary
    cv2.rectangle(pitch, (10, 10), (PITCH_W - 10, PITCH_H - 10), (255, 255, 255), 1)
    # Halfway line & center circle
    cv2.line(pitch, (PITCH_W // 2, 10), (PITCH_W // 2, PITCH_H - 10), (255, 255, 255), 1)
    cv2.circle(pitch, (PITCH_W // 2, PITCH_H // 2), 25, (255, 255, 255), 1)
    # Penalty boxes
    cv2.rectangle(pitch, (10, PITCH_H // 2 - 35), (45, PITCH_H // 2 + 35), (255, 255, 255), 1)
    cv2.rectangle(pitch, (PITCH_W - 45, PITCH_H // 2 - 35), (PITCH_W - 10, PITCH_H // 2 + 35), (255, 255, 255), 1)
    return pitch

def compute_homography(frame_w, frame_h):
    """
    Standard broadcast camera perspective mapping to top-down radar.
    Source: Typical trapezoidal camera field of view.
    Destination: Flat rectangular radar surface.
    """
    src_pts = np.float32([
        [frame_w * 0.15, frame_h * 0.35],  # Top-left field limit
        [frame_w * 0.85, frame_h * 0.35],  # Top-right field limit
        [frame_w * 0.98, frame_h * 0.95],  # Bottom-right
        [frame_w * 0.02, frame_h * 0.95]   # Bottom-left
    ])
    
    dst_pts = np.float32([
        [15, 15],
        [PITCH_W - 15, 15],
        [PITCH_W - 15, PITCH_H - 15],
        [15, PITCH_H - 15]
    ])
    
    H, _ = cv2.findHomography(src_pts, dst_pts)
    return H

def project_point(H, x, y):
    pt = np.array([[[x, y]]], dtype=np.float32)
    proj = cv2.perspectiveTransform(pt, H)[0][0]
    px, py = int(proj[0]), int(proj[1])
    # Clamp inside pitch boundaries
    px = max(10, min(PITCH_W - 10, px))
    py = max(10, min(PITCH_H - 10, py))
    return px, py

def main():
    model = YOLO("models/yolo11m.pt")
    cap = cv2.VideoCapture("data/vid1.mp4")
    classifier = TeamClassifier()

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25

    H = compute_homography(width, height)

    out = cv2.VideoWriter(
        "output/vid1_tactical_radar.mp4",
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    # Fast kit color calibration
    print("[*] Calibrating teams...")
    samples = []
    for _ in range(25):
        ret, frame = cap.read()
        if not ret:
            break
        res = model.track(frame, classes=[0], conf=0.35, persist=True, device=0, verbose=False)
        if res[0].boxes.id is not None:
            for b in res[0].boxes.xyxy.cpu().numpy():
                c = classifier.extract_jersey_color(frame, b)
                if np.any(c > 0):
                    samples.append(c)
    classifier.fit_teams(samples)

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    print("[*] Generating tactical radar overlay...")
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        radar = draw_2d_pitch()
        res = model.track(frame, classes=[0, 32], conf=0.3, persist=True, device=0, verbose=False)
        boxes = res[0].boxes

        if boxes.id is not None:
            xyxys = boxes.xyxy.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            track_ids = boxes.id.cpu().numpy().astype(int)

            for box, cls_id, tid in zip(xyxys, clss, track_ids):
                x1, y1, x2, y2 = map(int, box)
                # Bottom-center of the bounding box represents player contact point on grass
                foot_x = (x1 + x2) // 2
                foot_y = y2

                rx, ry = project_point(H, foot_x, foot_y)

                if cls_id == 32:  # Ball
                    cv2.circle(frame, (foot_x, foot_y), 5, (0, 255, 255), -1)
                    cv2.circle(radar, (rx, ry), 4, (0, 255, 255), -1)
                else:  # Player
                    c = classifier.extract_jersey_color(frame, box)
                    team_id = classifier.predict_team(c)
                    color = (0, 0, 255) if team_id == 0 else (255, 120, 0)

                    # Draw on main frame
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f"T{team_id}", (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)

                    # Plot dot on 2D tactical minimap
                    cv2.circle(radar, (rx, ry), 5, color, -1)
                    cv2.circle(radar, (rx, ry), 6, (255, 255, 255), 1)

        # Place radar in top-right corner of the video
        frame[20:20 + PITCH_H, width - PITCH_W - 20:width - 20] = radar
        cv2.rectangle(frame, (width - PITCH_W - 20, 20), (width - 20, 20 + PITCH_H), (200, 200, 200), 2)

        out.write(frame)
        frame_idx += 1
        if frame_idx % 100 == 0:
            print(f"Processed {frame_idx} frames...")

    cap.release()
    out.release()
    print("[*] Finished! Tactical radar video saved to output/vid1_tactical_radar.mp4")

if __name__ == "__main__":
    main()