import os
import cv2
import numpy as np
from collections import defaultdict, deque
from ultralytics import YOLO
import torch

from team_classifier import TeamClassifier
from radar_tactics import compute_homography, project_point, draw_2d_pitch, PITCH_W, PITCH_H
from batch_pipeline import is_on_pitch

# Standard pitch dimensions in meters (FIFA regulations)
REAL_PITCH_LENGTH_M = 105.0
REAL_PITCH_WIDTH_M = 68.0

# Conversion scale from 2D radar pixels to real-world meters
METER_PER_PIXEL_X = REAL_PITCH_LENGTH_M / PITCH_W
METER_PER_PIXEL_Y = REAL_PITCH_WIDTH_M / PITCH_H

class PlayerMetricsTracker:
    def __init__(self, fps=25, smoothing_window=5):
        self.fps = fps
        self.dt = 1.0 / fps
        self.smoothing_window = smoothing_window

        # History structures keyed by player track ID
        self.positions = defaultdict(lambda: deque(maxlen=smoothing_window))
        self.total_distance = defaultdict(float)  # in meters
        self.current_speed = defaultdict(float)   # in km/h

    def update(self, track_id, radar_x, radar_y):
        # Convert radar pixels to real pitch meters
        real_x = radar_x * METER_PER_PIXEL_X
        real_y = radar_y * METER_PER_PIXEL_Y

        hist = self.positions[track_id]
        if len(hist) > 0:
            prev_x, prev_y = hist[-1]
            dist_m = np.sqrt((real_x - prev_x)**2 + (real_y - prev_y)**2)

            # Sanity check: filter out teleports/re-identification glitches (> 12 m/s / ~43 km/h)
            if dist_m < 12.0 * self.dt:
                self.total_distance[track_id] += dist_m

                # Calculate instantaneous speed (m/s -> km/h)
                speed_kmh = (dist_m / self.dt) * 3.6
                # Exponential moving average smoothing
                self.current_speed[track_id] = 0.7 * self.current_speed[track_id] + 0.3 * speed_kmh
            else:
                self.current_speed[track_id] = 0.0

        hist.append((real_x, real_y))

    def get_stats(self, track_id):
        return {
            "speed_kmh": self.current_speed[track_id],
            "distance_m": self.total_distance[track_id]
        }


def process_with_metrics(video_path="data/vid1.mp4"):
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"[*] Processing with physical metrics on device: {device}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[!] Unable to open {video_path}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    H = compute_homography(width, height)
    model = YOLO("models/yolo11m.pt")
    classifier = TeamClassifier()
    metrics = PlayerMetricsTracker(fps=fps)

    # 1. Calibrate kits
    print("[*] Calibrating kits...")
    samples = []
    for _ in range(30):
        ret, frame = cap.read()
        if not ret:
            break
        res = model.track(frame, classes=[0], conf=0.35, persist=True, device=device, verbose=False)
        boxes = res[0].boxes
        if boxes.id is not None:
            for b in boxes.xyxy.cpu().numpy():
                if is_on_pitch(frame, b):
                    c = classifier.extract_jersey_color(frame, b)
                    if np.any(c > 0):
                        samples.append(c)
    classifier.fit_teams(samples)

    # 2. Main Tracking & Metrics Loop
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    out_path = "output/vid1_metrics_tactics.mp4"
    out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    frame_idx = 0
    print("[*] Rendering video with speed & distance HUD...")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        radar = draw_2d_pitch()
        res = model.track(frame, classes=[0, 32], conf=0.3, persist=True, device=device, verbose=False)
        boxes = res[0].boxes

        if boxes.id is not None:
            xyxys = boxes.xyxy.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            track_ids = boxes.id.cpu().numpy().astype(int)

            for box, cls_id, tid in zip(xyxys, clss, track_ids):
                x1, y1, x2, y2 = map(int, box)
                foot_x, foot_y = (x1 + x2) // 2, y2

                # Ball handling
                if cls_id == 32:
                    rx, ry = project_point(H, foot_x, foot_y)
                    cv2.circle(frame, (foot_x, foot_y), 5, (0, 255, 255), -1)
                    cv2.circle(radar, (rx, ry), 4, (0, 255, 255), -1)
                    continue

                # Filter out crowd/spectators
                if not is_on_pitch(frame, box):
                    continue

                # Player classification
                c = classifier.extract_jersey_color(frame, box)
                team_id = classifier.predict_team(c)
                color = (0, 0, 255) if team_id == 0 else (255, 120, 0)

                # Project point onto 2D pitch
                rx, ry = project_point(H, foot_x, foot_y)

                # Update physical telemetry
                metrics.update(tid, rx, ry)
                stats = metrics.get_stats(tid)

                # Visual bounding box & dynamic HUD tags
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                tag = f"T{team_id} #{tid} | {stats['speed_kmh']:.1f} km/h"
                cv2.putText(frame, tag, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)

                # Radar dot
                cv2.circle(radar, (rx, ry), 5, color, -1)
                cv2.circle(radar, (rx, ry), 6, (255, 255, 255), 1)

        # Embed top-right tactical radar
        frame[20:20 + PITCH_H, width - PITCH_W - 20:width - 20] = radar
        cv2.rectangle(frame, (width - PITCH_W - 20, 20), (width - 20, 20 + PITCH_H), (200, 200, 200), 2)

        out.write(frame)
        frame_idx += 1
        if frame_idx % 100 == 0 or frame_idx == total_frames:
            print(f"  Frame {frame_idx}/{total_frames} processed...")

    cap.release()
    out.release()
    print(f"\n[+] Output video saved: {out_path}")

    # 3. Post-match Physical Report
    print("\n" + "=" * 50)
    print("      POST-MATCH PHYSICAL PERFORMANCE LEADERBOARD")
    print("=" * 50)
    print(f"{'Player ID':<12} | {'Total Dist (m)':<15} | {'Avg Speed (km/h)':<18}")
    print("-" * 50)

    # Sort players by total distance covered
    ranked_players = sorted(metrics.total_distance.items(), key=lambda item: item[1], reverse=True)
    for tid, dist in ranked_players[:10]:
        avg_spd = (dist / ((frame_idx / fps))) * 3.6 if frame_idx > 0 else 0.0
        print(f"Player #{tid:<5} | {dist:<15.2f} | {avg_spd:<18.2f}")
    print("=" * 50)


if __name__ == "__main__":
    process_with_metrics("data/vid1.mp4")