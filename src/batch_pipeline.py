import os
import glob
import json
import time
import cv2
import torch
import numpy as np
from ultralytics import YOLO
from google import genai
from google.genai import types
from team_classifier import TeamClassifier
from radar_tactics import compute_homography, project_point, draw_2d_pitch, PITCH_W, PITCH_H

def is_on_pitch(frame, bbox, min_grass_ratio=0.22):
    """
    Filters out spectators/fans in the stands by checking if the
    player's feet are touching the green grass of the pitch.
    """
    x1, y1, x2, y2 = map(int, bbox)
    h_frame, w_frame = frame.shape[:2]

    # Sample a contact patch around the bottom of the bounding box
    foot_y1 = max(0, min(h_frame - 1, y2 - 12))
    foot_y2 = max(0, min(h_frame - 1, y2 + 10))
    foot_x1 = max(0, min(w_frame - 1, x1))
    foot_x2 = max(0, min(w_frame - 1, x2))

    foot_patch = frame[foot_y1:foot_y2, foot_x1:foot_x2]
    if foot_patch.size == 0 or foot_patch.shape[0] < 2 or foot_patch.shape[1] < 2:
        return False

    # Check HSV green channel for grass
    hsv = cv2.cvtColor(foot_patch, cv2.COLOR_BGR2HSV)
    lower_green = np.array([30, 35, 35])
    upper_green = np.array([85, 255, 255])
    mask = cv2.inRange(hsv, lower_green, upper_green)

    grass_ratio = np.sum(mask > 0) / mask.size
    return grass_ratio >= min_grass_ratio


def run_gemini_analysis(client, keyframe, telemetry, video_name):
    """Generates a UEFA-style tactical assessment using the multi-model fallback."""
    os.makedirs("output", exist_ok=True)
    keyframe_path = f"output/{video_name}_keyframe.jpg"
    cv2.imwrite(keyframe_path, keyframe)

    prompt = f"""
You are an elite football tactical analyst (UEFA Pro License style).
Analyze this match frame and the accompanying 2D radar pitch telemetry for clip: {video_name}.

Pitch dimensions in telemetry:
- X-axis: 0 (Left Goal) to 320 (Right Goal), Halfway is 160.
- Y-axis: 0 (Top Sideline) to 200 (Bottom Sideline).

Telemetry Data:
{json.dumps(telemetry, indent=2)}

Please provide:
1. **Defensive Organization & Shape**: Apparent structure, compactness, and line height.
2. **Space & Overload Analysis**: Which pitch zones feature numerical dominance or open passing lanes.
3. **Key Tactical Recommendation**: Immediate instructions for both the in-possession and out-of-possession teams.
"""

    with open(keyframe_path, "rb") as f:
        img_bytes = f.read()

    candidate_models = ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.8-flash"]
    response = None

    for m in candidate_models:
        try:
            print(f"  [*] Querying Gemini endpoint: {m}...")
            response = client.models.generate_content(
                model=m,
                contents=[
                    types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
                    prompt
                ]
            )
            if response and response.text:
                print(f"  [+] Gemini analysis generated via {m}!")
                break
        except Exception as err:
            print(f"  [!] {m} busy or unavailable. Trying next...")
            time.sleep(1)

    if response and response.text:
        report_path = f"output/{video_name}_tactical_report.txt"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(response.text)
        print(f"  [+] Saved report: {report_path}")


def process_single_video(video_path, model, client, device):
    base_name = os.path.splitext(os.path.basename(video_path))[0]
    print(f"\n{'=' * 65}")
    print(f"[*] Processing Video: {base_name} ({video_path})")
    print(f"{'=' * 65}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[!] Could not open {video_path}. Skipping...")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    H = compute_homography(width, height)
    classifier = TeamClassifier()

    output_video_path = f"output/{base_name}_radar_filtered.mp4"
    out = cv2.VideoWriter(
        output_video_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    # 1. Warm-up pass: calibrate kit colors while rejecting crowd
    print("  [*] Calibrating team kits (ignoring crowd)...")
    samples = []
    for _ in range(30):
        ret, frame = cap.read()
        if not ret:
            break
        res = model.track(frame, classes=[0], conf=0.35, persist=True, device=device, verbose=False)
        boxes = res[0].boxes
        if boxes.id is not None:
            for b in boxes.xyxy.cpu().numpy():
                if is_on_pitch(frame, b):  # Only players on pitch
                    c = classifier.extract_jersey_color(frame, b)
                    if np.any(c > 0):
                        samples.append(c)

    classifier.fit_teams(samples)
    print(f"  [*] Kits calibrated: Team 0 BGR={classifier.team_colors.get(0)}, Team 1 BGR={classifier.team_colors.get(1)}")

    # 2. Main Processing Loop
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    frame_idx = 0
    keyframe_sample = None
    keyframe_telemetry = None
    target_keyframe_idx = min(150, max(1, total_frames // 2))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        radar = draw_2d_pitch()
        res = model.track(frame, classes=[0, 32], conf=0.3, persist=True, device=device, verbose=False)
        boxes = res[0].boxes

        t0_coords = []
        t1_coords = []
        ball_coord = None

        if boxes.id is not None:
            xyxys = boxes.xyxy.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            track_ids = boxes.id.cpu().numpy().astype(int)

            for box, cls_id, tid in zip(xyxys, clss, track_ids):
                x1, y1, x2, y2 = map(int, box)
                foot_x = (x1 + x2) // 2
                foot_y = y2

                # Class 32 is Sports Ball
                if cls_id == 32:
                    rx, ry = project_point(H, foot_x, foot_y)
                    cv2.circle(frame, (foot_x, foot_y), 5, (0, 255, 255), -1)
                    cv2.circle(radar, (rx, ry), 4, (0, 255, 255), -1)
                    ball_coord = {"x_radar": rx, "y_radar": ry}
                    continue

                # Filter out fans / crowd in the stands
                if not is_on_pitch(frame, box):
                    continue

                # Legitimate player on grass
                c = classifier.extract_jersey_color(frame, box)
                team_id = classifier.predict_team(c)
                color = (0, 0, 255) if team_id == 0 else (255, 120, 0)

                rx, ry = project_point(H, foot_x, foot_y)
                if team_id == 0:
                    t0_coords.append({"x_radar": rx, "y_radar": ry})
                else:
                    t1_coords.append({"x_radar": rx, "y_radar": ry})

                # Draw player annotations
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"T{team_id} #{tid}", (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)

                # Draw radar projection
                cv2.circle(radar, (rx, ry), 5, color, -1)
                cv2.circle(radar, (rx, ry), 6, (255, 255, 255), 1)

        # Cache keyframe for Gemini analysis
        if frame_idx == target_keyframe_idx:
            keyframe_sample = frame.copy()
            keyframe_telemetry = {
                "analyzed_frame": target_keyframe_idx,
                "team_0_count": len(t0_coords),
                "team_1_count": len(t1_coords),
                "ball_position": ball_coord or "Not detected",
                "team_0_avg_x": float(np.mean([p["x_radar"] for p in t0_coords])) if t0_coords else 0,
                "team_1_avg_x": float(np.mean([p["x_radar"] for p in t1_coords])) if t1_coords else 0,
            }

        # Embed tactical minimap overlay
        frame[20:20 + PITCH_H, width - PITCH_W - 20:width - 20] = radar
        cv2.rectangle(frame, (width - PITCH_W - 20, 20), (width - 20, 20 + PITCH_H), (200, 200, 200), 2)

        out.write(frame)
        frame_idx += 1
        if frame_idx % 100 == 0 or frame_idx == total_frames:
            print(f"  Frame {frame_idx}/{total_frames} rendered...")

    cap.release()
    out.release()
    print(f"  [+] Video successfully exported to: {output_video_path}")

    # 3. Trigger Gemini Tactical Assessment if API key is present
    if client and keyframe_sample is not None and keyframe_telemetry is not None:
        run_gemini_analysis(client, keyframe_sample, keyframe_telemetry, base_name)


def main():
    api_key = os.environ.get("GEMINI_API_KEY")
    client = genai.Client(api_key=api_key) if api_key else None
    if not client:
        print("[!] Note: GEMINI_API_KEY not found. Video radar rendering will proceed without tactical reports.")

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"[*] Batch Pipeline initialized. Target device: {device}")

    model = YOLO("models/yolo11m.pt")

    # Find all mp4 videos inside data/
    video_files = sorted(glob.glob("data/*.mp4"))
    if not video_files:
        print("[!] No .mp4 files found in data/ directory.")
        return

    print(f"[*] Detected {len(video_files)} video(s): {[os.path.basename(v) for v in video_files]}")

    for vid in video_files:
        process_single_video(vid, model, client, device)

    print("\n" + "=" * 65)
    print("[*] ALL VIDEOS PROCESSED SUCCESSFULLY!")
    print("[*] Outputs saved inside the output/ directory.")
    print("=" * 65)


if __name__ == "__main__":
    main()