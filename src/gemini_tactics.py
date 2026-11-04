import os
import cv2
import json
import time
import torch
import numpy as np
from ultralytics import YOLO
from google import genai
from google.genai import types
from team_classifier import TeamClassifier
from radar_tactics import compute_homography, project_point

def analyze_tactics():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("[!] Error: GEMINI_API_KEY environment variable is not set.")
        print("Run: set GEMINI_API_KEY=your_key in cmd or $env:GEMINI_API_KEY='your_key' in PowerShell.")
        return

    # Select execution device safely (GPU if working, CPU if CUDA DLL issues arise)
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"[*] Inference running on device: {device}")

    # Initialize Gemini client
    client = genai.Client(api_key=api_key)

    # Load model and match footage
    model = YOLO("models/yolo11m.pt")
    cap = cv2.VideoCapture("data/vid1.mp4")
    classifier = TeamClassifier()

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    H = compute_homography(width, height)

    # 1. Calibrate kit colors on opening 25 frames
    print("[*] Calibrating teams...")
    samples = []
    for _ in range(25):
        ret, frame = cap.read()
        if not ret:
            break
        res = model.track(frame, classes=[0], conf=0.35, persist=True, device=device, verbose=False)
        if res[0].boxes.id is not None:
            for b in res[0].boxes.xyxy.cpu().numpy():
                c = classifier.extract_jersey_color(frame, b)
                if np.any(c > 0):
                    samples.append(c)
    classifier.fit_teams(samples)

    # 2. Extract key tactical moment (frame 150)
    target_frame_idx = 150
    cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame_idx)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        print("[!] Failed to read keyframe.")
        return

    # Run detection on keyframe
    res = model(frame, classes=[0, 32], conf=0.3, device=device, verbose=False)[0]
    boxes = res.boxes

    team0_coords = []
    team1_coords = []
    ball_coord = None

    if boxes is not None:
        for box, cls_id in zip(boxes.xyxy.cpu().numpy(), boxes.cls.cpu().numpy().astype(int)):
            x1, y1, x2, y2 = map(int, box)
            foot_x, foot_y = (x1 + x2) // 2, y2
            rx, ry = project_point(H, foot_x, foot_y)

            if cls_id == 32:
                ball_coord = {"x_radar": rx, "y_radar": ry}
            else:
                c = classifier.extract_jersey_color(frame, box)
                tid = classifier.predict_team(c)
                coord = {"x_radar": rx, "y_radar": ry}
                if tid == 0:
                    team0_coords.append(coord)
                else:
                    team1_coords.append(coord)

    # 3. Compile tactical telemetry summary
    telemetry = {
        "analyzed_frame": target_frame_idx,
        "team_0_count": len(team0_coords),
        "team_1_count": len(team1_coords),
        "ball_position": ball_coord or "Not detected",
        "team_0_avg_x": float(np.mean([p["x_radar"] for p in team0_coords])) if team0_coords else 0,
        "team_1_avg_x": float(np.mean([p["x_radar"] for p in team1_coords])) if team1_coords else 0,
    }

    print("[*] Tactical Telemetry Extracted:")
    print(json.dumps(telemetry, indent=2))

    # Temporarily save keyframe image
    os.makedirs("output", exist_ok=True)
    keyframe_path = "output/tactical_keyframe.jpg"
    cv2.imwrite(keyframe_path, frame)

    prompt = f"""
You are an elite football tactical analyst (UEFA Pro License style).
Analyze this match frame and the accompanying 2D radar pitch telemetry.

Pitch dimensions in telemetry:
- X-axis: 0 (Left Goal) to 320 (Right Goal), Halfway line is 160.
- Y-axis: 0 (Top Sideline) to 200 (Bottom Sideline).

Telemetry Data:
{json.dumps(telemetry, indent=2)}

Please provide:
1. **Defensive Organization & Shape**: Identify the apparent defensive structure and block height (low, mid, or high block).
2. **Space & Overload Analysis**: Which zones of the pitch have numerical superiorities?
3. **Key Tactical Recommendation**: What decision should the ball carrier or the pressing team make right now?
"""

    print("\n[*] Sending multimodal request to Gemini...")

    with open(keyframe_path, "rb") as f:
        img_bytes = f.read()

    # Fallback cascade to bypass temporary 503 capacity spikes
    candidate_models = ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.8-flash"]
    response = None

    for candidate in candidate_models:
        try:
            print(f"[*] Connecting with model: {candidate}...")
            response = client.models.generate_content(
                model=candidate,
                contents=[
                    types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
                    prompt
                ]
            )
            if response and response.text:
                print(f"[+] Success with {candidate}!")
                break
        except Exception as err:
            print(f"[!] {candidate} unavailable ({err}). Falling back...")
            time.sleep(1)

    if not response or not response.text:
        print("[!] All endpoints busy. Please wait 15 seconds and re-run.")
        return

    print("\n" + "=" * 60)
    print(" GEMINI TACTICAL INTELLIGENCE REPORT")
    print("=" * 60)
    print(response.text)
    print("=" * 60)

    # Save tactical report to disk
    report_path = "output/tactical_report.txt"
    with open(report_path, "w", encoding="utf-8") as rep:
        rep.write(response.text)
    print(f"[*] Full report saved to {report_path}")

if __name__ == "__main__":
    analyze_tactics()