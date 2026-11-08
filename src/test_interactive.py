import cv2
import torch
import numpy as np
from ultralytics import YOLO
from team_classifier import TeamClassifier
from radar_tactics import compute_homography, project_point, draw_2d_pitch, PITCH_W, PITCH_H
from batch_pipeline import is_on_pitch

ROSTER = {
    "Team_0": {
        1: "Forward A",
        3: "Midfielder A",
        4: "Defender A",
        15: "Defender B"
    },
    "Team_1": {
        12: "Striker 1",
        13: "Winger 1",
        7: "Midfielder B"
    }
}

def get_player_label(team_id, track_id):
    team_key = f"Team_{team_id}"
    if team_key in ROSTER and track_id in ROSTER[team_key]:
        return f"{ROSTER[team_key][track_id]} (T{team_id} #{track_id})"
    return f"T{team_id} #{track_id}"


def test_video(video_path="data/vid1.mp4"):
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"[*] Running interactive debugger on: {device}")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[!] Could not open {video_path}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    H = compute_homography(width, height)

    model = YOLO("models/yolo11m.pt")
    classifier = TeamClassifier()

    print("[*] Calibrating kits...")
    samples = []
    for _ in range(30):
        ret, frame = cap.read()
        if not ret:
            break
        res = model.track(frame, classes=[0], conf=0.35, persist=True, device=device, verbose=False)
        if res[0].boxes.id is not None:
            for b in res[0].boxes.xyxy.cpu().numpy():
                if is_on_pitch(frame, b):
                    c = classifier.extract_jersey_color(frame, b)
                    if np.any(c > 0):
                        samples.append(c)
    classifier.fit_teams(samples)

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    current_frame = 0

    print("\n--- CONTROLS ---")
    print("Press [SPACE]: Pause / Resume")
    print("Press [D]: Step 1 frame forward (when paused)")
    print("Press [A]: Step 1 frame backward (when paused)")
    print("Press [Q]: Quit")
    print("----------------\n")

    paused = False

    # Create resizable window sized to fit standard screens
    window_name = "Football Detection & Telemetry Test Bench"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)

    while cap.isOpened():
        if not paused:
            ret, frame = cap.read()
            if not ret:
                break
            current_frame += 1
        else:
            cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame)
            ret, frame = cap.read()
            if not ret:
                break

        radar = draw_2d_pitch()
        display = frame.copy()

        # 1. Player Tracking
        player_res = model.track(display, classes=[0], conf=0.35, persist=True, device=device, verbose=False)
        boxes = player_res[0].boxes

        if boxes.id is not None:
            xyxys = boxes.xyxy.cpu().numpy()
            track_ids = boxes.id.cpu().numpy().astype(int)

            for box, tid in zip(xyxys, track_ids):
                if not is_on_pitch(display, box):
                    continue

                x1, y1, x2, y2 = map(int, box)
                foot_x, foot_y = (x1 + x2) // 2, y2
                rx, ry = project_point(H, foot_x, foot_y)

                c = classifier.extract_jersey_color(display, box)
                team_id = classifier.predict_team(c)
                color = (0, 0, 255) if team_id == 0 else (255, 120, 0)

                label = get_player_label(team_id, tid)

                cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                cv2.putText(display, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)

                cv2.circle(radar, (rx, ry), 5, color, -1)
                cv2.circle(radar, (rx, ry), 6, (255, 255, 255), 1)

        # 2. Targeted Ball Detection
        ball_res = model(display, classes=[32], conf=0.12, device=device, verbose=False)[0]
        ball_boxes = ball_res.boxes
        ball_found = False

        if ball_boxes is not None and len(ball_boxes) > 0:
            best_ball = ball_boxes.xyxy.cpu().numpy()[0]
            bx1, by1, bx2, by2 = map(int, best_ball)
            bx, by = (bx1 + bx2) // 2, (by1 + by2) // 2

            if is_on_pitch(display, best_ball, min_grass_ratio=0.15):
                brx, bry = project_point(H, bx, by)
                ball_found = True

                cv2.circle(display, (bx, by), 6, (0, 255, 255), -1)
                cv2.circle(display, (bx, by), 10, (0, 255, 255), 2)
                cv2.putText(display, "BALL", (bx - 15, by - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 2)
                cv2.circle(radar, (brx, bry), 5, (0, 255, 255), -1)

        status_text = f"Frame: {current_frame}/{total_frames} | Ball: {'DETECTED' if ball_found else 'LOST'}"
        cv2.putText(display, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0) if ball_found else (0, 0, 255), 2)

        display[20:20 + PITCH_H, width - PITCH_W - 20:width - 20] = radar
        cv2.rectangle(display, (width - PITCH_W - 20, 20), (width - 20, 20 + PITCH_H), (200, 200, 200), 2)

        cv2.imshow(window_name, display)

        key = cv2.waitKey(1 if not paused else 0) & 0xFF
        if key == ord('q'):
            break
        elif key == ord(' '):
            paused = not paused
        elif key == ord('d') and paused:
            current_frame = min(total_frames - 1, current_frame + 1)
        elif key == ord('a') and paused:
            current_frame = max(0, current_frame - 1)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    test_video("data/vid1.mp4")