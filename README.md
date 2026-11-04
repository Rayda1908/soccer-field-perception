# Autonomous Soccer Field Perception & Multimodal Tactical Reasoning

An end-to-end computer vision and AI analytics pipeline designed to extract tactical telemetry from broadcast match footage and generate automated UEFA Pro License-style scouting reports.

## Pipeline Architecture
1. **Detection & Multi-Object Tracking**: Ultralytics YOLO11 + ByteTrack for player and ball trajectory persistence.
2. **Grass Contact Filtering**: HSV color-space thresholding around player contact patches to eliminate crowd and spectator noise.
3. **Unsupervised Kit Clustering**: K-Means clustering on torso regions to distinguish squads without manual labeling.
4. **Homography & Minimap Projection**: Perspective transformation mapping camera-space coordinates to a calibrated 2D top-down pitch.
5. **Multimodal Tactical Intelligence**: Automated UEFA scouting assessments powered by Google GenAI (`gemini-3.5-flash-lite`), synthesizing match keyframes with spatial telemetry.

## Workspace Structure

├── data/               # Raw match clips (vid1.mp4 - vid4.mp4)
├── models/             # YOLO11 weights
├── output/             # Processed radar clips, tactical reports, and keyframes
├── src/
│   ├── track_baseline.py
│   ├── team_classifier.py
│   ├── radar_tactics.py
│   ├── gemini_tactics.py
│   └── batch_pipeline.py
├── requirements.txt
└── README.md


## Quickstart
```bash
# Clone repository
git clone [https://github.com/Rayda1908/soccer-field-perception.git](https://github.com/Rayda1908/soccer-field-perception.git)
cd soccer-field-perception

# Install dependencies
pip install -r requirements.txt

# Export your Gemini API Key
set GEMINI_API_KEY="your_api_key_here"

# Execute batch processing
python src/batch_pipeline.py