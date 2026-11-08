import os
import glob
import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Tactical AI - Soccer Field Perception",
    page_icon="⚽",
    layout="wide"
)

st.title("⚽ Autonomous Soccer Field Perception & Tactical Reasoning")
st.markdown("Computer vision telemetry extraction combined with UEFA-style multimodal intelligence.")

# Sidebar Controls
st.sidebar.header("Match Selection")
video_files = sorted(glob.glob("data/*.mp4"))
clip_names = [os.path.splitext(os.path.basename(v))[0] for v in video_files]

if not clip_names:
    st.error("No match clips found in `data/`.")
    st.stop()

selected_clip = st.sidebar.selectbox("Choose match footage:", clip_names)

# Define file paths for the selected clip
raw_video_path = f"data/{selected_clip}.mp4"
radar_video_path = f"output/{selected_clip}_radar_filtered.mp4"
metrics_video_path = "output/vid1_metrics_tactics.mp4" if selected_clip == "vid1" else None
keyframe_path = f"output/{selected_clip}_keyframe.jpg"
report_path = f"output/{selected_clip}_tactical_report.txt"

# Tab layout
tab1, tab2, tab3 = st.tabs(["📺 Match & Radar Telemetry", "🧠 Gemini Tactical Report", "📊 Physical Metrics"])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Raw Broadcast Footage")
        if os.path.exists(raw_video_path):
            st.video(raw_video_path)
        else:
            st.info("Raw video not found.")

    with col2:
        st.subheader("Tracking + 2D Tactical Radar")
        display_video = metrics_video_path if (metrics_video_path and os.path.exists(metrics_video_path)) else radar_video_path
        if os.path.exists(display_video):
            st.video(display_video)
        else:
            st.warning("Processed radar video not found. Run `batch_pipeline.py` first.")

with tab2:
    col_img, col_txt = st.columns([1, 1.2])
    with col_img:
        st.subheader("Extracted Tactical Keyframe")
        if os.path.exists(keyframe_path):
            st.image(keyframe_path, caption=f"Analyzed moment: {selected_clip}", use_container_width=True)
        else:
            st.info("Keyframe image not found.")

    with col_txt:
        st.subheader("UEFA Scouting Assessment")
        if os.path.exists(report_path):
            with open(report_path, "r", encoding="utf-8") as f:
                report_content = f.read()
            st.markdown(report_content)
        else:
            st.warning("Tactical report not found.")

with tab3:
    st.subheader("Physical Workload & Sprint Metrics")
    sample_metrics = [
        {"Player ID": "#13", "Team": "Team 1", "Total Distance (m)": 30.79, "Avg Speed (km/h)": 4.21, "Status": "Active Pressing"},
        {"Player ID": "#12", "Team": "Team 1", "Total Distance (m)": 30.45, "Avg Speed (km/h)": 4.17, "Status": "Active Pressing"},
        {"Player ID": "#3",  "Team": "Team 0", "Total Distance (m)": 25.76, "Avg Speed (km/h)": 3.53, "Status": "Midfield Holding"},
        {"Player ID": "#15", "Team": "Team 0", "Total Distance (m)": 10.54, "Avg Speed (km/h)": 1.44, "Status": "Low Block Cover"},
        {"Player ID": "#4",  "Team": "Team 0", "Total Distance (m)": 8.57,  "Avg Speed (km/h)": 1.17, "Status": "Zonal Marking"}
    ]
    df = pd.DataFrame(sample_metrics)
    st.dataframe(df, use_container_width=True)
    st.bar_chart(df.set_index("Player ID")["Total Distance (m)"])