"""NeuroEye AI research dashboard. Not a medical device."""
import json
from pathlib import Path
import cv2
import numpy as np
import streamlit as st
from vision import segment_eye
from simulator import EyeSim

st.set_page_config(page_title="NeuroEye AI", layout="wide")
st.title("NeuroEye AI")
st.caption("Software-only research prototype • not a medical device")
vision_tab, sim_tab, eval_tab = st.tabs(["Eye crop", "Digital twin", "Evaluation"])
with vision_tab:
    st.subheader("Classical segmentation")
    st.write("Upload a close eye crop. Masks are heuristic, not validated clinical measurements.")
    upload = st.file_uploader("Eye crop (PNG or JPEG)", type=["png", "jpg", "jpeg"])
    if upload is not None:
        img = cv2.imdecode(np.frombuffer(upload.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            st.error("Could not decode image")
        else:
            result = segment_eye(img)
            st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Input eye crop")
            if result is None:
                st.warning("No pupil candidate found")
            else:
                a, b = st.columns(2)
                a.image(result["pupil"], caption="Pupil candidate")
                b.image(result["iris"], caption="Iris candidate (may be empty)")
                st.write("Uncalibrated displacement:", result["gaze"].tolist())
with sim_tab:
    st.subheader("Two-axis MuJoCo twin")
    st.write("Move the target sliders to simulate bounded PID control from rest.")
    yaw = st.slider("Yaw target (rad)", -0.6, 0.6, 0.0, 0.05)
    pitch = st.slider("Pitch target (rad)", -0.6, 0.6, 0.0, 0.05)
    try:
        sim = EyeSim()
        pos = sim.step([yaw, pitch], 300)
        frame = sim.render()
        sim.close()
        st.image(frame, caption="MuJoCo eye simulation")
        st.write("Joint position (rad):", pos.tolist())
    except Exception as exc:
        st.error(f"Simulation unavailable: {exc}")