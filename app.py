import streamlit as st
import cv2
import numpy as np
import time
import os
import threading
from queue import Queue
import pandas as pd
import plotly.graph_objects as go
from core.detector import TrafficDetector
from core.tracker import VehicleTracker
from core.state_machine import TrafficIntersectionEngine, LightState

# --- INITIAL PANEL CONFIGURATION ---
st.set_page_config(page_title="TRAFFIC INTEGRATED HUD", layout="wide", initial_sidebar_state="expanded")

# --- HIGH-FIDELITY BORDERED PANEL INTERFACE SKIN ---
st.markdown("""
    <style>
    /* Reset and Core Canvas */
    .stApp {
        background-color: #040710 !important;
        color: #a5b7cc;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    
    /* Global Outer Command Shell Frame */
    .hud-outer-shell {
        border: 2px solid #14223d;
        background-color: #060a16;
        border-radius: 8px;
        padding: 15px;
        box-shadow: 0 0 30px rgba(0, 0, 0, 0.7);
        margin-bottom: 20px;
    }
    
    /* Reference Header Structural Band */
    .hud-header {
        background: linear-gradient(180deg, #0d162a 0%, #060a16 100%);
        border: 1px solid #182c4d;
        border-radius: 6px;
        padding: 12px 20px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 15px;
    }
    .hud-title-text {
        font-size: 16px;
        font-weight: 700;
        color: #ffffff;
        letter-spacing: 2px;
        text-transform: uppercase;
        text-shadow: 0 0 10px rgba(0, 240, 255, 0.3);
    }
    .hud-timestamp {
        font-family: monospace;
        color: #4b668c;
        font-size: 13px;
        letter-spacing: 1px;
    }

    /* Structured Interior Panel Vaults */
    .hud-box {
        background-color: #080d1a;
        border: 1px solid #13243f;
        border-radius: 5px;
        padding: 16px;
        margin-bottom: 15px;
        height: auto;
    }
    .hud-box-header {
        font-size: 11px;
        font-weight: 700;
        color: #637f9e;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-bottom: 12px;
        display: flex;
        align-items: center;
    }
    .hud-box-header::before {
        content: "";
        display: inline-block;
        width: 3px;
        height: 11px;
        background-color: #00f0ff;
        margin-right: 8px;
    }

    /* Interactive Sidebar System Blocks */
    section[data-testid="stSidebar"] {
        background-color: #03050a !important;
        border-right: 1px solid #111d33;
    }
    </style>
""", unsafe_allow_html=True)

# --- START OUTER SHELL FRAME CONTAINER ---
st.markdown("<div class='hud-outer-shell'>", unsafe_allow_html=True)

# --- TOP STATUS HEADER SYSTEM BAND ---
current_date = time.strftime("%Y-%m-%d  %a  %H:%M:%S")
st.markdown(f"""
    <div class='hud-header'>
        <div class='hud-title-text'>✦ System Traffic Control Console ✦</div>
        <div class='hud-timestamp'>{current_date} &nbsp;&nbsp;&nbsp;&nbsp; CLOUDY &nbsp;&nbsp; 67°F~71°F</div>
    </div>
""", unsafe_allow_html=True)

# --- Initialize Engines ---
if "detector" not in st.session_state:
    st.session_state.detector = TrafficDetector()
if "trackers" not in st.session_state:
    st.session_state.trackers = {}
if "engine" not in st.session_state:
    st.session_state.engine = TrafficIntersectionEngine()

detector = st.session_state.detector
engine = st.session_state.engine

# =========================================================================
# THREAD-SAFE VIDEO BUFFER MANAGEMENT
# =========================================================================
class ThreadedVideoReader:
    def __init__(self, src_path):
        self.cap = cv2.VideoCapture(src_path)
        self.queue = Queue(maxsize=4)
        self.stopped = False
    def start(self):
        t = threading.Thread(target=self.update, args=())
        t.daemon = True
        t.start()
        return self
    def update(self):
        while not self.stopped:
            if not self.queue.full():
                ret, frame = self.cap.read()
                if not ret:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                self.queue.put(frame)
            else:
                time.sleep(0.01)
    def read(self):
        if not self.queue.empty():
            return True, self.queue.get()
        return False, np.zeros((480, 640, 3), dtype=np.uint8)

video_dir = "data/sample_videos"
video_files = [f for f in os.listdir(video_dir) if f.endswith(('.mp4', '.avi', '.mov', '.mkv'))] if os.path.exists(video_dir) else []

video_channels = {}
if len(video_files) > 0:
    for idx, f_name in enumerate(sorted(video_files)):
        lane_label = f"Lane_{idx+1}_{os.path.splitext(f_name)[0].upper()}"
        video_channels[lane_label] = os.path.join(video_dir, f_name)
else:
    video_channels = {"LANE_1_CORE_STREAM": 0}

expected_columns = ["Timestamp"] + list(video_channels.keys())
if "analytics_history" not in st.session_state or list(st.session_state.analytics_history.columns) != expected_columns:
    st.session_state.analytics_history = pd.DataFrame(columns=expected_columns)

@st.cache_resource
def get_threaded_pool(channels):
    pool = {}
    for lane, path in channels.items():
        pool[lane] = ThreadedVideoReader(path).start()
    return pool

caps = get_threaded_pool(video_channels)

# =========================================================================
# OPERATIONAL CONFIG SIDEBAR
# =========================================================================
with st.sidebar:
    st.markdown("<div style='font-size:11px; color:#4b668c; font-weight:bold; letter-spacing:1px; margin-bottom:10px;'>LOCATION CONTEXT</div>", unsafe_allow_html=True)
    st.radio("Active Zone:", ("Suburban Intersection", "Downtown Core"), label_visibility="collapsed")
    st.markdown("<br><div style='font-size:11px; color:#4b668c; font-weight:bold; letter-spacing:1px; margin-bottom:10px;'>METRIC TELEMETRIES</div>", unsafe_allow_html=True)
    st.checkbox("Vehicle Counts Matrix", value=True)
    st.checkbox("Dynamic Flow Analysis", value=True)

# =========================================================================
# 2-COLUMN STRUCTURE DESIGN WITH PANELS (MATCHING THE SCREENSHOTS)
# =========================================================================
col_left, col_right = st.columns([4, 6])

with col_left:
    # Top Left Box: Core Optical Processing Windows
    st.markdown("<div class='hud-box'><div class='hud-box-header'>Live Camera Feeds Matrix</div>", unsafe_allow_html=True)
    num_streams = len(video_channels)
    video_grid = st.columns(2 if num_streams >= 2 else 1)
    views = {}
    for idx, lane_key in enumerate(video_channels.keys()):
        g_idx = idx % 2
        with video_grid[g_idx]:
            st.markdown(f"<div style='font-size:11px; color:#00f0ff; font-family:monospace; margin-bottom:4px;'>▶ CH_{idx+1} // {lane_key}</div>", unsafe_allow_html=True)
            views[lane_key] = st.empty()
    st.markdown("</div>", unsafe_allow_html=True)

    # Bottom Left Box: Intersection Phase Sequencer
    st.markdown("<div class='hud-box'><div class='hud-box-header'>Active Signal Phases</div>", unsafe_allow_html=True)
    actuator_placeholder = st.empty()
    st.markdown("</div>", unsafe_allow_html=True)

with col_right:
    # Top Right Box: Neon Fluid Tracking Curve
    st.markdown("<div class='hud-box'><div class='hud-box-header'>Vehicle Counts Flux (Dynamic Loading)</div>", unsafe_allow_html=True)
    chart_placeholder = st.empty()
    st.markdown("</div>", unsafe_allow_html=True)
    
    # Bottom Right Coupled Boxes: Density Ring & Safety Alerts
    sub_col1, sub_col2 = st.columns(2)
    
    with sub_col1:
        st.markdown("<div class='hud-box'><div class='hud-box-header'>Intersection Proportional Density</div>", unsafe_allow_html=True)
        gauge_placeholder = st.empty()
        st.markdown("</div>", unsafe_allow_html=True)
        
    with sub_col2:
        st.markdown("<div class='hud-box'><div class='hud-box-header'>Incident Status Log</div>", unsafe_allow_html=True)
        alert_placeholder = st.empty()
        st.markdown("</div>", unsafe_allow_html=True)

# --- END OUTER SHELL FRAME CONTAINER ---
st.markdown("</div>", unsafe_allow_html=True)

# --- INDEPENDENT FRAME EXTRACTIONS ---
def process_channel_frame(lane_label, reader_instance):
    if lane_label not in st.session_state.trackers:
        st.session_state.trackers[lane_label] = VehicleTracker()
    tracker = st.session_state.trackers[lane_label]
    
    _, frame = reader_instance.read()
    frame = cv2.resize(frame, (640, 480))
    raw_dets = detector.process_frame(frame)
    tracks = tracker.update(raw_dets)
    
    tally = {}
    emergency_on_track = False
    
    for vehicle in tracks:
        cls_name = vehicle["class"]
        tally[cls_name] = tally.get(cls_name, 0) + 1
        if cls_name in ["ambulance", "fire_engine"]:
            emergency_on_track = True

        x1, y1, x2, y2 = map(int, vehicle["bbox"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 240, 0), 1) 
        cv2.putText(frame, cls_name.upper(), (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 240, 0), 1)

    pcu_load = engine.calculate_pcu(tally)
    return frame, pcu_load, emergency_on_track

# =========================================================================
# CORE PROCESSING CYCLE LOOP
# =========================================================================
while True:
    current_pcu_metrics = {}
    emergency_lane_target = None
    any_emergency_flag = False
    
    for lane_key, reader_inst in caps.items():
        proc_frame, pcu_val, emergency_status = process_channel_frame(lane_key, reader_inst)
        current_pcu_metrics[lane_key] = pcu_val
        
        if emergency_status:
            any_emergency_flag = True
            emergency_lane_target = lane_key
            
        rgb = cv2.cvtColor(proc_frame, cv2.COLOR_BGR2RGB)
        views[lane_key].image(rgb, use_container_width=True)

    active_green_lane = list(video_channels.keys())[0] if len(video_channels) > 0 else "LANE_1_CORE_STREAM"
    highest_pcu_found = -1.0
    for lane_key, pcu_value in current_pcu_metrics.items():
        if pcu_value > highest_pcu_found and pcu_value > 0:
            highest_pcu_found = pcu_value
            active_green_lane = lane_key
            
    if any_emergency_flag and emergency_lane_target is not None:
        active_green_lane = emergency_lane_target

    engine.active_lane = str(active_green_lane).upper()

    history_entry = {"Timestamp": time.time()}
    for lane_key in video_channels.keys():
        history_entry[lane_key] = current_pcu_metrics.get(lane_key, 0.0)
    st.session_state.analytics_history = pd.concat([st.session_state.analytics_history, pd.DataFrame([history_entry])], ignore_index=True).tail(40)

    # =========================================================================
    # SCI-FI PLOTLY RUNTIME CHARTS
    # =========================================================================
    df = st.session_state.analytics_history.copy()
    
    # 1. Main Smooth Area Curve
    fig_main = go.Figure()
    colors_pool = ["#00f0ff", "#0072ff", "#9b59b6", "#1f4482"]
    
    for idx, lane_key in enumerate(video_channels.keys()):
        fig_main.add_trace(go.Scatter(
            x=list(range(len(df))), y=df[lane_key],
            mode='lines', name=lane_key,
            line=dict(width=3, shape='spline', color=colors_pool[idx % len(colors_pool)]),
            fill='tozeroy', fillcolor=f"rgba(0, 240, 255, 0.04)" if idx == 0 else "rgba(0, 114, 255, 0.02)"
        ))
    fig_main.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=10, r=10, t=10, b=10), height=230,
        xaxis=dict(showgrid=False, visible=False),
        yaxis=dict(showgrid=True, gridcolor='#112138', zeroline=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#536e8c", size=9))
    )
    chart_placeholder.plotly_chart(fig_main, use_container_width=True, key=f"main_flux_wave_chart_{time.time()}")

    # 2. Phase Sequencer Signal Micro-Cards
    cards_html = ""
    for lane_key in video_channels.keys():
        if any_emergency_flag and lane_key == emergency_lane_target:
            bg, stroke, tx = "rgba(155, 89, 182, 0.12)", "#9b59b6", "🚨 EMERGENCY OVERRIDE CORRIDOR"
        elif lane_key.upper() == engine.active_lane:
            bg, stroke, tx = "rgba(46, 204, 113, 0.1)", "#2ecc71", "🟢 MOVE — INTERSECTION TRANSIT"
        else:
            bg, stroke, tx = "rgba(231, 76, 60, 0.1)", "#e74c3c", "🔴 STOP — LINE SEGMENT HOLD"
            
        cards_html += f"""
        <div style='background-color:{bg}; border:1px solid {stroke}; padding:9px; border-radius:4px; margin-bottom:8px;'>
            <div style='font-size:11px; font-weight:700; color:#ffffff;'>{lane_key.upper()}</div>
            <div style='font-size:10px; color:{stroke}; font-family:monospace; margin-top:2px;'>{tx} ({current_pcu_metrics.get(lane_key, 0.0):.1f} PCU)</div>
        </div>
        """
    actuator_placeholder.markdown(cards_html, unsafe_allow_html=True)

    # 3. Proportional Radial Segment
    fig_gauge = go.Figure(go.Pie(
        labels=list(video_channels.keys()),
        values=[current_pcu_metrics.get(k, 0.0) + 0.1 for k in video_channels.keys()],
        hole=.75, marker=dict(colors=['#00f0ff', '#0066ff', '#0f1f38', '#1b3b66'])
    ))
    fig_gauge.update_layout(
        showlegend=False, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=5, r=5, t=5, b=5), height=135
    )
    fig_gauge.update_traces(textinfo='none')
    gauge_placeholder.plotly_chart(fig_gauge, use_container_width=True, key=f"radial_proportional_gauge_{time.time()}")

    # 4. Status Logs
    if any_emergency_flag and emergency_lane_target is not None:
        alert_placeholder.markdown(f"""
            <div style='background-color:rgba(231, 76, 60, 0.12); border:1px solid #e74c3c; padding:12px; border-radius:4px; color:#e74c3c; font-size:11px; height:115px;'>
            🚨 INTERSECTION ALARM INSTANCE<br><span style='color:#a5b7cc;'>Emergency vehicle signature verified on segment {str(emergency_lane_target).upper()}. Signal prioritization deployed.</span>
            </div>
        """, unsafe_allow_html=True)
    else:
        alert_placeholder.markdown("""
            <div style='background-color:rgba(19, 36, 62, 0.3); border:1px solid #142742; padding:12px; border-radius:4px; color:#516c8c; font-size:11px; height:115px;'>
            ⚙️ OPERATIONAL CORE NETWORKS:<br><span style='color:#2ecc71; font-weight:bold;'>• SEGMENTS SECURE</span><br><span style='color:#a5b7cc;'>• Scanning active tracks. No unexpected bottlenecks or flow restrictions detected.</span>
            </div>
        """, unsafe_allow_html=True)

    time.sleep(0.01)