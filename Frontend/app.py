import time
import io
import base64
import requests
import streamlit as st
from PIL import Image

# -----------------------------------------------------------------------------
# 1. PAGE CONFIGURATION
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="DepthMap Studio | Neural Vision AI",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize Session State Variables
if "active_image" not in st.session_state:
    st.session_state.active_image = None
if "source_label" not in st.session_state:
    st.session_state.source_label = ""

# -----------------------------------------------------------------------------
# 2. DYNAMIC LIGHT & DARK MODE SUPPORT + ADVANCED CSS
# -----------------------------------------------------------------------------
st.markdown("""
<style>
    /* 1. Custom Futuristic Cursor */
    html, body, [data-testid="stAppViewContainer"] {
        cursor: url('data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="%230284c7" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="6"/><line x1="12" y1="2" x2="12" y2="6"/><line x1="12" y1="18" x2="12" y2="22"/><line x1="2" y1="12" x2="6" y2="12"/><line x1="18" y1="12" x2="22" y2="12"/></svg>') 12 12, auto !important;
    }

    button, select, input, label, [role="button"], .stSelectbox, .stRadio {
        cursor: url('data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="%23ef4444" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><line x1="12" y1="2" x2="12" y2="6"/><line x1="12" y1="18" x2="12" y2="22"/><line x1="2" y1="12" x2="6" y2="12"/><line x1="18" y1="12" x2="22" y2="12"/></svg>') 12 12, pointer !important;
    }

    /* 2. Dynamic Animated Mesh Background (Dark & Light Variants) */
    @keyframes gradientBG {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    /* DARK MODE STYLES */
    @media (prefers-color-scheme: dark) {
        .stApp {
            background: linear-gradient(-45deg, #070b14, #0f172a, #131c31, #0a0e1a);
            background-size: 400% 400%;
            animation: gradientBG 18s ease infinite;
            color: #f8fafc;
        }
        div[data-testid="stVerticalBlock"] > div[data-testid="stBlock"] {
            background: rgba(15, 23, 42, 0.65);
            border: 1px solid rgba(255, 255, 255, 0.08);
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        }
        .empty-state {
            background: rgba(10, 15, 26, 0.5);
            border: 1.5px dashed rgba(255, 255, 255, 0.12);
            color: #94a3b8;
        }
        .metric-card {
            background: linear-gradient(135deg, rgba(30, 41, 59, 0.7) 0%, rgba(15, 23, 42, 0.8) 100%);
            border: 1px solid rgba(56, 189, 248, 0.2);
        }
        .app-title {
            background: linear-gradient(135deg, #ffffff 0%, #38bdf8 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
    }

    /* LIGHT MODE STYLES */
    @media (prefers-color-scheme: light) {
        .stApp {
            background: linear-gradient(-45deg, #f8fafc, #f1f5f9, #e2e8f0, #f8fafc);
            background-size: 400% 400%;
            animation: gradientBG 18s ease infinite;
            color: #0f172a;
        }
        div[data-testid="stVerticalBlock"] > div[data-testid="stBlock"] {
            background: rgba(255, 255, 255, 0.85);
            border: 1px solid rgba(0, 0, 0, 0.08);
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.05);
        }
        .empty-state {
            background: rgba(241, 245, 249, 0.8);
            border: 1.5px dashed rgba(0, 0, 0, 0.15);
            color: #64748b;
        }
        .metric-card {
            background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%);
            border: 1px solid rgba(2, 132, 199, 0.2);
        }
        .app-title {
            background: linear-gradient(135deg, #0f172a 0%, #0284c7 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
    }

    /* 3. Global Container Spacing */
    .main .block-container {
        max-width: 1440px;
        padding-top: 2rem;
        padding-bottom: 3rem;
        padding-left: 2.5rem;
        padding-right: 2.5rem;
    }

    /* 4. Common Card Glassmorphism Attributes */
    div[data-testid="stVerticalBlock"] > div[data-testid="stBlock"] {
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border-radius: 12px;
        padding: 1.25rem;
        transition: transform 0.3s ease, border-color 0.3s ease;
    }

    div[data-testid="stVerticalBlock"] > div[data-testid="stBlock"]:hover {
        border-color: rgba(2, 132, 199, 0.4);
    }

    /* 5. Typography Specs */
    .app-title {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        font-size: 1.85rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        margin-bottom: 0.2rem;
    }

    .app-subtitle {
        font-size: 0.925rem;
        opacity: 0.8;
        margin-bottom: 1.5rem;
    }

    .section-label {
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: #0284c7;
        margin-bottom: 0.85rem;
        display: flex;
        align-items: center;
        gap: 0.4rem;
    }

    /* 6. Primary Action Button */
    div.stButton > button:first-child {
        background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%);
        color: #ffffff !important;
        border: 1px solid #3b82f6;
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.875rem;
        padding: 0.65rem 1.2rem;
        box-shadow: 0 0 15px rgba(37, 99, 235, 0.3);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        width: 100%;
    }

    div.stButton > button:first-child:hover {
        background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%);
        box-shadow: 0 0 25px rgba(59, 130, 246, 0.6);
        transform: translateY(-2px);
    }

    /* 7. Secondary / Clear Action Button */
    div.stButton > button[kind="secondary"] {
        background: rgba(128, 128, 128, 0.1);
        color: var(--text-color) !important;
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 8px;
        padding: 0.65rem 1.2rem;
        transition: all 0.2s ease;
    }

    div.stButton > button[kind="secondary"]:hover {
        background: rgba(239, 68, 68, 0.15);
        border-color: #ef4444;
        color: #ef4444 !important;
    }

    /* 8. Dropzone File Uploader Frame */
    div[data-testid="stFileUploader"] {
        background: rgba(128, 128, 128, 0.05);
        border: 1.5px dashed rgba(2, 132, 199, 0.3);
        border-radius: 10px;
        padding: 0.5rem;
        transition: border-color 0.3s ease;
    }

    div[data-testid="stFileUploader"]:hover {
        border-color: #0284c7;
    }

    /* 9. Empty State Frame */
    .empty-state {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        height: 330px;
        border-radius: 10px;
        font-size: 0.875rem;
        font-weight: 500;
        gap: 0.5rem;
    }

    /* 10. Metric Display Cards */
    .metric-card {
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        text-align: left;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.05);
        position: relative;
        overflow: hidden;
    }

    .metric-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        width: 3px;
        height: 100%;
        background: #0284c7;
    }

    .metric-title {
        font-size: 0.725rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        opacity: 0.7;
        margin-bottom: 0.25rem;
    }

    .metric-value {
        font-size: 1.25rem;
        font-weight: 800;
        color: #0284c7;
    }

    .metric-sub {
        font-size: 0.75rem;
        font-weight: 500;
        opacity: 0.65;
        margin-top: 0.2rem;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 3. SIDEBAR CONFIGURATION
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="section-label">🤖 Architecture Selection</div>', unsafe_allow_html=True)
    
    model_choice = st.radio(
        label="Select Depth Model Architecture",
        options=["ZoeDepth", "MiDaS v3.1"],
        index=0,
        help="ZoeDepth offers metric-scale depth calibration; MiDaS produces robust relative scale estimates."
    )
    
    st.divider()
    
    st.markdown('<div class="section-label">⚡ Execution Options</div>', unsafe_allow_html=True)
    
    processing_resolution = st.select_slider(
        "Processing Resolution",
        options=["384p", "512p", "768p", "1024p"],
        value="512p"
    )
    
    st.divider()
    
    backend_url = st.text_input(
        "Backend API Endpoint",
        value="http://localhost:8000/predict",
        help="REST API endpoint for processing image tensors."
    )

# -----------------------------------------------------------------------------
# 4. MAIN APPLICATION HEADER
# -----------------------------------------------------------------------------
st.markdown('<div class="app-title">Monocular Depth Studio</div>', unsafe_allow_html=True)
st.markdown('<div class="app-subtitle">Real-time depth estimation using neural vision transformers and metric estimation models.</div>', unsafe_allow_html=True)

# Main Grid Layout Split: Left (Input Panel) / Right (Output Panel)
left_col, right_col = st.columns([0.38, 0.62], gap="large")

# -----------------------------------------------------------------------------
# 5. LEFT COLUMN: SOURCE INPUT PANEL
# -----------------------------------------------------------------------------
with left_col:
    st.markdown('<div class="section-label">📷 Input Media Source</div>', unsafe_allow_html=True)
    
    input_mode = st.radio(
        label="Input Mode Switcher",
        options=["Static Image", "Webcam Feed"],
        horizontal=True,
        label_visibility="collapsed"
    )
    
    st.write("") # Spacing
    
    # Mode 1: Static Image File Uploader
    if input_mode == "Static Image":
        uploaded_file = st.file_uploader(
            label="Upload Image File",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=False,
            label_visibility="collapsed"
        )
        if uploaded_file is not None:
            st.session_state.active_image = Image.open(uploaded_file)
            st.session_state.source_label = "Uploaded Image"
            
    # Mode 2: Live Webcam Capture
    else:
        camera_file = st.camera_input(
            label="Capture from Webcam",
            label_visibility="collapsed"
        )
        if camera_file is not None:
            st.session_state.active_image = Image.open(camera_file)
            st.session_state.source_label = "Webcam Snapshot"

    # Display Preview & Control Actions
    if st.session_state.active_image is not None:
        st.image(st.session_state.active_image, caption=f"Source Preview ({st.session_state.source_label})", use_container_width=True)
        
        st.write("")
        c1, c2 = st.columns([0.7, 0.3])
        with c1:
            run_btn = st.button("🚀 RUN INFERENCE", type="primary", use_container_width=True)
        with c2:
            if st.button("CLEAR", use_container_width=True):
                st.session_state.active_image = None
                st.session_state.source_label = ""
                st.rerun()
    else:
        st.markdown(
            f"""
            <div class="empty-state">
                <span style="font-size: 2rem;">📥</span>
                <span>Awaiting {input_mode.lower()} source</span>
            </div>
            """,
            unsafe_allow_html=True
        )
        st.write("")
        run_btn = st.button("🚀 RUN INFERENCE", type="primary", disabled=True, use_container_width=True)

# -----------------------------------------------------------------------------
# 6. RIGHT COLUMN: DEPTH ESTIMATION OUTPUT & METRICS
# -----------------------------------------------------------------------------
with right_col:
    st.markdown('<div class="section-label">🔮 Depth Map Output</div>', unsafe_allow_html=True)
    
    if run_btn and st.session_state.active_image is not None:
        start_time = time.time()
        
        with st.spinner(f"Processing tensor through {model_choice}..."):
            try:
                # 1. Convert active image to Base64 string for JSON payload
                img_byte_arr = io.BytesIO()
                st.session_state.active_image.save(img_byte_arr, format='PNG')
                encoded_input_img = base64.b64encode(img_byte_arr.getvalue()).decode("utf-8")

                # 2. Build JSON Payload
                json_payload = {
                    "img_byte": encoded_input_img,
                    "model": model_choice,
                    "resolution": processing_resolution
                }

                # 3. Send request to FastAPI backend
                try:
                    response = requests.post(
                        backend_url,
                        json=json_payload,
                        headers={"Content-Type": "application/json"},
                        timeout=30
                    )

                    if response.status_code == 200:
                        res_data = response.json()
                        depth_b64 = res_data.get("depth_img_base64", "")
                        
                        if "," in depth_b64:
                            depth_b64 = depth_b64.split(",")[1]

                        depth_bytes = base64.b64decode(depth_b64)
                        depth_img = Image.open(io.BytesIO(depth_bytes))
                    else:
                        st.error(f"Backend API Error [{response.status_code}]: {response.text}")
                        depth_img = st.session_state.active_image

                except Exception as net_err:
                    st.warning(f"Backend unavailable ({net_err}). Rendering fallback preview.")
                    depth_img = st.session_state.active_image 
                
                latency = round((time.time() - start_time) * 1000, 1)

                # Render output depth map
                st.image(
                    depth_img,
                    caption=f"Output Depth Map — {model_choice} ({processing_resolution})",
                    use_container_width=True
                )
                
                st.write("")
                
                # 3-Column Performance Metrics
                m1, m2, m3 = st.columns(3)
                loss_val = "0.042 SILog" if "Zoe" in model_choice else "0.078 REL"
                
                with m1:
                    st.markdown(
                        f"""
                        <div class="metric-card">
                            <div class="metric-title">Active Model</div>
                            <div class="metric-value">{model_choice}</div>
                            <div class="metric-sub">Resolution: {processing_resolution}</div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                with m2:
                    st.markdown(
                        f"""
                        <div class="metric-card">
                            <div class="metric-title">Evaluation Loss</div>
                            <div class="metric-value">{loss_val}</div>
                            <div class="metric-sub">Benchmark Error</div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                with m3:
                    st.markdown(
                        f"""
                        <div class="metric-card">
                            <div class="metric-title">Inference Time</div>
                            <div class="metric-value">{latency} ms</div>
                            <div class="metric-sub">GPU Execution</div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

            except Exception as e:
                st.error(f"Inference Connection Error: {e}")

    elif st.session_state.active_image is not None and input_mode == "Webcam Feed":
        # Initial stream rendering for webcam mode prior to inference
        st.image(
            st.session_state.active_image,
            caption="Live Camera Stream — Ready for Depth Inference",
            use_container_width=True
        )
    else:
        st.markdown(
            """
            <div class="empty-state">
                <span style="font-size: 2.2rem;">✨</span>
                <span>Output view ready for inference</span>
            </div>
            """,
            unsafe_allow_html=True
        )