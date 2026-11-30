import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go
import cv2
from PIL import Image
from ultralytics import YOLO
import tempfile
import base64
import os

# ==========================================
# 1. BASE64 DYNAMIC LOCAL IMAGE LOADER
# ==========================================
def get_base64_background():
    possible_names = ["background.jpg.png", "background.png", "background.jpg"]
    for name in possible_names:
        if os.path.exists(name):
            mime_type = "image/png" if name.endswith(".png") else "image/jpeg"
            with open(name, "rb") as img_file:
                data = img_file.read()
            return f"url('data:{mime_type};base64,{base64.b64encode(data).decode()}')"
    return "url('https://images.unsplash.com/photo-1508098682722-e99c43a406b2?q=80&w=1920&auto=format&fit=crop')"

bg_style = get_base64_background()

# ==========================================
# 2. GLOBAL PAGE CONFIG & OLYMPIC VISUAL BACKGROUND INJECTION
# ==========================================
st.set_page_config(
    page_title="Olympia Premium Analytics Engine",
    page_icon="🏅",
    layout="wide"
)

st.markdown(f"""
    <style>
    html, body, .stApp, .stMain, [data-testid="stAppViewContainer"], .stAppHeader, [data-testid="stHeader"] {{
        background-image: linear-gradient(rgba(13, 16, 23, 0.78), rgba(38, 16, 22, 0.92)), {bg_style} !important;
        background-size: cover !important;
        background-position: center center !important;
        background-repeat: no-repeat !important;
        background-attachment: fixed !important;
    }}
    [data-testid="stVerticalBlock"], 
    [data-testid="stElementContainer"], 
    .stDataFrame, 
    div[role="dialog"],
    div[data-testid="stGrid"] > div,
    [data-testid="stCard"] {{
        background-color: transparent !important;
    }}
    [data-testid="stForm"], .stAlert, div[style*="border"], .stRadio, div[data-testid="stDataFrameResizable"] {{
        background-color: rgba(18, 22, 30, 0.82) !important;
        backdrop-filter: blur(12px) !important;
        border: 1px solid rgba(255, 75, 75, 0.3) !important;
        border-radius: 12px !important;
        padding: 24px !important;
        box-shadow: 0px 8px 24px rgba(0,0,0,0.5) !important;
    }}
    h1, h2, h3, h4, h5, h6, p, label, .stMetric label, [data-testid="stWidgetLabel"] p {{
        color: #FFFFFF !important;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif !important;
        text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.9) !important;
    }}
    [data-testid="stMetricValue"] div {{
        color: #FF4B4B !important;
        font-weight: 700 !important;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.9) !important;
    }}
    .stButton>button {{
        border-radius: 8px !important;
        transition: all 0.25s ease;
        box-shadow: 0px 4px 12px rgba(0,0,0,0.5) !important;
        background-color: #FF4B4B !important;
        color: white !important;
        border: none !important;
        font-weight: 600 !important;
    }}
    .stButton>button:hover {{
        background-color: #E63939 !important;
        transform: translateY(-1px);
    }}
    [data-testid="stSidebar"] {{
        background-color: rgba(12, 15, 22, 0.97) !important;
        backdrop-filter: blur(14px) !important;
        border-right: 1px solid rgba(255, 75, 75, 0.3) !important;
    }}
    </style>
""", unsafe_allow_html=True)

if "authenticated" not in st.session_state:
    st.session_state["authenticated"] = False
if "users_db" not in st.session_state:
    st.session_state["users_db"] = {"admin": "password123"}
if "username" not in st.session_state:
    st.session_state["username"] = ""

with st.sidebar:
    st.markdown("<h2 style='text-align: center; color: #FF4B4B;'>🏅 Olympia Hub</h2>", unsafe_allow_html=True)
    st.write("---")
    
    if not st.session_state["authenticated"]:
        page = st.radio("Access Controls", ["Login Gateway", "User Registration"])
    else:
        st.write(f"👤 Active Profile: **{st.session_state['username']}**")
        page = st.radio("System Menu Module", [
            "Home Dashboard",
            "Olympic Medal Analytics Workspace",
            "Gold Medal Classifier Interface",
            "Olympic Trivia Challenge",
            "AI Vision Engine (YOLO + Advanced Processing)",
            "About Project Suite"
        ])
        st.write("---")
        if st.button("Secure Logout", use_container_width=True, type="secondary"):
            st.session_state["authenticated"] = False
            st.session_state["username"] = ""
            st.rerun()

if not st.session_state["authenticated"]:
    if page == "Login Gateway":
        st.title("🔐 Secure System Authentication")
        st.write("Provide credentials to access the Olympic analysis engine.")
        with st.form("login_form"):
            user_input = st.text_input("Username")
            pass_input = st.text_input("Password", type="password")
            if st.form_submit_button("Authenticate"):
                if user_input in st.session_state["users_db"] and st.session_state["users_db"][user_input] == pass_input:
                    st.session_state["authenticated"] = True
                    st.session_state["username"] = user_input
                    st.rerun()
                else:
                    st.error("❌ Invalid Username or Password.")
                    
    elif page == "User Registration":
        st.title("📝 Profile Creation")
        st.write("Register a new system user profile.")
        with st.form("reg_form"):
            new_user = st.text_input("Choose Username")
            new_pass = st.text_input("Choose Password", type="password")
            confirm_pass = st.text_input("Confirm Password", type="password")
            if st.form_submit_button("Register"):
                if not new_user or not new_pass:
                    st.error("⚠️ Fields cannot be empty.")
                elif new_pass != confirm_pass:
                    st.error("⚠️ Passwords do not match.")
                elif new_user in st.session_state["users_db"]:
                    st.error("⚠️ Username already exists.")
                else:
                    st.session_state["users_db"][new_user] = new_pass
                    st.success("🎉 Account built successfully! Please proceed to the Login Gateway.")

else:
    if page == "Home Dashboard":
        st.title("🚀 Olympia Intelligent Unified Hub")
        st.subheader(f"System Operator Status: Welcome back, {st.session_state['username']}!")
        st.write("Integrated deployment dashboard processing Olympic historical databases and real-time deep learning tracking matrices simultaneously.")
        
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Core Server Matrix", "Online 🟢")
        with c2:
            st.metric("Neural Inference Frame", "YOLOv8 Engine Active")
        with c3:
            st.metric("Analytics Core Engine", "SKLearn Ensemble Active")
            
        st.info("💡 **Navigation Notice:** Select 'AI Vision Engine' to run computer vision inference, or choose 'Olympic Medal Analytics' to parse tabular structures.")

    # =========================================================================
    # OLYMPIC MEDAL ANALYTICS WORKSPACE
    # =========================================================================
    elif page == "Olympic Medal Analytics Workspace":
        st.title("📊 Olympic Medal Analytics Workspace")
        st.write("Explore spatial visualizations and distribution frequencies derived from modern Olympic datasets.")
        
        @st.cache_data
        def load_data():
            df = pd.read_csv("OlympicAthletes.csv")
            df['Age'] = df['Age'].fillna(df['Age'].median())
            return df

        try:
            df = load_data()
        except Exception as e:
            st.error(f"Failed to extract resource matrix: {e}")
            st.stop()

        st.subheader("📌 Age Distribution Matrix Across Contestants")
        fig_age = px.histogram(df, x="Age", nbins=30, title="Age Layout Frequencies", color_discrete_sequence=['#FF4B4B'])
        fig_age.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#F3F4F6')
        st.plotly_chart(fig_age, use_container_width=True)

        st.subheader("📌 Cross-Evaluation Matrix: Silver vs Bronze Accruals")
        fig_scatter = px.scatter(df, x="Silver Medals", y="Bronze Medals", color="Sport", hover_name="Athlete", title="Medal Multi-Variable Layout Matrix")
        fig_scatter.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#F3F4F6')
        st.plotly_chart(fig_scatter, use_container_width=True)

    # =========================================================================
    # GOLD MEDAL CLASSIFIER INTERFACE
    # =========================================================================
    elif page == "Gold Medal Classifier Interface":
        st.title("🤖 Predictive Gold Medal Classifier Matrix")
        st.write("Utilizes your trained custom supervised pipeline to estimate probabilistic chances of securing a Gold tier award.")

        try:
            with open("olympic_model.pkl", "rb") as f:
                model = pickle.load(f)
            with open("encoders.pkl", "rb") as f:
                encoders = pickle.load(f)
        except Exception as e:
            st.error(f"Error loading serial weights structure parameters: {e}")
            st.stop()

        st.subheader("Input Target Attribute Weights")
        age_in = st.slider("Age Value Vector", 10, 80, 24)
        silver_in = st.number_input("Silver Medal Historic Baseline Count", 0, 20, 0)
        bronze_in = st.number_input("Bronze Medal Historic Baseline Count", 0, 20, 0)

        country_in = st.selectbox("Country Node Alignment", encoders['Country'].classes_)
        sport_in = st.selectbox("Sport Discipline Variant", encoders['Sport'].classes_)

        if st.button("Compute Classifier Probability Output"):
            country_enc = encoders['Country'].transform([country_in])[0]
            sport_enc = encoders['Sport'].transform([sport_in])[0]
            
            input_features = np.array([[age_in, country_enc, sport_enc, silver_in, bronze_in]])
            prediction = model.predict(input_features)
            
            st.write("---")
            if prediction[0] == 1:
                st.balloons()
                st.success("🥇 Prediction Result Matrix: HIGH Propensity for achieving Gold Metric Placement!")
            else:
                st.info("🥈 Prediction Result Matrix: Likely alternative structural sorting outcome calculated.")

    # =========================================================================
    # OLYMPIC TRIVIA CHALLENGE
    # =========================================================================
    elif page == "Olympic Trivia Challenge":
        st.title("🏅 Interactive Olympic Trivia Challenge")
        st.write("---")

        q1 = st.radio(
            "1. Which athlete has historically won the most total Olympic medals?",
            ["Usain Bolt", "Michael Phelps", "Larisa Latynina", "Simone Biles"]
        )
        
        q2 = st.radio(
            "2. How frequently are the standard Olympic Games traditionally celebrated?",
            ["Every 2 years", "Every 4 years", "Every 6 years", "Annually"]
        )
        
        q3 = st.radio(
            "3. What do the five interlocking rings on the official Olympic flag represent?",
            ["The 5 original sports", "The 5 global continents", "The 5 founding athletes", "The 5 tiers of medals"]
        )

        if st.button("Evaluate My Quiz Score Matrix", type="primary"):
            score = 0
            if q1 == "Michael Phelps": score += 1
            if q2 == "Every 4 years": score += 1
            if q3 == "The 5 global continents": score += 1
            
            st.write("---")
            if score == 3:
                st.balloons()
                st.success(f"🏆 **Perfect Score!** You got {score}/3 correct answers. Excellent historic knowledge base matrix matching!")
            elif score > 0:
                st.info(f"👍 **Good Attempt!** You got {score}/3 correct answers. Refine historical tracking data loops.")
            else:
                st.error("❌ 0/3 Correct. Re-evaluate structural historical profiles.")

    # =========================================================================
    # AI VISION ENGINE (YOLO + ADVANCED PROCESSING)
    # =========================================================================
    elif page == "AI Vision Engine (YOLO + Advanced Processing)":
        st.title("🔍 Multi-Modal Deep Learning Vision Console")
        st.write("Processes localized structures using a fast **YOLO object detection** model coupled with real-time target structural filters.")

        @st.cache_resource
        def get_yolo():
            return YOLO("yolov8n.pt")

        try:
            yolo_model = get_yolo()
        except Exception as e:
            st.error(f"Weights load anomaly execution error: {e}")
            st.stop()

        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

        col_cfg1, col_cfg2, col_cfg3 = st.columns([1, 1, 2])
        with col_cfg1:
            conf_val = st.slider("YOLO Confidence Limit", 0.10, 1.00, 0.45)
        with col_cfg2:
            processing_layer = st.selectbox("Advanced Vision Layer", ["Disabled", "Structural Face Matrix Tracking", "Kinematic Contrast Analysis"])
        with col_cfg3:
            source_mode = st.radio("Inference Input Source", ["Upload Custom Image", "Upload Custom Video", "Real-Time Webcam Feed"], horizontal=True)

        st.write("---")

        def run_joint_inference(frame):
            # SAFEGUARD: Prevent processing of empty/corrupted frames
            if frame is None or frame.size == 0:
                return None

            yolo_res = yolo_model(frame, conf=conf_val)
            annotated_frame = yolo_res[0].plot()

            if processing_layer == "Structural Face Matrix Tracking":
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
                for (x, y, w, h) in faces:
                    cv2.rectangle(annotated_frame, (x, y), (x+w, y+h), (255, 0, 255), 3)
                    cv2.putText(annotated_frame, "FACE TRACK MATRIX", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)

            elif processing_layer == "Kinematic Contrast Analysis":
                gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                edges = cv2.Canny(gray_frame, 50, 150)
                edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
                annotated_frame = cv2.addWeighted(annotated_frame, 0.7, edges_bgr, 0.3, 0)
                
            return annotated_frame

        if source_mode == "Upload Custom Image":
            img_file = st.file_uploader("Select Target Source Image", type=["jpg", "png", "jpeg"])
            if img_file and st.button("Trigger Frame Matrix Analysis"):
                pil_img = Image.open(img_file)
                np_frame = np.array(pil_img)
                cv_frame = cv2.cvtColor(np_frame, cv2.COLOR_RGB2BGR)
                
                with st.spinner("Processing framework layers..."):
                    out_cv_frame = run_joint_inference(cv_frame)
                    if out_cv_frame is not None:
                        out_rgb = cv2.cvtColor(out_cv_frame, cv2.COLOR_BGR2RGB)
                        st.image(out_rgb, caption="Processed Matrix Result Output", use_container_width=True)
                    else:
                        st.error("Invalid image content detected.")

        elif source_mode == "Upload Custom Video":
            vid_file = st.file_uploader("Select Target Source Video Container", type=["mp4", "avi", "mov"])
            if vid_file:
                tfile = tempfile.NamedTemporaryFile(delete=False)
                tfile.write(vid_file.read())
                
                cap = cv2.VideoCapture(tfile.name)
                video_placeholder = st.empty()
                
                st.warning("To interrupt video tracking matrices execution loop, tap Stop near core browser settings.")
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        break
                    processed = run_joint_inference(frame)
                    if processed is not None:
                        video_placeholder.image(cv2.cvtColor(processed, cv2.COLOR_BGR2RGB), use_container_width=True)
                cap.release()

        elif source_mode == "Real-Time Webcam Feed":
            st.write("Ensure camera hardware peripherals are actively patched to local hardware addresses.")
            toggle_cam = st.toggle("Power Webcam Feed Transmission Stream")
            if toggle_cam:
                cap = cv2.VideoCapture(0)
                webcam_placeholder = st.empty()
                while cap.isOpened() and toggle_cam:
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        st.warning("Awaiting video stream frames...")
                        continue
                    processed = run_joint_inference(frame)
                    if processed is not None:
                        webcam_placeholder.image(cv2.cvtColor(processed, cv2.COLOR_BGR2RGB), use_container_width=True)
                cap.release()
                webcam_placeholder.empty()

    # =========================================================================
    # ABOUT PROJECT SUITE
    # =========================================================================
    elif page == "About Project Suite":
        st.title("ℹ️ Technical Deployment Architecture Specs")
        st.write("""
        This suite processes high-speed predictive matrices through two standalone models simultaneously:
        * **Tabular Supervised Model Layer**: Random Forest execution structure mapping athlete profiles back to statistical probabilities.
        * **Real-time Computer Vision Pipeline**: Custom multi-modal frame array overlay mapping via `ultralytics` YOLO engine linked directly over optimized structural visual filters.
        """)
