import streamlit as st
from groq import Groq
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import pandas as pd
from datetime import datetime
import os

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(
    page_title="Skin Cancer Detection System",
    layout="centered"
)

# -------------------------------
# SESSION STATE
# -------------------------------
if "page" not in st.session_state:
    st.session_state.page = "login"


# -------------------------------
# CSS
# -------------------------------
st.markdown("""
<style>

/* Background */
.stApp {
    background: linear-gradient(135deg,#0f172a,#111827,#1e293b);
}

/* Main Container */
.block-container {
    padding-top: 35px;
    background-color: rgba(17,24,39,0.92);
    padding: 35px;
    border-radius: 25px;
    box-shadow: 0px 0px 30px rgba(0,0,0,0.4);
}

/* Animated Title */
.title {
    text-align: center;
    font-size: 42px;
    font-weight: bold;
    margin-bottom: 12px;

    background: linear-gradient(270deg,#22c55e,#3b82f6,#9333ea,#ec4899);
    background-size: 800% 800%;

    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;

    animation: glowMove 8s ease infinite;
}

@keyframes glowMove {
    0% {background-position:0% 50%;}
    50% {background-position:100% 50%;}
    100% {background-position:0% 50%;}
}

/* Subtitle */
.subtitle {
    text-align:center;
    color:#9ca3af;
    margin-bottom:30px;
    font-size:17px;
}

/* Labels */
label {
    color:white !important;
    font-weight:600;
}

/* Inputs */
.stTextInput input,
.stNumberInput input,
.stSelectbox div {
    background-color:#1f2937 !important;
    color:white !important;
    border-radius:12px !important;
}

/* =========================
   GENDER SELECT FIX
========================= */

div[data-baseweb="select"] > div {
    background-color:#1f2937 !important;
    color:white !important;
    border-radius:12px !important;
    border:1px solid #374151 !important;
}

/* Dropdown selected text */
div[data-baseweb="select"] span {
    color:white !important;
    font-weight:600;
}

/* Dropdown menu */
ul {
    background-color:#111827 !important;
    border-radius:12px !important;
}

/* Dropdown options */
li {
    background-color:#111827 !important;
    color:white !important;
    font-weight:500;
}

/* Hover option */
li:hover {
    background-color:#2563eb !important;
    color:white !important;
}

/* Upload Text */
.upload-text {
    text-align:center;
    font-size:20px;
    color:white;
    margin-top:20px;
    margin-bottom:10px;
}

/* Upload Box */
section[data-testid="stFileUploader"] {
    background:#1f2937;
    padding:28px;
    border-radius:18px;
    border:2px dashed #4b5563;
    text-align:center;
    transition:0.3s;
}

section[data-testid="stFileUploader"]:hover {
    border:2px dashed #3b82f6;
    transform:scale(1.01);
}

/* Hide Upload Button */
section[data-testid="stFileUploader"] button {
    display:none !important;
}

/* Hide Small Text */
section[data-testid="stFileUploader"] small {
    display:none !important;
}

/* Hide Label */
section[data-testid="stFileUploader"] label {
    display:none !important;
}

/* Buttons */
.stButton button {
    width:100%;
    height:52px;
    border-radius:14px;
    border:none;
    color:white;
    font-size:18px;
    font-weight:600;
    background:linear-gradient(90deg,#2563eb,#7c3aed);
    transition:0.3s;
}

.stButton button:hover {
    transform:scale(1.02);
    box-shadow:0px 0px 20px rgba(59,130,246,0.6);
}

/* Image Card */
div[data-testid="stImage"] {
    background:black;
    padding:12px;
    border-radius:15px;
}

/* Result Card */
.result-card {
    padding:22px;
    border-radius:18px;
    text-align:center;
    font-size:22px;
    font-weight:bold;
    color:white;
}

/* Text */
p, div, h1, h2, h3 {
    color:white;
}

/* Report Box */
.report-box {
    background:#1f2937;
    padding:20px;
    border-radius:15px;
    margin-top:15px;
}

</style>
""", unsafe_allow_html=True)

import os
from groq import Groq

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

def get_ai_explanation(result, confidence):

    prompt = f"""
    You are an AI assistant for a skin cancer detection system.

    Prediction: {result}
    Confidence: {confidence}%

    Explain the result in simple patient-friendly language.
    Mention that this is not a final diagnosis and recommend
    consulting a dermatologist.
    """

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.choices[0].message.content
# -------------------------------
# LOAD MODEL
# -------------------------------
@st.cache_resource
def load_model():
    model = models.resnet50(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, 2)

    model.load_state_dict(torch.load("model.pth", map_location='cpu'))
    model.eval()
    return model

model = load_model()

# -------------------------------
# IMAGE TRANSFORM
# -------------------------------
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ==========================================================
# PAGE 1 : PATIENT DETAILS
# ==========================================================
if st.session_state.page == "login":

    st.markdown(
        '<div class="title">Skin Cancer Detection System</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">AI-Powered Skin Lesion Analysis Platform</div>',
        unsafe_allow_html=True
    )

    st.markdown("## 👤 Patient Information")

    col1, col2 = st.columns(2)

    with col1:
        patient_name = st.text_input("Patient Name")

    with col2:
        age = st.number_input("Age", 1, 100)

    gender = st.selectbox(
        "Gender",
        ["Male", "Female", "Other"]
    )

    if st.button("Continue to Detection →"):

        st.session_state.patient_name = patient_name
        st.session_state.age = age
        st.session_state.gender = gender

        st.session_state.page = "detect"
        st.rerun()

# ==========================================================
# PAGE 2 : DETECTION PAGE
# ==========================================================
if st.session_state.page == "detect":

    st.markdown(
        '<div class="title">Skin Cancer Detection</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Upload a skin image for AI analysis</div>',
        unsafe_allow_html=True
    )

    # -------------------------------
    # PATIENT DETAILS CARD
    # -------------------------------
    st.markdown("## 👤 Patient Details")

    st.markdown(f"""
    <div class="report-box">
    <b>Name:</b> {st.session_state.patient_name}<br>
    <b>Age:</b> {st.session_state.age}<br>
    <b>Gender:</b> {st.session_state.gender}
    </div>
    """, unsafe_allow_html=True)

    # -------------------------------
    # FILE UPLOAD
    # -------------------------------
    st.markdown(
        '<div class="upload-text">📂 Drag & Drop Skin Image Here</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "",
        type=["jpg", "png", "jpeg"]
    )

    # -------------------------------
    # PREDICT BUTTON
    # -------------------------------
    predict_btn = st.button("🔍 Analyze Image")

    # -------------------------------
    # PREDICTION
    # -------------------------------
    if uploaded_file is not None and predict_btn:

        image = Image.open(uploaded_file).convert("RGB")

        colA, colB = st.columns(2)

        with colA:
            st.image(
                image,
                caption="Uploaded Image",
                use_container_width=True
            )

        img = transform(image).unsqueeze(0)

        with st.spinner("Analyzing Skin Lesion..."):

            with torch.no_grad():
                output = model(img)
                _, predicted = torch.max(output, 1)

                prob = F.softmax(output, dim=1)
                confidence = prob[0][predicted.item()].item() * 100

        with colB:

            st.subheader("🧾 Diagnosis Result")

            if predicted.item() == 0:
                color = "#16a34a"
                result = "Benign (Non-Cancer)"
                status = "Normal"
            else:
                color = "#dc2626"
                result = "Malignant (Cancer)"
                status = "Needs Attention"

            st.markdown(f"""
            <div class="result-card"
            style="background:{color};
            box-shadow:0px 0px 25px {color};">
            {result}
            </div>
            """, unsafe_allow_html=True)

            st.metric(
                "Confidence Score",
                f"{confidence:.2f}%"
            )

            st.progress(int(confidence))


        # -------------------------------
        # AI MEDICAL ASSISTANT
        # -------------------------------

        st.markdown("## 🤖 AI Medical Assistant")

        with st.spinner("Generating AI Medical Report..."):
         ai_response = get_ai_explanation(result, confidence)

        st.markdown(f"""
        <div class="report-box">
        {ai_response}
         </div>
""", unsafe_allow_html=True)
        # -------------------------------
        # REPORT
        # -------------------------------
        st.markdown("## 🏥 Medical Report")

        st.markdown(f"""
        <div class="report-box">

        👤 <b>Patient Name:</b> {st.session_state.patient_name}<br><br>

        🎂 <b>Age:</b> {st.session_state.age}<br><br>

        🚻 <b>Gender:</b> {st.session_state.gender}<br><br>

        🧪 <b>Prediction:</b> {result}<br><br>

        📊 <b>Confidence:</b> {confidence:.2f}%<br><br>

        🧠 <b>Model:</b> ResNet50 CNN<br><br>

        📌 <b>Status:</b> {status}<br><br>

        📅 <b>Date:</b> {datetime.now().strftime('%d-%m-%Y %H:%M')}

        </div>
        """, unsafe_allow_html=True)

        # -------------------------------
        # SAVE HISTORY
        # -------------------------------
        history_data = {
            "Name": [st.session_state.patient_name],
            "Age": [st.session_state.age],
            "Gender": [st.session_state.gender],
            "Prediction": [result],
            "Confidence": [f"{confidence:.2f}%"],
            "Date": [datetime.now().strftime('%d-%m-%Y %H:%M')]
        }

        df = pd.DataFrame(history_data)

        if os.path.exists("history.csv"):
            df.to_csv("history.csv", mode='a', header=False, index=False)
        else:
            df.to_csv("history.csv", index=False)

        st.success("✅ Patient history saved successfully")

        # -------------------------------
        # SHOW HISTORY
        # -------------------------------
        st.markdown("## 📋 Patient History")

        history = pd.read_csv("history.csv")
        st.dataframe(history, use_container_width=True)

    # -------------------------------
    # BACK BUTTON
    # -------------------------------
    if st.button("⬅ Back"):
        st.session_state.page = "login"
        st.rerun()