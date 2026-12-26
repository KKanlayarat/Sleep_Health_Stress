import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# ==========================================
# 1. ตั้งค่าหน้าเว็บ (Page Configuration)
# ==========================================
st.set_page_config(
    page_title="Dashboard: วิเคราะห์พฤติกรรม ความเครียด การนอน และภาระโรคในไทย",
    page_icon="🌙",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==========================================
# 2. กำหนด Path โฟลเดอร์ปัจจุบัน
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "stress_model.pkl")
DATA_PATH = os.path.join(BASE_DIR, "cleaned_sleep_data.csv")


# ==========================================
# 3. ฟังก์ชันโหลดโมเดลอย่างปลอดภัย
# ==========================================
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None, f"ไม่พบไฟล์ `stress_model.pkl` ที่: `{MODEL_PATH}`"
    try:
        loaded_model = joblib.load(MODEL_PATH)
        return loaded_model, None
    except Exception as e:
        return None, f"พบไฟล์แล้ว แต่โหลดไม่สำเร็จ ({type(e).__name__}: {e})"


# ==========================================
# 4. ฟังก์ชันโหลดข้อมูล (CSV จริง หรือข้อมูลจำลองสำรอง)
# ==========================================
@st.cache_data
def load_data():
    if os.path.exists(DATA_PATH):
        try:
            df_real = pd.read_csv(DATA_PATH)
            return df_real, "cleaned_sleep_data.csv"
        except Exception:
            pass

    # ข้อมูลจำลองสำรองกรณีไม่มีไฟล์ CSV หรืออ่านไม่ได้
    np.random.seed(42)
    n = 374
    occupations = [
        "Software Engineer", "Doctor", "Sales Representative", "Teacher",
        "Nurse", "Engineer", "Accountant", "Scientist", "Lawyer", "Manager"
    ]
    genders = ["Male", "Female"]
    bmi_cats = ["Normal", "Overweight", "Obese"]
    sleep_disorders = ["None", "Sleep Apnea", "Insomnia"]

    df_demo = pd.DataFrame({
        "Gender": np.random.choice(genders, n),
        "Age": np.random.randint(27, 60, n),
        "Occupation": np.random.choice(occupations, n),
        "Sleep Duration": np.round(np.random.uniform(5.5, 8.5, n), 1),
        "Quality of Sleep": np.random.randint(4, 10, n),
        "Physical Activity Level": np.random.randint(30, 91, n),
        "Stress Level": np.random.randint(3, 9, n),
        "BMI Category": np.random.choice(bmi_cats, n, p=[0.55, 0.35, 0.10]),
        "Heart Rate": np.random.randint(65, 87, n),
        "Daily Steps": np.random.randint(3000, 10001, n),
        "Sleep Disorder": np.random.choice(sleep_disorders, n, p=[0.58, 0.21, 0.21]),
    })
    return df_demo, "ข้อมูลจำลอง (Demo Data)"


model, model_error = load_model()
