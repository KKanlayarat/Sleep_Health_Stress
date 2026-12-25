import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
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
# 2. การจัดการ Path และโหลดโมเดลอย่างปลอดภัย
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILENAME = "stress_model.pkl"
MODEL_PATH = os.path.join(BASE_DIR, MODEL_FILENAME)


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None, f"ไม่พบไฟล์ `{MODEL_FILENAME}` ที่ตำแหน่ง: `{MODEL_PATH}`"
    try:
        model = joblib.load(MODEL_PATH)
        return model, None
    except Exception as e:
        return None, f"พบไฟล์แล้ว แต่โหลดโมเดลไม่สำเร็จ ({type(e).__name__}: {e})"


model, model_error = load_model()

# ==========================================
# 3. ฟังก์ชันโหลด/สร้างข้อมูลตัวอย่างสำหรับแสดงผล Dashboard
# ==========================================
@st.cache_data
def load_demo_data():
    # ข้อมูลจำลองสำหรับแสดงผลกราฟและ KPI กรณีไม่มีไฟล์ CSV แยก
    np.random.seed(42)
    n = 374
    occupations = [
        "Software Engineer", "Doctor", "Sales Representative", "Teacher",
        "Nurse", "Engineer", "Accountant", "Scientist", "Lawyer", "Manager"
    ]
    genders = ["Male", "Female"]
    bmi_cats = ["Normal", "Overweight", "Obese"]
    sleep_disorders = ["None", "Sleep Apnea", "Insomnia"]

    df = pd.DataFrame({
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
    return df


df = load_demo_data()

# ==========================================
# 4. แถบเมนูด้านข้าง (Sidebar & Filters)
# ==========================================
st.sidebar.title("🎛️ ตัวกรองข้อมูล (Filters)")

selected_gender = st.sidebar.multiselect(
    "เพศ (Gender)",
    options=df["Gender"].unique().tolist(),
    default=df["Gender"].unique().tolist(),
)

age_range = st.sidebar.slider(
    "ช่วงอายุ (Age)",
    min_value=int(df["Age"].min()),
    max_value=int(df["Age"].max()),
    value=(int(df["Age"].min()), int(df["Age"].max())),
)

selected_occupation = st.sidebar.multiselect(
    "อาชีพ (Occupation)",
    options=sorted(df["Occupation"].unique().tolist()),
    default=sorted(df["Occupation"].unique().tolist()),
)

# กรองข้อมูล
filtered_df = df[
    (df["Gender"].isin(selected_gender))
    & (df["Age"].between(age_range[0], age_range[1]))
    & (df["Occupation"].isin(selected_occupation))
]

# ส่วนตรวจสอบสถานะไฟล์ (Debug) บน Sidebar
with st.sidebar.expander("🛠️ สถานะไฟล์ & ระบบ (Debug)", expanded=(model is None)):
    st.write(f"**โฟลเดอร์แอป:** `{BASE_DIR}`")
    try:
        files_in_dir = os.listdir(BASE_DIR)
        st.write("**ไฟล์ที่มองเห็นบนเซิร์ฟเวอร์:**", files_in_dir)
    except Exception as e:
        st.write("ไม่สามารถอ่านรายการไฟล์ได้:", e)

    if model is not None:
        st.success("✅ โหลดโมเดล `stress_model.pkl` สำเร็จ")
    else:
        st.error(f"❌ {model_error}")

# ==========================================
# 5. ส่วนหัวของ Dashboard
# ==========================================
st.title("🌙 Dashboard: วิเคราะห์พฤติกรรม ความเครียด การนอน และภาระโรคในไทย")
st.markdown(
    "การวิเคราะห์ปัจจัยด้านไลฟ์สไตล์ พฤติกรรม และระดับความเครียดที่สัมพันธ์กับคุณภาพการนอนหลับ "
    "ผลกระทบต่อสุขภาพ และการคาดการณ์ระดับความเครียดด้วย Machine Learning"
)

# ==========================================
# 6. KPI Cards
# ==========================================
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("จำนวนกลุ่มตัวอย่าง", f"{len(filtered_df):,} คน")
with col2:
    avg_sleep = filtered_df["Sleep Duration"].mean() if len(filtered_df) else 0
    st.metric("ชั่วโมงการนอนเฉลี่ย", f"{avg_sleep:.2f} ชม.")
with col3:
    avg_quality = filtered_df["Quality of Sleep"].mean() if len(filtered_df) else 0
    st.metric("คุณภาพการนอนเฉลี่ย", f"{avg_quality:.2f} / 10")
with col4:
    avg_stress = filtered_df["Stress Level"].mean() if len(filtered_df) else 0
    st.metric("ระดับความเครียดเฉลี่ย", f"{avg_stress:.2f} / 10")

st.divider()

# ==========================================
# 7. กราฟวิเคราะห์ข้อมูล (Visualizations)
# ==========================================
tab1, tab2 = st.tabs(["📊 วิเคราะห์พฤติกรรมและสุขภาพ", "🤖 ทำนายระดับความเครียด (Stress Predictor)"])

with tab1:
    if filtered_df.empty:
        st.warning("ไม่พบข้อมูลตามเงื่อนไขที่เลือก กรุณาปรับตัวกรองด้านซ้าย")
    else:
        c1, c2 = st.columns(2)
        with c1:
            fig_scatter = px.scatter(
                filtered_df,
                x="Sleep Duration",
                y="Stress Level",
                color="Quality of Sleep",
                size="Physical Activity Level",
                hover_data=["Occupation", "Age", "BMI Category"],
                title="ความสัมพันธ์ระหว่างชั่วโมงการนอน และระดับความเครียด",
                color_continuous_scale="Viridis",
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

        with c2:
            occ_stress = (
                filtered_df.groupby("Occupation")["Stress Level"]
                .mean()
                .sort_values(ascending=True)
                .reset_index()
            )
            fig_bar = px.bar(
                occ_stress,
                x="Stress Level",
                y="Occupation",
                orientation="h",
                color="Stress Level",
                title="ระดับความเครียดเฉลี่ยแยกตามอาชีพ",
                color_continuous_scale="Reds",
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            fig_box = px.box(
                filtered_df,
                x="BMI Category",
                y="Quality of Sleep",
                color="BMI Category",
                title="การกระจายคุณภาพการนอนตามกลุ่ม BMI",
            )
            st.plotly_chart(fig_box, use_container_width=True)

        with c4:
            disorder_counts = filtered_df["Sleep Disorder"].value_counts().reset_index()
            disorder_counts.columns = ["Sleep Disorder", "Count"]
            fig_pie = px.pie(
                disorder_counts,
                names="Sleep Disorder",
                values="Count",
                hole=0.4,
                title="สัดส่วนภาวะผิดปกติของการนอน (Sleep Disorder)",
            )
            st.plotly_chart(fig_pie, use_container_width=True)

# ==========================================
# 8. ส่วนทำนายผลด้วยโมเดล (Stress Predictor)
# ==========================================
with tab2:
    st.subheader("🔮 ทำนายระดับความเครียด (Stress Level Prediction)")

    if model is None:
        st.error(model_error)
        st.info(
            "💡 **วิธีตรวจสอบด่วน:** ดูในกล่อง **🛠️ สถานะไฟล์ & ระบบ (Debug)** ที่แถบด้านซ้าย "
            "เพื่อเช็กว่าไฟล์ `stress_model.pkl` อยู่ในโฟลเดอร์เดียวกับ `app.py` หรือไม่ "
            "และตรวจสอบว่าได้ใส่ `scikit-learn==1.6.1` ในไฟล์ `requirements.txt` แล้วหรือยัง"
        )
    else:
        with st.form("prediction_form"):
            p1, p2, p3 = st.columns(3)
            with p1:
                in_gender = st.selectbox("เพศ", ["Male", "Female"])
                in_age = st.number_input("อายุ (ปี)", min_value=18, max_value=80, value=30)
                in_occupation = st.selectbox("อาชีพ", sorted(df["Occupation"].unique().tolist()))
                in_sleep_dur = st.slider("ชั่วโมงการนอนต่อวัน", 4.0, 10.0, 7.0, 0.1)
            with p2:
                in_sleep_qual = st.slider("คุณภาพการนอน (1-10)", 1, 10, 7)
                in_activity = st.slider("ระดับกิจกรรมทางกาย (นาที/วัน)", 0, 120, 60)
                in_bmi = st.selectbox("กลุ่ม BMI", ["Normal", "Overweight", "Obese"])
                in_hr = st.number_input("อัตราการเต้นหัวใจขณะพัก (bpm)", 50, 120, 72)
            with p3:
                in_steps = st.number_input("จำนวนก้าวเดินต่อวัน", 1000, 20000, 7000, 500)
                in_disorder = st.selectbox("ภาวะผิดปกติของการนอน", ["None", "Sleep Apnea", "Insomnia"])
                in_bp_sys = st.number_input("ความดันตัวบน (Systolic)", 90, 180, 120)
                in_bp_dia = st.number_input("ความดันตัวล่าง (Diastolic)", 60, 120, 80)

            submitted = st.form_submit_button("ทำนายระดับความเครียด", type="primary")

        if submitted:
            # จัดเตรียม DataFrame ให้ตรงกับคอลัมน์ทั่วไปของ Pipeline
            input_data = pd.DataFrame([{
                "Gender": in_gender,
                "Age": in_age,
                "Occupation": in_occupation,
                "Sleep Duration": in_sleep_dur,
                "Quality of Sleep": in_sleep_qual,
                "Physical Activity Level": in_activity,
                "BMI Category": in_bmi,
                "Blood Pressure": f"{in_bp_sys}/{in_bp_dia}",
                "Heart Rate": in_hr,
                "Daily Steps": in_steps,
                "Sleep Disorder": in_disorder,
                "Systolic": in_bp_sys,
                "Diastolic": in_bp_dia,
            }])

            try:
                # ดึงชื่อคอลัมน์ที่โมเดลต้องการอัตโนมัติ (ถ้ามี)
                if hasattr(model, "feature_names_in_"):
                    required_cols = list(model.feature_names_in_)
                    missing_cols = [c for c in required_cols if c not in input_data.columns]
                    if missing_cols:
                        st.warning(f"คอลัมน์ที่โมเดลต้องการแต่ยังไม่พบในฟอร์ม: {missing_cols}")
                    else:
                        pred = model.predict(input_data[required_cols])[0]
                        st.success(f"ผลการทำนายระดับความเครียด: **{pred}**")
                else:
                    pred = model.predict(input_data)[0]
                    st.success(f"ผลการทำนายระดับความเครียด: **{pred}**")
            except Exception as e:
                st.error(f"ไม่สามารถทำนายได้เนื่องจากโครงสร้างคอลัมน์ไม่ตรงกับโมเดล: {e}")
                if hasattr(model, "feature_names_in_"):
                    st.write("คอลัมน์ที่โมเดลคาดหวัง:", list(model.feature_names_in_))
