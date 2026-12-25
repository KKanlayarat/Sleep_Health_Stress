import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib

# ตั้งค่าหน้าเว็บ
st.set_page_config(
    page_title="Dashboard: วิเคราะห์พฤติกรรม ความเครียด การนอน และสุขภาพ",
    page_icon="🌙",
    layout="wide"
)

# โหลดข้อมูลและโมเดล
@st.cache_data
def load_data():
    df = pd.read_csv("cleaned_sleep_data.csv")
    # ป้องกัน Pandas ตีความคำว่า "None" ในคอลัมน์ Sleep Disorder เป็นค่าว่าง (NaN)
    df["Sleep Disorder"] = df["Sleep Disorder"].fillna("None").astype(str)
    return df

@st.cache_resource
def load_model():
    return joblib.load("stress_model.pkl")

try:
    df = load_data()
except Exception as e:
    st.error(f"ไม่พบไฟล์ cleaned_sleep_data.csv กรุณารัน Colab Notebook (Part 1) เพื่อสร้างไฟล์ก่อน ({e})")
    st.stop()

model = None
try:
    model = load_model()
except Exception as e:
    st.warning("ไม่พบไฟล์ stress_model.pkl (แท็บทำนายความเครียดจะไม่สามารถใช้งานได้จนกว่าจะรัน Colab Part 2 เพื่อบันทึกโมเดล)")

# Header
st.title("🌙 Dashboard: วิเคราะห์พฤติกรรม ความเครียด การนอน และสุขภาพ")
st.markdown("**จัดทำโดย:** นางสาวกัลญารัตน์ ยะตัน (รหัส 056860405604-0) | **รายวิชา:** Data Visualization and Analytics")
st.divider()

# Sidebar Filter
st.sidebar.header("🔍 ตัวกรองข้อมูล (Filters)")

age_min, age_max = int(df["Age"].min()), int(df["Age"].max())
selected_age = st.sidebar.slider("ช่วงอายุ (ปี)", age_min, age_max, (age_min, age_max))

occupations = sorted(df["Occupation"].unique().tolist())
selected_occ = st.sidebar.multiselect("อาชีพ (Occupation)", occupations, default=occupations)

quality_min, quality_max = int(df["Quality of Sleep"].min()), int(df["Quality of Sleep"].max())
selected_quality = st.sidebar.slider("คุณภาพการนอน (1-10)", quality_min, quality_max, (quality_min, quality_max))

activity_min, activity_max = int(df["Physical Activity Level"].min()), int(df["Physical Activity Level"].max())
selected_activity = st.sidebar.slider("กิจกรรมทางกาย (นาที/วัน)", activity_min, activity_max, (activity_min, activity_max))

# กรองข้อมูลตาม Sidebar
filtered_df = df[
    (df["Age"] >= selected_age[0]) & (df["Age"] <= selected_age[1]) &
    (df["Occupation"].isin(selected_occ)) &
    (df["Quality of Sleep"] >= selected_quality[0]) & (df["Quality of Sleep"] <= selected_quality[1]) &
    (df["Physical Activity Level"] >= selected_activity[0]) & (df["Physical Activity Level"] <= selected_activity[1])
]

# สร้าง Tabs
tab1, tab2 = st.tabs(["📊 ภาพรวมและกราฟวิเคราะห์ (Dashboard)", "🤖 จำลองการทำนายความเครียด (Stress Predictor)"])

with tab1:
    if filtered_df.empty:
        st.warning("ไม่พบข้อมูลที่ตรงกับเงื่อนไขตัวกรอง กรุณาปรับตัวกรองใหม่")
    else:
        # KPI Cards
        total_samples = len(filtered_df)
        avg_stress = filtered_df["Stress Level"].mean()
        avg_sleep = filtered_df["Sleep Duration"].mean()
        high_risk_pct = (filtered_df["Stress_Binary"].mean() * 100)

        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        kpi1.metric("จำนวนกลุ่มตัวอย่าง", f"{total_samples:,} คน")
        kpi2.metric("ระดับความเครียดเฉลี่ย", f"{avg_stress:.2f} / 8")
        kpi3.metric("ชั่วโมงการนอนเฉลี่ย", f"{avg_sleep:.2f} ชม.")
        kpi4.metric("% ความเสี่ยงความเครียดสูง", f"{high_risk_pct:.1f}%")

        st.markdown("---")

        # Row 1 Charts
        col1, col2 = st.columns(2)
        with col1:
            fig_box = px.box(
                filtered_df, x="Stress Level", y="Occupation", color="Stress_Group",
                title="การกระจายตัวของระดับความเครียดแยกตามอาชีพ",
                color_discrete_map={"Low-Moderate Stress (3-5)": "#2ECC71", "High Stress (6-8)": "#E74C3C"}
            )
            st.plotly_chart(fig_box, use_container_width=True)

        with col2:
            fig_scatter = px.scatter(
                filtered_df, x="Sleep Duration", y="Stress Level",
                color="Quality of Sleep", size="Physical Activity Level",
                hover_data=["Occupation", "Age", "Sleep Disorder"],
                title="ความสัมพันธ์ระหว่างชั่วโมงการนอน คุณภาพการนอน และความเครียด",
                color_continuous_scale="Viridis"
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

        # Row 2 Charts
        col3, col4 = st.columns(2)
        with col3:
            disorder_counts = filtered_df["Sleep Disorder"].value_counts().reset_index()
            disorder_counts.columns = ["Sleep Disorder", "Count"]
            fig_pie = px.pie(
                disorder_counts, names="Sleep Disorder", values="Count",
                hole=0.45, title="สัดส่วนภาวะความผิดปกติของการนอนหลับ",
                color_discrete_sequence=px.colors.qualitative.Set2
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        with col4:
            corr_cols = ["Age", "Sleep Duration", "Quality of Sleep", "Physical Activity Level", "Stress Level", "Heart Rate", "Daily Steps"]
            corr_mat = filtered_df[corr_cols].corr().round(2)
            fig_heat = px.imshow(
                corr_mat, text_auto=True, aspect="auto",
                color_continuous_scale="RdBu_r", title="Correlation Heatmap (ข้อมูลที่กรองแล้ว)"
            )
            st.plotly_chart(fig_heat, use_container_width=True)

with tab2:
    st.subheader("🤖 จำลองการทำนายความเสี่ยงความเครียดสูง (Stress Level Predictor)")
    st.write("กรอกข้อมูลไลฟ์สไตล์และการนอนของคุณ เพื่อให้โมเดล Random Forest ประเมินความเสี่ยงความเครียด")

    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            p_gender = st.selectbox("เพศ", sorted(df["Gender"].astype(str).unique().tolist()))
            p_age = st.number_input("อายุ (ปี)", min_value=18, max_value=80, value=28)
            p_occ = st.selectbox("อาชีพ", occupations)
            p_bmi = st.selectbox("กลุ่มดัชนีมวลกาย (BMI)", sorted(df["BMI Category"].astype(str).unique().tolist()))
        with c2:
            p_sleep_dur = st.slider("ชั่วโมงการนอนต่อวัน (ชม.)", 4.0, 10.0, 6.5, 0.1)
            p_sleep_qual = st.slider("คุณภาพการนอน (1=แย่มาก, 10=ดีมาก)", 1, 10, 6)
            p_activity = st.slider("กิจกรรมทางกาย (นาที/วัน)", 0, 120, 45)
            p_steps = st.number_input("จำนวนก้าวเดินต่อวัน", min_value=1000, max_value=20000, value=6000, step=500)
        with c3:
            p_hr = st.number_input("อัตราการเต้นหัวใจขณะพัก (bpm)", min_value=50, max_value=120, value=72)
            p_sys = st.number_input("ความดันโลหิตตัวบน (Systolic)", min_value=90, max_value=180, value=120)
            p_dia = st.number_input("ความดันโลหิตตัวล่าง (Diastolic)", min_value=60, max_value=120, value=80)
            p_disorder = st.selectbox("ภาวะผิดปกติของการนอน", sorted(df["Sleep Disorder"].fillna("None").astype(str).unique().tolist()))

        submitted = st.form_submit_button("🔍 ทำนายความเสี่ยงความเครียด")

    if submitted:
        if model is None:
            st.error("ไม่สามารถทำนายได้ เนื่องจากไม่พบไฟล์โมเดล stress_model.pkl")
        else:
            input_data = pd.DataFrame([{
                "Gender": p_gender,
                "Age": p_age,
                "Occupation": p_occ,
                "Sleep Duration": p_sleep_dur,
                "Quality of Sleep": p_sleep_qual,
                "Physical Activity Level": p_activity,
                "BMI Category": p_bmi,
                "Heart Rate": p_hr,
                "Daily Steps": p_steps,
                "Systolic_BP": p_sys,
                "Diastolic_BP": p_dia,
                "Sleep Disorder": p_disorder
            }])
            pred = model.predict(input_data)[0]
            proba = model.predict_proba(input_data)[0]

            if pred == 1:
                st.error(f"⚠️ **ผลการทำนาย: ความเสี่ยงความเครียดสูง (High Stress: ระดับ 6–8)** (ความน่าจะเป็น {proba[1]*100:.1f}%)")
                st.info("💡 **คำแนะนำ:** ควรเพิ่มชั่วโมงการนอนให้ได้อย่างน้อย 7 ชั่วโมง/วัน ลดสิ่งรบกวนก่อนนอน และหาเวลาผ่อนคลายหรือออกกำลังกายสม่ำเสมอ")
            else:
                st.success(f"✅ **ผลการทำนาย: ความเสี่ยงความเครียดต่ำถึงปานกลาง (Low–Moderate Stress: ระดับ 3–5)** (ความน่าจะเป็น {proba[0]*100:.1f}%)")
                st.info("💡 **คำแนะนำ:** รักษาพฤติกรรมการนอนและกิจกรรมทางกายที่สม่ำเสมอต่อไปเพื่อสุขภาพระยะยาว")
