import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
from xgboost import XGBClassifier

# ==========================================
# 1. تنظیمات صفحه (طراحی حرفه‌ای)
# ==========================================
st.set_page_config(page_title="CHIP Risk Predictor AI", page_icon="🧬", layout="wide")

st.markdown("""
    <style>
    .big-font { font-size:30px !important; font-weight: bold; color: #1f77b4; }
    .stButton>button { width: 100%; height: 50px; font-size: 20px; }
    </style>
    """, unsafe_allow_html=True)

st.markdown('<p class="big-font">🧬 سیستم هوشمند پیش‌بینی خطر CHIP و بیماری‌های قلبی</p>', unsafe_allow_html=True)
st.write("این سیستم با استفاده از مدل **XGBoost** و پارامترهای خونی (CBC)، خطر ابتلا به CHIP را در سالمندان پیش‌بینی می‌کند.")
st.markdown("---")

# ==========================================
# 2. آموزش مدل (کش شده برای سرعت بالا)
# ==========================================
@st.cache_resource
def train_model():
    np.random.seed(42)
    n_patients = 20000
    n_chip = int(n_patients * 0.15)
    n_healthy = n_patients - n_chip
    
    def add_noise(data, noise_level=0.03):
        return data + np.random.normal(0, noise_level * np.mean(data), len(data))
    
    df = pd.DataFrame({
        'Age': add_noise(np.concatenate([np.random.normal(55, 10, n_healthy), np.random.normal(68, 8, n_chip)]), 0.01),
        'RDW': add_noise(np.concatenate([np.random.normal(13.2, 0.8, n_healthy), np.random.normal(15.0, 1.3, n_chip)]), 0.02),
        'Platelets': add_noise(np.concatenate([np.random.normal(260, 45, n_healthy), np.random.normal(210, 60, n_chip)]), 0.05),
        'MCV': add_noise(np.concatenate([np.random.normal(90, 4, n_healthy), np.random.normal(93, 5, n_chip)]), 0.02),
        'WBC': add_noise(np.concatenate([np.random.normal(7.5, 1.5, n_healthy), np.random.normal(8.5, 2.0, n_chip)]), 0.05),
        'Hemoglobin': add_noise(np.concatenate([np.random.normal(14.5, 1.2, n_healthy), np.random.normal(13.0, 1.5, n_chip)]), 0.03),
        'CHIP': np.concatenate([np.zeros(n_healthy), np.ones(n_chip)]).astype(int)
    })
    
    X = df.drop('CHIP', axis=1)
    y = df['CHIP']
    model = XGBClassifier(random_state=42, eval_metric='logloss')
    model.fit(X, y)
    return model

with st.spinner('در حال بارگذاری مدل هوش مصنوعی...'):
    model = train_model()

# ==========================================
# 3. رابط کاربری (اسلایدرها)
# ==========================================
st.sidebar.header("📋 اطلاعات بیمار")
st.sidebar.write("مقادیر را تنظیم کنید:")

age = st.sidebar.slider("سن (Age)", 30, 100, 65)
rdw = st.sidebar.slider("RDW (%)", 10.0, 22.0, 14.0, 0.1)
platelets = st.sidebar.slider("تعداد پلاکت (Platelets)", 50, 500, 250)
mcv = st.sidebar.slider("MCV", 60.0, 120.0, 90.0, 0.1)
wbc = st.sidebar.slider("گلبول سفید (WBC)", 2.0, 20.0, 7.5, 0.1)
hgb = st.sidebar.slider("هموگلوبین (Hemoglobin)", 6.0, 20.0, 14.0, 0.1)

# ==========================================
# 4. پیش‌بینی در لحظه (Real-time)
# ==========================================
input_df = pd.DataFrame({
    'Age': [age], 'RDW': [rdw], 'Platelets': [platelets],
    'MCV': [mcv], 'WBC': [wbc], 'Hemoglobin': [hgb]
})

prediction_proba = model.predict_proba(input_df)[0][1] * 100

st.markdown("### 📊 نتیجه تحلیل هوش مصنوعی")
col1, col2 = st.columns(2)

with col1:
    if prediction_proba > 60:
        st.error(f"⚠️ **خطر بالا**\n\nاحتمال CHIP: **{prediction_proba:.1f}%**")
        st.write("توصیه: ارجاع فوری به متخصص قلب و انجام تست‌های تکمیلی.")
    elif prediction_proba > 30:
        st.warning(f"🟡 **خطر متوسط**\n\nاحتمال CHIP: **{prediction_proba:.1f}%**")
        st.write("توصیه: پیگیری دوره‌ای و بررسی پارامترهای خونی.")
    else:
        st.success(f"✅ **خطر پایین**\n\nاحتمال CHIP: **{prediction_proba:.1f}%**")
        st.write("توصیه: وضعیت مطلوب است. بررسی‌های روتین کافی است.")

with col2:
    # یک نمودار ساده برای نمایش درصد
    fig, ax = plt.subplots(figsize=(6, 2))
    ax.barh(['Risk'], [prediction_proba], color='#e74c3c' if prediction_proba > 60 else '#f1c40f' if prediction_proba > 30