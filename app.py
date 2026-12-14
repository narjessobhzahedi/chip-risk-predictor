import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve, auc

st.set_page_config(page_title="CHIP Risk Predictor AI", layout="wide")

col1, col2, col3 = st.columns([1, 1, 1])
with col2:
    try:
        st.image("logo.png", width=120)
    except:
        st.info("(لوگو پیدا نشد)")

st.markdown("<h1 style='text-align: center; color: #1f77b4;'>🧬 سیستم هوشمند پیش‌بینی خطر CHIP و بیماری‌های قلبی</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>این سیستم با استفاده از مدل‌های یادگیری ماشین و پارامترهای خونی (CBC)، خطر ابتلا به CHIP را در سالمندان پیش‌بینی می‌کند.</p>", unsafe_allow_html=True)
st.markdown("---")

@st.cache_resource
def train_models():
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
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    models = {
        'XGBoost': XGBClassifier(random_state=42, eval_metric='logloss'),
        'Random Forest': RandomForestClassifier(random_state=42),
        'SVM': SVC(probability=True, random_state=42)
    }
    
    results = {}
    plt.figure(figsize=(8, 6))
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        results[name] = {
            'دقت (Accuracy)': accuracy_score(y_test, y_pred),
            'AUC': roc_auc_score(y_test, y_proba)
        }
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        plt.plot(fpr, tpr, lw=2, label=f'{name} (AUC={results[name]["AUC"]:.3f})')
    
    plt.plot([0, 1], [0, 1], '--', color='navy')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves Comparison')
    plt.legend()
    plt.tight_layout()
    plt.savefig('roc_curve_app.png')
    plt.close()
    
    return models['XGBoost'], results, df

with st.spinner('در حال بارگذاری مدل هوش مصنوعی...'):
    best_model, model_results, df_sim = train_models()

st.sidebar.header("📋 اطلاعات بیمار")
age = st.sidebar.slider("Age", 30, 100, 65)
rdw = st.sidebar.slider("RDW (%)", 10.0, 22.0, 14.0, 0.1)
platelets = st.sidebar.slider("Platelets", 50, 500, 250)
mcv = st.sidebar.slider("MCV", 60.0, 120.0, 90.0, 0.1)
wbc = st.sidebar.slider("WBC", 2.0, 20.0, 7.5, 0.1)
hgb = st.sidebar.slider("Hemoglobin", 6.0, 20.0, 14.0, 0.1)
input_df = pd.DataFrame({
    'Age': [age], 'RDW': [rdw], 'Platelets': [platelets],
    'MCV': [mcv], 'WBC': [wbc], 'Hemoglobin': [hgb]
})

prediction_proba = best_model.predict_proba(input_df)[0][1] * 100

st.markdown("### 📊 نتیجه تحلیل هوش مصنوعی")
col_res1, col_res2 = st.columns(2)

with col_res1:
    if prediction_proba > 60:
        st.error(f"⚠️ **خطر بالا**\n\nاحتمال CHIP: **{prediction_proba:.1f}%**")
        st.write("توصیه: ارجاع فوری به متخصص قلب.")
        risk_level = "بالا"
    elif prediction_proba > 30:
        st.warning(f"🟡 **خطر متوسط**\n\nاحتمال CHIP: **{prediction_proba:.1f}%**")
        st.write("توصیه: پیگیری دوره‌ای.")
        risk_level = "متوسط"
    else:
        st.success(f"✅ **خطر پایین**\n\nاحتمال CHIP: **{prediction_proba:.1f}%**")
        st.write("توصیه: بررسی‌های روتین کافی است.")
        risk_level = "پایین"

with col_res2:
    fig, ax = plt.subplots(figsize=(6, 2.5))
    color_val = '#e74c3c' if prediction_proba > 60 else ('#f1c40f' if prediction_proba > 30 else '#2ecc71')
    ax.barh(['Risk'], [prediction_proba], color=color_val)
    ax.set_xlim(0, 100)
    ax.set_xlabel('Probability (%)')
    ax.set_title('CHIP Risk Score')
    st.pyplot(fig)

st.markdown("---")
report_text = f"""
گزارش بالینی - سیستم هوشمند پیش‌بینی CHIP
==========================================
بیمار فرضی:
- سن: {age} سال
- RDW: {rdw} %
- تعداد پلاکت: {platelets}
- MCV: {mcv}
- WBC: {wbc}
- هموگلوبین: {hgb} g/dL

نتیجه پیش‌بینی:
- احتمال CHIP: {prediction_proba:.1f}%
- سطح خطر: {risk_level}
- توصیه: {'ارجاع فوری به متخصص قلب' if prediction_proba > 60 else 'پیگیری دوره‌ای' if prediction_proba > 30 else 'بررسی‌های روتین کافی است'}

توجه: این گزارش صرفاً جنبه پژوهشی دارد.
"""
st.download_button(
    label="📥 دانلود گزارش بالینی",
    data=report_text,
    file_name="CHIP_Clinical_Report.txt",
    mime="text/plain"
)

st.markdown("---")
st.markdown("### 🏆 مقایسه عملکرد مدل‌های هوش مصنوعی")
results_df = pd.DataFrame(model_results).T
results_df.columns = ['دقت (Accuracy)', 'AUC']
results_df = results_df.round(3)
st.table(results_df)
st.markdown("---")
st.markdown("### 📈 نمودار ROC (مقایسه قدرت تشخیص مدل‌ها)")
try:
    st.image('roc_curve_app.png', caption='ROC Curves Comparison')
except:
    st.info("نمودار ROC در پوشه پیدا نشد.")

st.markdown("---")
st.markdown("### 🧠 چرا هوش مصنوعی این تصمیم را گرفت؟ (SHAP)")
explainer = shap.TreeExplainer(best_model)
shap_values = explainer.shap_values(input_df)

fig2, ax2 = plt.subplots(figsize=(8, 3))
shap.bar_plot(shap_values[0], feature_names=input_df.columns, max_display=6, show=False)
plt.tight_layout()
st.pyplot(fig2)

st.markdown("---")
st.markdown("### 🔬 مقایسه با نتایج مطالعات قبلی")
comparison_data = {
    "مطالعه": ["Dunn et al., 2025", "Nandi et al., 2025", "Nandi et al., 2026", "Otieno et al., 2026", "مدل ما (XGBoost)"],
    "AUC": [0.85, 0.90, 0.89, 0.91, model_results['XGBoost']['AUC']]
}
st.table(pd.DataFrame(comparison_data))

st.markdown("---")
st.markdown("### 📊 توزیع سن و RDW در گروه‌های سالم و CHIP+")
fig3, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
df_sim[df_sim['CHIP'] == 0]['Age'].hist(ax=ax1, alpha=0.7, label='Healthy', color='#2ecc71')
df_sim[df_sim['CHIP'] == 1]['Age'].hist(ax=ax1, alpha=0.7, label='CHIP+', color='#e74c3c')
ax1.set_title('Age Distribution')
ax1.legend()

df_sim[df_sim['CHIP'] == 0]['RDW'].hist(ax=ax2, alpha=0.7, label='Healthy', color='#2ecc71')
df_sim[df_sim['CHIP'] == 1]['RDW'].hist(ax=ax2, alpha=0.7, label='CHIP+', color='#e74c3c')
ax2.set_title('RDW Distribution')
ax2.legend()
st.pyplot(fig3)

st.markdown("---")
st.markdown("### ⚠️ محدودیت‌ها و چشم‌انداز آینده")
st.info("""
- این سیستم بر اساس **داده‌های شبیه‌سازی‌شده** طراحی شده است.
- برای استفاده بالینی نیازمند اعتبارسنجی روی بیماران واقعی است.
""")
