"""
Telecom Customer Churn Prediction — Streamlit App
==================================================
Trains a Random Forest model from telecom_churn.csv
and provides an interactive prediction dashboard.

Run:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, accuracy_score
)

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Telecom Churn Predictor",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600;700&display=swap');

  html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

  .main { background: #0e1117; }

  /* Hero banner */
  .hero {
    background: linear-gradient(135deg, #1a1f2e 0%, #0d1117 50%, #1a1f2e 100%);
    border: 1px solid #2d3748;
    border-radius: 16px;
    padding: 32px 40px;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
  }
  .hero::before {
    content: '';
    position: absolute; top: -50%; left: -50%;
    width: 200%; height: 200%;
    background: radial-gradient(circle at 30% 50%, rgba(99,179,237,0.06) 0%, transparent 60%),
                radial-gradient(circle at 70% 50%, rgba(237,100,166,0.05) 0%, transparent 60%);
    pointer-events: none;
  }
  .hero h1 {
    font-family: 'Space Mono', monospace;
    font-size: 2.2rem; font-weight: 700;
    color: #e2e8f0; margin: 0 0 8px 0;
    letter-spacing: -0.5px;
  }
  .hero p { color: #718096; font-size: 1rem; margin: 0; }
  .hero .accent { color: #63b3ed; }

  /* Metric cards */
  .metric-row { display: flex; gap: 16px; margin-bottom: 24px; flex-wrap: wrap; }
  .metric-card {
    flex: 1; min-width: 140px;
    background: #1a1f2e;
    border: 1px solid #2d3748;
    border-radius: 12px;
    padding: 20px;
    text-align: center;
  }
  .metric-card .val {
    font-family: 'Space Mono', monospace;
    font-size: 2rem; font-weight: 700;
    color: #63b3ed; display: block;
  }
  .metric-card .lbl { color: #718096; font-size: 0.8rem; margin-top: 4px; }

  /* Result cards */
  .result-churn {
    background: linear-gradient(135deg, #2d1515, #1a0d0d);
    border: 2px solid #fc8181;
    border-radius: 16px; padding: 28px; text-align: center;
  }
  .result-safe {
    background: linear-gradient(135deg, #0d2d1a, #071a10);
    border: 2px solid #68d391;
    border-radius: 16px; padding: 28px; text-align: center;
  }
  .result-emoji { font-size: 3rem; display: block; margin-bottom: 12px; }
  .result-label {
    font-family: 'Space Mono', monospace;
    font-size: 1.6rem; font-weight: 700; display: block;
  }
  .result-sub { color: #a0aec0; margin-top: 8px; }

  /* Prob bar */
  .prob-bar-wrap { background: #2d3748; border-radius: 8px; height: 10px; margin: 6px 0; }
  .prob-bar-fill { height: 10px; border-radius: 8px; transition: width 0.5s ease; }

  /* Info box */
  .info-box {
    background: #1a1f2e; border-left: 3px solid #63b3ed;
    border-radius: 8px; padding: 14px 18px; margin: 12px 0;
    color: #a0aec0; font-size: 0.9rem;
  }
  .info-box strong { color: #e2e8f0; }

  /* Section header */
  .sec-header {
    font-family: 'Space Mono', monospace;
    color: #e2e8f0; font-size: 1.1rem;
    border-bottom: 1px solid #2d3748;
    padding-bottom: 8px; margin-bottom: 20px;
  }
  
  /* Tab styling */
  .stTabs [data-baseweb="tab-list"] { gap: 8px; }
  .stTabs [data-baseweb="tab"] {
    background: #1a1f2e; border-radius: 8px;
    border: 1px solid #2d3748; color: #718096;
    padding: 8px 20px;
  }
  .stTabs [aria-selected="true"] {
    background: #2d3748 !important;
    color: #e2e8f0 !important;
    border-color: #63b3ed !important;
  }

  /* Sidebar */
  section[data-testid="stSidebar"] {
    background: #0d1117;
    border-right: 1px solid #2d3748;
  }
  .sidebar-badge {
    background: #1a1f2e; border: 1px solid #2d3748;
    border-radius: 8px; padding: 12px;
    margin-bottom: 12px; text-align: center;
  }
  .sidebar-badge .num { font-family:'Space Mono',monospace; color:#63b3ed; font-size:1.4rem; }
  .sidebar-badge .txt { color:#718096; font-size:0.78rem; }

  div[data-testid="stButton"] > button {
    background: linear-gradient(135deg, #2b6cb0, #2c5282);
    color: white; border: none; border-radius: 10px;
    padding: 12px 32px; font-size: 1rem; font-weight: 600;
    width: 100%; cursor: pointer;
    transition: all 0.2s ease;
    font-family: 'DM Sans', sans-serif;
  }
  div[data-testid="stButton"] > button:hover {
    background: linear-gradient(135deg, #3182ce, #2b6cb0);
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(99,179,237,0.3);
  }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# DATA & MODEL (cached so it only runs once)
# ─────────────────────────────────────────────
FEATURE_COLS = [
    'account_length', 'international_plan', 'voice_mail_plan',
    'number_vmail_messages', 'total_day_minutes', 'total_day_calls',
    'total_day_charge', 'total_eve_minutes', 'total_eve_calls',
    'total_eve_charge', 'total_night_minutes', 'total_night_calls',
    'total_night_charge', 'total_intl_minutes', 'total_intl_calls',
    'total_intl_charge', 'number_customer_service_calls'
]

FEATURE_LABELS = {
    'account_length':               'Account Length (months)',
    'international_plan':           'International Plan (1=Yes, 0=No)',
    'voice_mail_plan':              'Voice Mail Plan (1=Yes, 0=No)',
    'number_vmail_messages':        'Number of Voicemail Messages',
    'total_day_minutes':            'Total Day Minutes',
    'total_day_calls':              'Total Day Calls',
    'total_day_charge':             'Total Day Charge ($)',
    'total_eve_minutes':            'Total Evening Minutes',
    'total_eve_calls':              'Total Evening Calls',
    'total_eve_charge':             'Total Evening Charge ($)',
    'total_night_minutes':          'Total Night Minutes',
    'total_night_calls':            'Total Night Calls',
    'total_night_charge':           'Total Night Charge ($)',
    'total_intl_minutes':           'Total International Minutes',
    'total_intl_calls':             'Total International Calls',
    'total_intl_charge':            'Total International Charge ($)',
    'number_customer_service_calls':'Customer Service Calls',
}

@st.cache_resource(show_spinner="🔬 Training models — please wait …")
def load_and_train():
    df = pd.read_csv("telecom_churn.csv")

    X = df[FEATURE_COLS].copy()
    y = df['class'].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
        "Logistic Regression": LogisticRegression(C=0.001, penalty="l2", max_iter=1000),
        "SVM (Calibrated)":    CalibratedClassifierCV(LinearSVC(max_iter=10000)),
        "KNN (k=6)":           KNeighborsClassifier(n_neighbors=6),
        "Naive Bayes":         GaussianNB(),
    }

    results = {}
    for name, mdl in models.items():
        mdl.fit(X_train, y_train)
        y_pred = mdl.predict(X_test)
        y_prob = mdl.predict_proba(X_test)[:, 1]
        acc  = accuracy_score(y_test, y_pred)
        auc  = roc_auc_score(y_test, y_prob)
        cr   = classification_report(y_test, y_pred, output_dict=True)
        cm   = confusion_matrix(y_test, y_pred)
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        results[name] = dict(
            model=mdl, acc=acc, auc=auc, cr=cr, cm=cm, fpr=fpr, tpr=tpr
        )

    best_model = results["Random Forest"]["model"]
    return df, X, y, X_train, X_test, y_train, y_test, results, best_model


# ─────────────────────────────────────────────
# LOAD
# ─────────────────────────────────────────────
df, X, y, X_train, X_test, y_train, y_test, results, best_model = load_and_train()

total     = len(df)
churned   = int(y.sum())
retained  = total - churned
churn_pct = churned / total * 100
rf_acc    = results["Random Forest"]["acc"]
rf_auc    = results["Random Forest"]["auc"]


# ─────────────────────────────────────────────
# HERO
# ─────────────────────────────────────────────
st.markdown(f"""
<div class="hero">
  <h1>📡 Telecom Churn <span class="accent">Predictor</span></h1>
  <p>Random Forest · {total:,} customers · {len(FEATURE_COLS)} features · AUC {rf_auc:.3f}</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📊 Dataset Summary")
    for num, txt in [
        (f"{total:,}", "Total Customers"),
        (f"{churned:,}", "Churned"),
        (f"{retained:,}", "Retained"),
        (f"{churn_pct:.1f}%", "Churn Rate"),
        (f"{rf_acc*100:.1f}%", "RF Accuracy"),
        (f"{rf_auc:.3f}", "RF AUC Score"),
    ]:
        st.markdown(f"""
        <div class="sidebar-badge">
          <div class="num">{num}</div>
          <div class="txt">{txt}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🧠 Models Compared")
    for name, r in results.items():
        st.markdown(f"**{name}**")
        cols = st.columns(2)
        cols[0].metric("Accuracy", f"{r['acc']*100:.1f}%")
        cols[1].metric("AUC", f"{r['auc']:.3f}")


# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📊  Data Overview", "🔮  Predict Churn", "📈  Model Performance"])


# ══════════════════════════════════
# TAB 1 — DATA OVERVIEW
# ══════════════════════════════════
with tab1:
    # Top metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Customers", f"{total:,}")
    c2.metric("Churned",         f"{churned:,}", f"{churn_pct:.1f}%")
    c3.metric("Retained",        f"{retained:,}")
    c4.metric("Features Used",   len(FEATURE_COLS))

    st.markdown("---")
    col_left, col_right = st.columns(2)

    # Churn Pie
    with col_left:
        st.markdown('<p class="sec-header">Churn Distribution</p>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5, 4))
        fig.patch.set_facecolor('#0e1117')
        ax.set_facecolor('#0e1117')
        wedges, texts, autotexts = ax.pie(
            [retained, churned],
            labels=['Retained', 'Churned'],
            autopct='%1.1f%%',
            colors=['#48BB78', '#FC8181'],
            startangle=140,
            wedgeprops=dict(linewidth=2, edgecolor='#0e1117')
        )
        for t in texts:    t.set_color('#a0aec0')
        for t in autotexts: t.set_color('white'); t.set_fontweight('bold')
        st.pyplot(fig)
        plt.close()

    # Feature importance
    with col_right:
        st.markdown('<p class="sec-header">Top Feature Importances (Random Forest)</p>', unsafe_allow_html=True)
        rf = results["Random Forest"]["model"]
        fi = pd.Series(rf.feature_importances_, index=FEATURE_COLS).sort_values(ascending=True).tail(10)
        fig, ax = plt.subplots(figsize=(5, 4))
        fig.patch.set_facecolor('#0e1117')
        ax.set_facecolor('#0e1117')
        bars = ax.barh(fi.index, fi.values, color='#63b3ed', edgecolor='none')
        ax.set_xlabel('Importance', color='#718096')
        ax.tick_params(colors='#a0aec0', labelsize=8)
        ax.spines[:].set_visible(False)
        ax.set_xlim(0, fi.values.max() * 1.2)
        st.pyplot(fig)
        plt.close()

    st.markdown("---")
    st.markdown('<p class="sec-header">Churn vs Key Features</p>', unsafe_allow_html=True)

    col_a, col_b = st.columns(2)

    # Day charge distribution
    with col_a:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        fig.patch.set_facecolor('#0e1117')
        ax.set_facecolor('#1a1f2e')
        ax.hist(df[df['class']==0]['total_day_charge'], bins=40, alpha=0.7, color='#48BB78', label='Retained', edgecolor='none')
        ax.hist(df[df['class']==1]['total_day_charge'], bins=40, alpha=0.7, color='#FC8181', label='Churned',  edgecolor='none')
        ax.set_xlabel('Total Day Charge ($)', color='#a0aec0', fontsize=9)
        ax.set_ylabel('Count', color='#a0aec0', fontsize=9)
        ax.set_title('Day Charges by Churn Status', color='#e2e8f0', fontsize=10)
        ax.tick_params(colors='#718096', labelsize=8)
        ax.spines[:].set_color('#2d3748')
        ax.legend(fontsize=8, facecolor='#1a1f2e', labelcolor='#a0aec0', edgecolor='#2d3748')
        st.pyplot(fig)
        plt.close()

    # Customer service calls
    with col_b:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        fig.patch.set_facecolor('#0e1117')
        ax.set_facecolor('#1a1f2e')
        cs_churn    = df[df['class']==1]['number_customer_service_calls'].value_counts().sort_index()
        cs_retained = df[df['class']==0]['number_customer_service_calls'].value_counts().sort_index()
        ax.bar(cs_retained.index - 0.2, cs_retained.values, width=0.4, color='#48BB78', alpha=0.8, label='Retained')
        ax.bar(cs_churn.index    + 0.2, cs_churn.values,    width=0.4, color='#FC8181', alpha=0.8, label='Churned')
        ax.set_xlabel('Customer Service Calls', color='#a0aec0', fontsize=9)
        ax.set_ylabel('Count', color='#a0aec0', fontsize=9)
        ax.set_title('Service Calls vs Churn', color='#e2e8f0', fontsize=10)
        ax.tick_params(colors='#718096', labelsize=8)
        ax.spines[:].set_color('#2d3748')
        ax.legend(fontsize=8, facecolor='#1a1f2e', labelcolor='#a0aec0', edgecolor='#2d3748')
        st.pyplot(fig)
        plt.close()

    st.markdown("---")
    st.markdown('<p class="sec-header">Raw Data Sample</p>', unsafe_allow_html=True)
    st.dataframe(df[FEATURE_COLS + ['class']].head(20), use_container_width=True)


# ══════════════════════════════════
# TAB 2 — PREDICTION FORM
# ══════════════════════════════════
with tab2:
    st.markdown("""
    <div class="info-box">
      <strong>How to use:</strong> Fill in the customer details below and click <em>Predict Churn</em>.
      The model will tell you if the customer is likely to leave and with what confidence.
    </div>
    """, unsafe_allow_html=True)

    with st.form("prediction_form"):
        st.markdown('<p class="sec-header">📋 Customer Account Details</p>', unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        with c1:
            account_length = st.number_input("Account Length (months)", min_value=0, max_value=500, value=100, step=1)
            international_plan = st.selectbox("International Plan", options=[0, 1], format_func=lambda x: "Yes" if x else "No")
            voice_mail_plan = st.selectbox("Voice Mail Plan", options=[0, 1], format_func=lambda x: "Yes" if x else "No")
            number_vmail_messages = st.number_input("# Voicemail Messages", min_value=0, max_value=50, value=0, step=1)
            number_customer_service_calls = st.number_input("Customer Service Calls", min_value=0, max_value=20, value=1, step=1)

        with c2:
            st.markdown("**🌞 Day Usage**")
            total_day_minutes = st.number_input("Day Minutes", min_value=0.0, max_value=400.0, value=180.0, step=0.1)
            total_day_calls   = st.number_input("Day Calls",   min_value=0,   max_value=200,   value=100, step=1)
            total_day_charge  = st.number_input("Day Charge ($)", min_value=0.0, max_value=70.0,
                                                value=round(total_day_minutes * 0.17, 2), step=0.01)

            st.markdown("**🌆 Evening Usage**")
            total_eve_minutes = st.number_input("Evening Minutes", min_value=0.0, max_value=400.0, value=200.0, step=0.1)
            total_eve_calls   = st.number_input("Evening Calls",   min_value=0,   max_value=200,   value=100, step=1)
            total_eve_charge  = st.number_input("Evening Charge ($)", min_value=0.0, max_value=40.0,
                                                value=round(total_eve_minutes * 0.085, 2), step=0.01)

        with c3:
            st.markdown("**🌙 Night Usage**")
            total_night_minutes = st.number_input("Night Minutes", min_value=0.0, max_value=400.0, value=200.0, step=0.1)
            total_night_calls   = st.number_input("Night Calls",   min_value=0,   max_value=200,   value=100, step=1)
            total_night_charge  = st.number_input("Night Charge ($)", min_value=0.0, max_value=20.0,
                                                  value=round(total_night_minutes * 0.045, 2), step=0.01)

            st.markdown("**🌍 International Usage**")
            total_intl_minutes = st.number_input("International Minutes", min_value=0.0, max_value=30.0, value=10.0, step=0.1)
            total_intl_calls   = st.number_input("International Calls",   min_value=0,   max_value=20,   value=3, step=1)
            total_intl_charge  = st.number_input("International Charge ($)", min_value=0.0, max_value=10.0,
                                                  value=round(total_intl_minutes * 0.27, 2), step=0.01)

        submitted = st.form_submit_button("🔮  Predict Churn", use_container_width=True)

    # ── Prediction Result ──────────────────────
    if submitted:
        features = np.array([[
            account_length, international_plan, voice_mail_plan,
            number_vmail_messages, total_day_minutes, total_day_calls,
            total_day_charge, total_eve_minutes, total_eve_calls,
            total_eve_charge, total_night_minutes, total_night_calls,
            total_night_charge, total_intl_minutes, total_intl_calls,
            total_intl_charge, number_customer_service_calls
        ]])

        prediction  = best_model.predict(features)[0]
        proba       = best_model.predict_proba(features)[0]
        p_churn     = proba[1]
        p_retain    = proba[0]
        confidence  = max(proba)

        st.markdown("---")
        st.markdown('<p class="sec-header">🎯 Prediction Result</p>', unsafe_allow_html=True)

        res_col, prob_col = st.columns([1, 1])

        with res_col:
            if prediction == 1:
                st.markdown(f"""
                <div class="result-churn">
                  <span class="result-emoji">⚠️</span>
                  <span class="result-label" style="color:#FC8181;">CHURN RISK</span>
                  <p class="result-sub">This customer is likely to leave.<br>
                  Confidence: <strong style="color:#FC8181;">{confidence*100:.1f}%</strong></p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-safe">
                  <span class="result-emoji">✅</span>
                  <span class="result-label" style="color:#68D391;">WILL RETAIN</span>
                  <p class="result-sub">This customer is likely to stay.<br>
                  Confidence: <strong style="color:#68D391;">{confidence*100:.1f}%</strong></p>
                </div>
                """, unsafe_allow_html=True)

        with prob_col:
            st.markdown("**Probability Breakdown**")

            st.markdown(f"🟢 Retain: **{p_retain*100:.1f}%**")
            st.markdown(f"""
            <div class="prob-bar-wrap">
              <div class="prob-bar-fill" style="width:{p_retain*100:.1f}%;background:#48BB78;"></div>
            </div>""", unsafe_allow_html=True)

            st.markdown(f"🔴 Churn: **{p_churn*100:.1f}%**")
            st.markdown(f"""
            <div class="prob-bar-wrap">
              <div class="prob-bar-fill" style="width:{p_churn*100:.1f}%;background:#FC8181;"></div>
            </div>""", unsafe_allow_html=True)

            # Risk gauge (simple bar chart)
            fig, ax = plt.subplots(figsize=(4, 1.5))
            fig.patch.set_facecolor('#0e1117')
            ax.set_facecolor('#0e1117')
            ax.barh(['Retain', 'Churn'], [p_retain, p_churn],
                    color=['#48BB78', '#FC8181'], edgecolor='none', height=0.4)
            ax.set_xlim(0, 1)
            ax.set_xlabel('Probability', color='#718096', fontsize=8)
            ax.tick_params(colors='#a0aec0', labelsize=8)
            ax.spines[:].set_color('#2d3748')
            for i, v in enumerate([p_retain, p_churn]):
                ax.text(v + 0.02, i, f'{v:.1%}', va='center', color='#e2e8f0', fontsize=8)
            st.pyplot(fig)
            plt.close()

        # Key drivers explanation
        st.markdown("---")
        st.markdown('<p class="sec-header">💡 Key Risk Indicators</p>', unsafe_allow_html=True)

        tips = []
        if number_customer_service_calls >= 4:
            tips.append(("🔴 High", "Customer Service Calls",
                         f"{number_customer_service_calls} calls — customers with ≥4 calls churn at much higher rates."))
        if international_plan == 1 and total_intl_charge > 3.5:
            tips.append(("🔴 High", "International Plan + High Charges",
                         "International plan users with high charges are a top churn segment."))
        if total_day_charge > 45:
            tips.append(("🟡 Medium", "High Day Charges",
                         f"${total_day_charge:.2f} — above-average day charges increase churn risk."))
        if voice_mail_plan == 0:
            tips.append(("🟢 Low", "No Voicemail Plan",
                         "Customers without voicemail tend to have slightly higher churn."))
        if not tips:
            tips.append(("🟢 Low", "All Indicators Normal",
                         "No major risk factors detected for this customer profile."))

        for level, factor, detail in tips:
            st.markdown(f"""
            <div class="info-box">
              <strong>{level} Risk — {factor}</strong><br>{detail}
            </div>""", unsafe_allow_html=True)


# ══════════════════════════════════
# TAB 3 — MODEL PERFORMANCE
# ══════════════════════════════════
with tab3:
    st.markdown('<p class="sec-header">Model Comparison</p>', unsafe_allow_html=True)

    # Accuracy table
    perf_df = pd.DataFrame([
        {"Model": n, "Accuracy": f"{r['acc']*100:.2f}%", "AUC": f"{r['auc']:.4f}",
         "Precision (Churn)": f"{r['cr']['1']['precision']:.3f}",
         "Recall (Churn)":    f"{r['cr']['1']['recall']:.3f}",
         "F1 (Churn)":        f"{r['cr']['1']['f1-score']:.3f}"}
        for n, r in results.items()
    ])
    st.dataframe(perf_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    col_roc, col_cm = st.columns(2)

    with col_roc:
        st.markdown('<p class="sec-header">ROC Curves (All Models)</p>', unsafe_allow_html=True)
        palette = ['#63b3ed', '#FC8181', '#68D391', '#F6AD55', '#B794F4']
        fig, ax = plt.subplots(figsize=(6, 5))
        fig.patch.set_facecolor('#0e1117')
        ax.set_facecolor('#1a1f2e')
        for i, (name, r) in enumerate(results.items()):
            ax.plot(r['fpr'], r['tpr'], color=palette[i], lw=2,
                    label=f"{name} (AUC={r['auc']:.3f})")
        ax.plot([0,1],[0,1], '--', color='#4a5568', lw=1)
        ax.set_xlabel('False Positive Rate', color='#a0aec0')
        ax.set_ylabel('True Positive Rate',  color='#a0aec0')
        ax.set_title('ROC Comparison', color='#e2e8f0')
        ax.tick_params(colors='#718096')
        ax.spines[:].set_color('#2d3748')
        ax.legend(fontsize=7.5, facecolor='#1a1f2e', labelcolor='#a0aec0',
                  edgecolor='#2d3748', loc='lower right')
        st.pyplot(fig)
        plt.close()

    with col_cm:
        st.markdown('<p class="sec-header">Confusion Matrix — Random Forest</p>', unsafe_allow_html=True)
        cm = results["Random Forest"]["cm"]
        fig, ax = plt.subplots(figsize=(5, 4))
        fig.patch.set_facecolor('#0e1117')
        ax.set_facecolor('#1a1f2e')
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['Retain','Churn'], yticklabels=['Retain','Churn'],
                    cbar=False, linewidths=0.5, linecolor='#0e1117',
                    annot_kws={'size': 14, 'weight': 'bold'})
        ax.set_xlabel('Predicted', color='#a0aec0', fontsize=10)
        ax.set_ylabel('Actual',    color='#a0aec0', fontsize=10)
        ax.tick_params(colors='#a0aec0', labelsize=9)
        ax.set_title('Confusion Matrix', color='#e2e8f0')
        st.pyplot(fig)
        plt.close()

    st.markdown("---")
    st.markdown('<p class="sec-header">Classification Report — Random Forest</p>', unsafe_allow_html=True)
    cr = results["Random Forest"]["cr"]
    cr_df = pd.DataFrame({
        "Class":     ["Retained (0)", "Churned (1)", "Macro Avg", "Weighted Avg"],
        "Precision": [cr['0']['precision'], cr['1']['precision'], cr['macro avg']['precision'], cr['weighted avg']['precision']],
        "Recall":    [cr['0']['recall'],    cr['1']['recall'],    cr['macro avg']['recall'],    cr['weighted avg']['recall']],
        "F1-Score":  [cr['0']['f1-score'],  cr['1']['f1-score'],  cr['macro avg']['f1-score'],  cr['weighted avg']['f1-score']],
        "Support":   [int(cr['0']['support']), int(cr['1']['support']), '', ''],
    })
    cr_df[['Precision','Recall','F1-Score']] = cr_df[['Precision','Recall','F1-Score']].applymap(lambda x: f"{x:.4f}")
    st.dataframe(cr_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown(f"""
    <div class="info-box">
      <strong>✅ Best Model: Random Forest</strong><br>
      Accuracy <strong>{results['Random Forest']['acc']*100:.2f}%</strong> · 
      AUC <strong>{results['Random Forest']['auc']:.4f}</strong> — 
      outperforms all other models on this dataset.
    </div>""", unsafe_allow_html=True)
