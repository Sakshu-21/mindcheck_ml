import streamlit as st
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import warnings
import time
import random
warnings.filterwarnings('ignore')

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MindCheck · Mental Health Predictor",
    page_icon="🧠",
    layout="centered"
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;700&family=DM+Sans:wght@300;400;500&display=swap');

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, [data-testid="stAppViewContainer"] {
    background: #0d0d0d !important;
    color: #f0ece4 !important;
    font-family: 'DM Sans', sans-serif !important;
}

[data-testid="stAppViewContainer"] {
    background: radial-gradient(ellipse at 20% 50%, #1a0a2e 0%, #0d0d0d 60%) !important;
}

[data-testid="stSidebar"] { display: none; }
[data-testid="stToolbar"] { display: none; }
footer { display: none; }
#MainMenu { display: none; }

h1, h2, h3 {
    font-family: 'Playfair Display', serif !important;
}

.stButton > button {
    background: linear-gradient(135deg, #7c3aed, #4f46e5) !important;
    color: white !important;
    border: none !important;
    border-radius: 50px !important;
    padding: 0.75rem 2.5rem !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 1rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.05em !important;
    cursor: pointer !important;
    transition: all 0.3s ease !important;
    width: 100% !important;
    margin-top: 1rem !important;
}

.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(124, 58, 237, 0.5) !important;
}

.stTextInput > div > div > input {
    background: #1a1030 !important;
    border: 1px solid rgba(124,58,237,0.4) !important;
    border-radius: 12px !important;
    color: #f0ece4 !important;
    font-family: 'DM Sans', sans-serif !important;
    padding: 0.75rem 1rem !important;
}

.stTextInput > div > div {
    background: #1a1030 !important;
    border-radius: 12px !important;
}

.stTextInput > div > div > input:focus {
    border-color: #7c3aed !important;
    box-shadow: 0 0 0 2px rgba(124,58,237,0.3) !important;
}

.stTextInput > div > div > input::placeholder {
    color: #7060a0 !important;
    opacity: 1 !important;
}

.stTextInput > div > div > input {
    caret-color: #7c3aed !important;
}

.stSelectbox > div > div {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,255,255,0.15) !important;
    border-radius: 12px !important;
    color: #f0ece4 !important;
}

.stSlider > div { padding: 0.5rem 0; }

label, .stSelectbox label, .stSlider label {
    color: #b8b0c8 !important;
    font-size: 0.9rem !important;
    font-weight: 400 !important;
    letter-spacing: 0.03em !important;
}

div[data-testid="stMarkdownContainer"] p {
    color: #c8c0d8 !important;
}

.card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 20px;
    padding: 2.5rem;
    margin: 1rem 0;
    backdrop-filter: blur(10px);
}

.quote-card {
    background: linear-gradient(135deg, rgba(124,58,237,0.15), rgba(79,70,229,0.1));
    border: 1px solid rgba(124,58,237,0.3);
    border-radius: 16px;
    padding: 1.5rem 2rem;
    margin: 1.5rem 0;
    border-left: 4px solid #7c3aed;
}

.quote-text {
    font-family: 'Playfair Display', serif;
    font-size: 1.1rem;
    font-style: italic;
    color: #e0d8f0 !important;
    line-height: 1.6;
}

.quote-author {
    font-size: 0.85rem;
    color: #9080b0 !important;
    margin-top: 0.5rem;
}

.hero-title {
    font-family: 'Playfair Display', serif;
    font-size: 3rem;
    font-weight: 700;
    background: linear-gradient(135deg, #e0d8f0, #7c3aed);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.2;
    margin-bottom: 0.5rem;
}

.hero-sub {
    font-size: 1.05rem;
    color: #9080b0;
    margin-bottom: 2rem;
    font-weight: 300;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}

.greeting {
    font-family: 'Playfair Display', serif;
    font-size: 1.8rem;
    color: #e0d8f0;
    margin-bottom: 0.3rem;
}

.step-label {
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.15em;
    color: #7c3aed;
    font-weight: 500;
    margin-bottom: 0.5rem;
}

.result-yes {
    background: linear-gradient(135deg, rgba(239,68,68,0.15), rgba(220,38,38,0.08));
    border: 1px solid rgba(239,68,68,0.4);
    border-radius: 20px;
    padding: 2rem;
    text-align: center;
}

.result-no {
    background: linear-gradient(135deg, rgba(16,185,129,0.15), rgba(5,150,105,0.08));
    border: 1px solid rgba(16,185,129,0.4);
    border-radius: 20px;
    padding: 2rem;
    text-align: center;
}

.result-maybe {
    background: linear-gradient(135deg, rgba(245,158,11,0.15), rgba(217,119,6,0.08));
    border: 1px solid rgba(245,158,11,0.4);
    border-radius: 20px;
    padding: 2rem;
    text-align: center;
}

.result-title {
    font-family: 'Playfair Display', serif;
    font-size: 2rem;
    margin-bottom: 0.5rem;
}

.divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(124,58,237,0.4), transparent);
    margin: 2rem 0;
}

.pill {
    display: inline-block;
    background: rgba(124,58,237,0.2);
    border: 1px solid rgba(124,58,237,0.4);
    border-radius: 50px;
    padding: 0.3rem 1rem;
    font-size: 0.8rem;
    color: #b090e0;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 1rem;
}
</style>
""", unsafe_allow_html=True)

# ── Quotes ────────────────────────────────────────────────────────────────────
QUOTES = [
    ("Mental health is not a destination, but a process. It's about how you drive, not where you're going.", "Noam Shpancer"),
    ("You don't have to be positive all the time. It's perfectly okay to feel sad, angry, annoyed, frustrated, scared, or anxious.", "Lori Deschene"),
    ("There is hope, even when your brain tells you there isn't.", "John Green"),
    ("Self-care is not selfish. You cannot serve from an empty vessel.", "Eleanor Brownn"),
    ("It's okay to not be okay — as long as you are not giving up.", "Karen Salmansohn"),
    ("Healing takes time, and asking for help is a courageous step.", "Mariska Hargitay"),
    ("Your present circumstances don't determine where you can go.", "Nido Qubein"),
]

# ── Load & train model ────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    df = pd.read_csv('mental-heath-in-tech-2016_20161114.csv')
    target = 'Do you currently have a mental health disorder?'
    threshold = len(df) * 0.5
    df = df.dropna(thresh=threshold, axis=1)
    for col in df.columns:
        df[col].fillna(df[col].mode()[0], inplace=True)
    for col in df.columns:
        if df[col].dtype == 'object':
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
    X = df.drop(columns=[target])
    y = df[target]
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    return model, X

model, X_template = load_model()

# ── Session state ─────────────────────────────────────────────────────────────
if 'page' not in st.session_state:
    st.session_state.page = 'login'
if 'username' not in st.session_state:
    st.session_state.username = ''
if 'quote' not in st.session_state:
    st.session_state.quote = random.choice(QUOTES)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — LOGIN
# ═══════════════════════════════════════════════════════════════════════════════
if st.session_state.page == 'login':

    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown('<div class="pill">✦ Mental Health Awareness Tool</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-title">MindCheck</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Your personal mental wellness predictor</div>', unsafe_allow_html=True)

    # Quote
    q, a = st.session_state.quote
    st.markdown(f"""
    <div class="quote-card">
        <div class="quote-text">"{q}"</div>
        <div class="quote-author">— {a}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    st.markdown('<div class="step-label">Get Started</div>', unsafe_allow_html=True)
    st.markdown('<div class="greeting">What should we call you?</div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    name = st.text_input("", placeholder="Enter your first name...", label_visibility="collapsed")

    if st.button("Begin Assessment →"):
        if name.strip() == "":
            st.error("Please enter your name to continue.")
        else:
            st.session_state.username = name.strip()
            st.session_state.page = 'assess'
            st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div style='text-align:center; font-size:0.8rem; color:#504060;'>
    🔒 Your responses are private and never stored.<br>
    This tool is for awareness only — not a medical diagnosis.
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — ASSESSMENT
# ═══════════════════════════════════════════════════════════════════════════════
elif st.session_state.page == 'assess':

    name = st.session_state.username
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f'<div class="greeting">Hey, {name} 👋</div>', unsafe_allow_html=True)
    st.markdown("<p style='color:#9080b0; margin-bottom:2rem;'>Answer honestly — there are no right or wrong answers. This takes about 2 minutes.</p>", unsafe_allow_html=True)

    # Random quote at top
    q, a = st.session_state.quote
    st.markdown(f"""
    <div class="quote-card">
        <div class="quote-text">"{q}"</div>
        <div class="quote-author">— {a}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ── Section 1: About You
    st.markdown('<div class="step-label">Section 1 of 3 · About You</div>', unsafe_allow_html=True)
    with st.container():
        age = st.slider("🎂 Your age", 18, 70, 25)
        self_employed = st.selectbox("💼 Are you self-employed?", ["No", "Yes"])
        remote_work = st.selectbox("🏠 Do you work remotely?", ["Sometimes", "Always", "Never"])

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ── Section 2: Workplace
    st.markdown('<div class="step-label">Section 2 of 3 · Your Workplace</div>', unsafe_allow_html=True)
    with st.container():
        tech_company = st.selectbox("💻 Do you work at a tech company?", ["Yes", "No"])
        mental_health_benefits = st.selectbox("🏥 Does your employer provide mental health benefits?", ["Yes", "No", "I don't know"])
        seek_help = st.selectbox("🤝 Does your employer encourage seeking mental health help?", ["Yes", "No", "I don't know"])
        anonymity = st.selectbox("🔒 Is your anonymity protected if you seek help?", ["Yes", "No", "I don't know"])

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ── Section 3: Personal
    st.markdown('<div class="step-label">Section 3 of 3 · Personal</div>', unsafe_allow_html=True)
    with st.container():
        family_history = st.selectbox("🧬 Do you have a family history of mental illness?", ["No", "Yes"])
        work_interfere = st.selectbox("⚡ How often does your mental state interfere with work?", ["Never", "Rarely", "Sometimes", "Often"])
        sought_treatment = st.selectbox("💊 Have you ever sought treatment for a mental health condition?", ["No", "Yes"])

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2 = st.columns([1, 1])
    with col1:
        if st.button("← Back"):
            st.session_state.page = 'login'
            st.rerun()
    with col2:
        if st.button("Analyze My Results →"):
            # Build input
            input_df = X_template.iloc[[0]].copy()
            input_df[:] = 0

            mapping = {
                'Are you self-employed?': 1 if self_employed == "Yes" else 0,
                'Do you work remotely?': {"Always": 0, "Sometimes": 1, "Never": 2}.get(remote_work, 1),
                'Is your employer primarily a tech company/organization?': 1 if tech_company == "Yes" else 0,
                'Do you have a family history of mental illness?': 1 if family_history == "Yes" else 0,
            }
            for col, val in mapping.items():
                if col in input_df.columns:
                    input_df[col] = val

            prediction = model.predict(input_df)[0]
            proba = model.predict_proba(input_df)[0]

            st.session_state.prediction = int(prediction)
            st.session_state.proba = proba.tolist()
            st.session_state.page = 'result'
            st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — RESULTS
# ═══════════════════════════════════════════════════════════════════════════════
elif st.session_state.page == 'result':

    name = st.session_state.username
    prediction = st.session_state.prediction
    proba = st.session_state.proba

    labels = {
        0: ("Maybe", "⚠️", "maybe", "#f59e0b"),
        1: ("Lower Risk", "✅", "no", "#10b981"),
        2: ("Higher Risk", "🚨", "yes", "#ef4444"),
    }
    label, icon, css_class, color = labels[prediction]

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f'<div class="greeting">Your results, {name}</div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown(f"""
    <div class="result-{css_class}">
        <div style="font-size:3rem;">{icon}</div>
        <div class="result-title" style="color:{color};">{label}</div>
        <div style="color:#c0b8d0; font-size:0.95rem; margin-top:0.5rem;">
            Based on your responses
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    if prediction == 2:  # Yes / Higher risk
        st.markdown("""
        <div class="card">
        <p style="color:#e0d8f0; font-size:1rem; line-height:1.7;">
        Your responses suggest you may be experiencing some mental health challenges.
        Remember — recognizing this is the first and most important step. 💜<br><br>
        <b style="color:#f0ece4;">What you can do:</b><br>
        • Talk to a trusted friend, family member, or colleague<br>
        • Consider speaking with a mental health professional<br>
        • Practice small daily self-care rituals<br>
        • Remember: seeking help is a sign of strength, not weakness
        </p>
        </div>
        """, unsafe_allow_html=True)

    elif prediction == 0:  # Maybe
        st.markdown("""
        <div class="card">
        <p style="color:#e0d8f0; font-size:1rem; line-height:1.7;">
        Your responses suggest a moderate level of concern. It's worth paying attention to how you're feeling. 🌤️<br><br>
        <b style="color:#f0ece4;">What you can do:</b><br>
        • Check in with yourself regularly<br>
        • Maintain healthy sleep and exercise habits<br>
        • Don't hesitate to reach out if things get harder<br>
        • Consider journaling or mindfulness practices
        </p>
        </div>
        """, unsafe_allow_html=True)

    else:  # No / Lower risk
        st.markdown("""
        <div class="card">
        <p style="color:#e0d8f0; font-size:1rem; line-height:1.7;">
        Great news — your responses suggest a lower mental health risk right now! 🌱<br><br>
        <b style="color:#f0ece4;">Keep it up by:</b><br>
        • Continuing healthy routines and habits<br>
        • Staying connected with people you care about<br>
        • Being aware of others around you who might need support<br>
        • Checking in with yourself periodically
        </p>
        </div>
        """, unsafe_allow_html=True)

    # Confidence bar
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="step-label">Model Confidence Breakdown</div>', unsafe_allow_html=True)

    conf_labels = ["Maybe", "Lower Risk", "Higher Risk"]
    for i, (lbl, p) in enumerate(zip(conf_labels, proba)):
        pct = round(p * 100, 1)
        bar_color = ["#f59e0b", "#10b981", "#ef4444"][i]
        st.markdown(f"""
        <div style="margin: 0.5rem 0;">
            <div style="display:flex; justify-content:space-between; margin-bottom:4px;">
                <span style="font-size:0.85rem; color:#b0a8c0;">{lbl}</span>
                <span style="font-size:0.85rem; color:#b0a8c0;">{pct}%</span>
            </div>
            <div style="background:rgba(255,255,255,0.08); border-radius:50px; height:8px;">
                <div style="width:{pct}%; background:{bar_color}; border-radius:50px; height:8px; transition:width 1s ease;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # Closing quote
    q, a = random.choice(QUOTES)
    st.markdown(f"""
    <div class="quote-card">
        <div class="quote-text">"{q}"</div>
        <div class="quote-author">— {a}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style='text-align:center; font-size:0.8rem; color:#504060; margin-top:1rem;'>
    ⚠️ This is not a medical diagnosis. Always consult a qualified mental health professional.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("← Start Over"):
        st.session_state.page = 'gulogin'
        st.session_state.quote = random.choice(QUOTES)
        st.rerun()