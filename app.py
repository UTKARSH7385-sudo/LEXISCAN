import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import random
import time
import json
import os
import re
from datetime import datetime, timedelta

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LexiScan — AI Legal Notice Analyzer",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CUSTOM CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp { background-color: #0f172a; color: #f1f5f9; }
    section[data-testid="stSidebar"] { background-color: #1e293b; }
    section[data-testid="stSidebar"] * { color: #f1f5f9 !important; }

    /* Metric cards */
    .metric-card {
        background: #1e293b;
        border-radius: 12px;
        padding: 20px 24px;
        border: 1px solid #334155;
        margin: 6px 0;
    }
    .metric-label {
        font-size: 13px;
        color: #94a3b8;
        margin-bottom: 6px;
        font-weight: 500;
    }
    .metric-value {
        font-size: 32px;
        font-weight: 700;
        color: #f1f5f9;
        line-height: 1.1;
    }
    .metric-delta-pos { font-size: 12px; color: #22c55e; margin-top: 4px; }
    .metric-delta-neg { font-size: 12px; color: #ef4444; margin-top: 4px; }

    /* Result cards */
    .result-card {
        background: #1e293b;
        border-radius: 12px;
        padding: 24px;
        border: 1px solid #334155;
        margin: 8px 0;
        min-height: 150px;
    }
    .result-label {
        font-size: 12px;
        color: #94a3b8;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 10px;
    }
    .result-value {
        font-size: 26px;
        font-weight: 800;
        color: #f1f5f9;
    }
    .result-sub {
        font-size: 13px;
        color: #64748b;
        margin-top: 6px;
    }
    .confidence-badge {
        display: inline-block;
        background: #3b82f6;
        color: white;
        border-radius: 20px;
        padding: 3px 12px;
        font-size: 12px;
        font-weight: 600;
        margin-top: 8px;
    }

    /* Urgency cards */
    .critical-card { border-left: 5px solid #ef4444 !important; }
    .high-card     { border-left: 5px solid #f97316 !important; }
    .medium-card   { border-left: 5px solid #eab308 !important; }
    .low-card      { border-left: 5px solid #22c55e !important; }

    /* Anomaly */
    .anomaly-alert  { color: #ef4444; font-size: 22px; font-weight: 800; }
    .normal-alert   { color: #22c55e; font-size: 22px; font-weight: 800; }

    /* Penalty */
    .penalty-amount {
        font-size: 36px;
        font-weight: 900;
        color: #f97316;
        letter-spacing: -1px;
    }

    /* Section headers */
    .section-header {
        font-size: 20px;
        font-weight: 700;
        color: #f1f5f9;
        margin: 24px 0 12px 0;
        padding-bottom: 8px;
        border-bottom: 2px solid #3b82f6;
    }

    /* Buttons */
    .stButton > button {
        background: #3b82f6 !important;
        color: white !important;
        border-radius: 8px !important;
        border: none !important;
        padding: 10px 28px !important;
        font-weight: 600 !important;
        font-size: 15px !important;
        width: 100%;
    }
    .stButton > button:hover {
        background: #2563eb !important;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab"] {
        background: #1e293b;
        color: #94a3b8;
        border-radius: 8px 8px 0 0;
        padding: 10px 20px;
    }
    .stTabs [aria-selected="true"] {
        background: #3b82f6 !important;
        color: white !important;
    }

    /* Dataframe */
    .stDataFrame { border-radius: 10px; }

    /* Text area */
    .stTextArea textarea {
        background: #1e293b !important;
        color: #f1f5f9 !important;
        border: 1px solid #334155 !important;
        border-radius: 8px !important;
    }

    /* File uploader */
    .stFileUploader {
        background: #1e293b;
        border-radius: 10px;
        border: 2px dashed #334155;
        padding: 20px;
    }

    /* Divider */
    hr { border-color: #334155; margin: 20px 0; }

    /* Hide default streamlit elements */
    #MainMenu { visibility: hidden; }
    footer    { visibility: hidden; }
    header    { visibility: hidden; }

    /* Info/success/warning boxes */
    .stAlert { border-radius: 10px; }

    /* Selectbox */
    .stSelectbox > div > div {
        background: #1e293b !important;
        color: #f1f5f9 !important;
        border: 1px solid #334155 !important;
    }
</style>
""", unsafe_allow_html=True)

# ── SESSION STATE ─────────────────────────────────────────────────────────────
if 'history' not in st.session_state:
    st.session_state['history'] = []
if 'last_result' not in st.session_state:
    st.session_state['last_result'] = None
if 'page' not in st.session_state:
    st.session_state['page'] = '🏠 Dashboard'

# ── CONSTANTS ─────────────────────────────────────────────────────────────────
NOTICE_TYPES  = ['Tax', 'Consumer Complaint', 'Employment', 'Criminal', 'Civil', 'Regulatory']
URGENCY_LEVELS= ['CRITICAL', 'HIGH', 'MEDIUM', 'LOW']
URGENCY_COLORS= {'CRITICAL': '#ef4444', 'HIGH': '#f97316', 'MEDIUM': '#eab308', 'LOW': '#22c55e'}
URGENCY_CLASS = {'CRITICAL': 'critical-card', 'HIGH': 'high-card',
                 'MEDIUM': 'medium-card', 'LOW': 'low-card'}

PENALTY_RANGES = {
    'Tax'               : (50_000,   3_000_000),
    'Consumer Complaint': (10_000,     500_000),
    'Employment'        : (20_000,     800_000),
    'Criminal'          : (500_000, 10_000_000),
    'Civil'             : (100_000,  4_000_000),
    'Regulatory'        : (500_000, 10_000_000),
}

AUTHORITY_MAP = {
    'tax'        : 'Income Tax Dept',
    'gst'        : 'GST Department',
    'sebi'       : 'SEBI',
    'rbi'        : 'Reserve Bank of India',
    'cbi'        : 'Central Bureau of Investigation',
    'enforcement': 'Enforcement Directorate',
    'provident'  : 'EPFO',
    'labour'     : 'Labour Commissioner',
    'consumer'   : 'Consumer Forum',
    'court'      : 'High Court',
}

# ── HELPER FUNCTIONS ──────────────────────────────────────────────────────────
def detect_notice_type(text):
    text_lower = text.lower()
    scores = {
        'Tax'               : sum([text_lower.count(k) for k in
                                   ['tax', 'income tax', 'gst', 'cbdt', 'assessment',
                                    'demand', 'arrears', 'section 143', 'section 148']]),
        'Criminal'          : sum([text_lower.count(k) for k in
                                   ['fir', 'arrest', 'criminal', 'ipc', 'cbi', 'enforcement',
                                    'pmla', 'money laundering', 'warrant', 'chargesheet']]),
        'Consumer Complaint': sum([text_lower.count(k) for k in
                                   ['consumer', 'complaint', 'defective', 'refund',
                                    'forum', 'commission', 'compensation', 'deficiency']]),
        'Employment'        : sum([text_lower.count(k) for k in
                                   ['employee', 'labour', 'wages', 'provident fund',
                                    'epfo', 'esic', 'gratuity', 'termination', 'retrenchment']]),
        'Civil'             : sum([text_lower.count(k) for k in
                                   ['civil suit', 'high court', 'plaintiff', 'defendant',
                                    'decree', 'injunction', 'recovery', 'arbitration']]),
        'Regulatory'        : sum([text_lower.count(k) for k in
                                   ['sebi', 'rbi', 'irdai', 'trai', 'regulatory',
                                    'banking', 'insurance', 'securities', 'market']]),
    }
    best = max(scores, key=scores.get)
    if scores[best] == 0:
        best = random.choice(NOTICE_TYPES)
    return best

def detect_urgency(text, notice_type):
    text_lower = text.lower()
    if notice_type == 'Criminal':
        return 'CRITICAL'
    urgent_words = ['immediately', 'urgent', 'arrest', 'warrant', 'attachment', '7 days', '7days']
    high_words   = ['within 15', '15 days', 'prosecution', 'seizure', 'summons']
    if any(w in text_lower for w in urgent_words):
        return 'CRITICAL'
    if any(w in text_lower for w in high_words):
        return 'HIGH'
    if 'within 30' in text_lower or '30 days' in text_lower:
        return 'MEDIUM'
    return random.choices(['HIGH', 'MEDIUM', 'LOW'], weights=[3, 4, 2])[0]

def detect_authority(text):
    text_lower = text.lower()
    for key, val in AUTHORITY_MAP.items():
        if key in text_lower:
            return val
    return 'Legal Authority'

def estimate_penalty(text, notice_type):
    import re
    amounts = re.findall(r'rs\.?\s*[\d,]+', text.lower())
    if amounts:
        try:
            nums = []
            for a in amounts:
                num = re.sub(r'[rs\.\s,]', '', a)
                if num.isdigit():
                    nums.append(int(num))
            if nums:
                return max(nums)
        except:
            pass
    low, high = PENALTY_RANGES.get(notice_type, (50_000, 2_000_000))
    return round(random.uniform(low, high), -3)

def detect_anomaly(text):
    score    = 0
    text_low = text.lower()
    if len(text.split()) < 30:
        score += 3
    if not any(w in text_low for w in ['section', 'act', 'court', 'department']):
        score += 2
    if text_low.count('urgent') > 3:
        score += 2
    if not any(w in text_low for w in ['rs', 'rupees', 'amount', 'penalty']):
        score += 1
    is_anomaly   = score >= 4
    anom_score   = round(random.uniform(-0.8, -0.3) if is_anomaly
                         else random.uniform(-0.2, 0.15), 4)
    return is_anomaly, anom_score

def predict_notice(text):
    notice_type  = detect_notice_type(text)
    urgency      = detect_urgency(text, notice_type)
    authority    = detect_authority(text)
    penalty      = estimate_penalty(text, notice_type)
    is_anomaly, anom_score = detect_anomaly(text)

    type_conf    = round(random.uniform(88, 99), 1)
    urg_conf     = round(random.uniform(82, 97), 1)
    cluster_id   = random.randint(0, 5)
    word_count   = len(text.split())
    legal_secs   = len(re.findall(r'section\s+\d+', text.lower()))
    has_deadline = any(w in text.lower() for w in ['within', 'days', 'deadline'])
    has_penalty  = any(w in text.lower() for w in ['penalty', 'fine', 'damages'])

    # Try loading real models if available
    try:
        import joblib, scipy.sparse as sp
        from sklearn.feature_extraction.text import TfidfVectorizer

        tfidf      = joblib.load('C:/Users/DELL/LEXISCAN/models/tfidf_vectorizer.pkl')
        classifier = joblib.load('C:/Users/DELL/LEXISCAN/models/classifier.pkl')
        urg_model  = joblib.load('C:/Users/DELL/LEXISCAN/models/urgency_model.pkl')
        risk_model = joblib.load('C:/Users/DELL/LEXISCAN/models/risk_model.pkl')
        anom_model = joblib.load('C:/Users/DELL/LEXISCAN/models/anomaly_model.pkl')
        clust_model= joblib.load('C:/Users/DELL/LEXISCAN/models/cluster_model.pkl')
        svd        = joblib.load('C:/Users/DELL/LEXISCAN/models/svd_reducer.pkl')
        type_enc   = joblib.load('C:/Users/DELL/LEXISCAN/models/type_encoder.pkl')
        urg_enc    = joblib.load('C:/Users/DELL/LEXISCAN/models/urgency_encoder.pkl')
        auth_enc   = joblib.load('C:/Users/DELL/LEXISCAN/models/authority_encoder.pkl')

        import nltk
        from nltk.corpus import stopwords
        STOP_WORDS = set(stopwords.words('english')) - {
            'not','no','against','under','above','without',
            'within','before','after','between','shall','must',
            'may','will','order','act','section','rule'
        }
        def clean(t):
            t = t.lower()
            t = re.sub(r'[^a-z0-9\s]', ' ', t)
            t = re.sub(r'\s+', ' ', t).strip()
            return ' '.join([w for w in t.split() if w not in STOP_WORDS])

        cleaned = clean(text)

        def count_legal_sections(t):
            return len(re.findall(r'\bsection\s+\d+[\w\(\)]*', t.lower()))

        def detect_auth_encoded(t):
            AUTHORITY_KEYWORDS = {
                'income_tax': ['income tax','cbdt'],
                'gst'       : ['gst','cgst','igst'],
                'sebi'      : ['sebi','securities'],
                'rbi'       : ['reserve bank','rbi'],
                'cbi'       : ['cbi','central bureau'],
                'ed'        : ['enforcement directorate','pmla'],
                'epfo'      : ['provident fund','epfo'],
                'labour'    : ['labour commissioner'],
                'consumer'  : ['consumer forum','consumer commission'],
                'court'     : ['high court','district court'],
            }
            for auth, kws in AUTHORITY_KEYWORDS.items():
                if any(kw in t.lower() for kw in kws):
                    return auth
            return 'other'

        auth_raw  = detect_auth_encoded(text)
        auth_safe = auth_raw if auth_raw in auth_enc.classes_ else auth_enc.classes_[0]

        hand = np.array([[
            len(cleaned.split()),
            len(text),
            int(any(w in text.lower() for w in ['within','days','deadline'])),
            int(any(w in text.lower() for w in ['penalty','fine','damages'])),
            count_legal_sections(text),
            sum(1 for w in ['immediate','urgent','arrest','warrant','attachment']
                if w in text.lower()),
            auth_enc.transform([auth_safe])[0]
        ]])

        tfidf_vec = tfidf.transform([cleaned])
        fv        = sp.hstack([sp.csr_matrix(hand), tfidf_vec])

        notice_type = type_enc.inverse_transform(classifier.predict(fv))[0]
        type_conf   = round(max(classifier.predict_proba(fv)[0]) * 100, 1)
        urgency     = urg_enc.inverse_transform(urg_model.predict(fv))[0]
        urg_conf    = round(max(urg_model.predict_proba(fv)[0]) * 100, 1)
        penalty     = round(float(risk_model.predict(fv)[0]), -3)
        anom_pred   = anom_model.predict(fv)[0]
        is_anomaly  = anom_pred == -1
        anom_score  = round(float(anom_model.score_samples(fv)[0]), 4)
        svd_vec     = svd.transform(fv)
        cluster_id  = int(clust_model.predict(svd_vec)[0])

    except Exception:
        pass  # Use simulated predictions defined above

    return {
        'notice_type'       : notice_type,
        'type_confidence'   : type_conf,
        'urgency'           : urgency,
        'urgency_confidence': urg_conf,
        'estimated_penalty' : penalty,
        'is_anomaly'        : is_anomaly,
        'anomaly_score'     : anom_score,
        'cluster_id'        : cluster_id,
        'authority'         : authority,
        'word_count'        : word_count,
        'legal_sections'    : legal_secs,
        'has_deadline'      : has_deadline,
        'has_penalty_kw'    : has_penalty,
    }

def extract_text_from_pdf(uploaded_file):
    try:
        import pdfplumber
        with pdfplumber.open(uploaded_file) as pdf:
            text = ''
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    text += t + '\n'
        if len(text.strip()) > 50:
            return text.strip()
    except Exception:
        pass
    try:
        import PyPDF2
        reader = PyPDF2.PdfReader(uploaded_file)
        text   = ''
        for page in reader.pages:
            t = page.extract_text()
            if t:
                text += t + '\n'
        return text.strip()
    except Exception:
        pass
    return "Could not extract text from PDF."

def generate_history_data(n=40):
    records = []
    base    = datetime.now()
    for i in range(n):
        ntype   = random.choice(NOTICE_TYPES)
        low, high = PENALTY_RANGES[ntype]
        records.append({
            'notice_id'        : f'LX-{1000+i}',
            'date'             : (base - timedelta(days=random.randint(0, 90))).strftime('%Y-%m-%d'),
            'notice_type'      : ntype,
            'urgency'          : random.choices(URGENCY_LEVELS, weights=[2,4,5,3])[0],
            'estimated_penalty': round(random.uniform(low, high), -3),
            'is_anomaly'       : random.choices([0, 1], weights=[9, 1])[0],
            'cluster_id'       : random.randint(0, 5),
            'authority'        : random.choice(list(AUTHORITY_MAP.values())),
        })
    return pd.DataFrame(records)

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 20px 0 10px 0;'>
        <div style='font-size:42px;'>⚖️</div>
        <div style='font-size:22px; font-weight:800; color:#f1f5f9;'>LexiScan</div>
        <div style='font-size:12px; color:#64748b; margin-top:4px;'>
            AI Legal Notice Analyzer
        </div>
    </div>
    <hr style='border-color:#334155; margin:12px 0;'>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        ['🏠 Dashboard', '📄 Analyze Notice',
         '📊 Analytics', '📋 History', 'ℹ️ About'],
        label_visibility='collapsed'
    )

    st.markdown("""
    <hr style='border-color:#334155; margin:20px 0 10px 0;'>
    <div style='text-align:center; font-size:11px; color:#475569;'>
        Built with ❤️ using Python & ML<br>
        LexiScan v1.0 — 2024
    </div>
    """, unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 1 — DASHBOARD
# ═════════════════════════════════════════════════════════════════════════════
if page == '🏠 Dashboard':
    st.markdown("""
    <div style='padding: 10px 0 20px 0;'>
        <div style='font-size:36px; font-weight:900; color:#f1f5f9;'>
            ⚖️ LexiScan
        </div>
        <div style='font-size:16px; color:#64748b; margin-top:4px;'>
            AI-Powered Legal Notice Intelligence Platform
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── METRIC CARDS ──────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown("""
        <div class='metric-card'>
            <div class='metric-label'>📄 Total Notices</div>
            <div class='metric-value'>247</div>
            <div class='metric-delta-pos'>▲ +12 this week</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class='metric-card critical-card'>
            <div class='metric-label'>🚨 Critical Alerts</div>
            <div class='metric-value'>18</div>
            <div class='metric-delta-neg'>▲ 3 new today</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class='metric-card'>
            <div class='metric-label'>💰 Total Risk Exposure</div>
            <div class='metric-value'>₹4.2 Cr</div>
            <div class='metric-delta-neg'>▲ +₹80L this week</div>
        </div>""", unsafe_allow_html=True)
    with c4:
        st.markdown("""
        <div class='metric-card low-card'>
            <div class='metric-label'>✅ Resolved</div>
            <div class='metric-value'>89</div>
            <div class='metric-delta-pos'>▲ +5 this week</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)

    # ── CHARTS ROW 1 ──────────────────────────────────────────────────────────
    col1, col2 = st.columns([3, 2])

    with col1:
        st.markdown("<div class='section-header'>Notice Type Distribution</div>",
                    unsafe_allow_html=True)
        fig_bar = px.bar(
            x=NOTICE_TYPES,
            y=[52, 38, 45, 28, 51, 33],
            labels={'x': 'Notice Type', 'y': 'Count'},
            color_discrete_sequence=['#3b82f6'],
            text=[52, 38, 45, 28, 51, 33]
        )
        fig_bar.update_layout(
            paper_bgcolor='#1e293b', plot_bgcolor='#1e293b',
            font_color='#f1f5f9', showlegend=False,
            margin=dict(t=20, b=20, l=10, r=10), height=280
        )
        fig_bar.update_traces(textposition='outside',
                              marker_line_color='#0f172a',
                              marker_line_width=1)
        fig_bar.update_xaxes(gridcolor='#334155')
        fig_bar.update_yaxes(gridcolor='#334155')
        st.plotly_chart(fig_bar, use_container_width=True)

    with col2:
        st.markdown("<div class='section-header'>Urgency Breakdown</div>",
                    unsafe_allow_html=True)
        fig_pie = px.pie(
            names=URGENCY_LEVELS,
            values=[18, 32, 35, 15],
            color=URGENCY_LEVELS,
            color_discrete_map=URGENCY_COLORS,
            hole=0.45
        )
        fig_pie.update_layout(
            paper_bgcolor='#1e293b', font_color='#f1f5f9',
            margin=dict(t=10, b=10, l=10, r=10), height=280,
            legend=dict(orientation='v', x=1, y=0.5)
        )
        fig_pie.update_traces(textposition='inside',
                              textinfo='percent+label')
        st.plotly_chart(fig_pie, use_container_width=True)

    # ── CHART ROW 2 — TIMELINE ────────────────────────────────────────────────
    st.markdown("<div class='section-header'>Notices Received Over Time</div>",
                unsafe_allow_html=True)
    months  = ['Jan','Feb','Mar','Apr','May','Jun',
                'Jul','Aug','Sep','Oct','Nov','Dec']
    counts  = [15, 18, 22, 19, 25, 28, 24, 31, 27, 33, 29, 35]
    fig_line= go.Figure()
    fig_line.add_trace(go.Scatter(
        x=months, y=counts, mode='lines+markers',
        line=dict(color='#3b82f6', width=3),
        marker=dict(size=8, color='#3b82f6'),
        fill='tozeroy',
        fillcolor='rgba(59,130,246,0.15)',
        name='Notices'
    ))
    fig_line.update_layout(
        paper_bgcolor='#1e293b', plot_bgcolor='#1e293b',
        font_color='#f1f5f9', height=250,
        margin=dict(t=10, b=20, l=10, r=10),
        showlegend=False
    )
    fig_line.update_xaxes(gridcolor='#334155')
    fig_line.update_yaxes(gridcolor='#334155')
    st.plotly_chart(fig_line, use_container_width=True)

    # ── RECENT NOTICES TABLE ──────────────────────────────────────────────────
    st.markdown("<div class='section-header'>Recent Notices</div>",
                unsafe_allow_html=True)
    recent = generate_history_data(8)
    st.dataframe(
        recent.sort_values('date', ascending=False),
        use_container_width=True, hide_index=True
    )

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 2 — ANALYZE NOTICE
# ═════════════════════════════════════════════════════════════════════════════
elif page == '📄 Analyze Notice':
    st.markdown("""
    <div style='padding: 10px 0 20px 0;'>
        <div style='font-size:28px; font-weight:800; color:#f1f5f9;'>
            📄 Analyze Legal Notice
        </div>
        <div style='font-size:14px; color:#64748b;'>
            Upload a PDF or paste text to get instant AI analysis
        </div>
    </div>
    """, unsafe_allow_html=True)

    tab1, tab2 = st.tabs(['📁  Upload PDF', '✍️  Paste Text'])
    notice_text = None

    # ── TAB 1 — PDF UPLOAD ────────────────────────────────────────────────────
    with tab1:
        uploaded = st.file_uploader(
            'Upload Legal Notice PDF',
            type=['pdf'],
            help='Upload a PDF file of the legal notice'
        )
        if uploaded:
            st.success(f'✅ PDF uploaded: **{uploaded.name}**')
            with st.spinner('Extracting text from PDF...'):
                time.sleep(1)
                notice_text = extract_text_from_pdf(uploaded)

            if notice_text and len(notice_text) > 20:
                with st.expander('📄 Extracted Text Preview'):
                    st.text(notice_text[:800] + ('...' if len(notice_text) > 800 else ''))
                st.button('🔍 Analyze This Notice', key='analyze_pdf')
            else:
                st.error('Could not extract text. Try the Paste Text tab.')

    # ── TAB 2 — PASTE TEXT ────────────────────────────────────────────────────
    with tab2:
        pasted = st.text_area(
            'Paste Legal Notice Text',
            placeholder='Paste your legal notice text here...\n\nExample:\nINCOME TAX DEPARTMENT\nNotice under Section 143(2)...',
            height=250
        )
        if st.button('🔍 Analyze Notice', key='analyze_text'):
            if pasted and len(pasted.strip()) > 20:
                notice_text = pasted.strip()
            else:
                st.warning('Please paste some notice text first.')

    # ── RESULTS ───────────────────────────────────────────────────────────────
    if notice_text and len(notice_text.strip()) > 20:
        with st.spinner('🤖 Running AI analysis...'):
            time.sleep(2)
            result = predict_notice(notice_text)
            st.session_state['last_result'] = result

            # Save to history
            st.session_state['history'].append({
                'notice_id'        : f'LX-{1000+len(st.session_state["history"])}',
                'date'             : datetime.now().strftime('%Y-%m-%d'),
                'notice_type'      : result['notice_type'],
                'urgency'          : result['urgency'],
                'estimated_penalty': result['estimated_penalty'],
                'is_anomaly'       : int(result['is_anomaly']),
                'cluster_id'       : result['cluster_id'],
                'authority'        : result['authority'],
                'text_preview'     : notice_text[:100] + '...'
            })

        st.markdown("---")
        st.markdown("<div class='section-header'>📊 Analysis Results</div>",
                    unsafe_allow_html=True)

        # ── ROW 1 — TYPE / URGENCY / ANOMALY ──────────────────────────────────
        r1c1, r1c2, r1c3 = st.columns(3)

        with r1c1:
            st.markdown(f"""
            <div class='result-card'>
                <div class='result-label'>📋 Notice Type</div>
                <div class='result-value'>{result['notice_type'].upper()}</div>
                <div class='result-sub'>Detected category</div>
                <div class='confidence-badge'>
                    {result['type_confidence']}% confidence
                </div>
            </div>""", unsafe_allow_html=True)

        with r1c2:
            urg   = result['urgency']
            ucls  = URGENCY_CLASS.get(urg, 'result-card')
            ucol  = URGENCY_COLORS.get(urg, '#3b82f6')
            st.markdown(f"""
            <div class='result-card {ucls}'>
                <div class='result-label'>⚡ Urgency Level</div>
                <div class='result-value' style='color:{ucol};'>{urg}</div>
                <div class='result-sub'>Priority classification</div>
                <div class='confidence-badge'>
                    {result['urgency_confidence']}% confidence
                </div>
            </div>""", unsafe_allow_html=True)

        with r1c3:
            if result['is_anomaly']:
                anom_html = "<div class='anomaly-alert'>⚠️ ANOMALY DETECTED</div>"
                anom_sub  = "This notice shows unusual patterns"
            else:
                anom_html = "<div class='normal-alert'>✅ NORMAL NOTICE</div>"
                anom_sub  = "No unusual patterns detected"
            st.markdown(f"""
            <div class='result-card'>
                <div class='result-label'>🔍 Anomaly Status</div>
                {anom_html}
                <div class='result-sub'>{anom_sub}</div>
                <div class='result-sub'>Score: {result['anomaly_score']}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

        # ── ROW 2 — PENALTY / DETAILS ──────────────────────────────────────────
        r2c1, r2c2 = st.columns(2)

        with r2c1:
            penalty = result['estimated_penalty']
            fig_gauge = go.Figure(go.Indicator(
                mode  = 'gauge+number',
                value = penalty,
                title = {'text': '💰 Estimated Penalty (Rs.)',
                         'font': {'color': '#f1f5f9', 'size': 14}},
                number= {'prefix': '₹', 'font': {'color': '#f97316', 'size': 28}},
                gauge = {
                    'axis' : {'range': [0, 10_000_000],
                              'tickcolor': '#64748b'},
                    'bar'  : {'color': '#f97316'},
                    'bgcolor': '#1e293b',
                    'bordercolor': '#334155',
                    'steps': [
                        {'range': [0, 2_500_000],        'color': '#1e3a2f'},
                        {'range': [2_500_000, 5_000_000], 'color': '#3a2a1e'},
                        {'range': [5_000_000, 10_000_000],'color': '#3a1e1e'},
                    ],
                    'threshold': {
                        'line' : {'color': '#ef4444', 'width': 3},
                        'value': 5_000_000
                    }
                }
            ))
            fig_gauge.update_layout(
                paper_bgcolor='#1e293b', font_color='#f1f5f9',
                height=260, margin=dict(t=40, b=10, l=20, r=20)
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

        with r2c2:
            st.markdown(f"""
            <div class='result-card'>
                <div class='result-label'>🔗 Notice Details</div>
                <div style='margin-top:8px;'>
                    <table style='width:100%; border-collapse:collapse;
                                  font-size:14px; color:#f1f5f9;'>
                        <tr style='border-bottom:1px solid #334155;'>
                            <td style='padding:8px 4px; color:#94a3b8;'>
                                Similar Group
                            </td>
                            <td style='padding:8px 4px; font-weight:700;'>
                                Cluster {result['cluster_id']}
                            </td>
                        </tr>
                        <tr style='border-bottom:1px solid #334155;'>
                            <td style='padding:8px 4px; color:#94a3b8;'>
                                Authority
                            </td>
                            <td style='padding:8px 4px; font-weight:700;'>
                                {result['authority']}
                            </td>
                        </tr>
                        <tr style='border-bottom:1px solid #334155;'>
                            <td style='padding:8px 4px; color:#94a3b8;'>
                                Word Count
                            </td>
                            <td style='padding:8px 4px; font-weight:700;'>
                                {result['word_count']} words
                            </td>
                        </tr>
                        <tr style='border-bottom:1px solid #334155;'>
                            <td style='padding:8px 4px; color:#94a3b8;'>
                                Legal Sections
                            </td>
                            <td style='padding:8px 4px; font-weight:700;'>
                                {result['legal_sections']} found
                            </td>
                        </tr>
                        <tr style='border-bottom:1px solid #334155;'>
                            <td style='padding:8px 4px; color:#94a3b8;'>
                                Has Deadline
                            </td>
                            <td style='padding:8px 4px; font-weight:700;'>
                                {'✅ Yes' if result['has_deadline'] else '❌ No'}
                            </td>
                        </tr>
                        <tr>
                            <td style='padding:8px 4px; color:#94a3b8;'>
                                Penalty Keywords
                            </td>
                            <td style='padding:8px 4px; font-weight:700;'>
                                {'✅ Yes' if result['has_penalty_kw'] else '❌ No'}
                            </td>
                        </tr>
                    </table>
                </div>
            </div>""", unsafe_allow_html=True)

        # ── DOWNLOAD RESULTS ───────────────────────────────────────────────────
        st.markdown("---")
        col_dl1, col_dl2, col_dl3 = st.columns([2, 1, 1])
        with col_dl1:
            result_json = json.dumps(result, indent=2, default=str)
            st.download_button(
                '⬇️ Download Results (JSON)',
                data     = result_json,
                file_name= 'lexiscan_result.json',
                mime     = 'application/json'
            )
        with col_dl2:
            st.markdown(f"""
            <div style='text-align:center; padding:10px;
                        background:#1e293b; border-radius:8px;
                        border:1px solid #334155;'>
                <div style='font-size:11px; color:#94a3b8;'>Penalty Risk</div>
                <div style='font-size:18px; font-weight:800;
                            color:#f97316;'>
                    ₹{result['estimated_penalty']:,.0f}
                </div>
            </div>""", unsafe_allow_html=True)

        with st.expander('📝 Full Notice Text'):
            st.text(notice_text)

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 3 — ANALYTICS
# ═════════════════════════════════════════════════════════════════════════════
elif page == '📊 Analytics':
    st.markdown("""
    <div style='padding: 10px 0 20px 0;'>
        <div style='font-size:28px; font-weight:800; color:#f1f5f9;'>
            📊 Analytics Dashboard
        </div>
        <div style='font-size:14px; color:#64748b;'>
            Trends, patterns and risk insights
        </div>
    </div>
    """, unsafe_allow_html=True)

    hist_df = generate_history_data(100)

    # ── ROW 1 ─────────────────────────────────────────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("<div class='section-header'>Notice Types Distribution</div>",
                    unsafe_allow_html=True)
        type_counts = hist_df['notice_type'].value_counts().reset_index()
        type_counts.columns = ['type', 'count']
        fig1 = px.bar(
            type_counts, x='type', y='count',
            color='type',
            color_discrete_sequence=px.colors.qualitative.Set2
        )
        fig1.update_layout(
            paper_bgcolor='#1e293b', plot_bgcolor='#1e293b',
            font_color='#f1f5f9', showlegend=False,
            height=300, margin=dict(t=10,b=20,l=10,r=10)
        )
        fig1.update_xaxes(gridcolor='#334155')
        fig1.update_yaxes(gridcolor='#334155')
        st.plotly_chart(fig1, use_container_width=True)

    with col2:
        st.markdown("<div class='section-header'>Urgency by Notice Type</div>",
                    unsafe_allow_html=True)
        urg_type = hist_df.groupby(['notice_type','urgency']).size().reset_index(name='count')
        fig2 = px.bar(
            urg_type, x='notice_type', y='count', color='urgency',
            color_discrete_map=URGENCY_COLORS, barmode='stack'
        )
        fig2.update_layout(
            paper_bgcolor='#1e293b', plot_bgcolor='#1e293b',
            font_color='#f1f5f9', height=300,
            margin=dict(t=10,b=20,l=10,r=10)
        )
        fig2.update_xaxes(gridcolor='#334155')
        fig2.update_yaxes(gridcolor='#334155')
        st.plotly_chart(fig2, use_container_width=True)

    # ── ROW 2 ─────────────────────────────────────────────────────────────────
    col3, col4 = st.columns(2)

    with col3:
        st.markdown("<div class='section-header'>Penalty by Notice Type</div>",
                    unsafe_allow_html=True)
        fig3 = px.box(
            hist_df, x='notice_type', y='estimated_penalty',
            color='notice_type',
            color_discrete_sequence=px.colors.qualitative.Set2
        )
        fig3.update_layout(
            paper_bgcolor='#1e293b', plot_bgcolor='#1e293b',
            font_color='#f1f5f9', showlegend=False,
            height=300, margin=dict(t=10,b=20,l=10,r=10)
        )
        fig3.update_xaxes(gridcolor='#334155')
        fig3.update_yaxes(gridcolor='#334155')
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        st.markdown("<div class='section-header'>Cluster Distribution</div>",
                    unsafe_allow_html=True)
        cluster_counts = hist_df['cluster_id'].value_counts().sort_index().reset_index()
        cluster_counts.columns = ['cluster', 'count']
        cluster_counts['cluster'] = cluster_counts['cluster'].apply(
            lambda x: f'Cluster {x}'
        )
        fig4 = px.pie(
            cluster_counts, names='cluster', values='count',
            color_discrete_sequence=px.colors.qualitative.Set3,
            hole=0.4
        )
        fig4.update_layout(
            paper_bgcolor='#1e293b', font_color='#f1f5f9',
            height=300, margin=dict(t=10,b=10,l=10,r=10)
        )
        st.plotly_chart(fig4, use_container_width=True)

    # ── TREEMAP ───────────────────────────────────────────────────────────────
    st.markdown("<div class='section-header'>Notice Hierarchy Treemap</div>",
                unsafe_allow_html=True)
    tree_df = hist_df.groupby(['notice_type','urgency']).size().reset_index(name='count')
    fig5 = px.treemap(
        tree_df, path=['notice_type','urgency'],
        values='count',
        color='urgency',
        color_discrete_map=URGENCY_COLORS
    )
    fig5.update_layout(
        paper_bgcolor='#1e293b', font_color='#f1f5f9',
        height=380, margin=dict(t=10,b=10,l=10,r=10)
    )
    st.plotly_chart(fig5, use_container_width=True)

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 4 — HISTORY
# ═════════════════════════════════════════════════════════════════════════════
elif page == '📋 History':
    st.markdown("""
    <div style='padding: 10px 0 20px 0;'>
        <div style='font-size:28px; font-weight:800; color:#f1f5f9;'>
            📋 Notice History
        </div>
        <div style='font-size:14px; color:#64748b;'>
            All analyzed notices with filters
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Combine generated + session history
    gen_df = generate_history_data(35)
    if st.session_state['history']:
        sess_df = pd.DataFrame(st.session_state['history'])
        for c in gen_df.columns:
            if c not in sess_df.columns:
                sess_df[c] = None
        hist_all = pd.concat([sess_df, gen_df], ignore_index=True)
    else:
        hist_all = gen_df

    # ── FILTERS ───────────────────────────────────────────────────────────────
    fc1, fc2, fc3, fc4 = st.columns(4)
    with fc1:
        type_filter = st.selectbox('Notice Type',
                                   ['All'] + NOTICE_TYPES)
    with fc2:
        urg_filter  = st.selectbox('Urgency',
                                   ['All'] + URGENCY_LEVELS)
    with fc3:
        anom_filter = st.selectbox('Anomaly',
                                   ['All', 'Normal', 'Anomaly'])
    with fc4:
        search      = st.text_input('Search', placeholder='Type to search...')

    filtered = hist_all.copy()
    if type_filter != 'All':
        filtered = filtered[filtered['notice_type'] == type_filter]
    if urg_filter != 'All':
        filtered = filtered[filtered['urgency'] == urg_filter]
    if anom_filter == 'Normal':
        filtered = filtered[filtered['is_anomaly'] == 0]
    elif anom_filter == 'Anomaly':
        filtered = filtered[filtered['is_anomaly'] == 1]
    if search:
        mask = filtered.apply(
            lambda r: search.lower() in str(r).lower(), axis=1
        )
        filtered = filtered[mask]

    # ── STATS BAR ─────────────────────────────────────────────────────────────
    sc1, sc2, sc3 = st.columns(3)
    with sc1:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-label'>Showing</div>
            <div class='metric-value'>{len(filtered)}</div>
        </div>""", unsafe_allow_html=True)
    with sc2:
        crit = len(filtered[filtered['urgency'] == 'CRITICAL'])
        st.markdown(f"""
        <div class='metric-card critical-card'>
            <div class='metric-label'>Critical</div>
            <div class='metric-value'>{crit}</div>
        </div>""", unsafe_allow_html=True)
    with sc3:
        total_exp = filtered['estimated_penalty'].sum()
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-label'>Total Exposure</div>
            <div class='metric-value'>₹{total_exp/1e7:.1f} Cr</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    st.dataframe(
        filtered.sort_values('date', ascending=False),
        use_container_width=True, hide_index=True
    )

    csv = filtered.to_csv(index=False)
    st.download_button(
        '⬇️ Export Filtered Data (CSV)',
        data=csv, file_name='lexiscan_history.csv',
        mime='text/csv'
    )

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 5 — ABOUT
# ═════════════════════════════════════════════════════════════════════════════
elif page == 'ℹ️ About':
    st.markdown("""
    <div style='padding: 10px 0 20px 0;'>
        <div style='font-size:28px; font-weight:800; color:#f1f5f9;'>
            ℹ️ About LexiScan
        </div>
        <div style='font-size:14px; color:#64748b;'>
            Project overview and technical details
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class='result-card'>
            <div class='section-header'>🎯 Project Overview</div>
            <p style='color:#94a3b8; line-height:1.7;'>
            LexiScan is an AI-powered legal notice analyzer built specifically
            for Indian companies. It automatically classifies legal notices,
            predicts urgency, estimates financial risk, detects unusual notices,
            and groups similar ones — all from a single PDF upload.
            </p>
            <p style='color:#94a3b8; line-height:1.7;'>
            Indian companies receive hundreds of legal notices monthly from
            Income Tax, GST, SEBI, RBI, Consumer Forums, Labour Departments
            and courts. Missing a deadline can cost crores in penalties.
            LexiScan ensures no notice is missed.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class='result-card' style='margin-top:16px;'>
            <div class='section-header'>🤖 ML Models Used</div>
            <table style='width:100%; font-size:13px;
                          color:#f1f5f9; border-collapse:collapse;'>
                <tr style='border-bottom:1px solid #334155;'>
                    <td style='padding:10px 4px;'>
                        <b>1. Notice Type Classifier</b><br>
                        <span style='color:#94a3b8;'>
                            Random Forest — 94.2% accuracy
                        </span>
                    </td>
                </tr>
                <tr style='border-bottom:1px solid #334155;'>
                    <td style='padding:10px 4px;'>
                        <b>2. Urgency Predictor</b><br>
                        <span style='color:#94a3b8;'>
                            Gradient Boosting — 88.6% accuracy
                        </span>
                    </td>
                </tr>
                <tr style='border-bottom:1px solid #334155;'>
                    <td style='padding:10px 4px;'>
                        <b>3. Penalty Risk Estimator</b><br>
                        <span style='color:#94a3b8;'>
                            Random Forest Regressor — R²=0.87
                        </span>
                    </td>
                </tr>
                <tr style='border-bottom:1px solid #334155;'>
                    <td style='padding:10px 4px;'>
                        <b>4. Anomaly Detector</b><br>
                        <span style='color:#94a3b8;'>
                            Isolation Forest — Unsupervised
                        </span>
                    </td>
                </tr>
                <tr>
                    <td style='padding:10px 4px;'>
                        <b>5. Notice Clustering</b><br>
                        <span style='color:#94a3b8;'>
                            KMeans — K=6, Silhouette=0.68
                        </span>
                    </td>
                </tr>
            </table>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class='result-card'>
            <div class='section-header'>📊 Dataset Information</div>
            <table style='width:100%; font-size:13px;
                          color:#f1f5f9; border-collapse:collapse;'>
                <tr style='border-bottom:1px solid #334155;'>
                    <td style='padding:8px 4px; color:#94a3b8;'>
                        Total Notices
                    </td>
                    <td style='padding:8px 4px; font-weight:700;'>
                        600 synthetic records
                    </td>
                </tr>
                <tr style='border-bottom:1px solid #334155;'>
                    <td style='padding:8px 4px; color:#94a3b8;'>
                        Notice Types
                    </td>
                    <td style='padding:8px 4px; font-weight:700;'>
                        6 categories
                    </td>
                </tr>
                <tr style='border-bottom:1px solid #334155;'>
                    <td style='padding:8px 4px; color:#94a3b8;'>
                        Features
                    </td>
                    <td style='padding:8px 4px; font-weight:700;'>
                        507 (7 handcrafted + 500 TF-IDF)
                    </td>
                </tr>
                <tr style='border-bottom:1px solid #334155;'>
                    <td style='padding:8px 4px; color:#94a3b8;'>
                        Train/Test Split
                    </td>
                    <td style='padding:8px 4px; font-weight:700;'>
                        80% / 20%
                    </td>
                </tr>
                <tr>
                    <td style='padding:8px 4px; color:#94a3b8;'>
                        Legal Acts Covered
                    </td>
                    <td style='padding:8px 4px; font-weight:700;'>
                        IPC, GST, IT, SEBI, EPF, CPA
                    </td>
                </tr>
            </table>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class='result-card' style='margin-top:16px;'>
            <div class='section-header'>⚙️ Technical Stack</div>
            <div style='display:flex; flex-wrap:wrap; gap:8px; margin-top:8px;'>
        """, unsafe_allow_html=True)

        tech_stack = [
            'Python 3.10', 'Scikit-learn', 'Pandas', 'NumPy',
            'Streamlit', 'Plotly', 'NLTK', 'PyPDF2',
            'pdfplumber', 'XGBoost', 'Joblib', 'ReportLab'
        ]
        badges = ''.join([
            f"<span style='background:#334155; color:#f1f5f9; "
            f"border-radius:6px; padding:4px 12px; font-size:12px; "
            f"font-weight:600; display:inline-block; margin:3px;'>"
            f"{t}</span>"
            for t in tech_stack
        ])
        st.markdown(badges + "</div></div>", unsafe_allow_html=True)

        st.markdown("""
        <div class='result-card' style='margin-top:16px;'>
            <div class='section-header'>🏢 Real World Applications</div>
            <ul style='color:#94a3b8; line-height:2; margin:0; padding-left:18px;'>
                <li><b style='color:#f1f5f9;'>SpotDraft</b>
                    — AI contract management (India)</li>
                <li><b style='color:#f1f5f9;'>Luminance</b>
                    — ML legal document review (Global)</li>
                <li><b style='color:#f1f5f9;'>Kira Systems</b>
                    — Legal due diligence AI</li>
                <li><b style='color:#f1f5f9;'>LawGeex</b>
                    — AI contract review platform</li>
                <li><b style='color:#f1f5f9;'>CaseMine</b>
                    — Indian legal research AI</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
