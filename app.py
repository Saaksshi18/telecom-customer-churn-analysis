from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# -------------------------------------------------------------------
# Page configuration
# -------------------------------------------------------------------
st.set_page_config(
    page_title="Clerio | Customer Churn Intelligence",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

def find_project_dir():
    """Return the folder that holds models/final_xgboost_model.pkl."""
    script_dir = Path(__file__).resolve().parent
    candidates = [
        script_dir,
        Path.cwd(),
        script_dir / "telecom-churn-analysis",
        Path.cwd() / "telecom-churn-analysis",
    ]
    for folder in candidates:
        if (folder / "models" / "final_xgboost_model.pkl").exists():
            return folder
    return script_dir


PROJECT_DIR = find_project_dir()
MODEL_PATH = PROJECT_DIR / "models" / "final_xgboost_model.pkl"
THRESHOLD_PATH = PROJECT_DIR / "models" / "churn_threshold.pkl"
DATA_PATH = PROJECT_DIR / "data" / "processed" / "telecom_churn_cleaned.csv"

# -------------------------------------------------------------------
# Visual styling – inspired by the supplied pale-blue analytics UI
# -------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --ink: #172b4d;
        --muted: #4a607a;
        --blue: #3989d8;
        --blue-dark: #2367ad;
        --blue-pale: #eaf4fc;
        --line: #e5edf5;
        --surface: #ffffff;
        --canvas: #f4f7fb;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
        color: var(--ink);
    }

    .stApp {
        background:
            radial-gradient(circle at 8% 0%, rgba(186, 220, 247, .55), transparent 28rem),
            linear-gradient(180deg, #edf5fc 0%, #f5f8fc 36%, #f4f7fb 100%);
    }

    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #e5f1fb 0%, #f7faff 100%);
        border-right: 1px solid #dce9f5;
    }
    [data-testid="stSidebar"] > div { padding-top: 1.5rem; }

    /* Explicit contrast for Streamlit navigation and page labels */
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong,
    [data-testid="stSidebar"] [data-testid="stRadio"] label,
    [data-testid="stSidebar"] [data-testid="stRadio"] label p,
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
        color: #385875 !important;
        opacity: 1 !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label p {
        font-size: 14px !important;
        font-weight: 600 !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] > label {
        color: #294a6b !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {
        gap: 10px;
    }
    .stApp [data-testid="stMarkdownContainer"] h1,
    .stApp [data-testid="stMarkdownContainer"] h2,
    .stApp [data-testid="stMarkdownContainer"] h3 {
        color: #193c61 !important;
        opacity: 1 !important;
    }
    .stApp [data-testid="stMarkdownContainer"] p {
        color: #47617c;
    }

    .block-container {
        max-width: 1500px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3 {
        font-family: 'Manrope', sans-serif !important;
        letter-spacing: -0.035em;
        color: #172b4d;
    }

    .brand {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 4px 0 26px 2px;
    }
    .brand-mark {
        width: 38px; height: 38px; border-radius: 13px;
        display: grid; place-items: center;
        color: white; font-size: 21px; font-weight: 800;
        background: linear-gradient(145deg, #76b9ed, #317ec8);
        box-shadow: 0 8px 18px rgba(49,126,200,.24);
    }
    .brand-name { font: 800 19px 'Manrope', sans-serif; color: #24466b; }
    .brand-sub { color: #546b85; font-size: 10px; letter-spacing: .16em; text-transform: uppercase; }

    .eyebrow {
        color: #5489b9; font-size: 11px; font-weight: 700;
        letter-spacing: .16em; text-transform: uppercase;
        margin-bottom: 8px;
    }
    .hero-title {
        font: 800 clamp(28px, 3vw, 43px)/1.12 'Manrope', sans-serif;
        color: #193c61; letter-spacing: -.055em;
        margin: 0;
    }
    .hero-copy { color: #47617c; font-size: 14px; margin-top: 9px; }
    .hero {
        padding: 26px 30px 28px;
        border: 1px solid rgba(255,255,255,.9);
        border-radius: 24px;
        background:
          radial-gradient(circle at 82% 20%, rgba(255,255,255,.55), transparent 13rem),
          linear-gradient(115deg, rgba(194,224,247,.92), rgba(230,243,253,.92) 58%, rgba(245,250,255,.96));
        box-shadow: 0 12px 35px rgba(55,105,151,.08);
        margin-bottom: 22px;
        position: relative;
        overflow: hidden;
    }
    .hero:after {
        content: "✳";
        position: absolute; right: 7%; top: -42px;
        font-size: 190px; color: rgba(255,255,255,.38);
        transform: rotate(15deg); pointer-events: none;
    }

    .section-label {
        color: #46607a; font-size: 11px; font-weight: 700;
        letter-spacing: .13em; text-transform: uppercase;
        margin: 8px 0 12px;
    }
    .metric-card {
        background: rgba(255,255,255,.88);
        border: 1px solid #e6eef6;
        border-radius: 18px;
        padding: 17px 19px;
        min-height: 112px;
        box-shadow: 0 7px 22px rgba(31,73,112,.045);
    }
    .metric-label { color: #4f6680; font-size: 12px; font-weight: 600; }
    .metric-value {
        color: #203e5f; font: 800 27px 'Manrope', sans-serif;
        margin-top: 7px; letter-spacing: -.04em;
    }
    .metric-note { color: #566e88; font-size: 11px; margin-top: 2px; }
    .panel {
        background: rgba(255,255,255,.92);
        border: 1px solid #e6eef6;
        border-radius: 20px;
        padding: 21px 23px;
        box-shadow: 0 8px 24px rgba(31,73,112,.045);
        margin-bottom: 16px;
    }
    .panel-title {
        color: #294a6b; font: 700 16px 'Manrope', sans-serif;
        margin-bottom: 4px;
    }
    .panel-caption { color: #566e88; font-size: 12px; margin-bottom: 15px; }

    div[data-testid="stForm"] {
        background: rgba(255,255,255,.94);
        border: 1px solid #e5edf5;
        border-radius: 20px;
        padding: 22px 24px 12px;
        box-shadow: 0 8px 24px rgba(31,73,112,.045);
    }
    div[data-testid="stForm"] label {
        color: #536d87 !important; font-size: 12px !important; font-weight: 600 !important;
        opacity: 1 !important;
    }
    div[data-testid="stForm"] [data-testid="stMarkdownContainer"] .panel-title {
        color: #294a6b !important;
    }
    .stButton > button, div[data-testid="stFormSubmitButton"] > button {
        border: 0 !important;
        border-radius: 12px !important;
        background: linear-gradient(110deg, #4b9add, #317dc4) !important;
        color: white !important;
        font-weight: 700 !important;
        padding: .72rem 1.25rem !important;
        box-shadow: 0 7px 16px rgba(49,125,196,.2);
    }
    .stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {
        background: linear-gradient(110deg, #398bd3, #246caf) !important;
        border: 0 !important;
    }
    div[data-baseweb="select"] > div, div[data-baseweb="input"] > div {
        border-radius: 10px !important;
        border-color: #dce7f1 !important;
        background: #fbfdff !important;
    }
    .result-card {
        border-radius: 20px; padding: 22px 24px;
        background: linear-gradient(125deg, #e4f2fd, #f7fbff);
        border: 1px solid #d6e9f8;
        box-shadow: 0 8px 24px rgba(31,73,112,.05);
    }
    .result-risk {
        font: 800 35px 'Manrope', sans-serif; color: #214b70;
        letter-spacing: -.05em;
    }
    .result-caption { color: #47617c; font-size: 12px; }
    .small-muted { color: #546b85; font-size: 11px; }
    .footer {
        text-align: center; color: #5c738c; font-size: 11px;
        padding: 24px 0 5px;
    }
    div[data-testid="stAlert"] { border-radius: 13px; }

    /* Readable text even if the browser or OS is in dark mode */
    :root, .stApp { color-scheme: light; }
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] label div { color: #24466b !important; opacity: 1 !important; }
    [data-testid="stSidebar"] hr { border-color: #cfdfee !important; }
    [data-testid="stHeader"] *, [data-testid="stSidebarCollapseButton"] * { color: #385875 !important; }
    [data-testid="stHeading"] h1, [data-testid="stHeading"] h2,
    .stApp h1, .stApp h2, .stApp h3 { color: #193c61 !important; }
    [data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label { color: #294a6b !important; }
    [data-testid="stSlider"] * { color: #24466b; }
    div[data-baseweb="select"] *, div[data-baseweb="input"] input,
    [data-testid="stNumberInput"] button { color: #172b4d !important; }
    div[data-baseweb="input"] input { background: #fbfdff !important; }
    [data-testid="stNumberInput"] button { background: #eaf4fc !important; }
    div[data-baseweb="popover"] ul { background: #ffffff !important; }
    div[data-baseweb="popover"] li { color: #172b4d !important; }
    div[data-baseweb="popover"] li:hover { background: #eaf4fc !important; }
    div[data-testid="stFormSubmitButton"] button p { color: #ffffff !important; }
    div[data-testid="stAlert"] > div { background: #eaf4fc !important; border: 1px solid #cfe3f5; }
    div[data-testid="stAlert"] *, div[data-testid="stAlert"] p { color: #1f4568 !important; }
    div[data-testid="stAlert"] code { background: #ffffff !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


# -------------------------------------------------------------------
# Model loading
# -------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Save final_xgboost_model.pkl "
            "inside the project's models folder."
        )
    model = joblib.load(MODEL_PATH)

    threshold = 0.35
    if THRESHOLD_PATH.exists():
        threshold = float(joblib.load(THRESHOLD_PATH))

    return model, threshold


def load_dataset_summary():
    if not DATA_PATH.exists():
        return None
    try:
        data = pd.read_csv(DATA_PATH)
        churn = data["Churn"].astype(str).str.strip().str.lower()
        churn_rate = churn.isin(["yes", "1", "1.0", "true"]).mean() * 100
        return {
            "customers": len(data),
            "churn_rate": churn_rate,
            "features": len([c for c in data.columns if c not in ("customerID", "Churn")]),
        }
    except Exception:
        return None


# -------------------------------------------------------------------
# SHAP explanation for one customer
# -------------------------------------------------------------------
def explain_prediction(model, customer):
    """Return each input column's SHAP contribution (log-odds) for one customer."""
    import shap

    data = customer
    names = list(customer.columns)
    classifier = model

    if hasattr(model, "steps"):
        classifier = model.steps[-1][1]
        for _, step in model.steps[:-1]:
            # Resamplers such as SMOTE have no transform and are skipped
            if step == "passthrough" or not hasattr(step, "transform"):
                continue
            data = step.transform(data)
            if hasattr(step, "get_feature_names_out"):
                names = list(step.get_feature_names_out())

    if hasattr(data, "toarray"):
        data = data.toarray()

    values = shap.TreeExplainer(classifier).shap_values(data)[0]
    if len(values) != len(names):
        raise ValueError("Feature names do not match the model's inputs.")

    # Add the encoded columns (e.g. Contract_Two year) back into one per input
    totals = {}
    for name, value in zip(names, values):
        short = str(name).split("__")[-1]
        column = next(
            (c for c in customer.columns if short == c or short.startswith(c + "_")),
            short,
        )
        totals[column] = totals.get(column, 0.0) + float(value)
    return totals


def show_explanation(model, customer, top_n=8):
    try:
        totals = explain_prediction(model, customer)
    except Exception as exc:
        st.warning(f"The SHAP explanation could not be generated: {exc}")
        return

    top = sorted(totals.items(), key=lambda item: abs(item[1]), reverse=True)[:top_n]
    largest = max((abs(v) for _, v in top), default=0) or 1

    rows = ""
    for column, value in top:
        color = "#c45b63" if value > 0 else "#2c9876"
        shown = customer[column].iloc[0] if column in customer.columns else ""
        if column == "SeniorCitizen":
            shown = "Yes" if shown else "No"
        rows += (
            '<div style="display:flex;align-items:center;gap:12px;margin-top:11px;">'
            f'<div style="width:38%;font-size:12px;color:#294a6b;"><b>{column}</b> · {shown}</div>'
            '<div style="flex:1;height:8px;background:#edf3f8;border-radius:9px;">'
            f'<div style="height:8px;width:{abs(value) / largest * 100:.1f}%;background:{color};border-radius:9px;"></div></div>'
            f'<div style="width:52px;text-align:right;font-size:12px;font-weight:700;color:{color};">{value:+.2f}</div>'
            '</div>'
        )

    st.markdown(
        '<div class="panel" style="margin-top:16px;">'
        '<div class="panel-title">Why this prediction? (SHAP)</div>'
        '<div class="panel-caption">Top factors for this customer. Red pushes churn risk up, green pushes it down. '
        'Values are in log-odds, not percentage points.</div>'
        f'{rows}</div>',
        unsafe_allow_html=True,
    )


# -------------------------------------------------------------------
# Sidebar navigation
# -------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="brand">
          <div class="brand-mark">✦</div>
          <div>
            <div class="brand-name">clerio</div>
            <div class="brand-sub">customer intelligence</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("**WORKSPACE**")
    page = st.radio(
        "Navigate",
        ["Overview", "Churn prediction", "About the model"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown(
        """
        <div style="padding:12px 13px;border-radius:14px;background:rgba(255,255,255,.7);border:1px solid #e1ebf5;">
          <div style="font-size:10px;color:#566e88;letter-spacing:.13em;font-weight:700;">MODEL STATUS</div>
          <div style="margin-top:7px;color:#315c7f;font-weight:700;font-size:13px;">✦ XGBoost pipeline</div>
          <div style="font-size:11px;color:#566e88;margin-top:3px;">Binary churn classification</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
    st.caption("TELECOM CHURN ANALYTICS · 2026")


summary = load_dataset_summary()

# -------------------------------------------------------------------
# Shared page header
# -------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Customer analytics / Retention intelligence</div>
      <div class="hero-title">Know your customers.<br>Keep the ones who matter.</div>
      <div class="hero-copy">A clear view of customer churn signals, powered by your trained machine learning model.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if page == "Overview":
    st.markdown('<div class="section-label">Portfolio snapshot</div>', unsafe_allow_html=True)
    if summary:
        total_text = f"{summary['customers']:,}"
        churn_text = f"{summary['churn_rate']:.1f}%"
        feature_text = str(summary["features"])
        churn_note = "Observed churn in the project dataset"
    else:
        total_text, churn_text, feature_text = "7,043", "26.5%", "19"
        churn_note = "Reference dataset figures"

    m1, m2, m3, m4 = st.columns(4)
    metrics = [
        (m1, "CUSTOMER RECORDS", total_text, "Telco customer dataset"),
        (m2, "OBSERVED CHURN RATE", churn_text, churn_note),
        (m3, "MODEL INPUT FEATURES", feature_text, "Customer and service attributes"),
        (m4, "CLASSIFICATION MODEL", "XGBoost", "Trained pipeline + preprocessing"),
    ]
    for col, label, value, note in metrics:
        with col:
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">{label}</div>'
                f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    left, right = st.columns([1.35, 1])
    with left:
        st.markdown(
            """
            <div class="panel">
              <div class="panel-title">A smarter retention workflow</div>
              <div class="panel-caption">From customer information to an actionable churn signal.</div>
              <div style="display:flex;gap:12px;align-items:center;margin:18px 0;">
                <div style="width:42px;height:42px;border-radius:13px;background:#e8f3fc;display:grid;place-items:center;color:#3989d8;font-size:19px;">01</div>
                <div><b style="color:#355775;font-size:13px;">Capture customer profile</b><div class="small-muted">Service, billing and contract details</div></div>
              </div>
              <div style="height:1px;background:#edf2f7;margin-left:54px;"></div>
              <div style="display:flex;gap:12px;align-items:center;margin:18px 0;">
                <div style="width:42px;height:42px;border-radius:13px;background:#e8f3fc;display:grid;place-items:center;color:#3989d8;font-size:19px;">02</div>
                <div><b style="color:#355775;font-size:13px;">Score churn probability</b><div class="small-muted">Run the saved XGBoost model pipeline</div></div>
              </div>
              <div style="height:1px;background:#edf2f7;margin-left:54px;"></div>
              <div style="display:flex;gap:12px;align-items:center;margin:18px 0 4px;">
                <div style="width:42px;height:42px;border-radius:13px;background:#e8f3fc;display:grid;place-items:center;color:#3989d8;font-size:19px;">03</div>
                <div><b style="color:#355775;font-size:13px;">Prioritize retention action</b><div class="small-muted">Use the prediction as a decision-support signal</div></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            """
            <div class="panel" style="height:100%;">
              <div class="panel-title">Model at a glance</div>
              <div class="panel-caption">Final held-out test-set evaluation</div>
              <div style="display:flex;justify-content:space-between;margin:18px 0 7px;"><span class="small-muted">ROC-AUC</span><b style="color:#315f87;">84.57%</b></div>
              <div style="height:7px;background:#edf3f8;border-radius:9px;"><div style="height:7px;width:84.57%;background:#4b9add;border-radius:9px;"></div></div>
              <div style="display:flex;justify-content:space-between;margin:16px 0 7px;"><span class="small-muted">Churn recall</span><b style="color:#315f87;">71.66%</b></div>
              <div style="height:7px;background:#edf3f8;border-radius:9px;"><div style="height:7px;width:71.66%;background:#75b8e8;border-radius:9px;"></div></div>
              <div style="display:flex;justify-content:space-between;margin:16px 0 7px;"><span class="small-muted">Churn F1-score</span><b style="color:#315f87;">63.13%</b></div>
              <div style="height:7px;background:#edf3f8;border-radius:9px;"><div style="height:7px;width:63.13%;background:#9acbed;border-radius:9px;"></div></div>
              <div class="small-muted" style="margin-top:17px;">Threshold selected on validation data: 0.35</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

elif page == "Churn prediction":
    st.markdown('<div class="section-label">Customer workspace</div>', unsafe_allow_html=True)
    st.markdown("## Assess a customer")
    st.markdown(
        '<p style="color:#47617c;font-size:13px;margin-top:-8px;">Enter the customer details below to estimate their churn probability.</p>',
        unsafe_allow_html=True,
    )

    try:
        model, threshold = load_artifacts()
    except Exception as exc:
        st.error(f"Unable to load the saved model: {exc}")
        st.info(
            "Check that `models/final_xgboost_model.pkl` and "
            "`models/churn_threshold.pkl` exist in your project folder."
        )
        st.stop()

    with st.form("customer_prediction_form"):
        st.markdown('<div class="panel-title">01 · Customer profile</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        with c1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
            partner = st.selectbox("Has partner", ["Yes", "No"])
        with c2:
            dependents = st.selectbox("Has dependents", ["Yes", "No"])
            tenure = st.slider("Tenure (months)", 0, 72, 12)
            phone = st.selectbox("Phone service", ["Yes", "No"])
        with c3:
            multiple_lines = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
            paperless = st.selectbox("Paperless billing", ["Yes", "No"])
            payment = st.selectbox(
                "Payment method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )

        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        st.markdown('<div class="panel-title">02 · Services and contract</div>', unsafe_allow_html=True)
        s1, s2, s3 = st.columns(3)
        with s1:
            internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
            online_security = st.selectbox("Online security", ["No", "Yes", "No internet service"])
            online_backup = st.selectbox("Online backup", ["No", "Yes", "No internet service"])
        with s2:
            device_protection = st.selectbox("Device protection", ["No", "Yes", "No internet service"])
            tech_support = st.selectbox("Tech support", ["No", "Yes", "No internet service"])
            streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        with s3:
            streaming_movies = st.selectbox("Streaming movies", ["No", "Yes", "No internet service"])
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            monthly_charges = st.number_input(
                "Monthly charges ($)", min_value=0.0, max_value=2000.0, value=70.0, step=1.0
            )

        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        st.markdown('<div class="panel-title">03 · Billing details</div>', unsafe_allow_html=True)
        b1, b2 = st.columns(2)
        with b1:
            total_charges = st.number_input(
                "Total charges ($)",
                min_value=0.0,
                max_value=100000.0,
                value=None,
                step=10.0,
                placeholder="Leave blank to estimate",
                help="Cumulative charges to date. If blank, tenure x monthly charges is used.",
            )
        with b2:
            st.markdown(
                '<div style="padding:12px 14px;border-radius:12px;background:#f2f8fd;border:1px solid #e2eef8;margin-top:5px;">'
                '<div style="font-size:11px;color:#4f6680;font-weight:700;">INPUT CHECK</div>'
                '<div style="font-size:12px;color:#58738d;margin-top:5px;">Use values that reflect the same customer record. Total charges are cumulative, not monthly.</div>'
                '</div>',
                unsafe_allow_html=True,
            )

        submitted = st.form_submit_button("✦  Predict churn risk", use_container_width=True)

    if submitted:
        if total_charges is None:
            total_charges = tenure * monthly_charges

        # Keep dependent services consistent with the phone and internet choices
        if phone == "No":
            multiple_lines = "No phone service"
        elif multiple_lines == "No phone service":
            multiple_lines = "No"

        services = [online_security, online_backup, device_protection,
                    tech_support, streaming_tv, streaming_movies]
        if internet == "No":
            services = ["No internet service"] * len(services)
        else:
            services = ["No" if v == "No internet service" else v for v in services]
        (online_security, online_backup, device_protection,
         tech_support, streaming_tv, streaming_movies) = services

        customer = pd.DataFrame(
            [{
                "gender": gender,
                "SeniorCitizen": int(senior),
                "Partner": partner,
                "Dependents": dependents,
                "tenure": int(tenure),
                "PhoneService": phone,
                "MultipleLines": multiple_lines,
                "InternetService": internet,
                "OnlineSecurity": online_security,
                "OnlineBackup": online_backup,
                "DeviceProtection": device_protection,
                "TechSupport": tech_support,
                "StreamingTV": streaming_tv,
                "StreamingMovies": streaming_movies,
                "Contract": contract,
                "PaperlessBilling": paperless,
                "PaymentMethod": payment,
                "MonthlyCharges": float(monthly_charges),
                "TotalCharges": float(total_charges),
            }]
        )

        try:
            probability = float(model.predict_proba(customer)[0][1])
            prediction = int(probability >= threshold)
            st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
            st.markdown('<div class="section-label">Prediction result</div>', unsafe_allow_html=True)

            result_left, result_right = st.columns([1.1, 1])
            with result_left:
                if prediction == 1:
                    st.error("Higher churn risk · Customer flagged for retention review")
                    status_text = "Likely to churn"
                    status_color = "#c45b63"
                    recommendation = "Consider reviewing this customer's service experience, contract options and support needs."
                else:
                    st.success("Lower churn risk · Customer is below the selected threshold")
                    status_text = "Unlikely to churn"
                    status_color = "#2c9876"
                    recommendation = "Continue monitoring the account and maintain a positive customer experience."

                st.markdown(
                    f"""
                    <div class="result-card">
                      <div class="result-caption">ESTIMATED CHURN PROBABILITY</div>
                      <div class="result-risk">{probability:.1%}</div>
                      <div style="height:9px;background:#dceaf5;border-radius:10px;margin:13px 0 10px;">
                        <div style="height:9px;width:{probability*100:.2f}%;max-width:100%;background:{status_color};border-radius:10px;"></div>
                      </div>
                      <div style="font-weight:700;color:{status_color};font-size:14px;">{status_text}</div>
                      <div class="result-caption" style="margin-top:9px;">{recommendation}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with result_right:
                st.markdown(
                    f"""
                    <div class="panel" style="height:100%;">
                      <div class="panel-title">Decision details</div>
                      <div style="display:flex;justify-content:space-between;margin-top:18px;">
                        <span class="small-muted">Model threshold</span><b style="color:#315f87;">{threshold:.0%}</b>
                      </div>
                      <div style="display:flex;justify-content:space-between;margin-top:14px;">
                        <span class="small-muted">Model decision</span><b style="color:#315f87;">{status_text}</b>
                      </div>
                      <div style="display:flex;justify-content:space-between;margin-top:14px;">
                        <span class="small-muted">Contract</span><b style="color:#315f87;">{contract}</b>
                      </div>
                      <div style="display:flex;justify-content:space-between;margin-top:14px;">
                        <span class="small-muted">Tenure</span><b style="color:#315f87;">{tenure} months</b>
                      </div>
                      <div class="small-muted" style="margin-top:20px;">This is a model estimate, not a guarantee of future customer behavior.</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            show_explanation(model, customer)
        except Exception as exc:
            st.error(f"Prediction could not be generated: {exc}")
            st.caption("Check that the input columns and categories match the model's training data.")

elif page == "About the model":
    st.markdown('<div class="section-label">Model information</div>', unsafe_allow_html=True)
    st.markdown("## About this churn model")
    st.markdown(
        """
        <div class="panel">
          <div class="panel-title">XGBoost binary classification pipeline</div>
          <div class="panel-caption">The saved pipeline includes preprocessing and the trained classifier.</div>
          <p style="color:#637d96;font-size:13px;line-height:1.8;">
          Customer information is passed through the fitted preprocessing pipeline, then scored by the
          XGBoost classifier. The application uses a 0.35 probability threshold selected using validation
          data to convert the churn probability into a binary prediction.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    a, b, c = st.columns(3)
    for col, label, value in [
        (a, "TEST ROC-AUC", "84.57%"),
        (b, "TEST RECALL", "71.66%"),
        (c, "TEST F1-SCORE", "63.13%"),
    ]:
        with col:
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">{label}</div>'
                f'<div class="metric-value">{value}</div><div class="metric-note">Held-out test set</div></div>',
                unsafe_allow_html=True,
            )
    st.info(
        "Predictions are decision-support estimates. They should be combined with customer context "
        "and business judgment before taking retention actions."
    )

st.markdown(
    '<div class="footer">CLERIO · CUSTOMER INTELLIGENCE · TELECOM CHURN PREDICTION</div>',
    unsafe_allow_html=True,
)