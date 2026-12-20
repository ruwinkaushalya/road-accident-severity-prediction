import os
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="AccidentAI · SL Severity Predictor",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"

# =========================================================
# REDESIGNED CSS — Cyberpunk Teal / Dark Navy Theme
# =========================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500;600&family=JetBrains+Mono:wght@400;600&display=swap');

:root {
    --bg-deep:    #020c14;
    --bg-mid:     #041525;
    --bg-card:    rgba(4, 22, 40, 0.85);
    --border:     rgba(0, 220, 200, 0.15);
    --border-hi:  rgba(0, 220, 200, 0.45);
    --teal:       #00dcc8;
    --teal-dim:   rgba(0, 220, 200, 0.12);
    --cyan:       #67e8f9;
    --green:      #4ade80;
    --amber:      #fbbf24;
    --red:        #f87171;
    --text-hi:    #f0fafa;
    --text-mid:   #8fb8c8;
    --text-dim:   #4a7080;
    --font-head:  'Syne', sans-serif;
    --font-body:  'DM Sans', sans-serif;
    --font-mono:  'JetBrains Mono', monospace;
    --r-sm: 12px;
    --r-md: 18px;
    --r-lg: 26px;
    --glow: 0 0 36px rgba(0,220,200,0.18), 0 12px 48px rgba(0,0,0,0.55);
}

html, body, [data-testid="stAppViewContainer"], .stApp {
    overflow-x: hidden !important;
}

.stApp {
    background:
        radial-gradient(ellipse 80% 40% at 10% 0%, rgba(0,180,160,0.10) 0%, transparent 60%),
        radial-gradient(ellipse 60% 50% at 90% 80%, rgba(0,100,180,0.10) 0%, transparent 60%),
        linear-gradient(175deg, #020c14 0%, #041525 55%, #030e1c 100%);
    font-family: var(--font-body);
    color: var(--text-hi);
}

/* ── Hide Streamlit chrome ── */
[data-testid="stHeader"], [data-testid="stToolbar"] { visibility: hidden !important; }
#MainMenu, footer { visibility: hidden !important; }

/* ── Container ── */
.block-container {
    max-width: 1360px !important;
    padding: 1.8rem 2.4rem 5rem 2.4rem !important;
    margin: 0 auto !important;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #020c14 0%, #041525 100%) !important;
    border-right: 1px solid var(--border) !important;
    padding-top: 1.6rem;
}
section[data-testid="stSidebar"] * { color: var(--text-hi) !important; }
section[data-testid="stSidebar"] .stRadio label {
    background: transparent !important;
    border-radius: var(--r-sm) !important;
    padding: 0.4rem 0.6rem !important;
    transition: background 0.2s;
}

/* ── LOGO BADGE in sidebar ── */
.sidebar-logo {
    display: flex;
    align-items: center;
    gap: 0.7rem;
    padding: 0.6rem 0.4rem 1.2rem 0.4rem;
}
.sidebar-logo-icon {
    width: 42px; height: 42px;
    background: linear-gradient(135deg, var(--teal), #0891b2);
    border-radius: 12px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.3rem;
    box-shadow: 0 0 20px rgba(0,220,200,0.35);
}
.sidebar-logo-text { font-family: var(--font-head); font-size: 1.25rem; font-weight: 800; color: var(--text-hi); }
.sidebar-logo-sub { font-size: 0.72rem; color: var(--text-mid); margin-top: -2px; }

/* ── HERO SECTION ── */
.hero-wrap {
    position: relative;
    border: 1px solid var(--border-hi);
    border-radius: var(--r-lg);
    padding: clamp(1.6rem, 4vw, 2.6rem) clamp(1.6rem, 4vw, 3rem);
    margin-bottom: 2rem;
    overflow: hidden;
    background: linear-gradient(135deg, rgba(0,220,200,0.07) 0%, rgba(6,30,55,0.6) 60%);
    box-shadow: var(--glow);
}
.hero-wrap::before {
    content: '';
    position: absolute;
    top: -80px; right: -80px;
    width: 340px; height: 340px;
    background: radial-gradient(circle, rgba(0,220,200,0.14), transparent 70%);
    pointer-events: none;
}
.hero-chip {
    display: inline-flex; align-items: center; gap: 0.5rem;
    background: rgba(0,220,200,0.12);
    border: 1px solid var(--border-hi);
    color: var(--teal);
    padding: 0.35rem 0.85rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-bottom: 1rem;
}
.hero-title {
    font-family: var(--font-head);
    font-size: clamp(2.1rem, 4.5vw, 3.8rem);
    font-weight: 800;
    line-height: 1.05;
    letter-spacing: -0.03em;
    margin: 0 0 0.8rem 0;
    background: linear-gradient(135deg, #f0fafa 20%, var(--cyan) 80%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero-sub {
    color: var(--text-mid);
    font-size: clamp(0.95rem, 1.3vw, 1.08rem);
    max-width: 820px;
    line-height: 1.75;
}

/* ── METRIC CARDS ── */
.mc-grid { display: grid; grid-template-columns: repeat(4,1fr); gap: 1rem; margin-bottom: 1.6rem; }
@media(max-width:900px){ .mc-grid{grid-template-columns:repeat(2,1fr);} }
.mc {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--r-md);
    padding: 1.3rem 1.4rem 1.1rem;
    position: relative; overflow: hidden;
    transition: border-color 0.25s, transform 0.25s;
}
.mc::after {
    content:'';
    position: absolute; top:0; left:0; right:0; height:2px;
    background: linear-gradient(90deg, transparent, var(--teal), transparent);
    opacity: 0.6;
}
.mc:hover { border-color: var(--border-hi); transform: translateY(-2px); }
.mc-val {
    font-family: var(--font-head);
    font-size: clamp(1.9rem,3.2vw,2.9rem);
    font-weight: 800;
    background: linear-gradient(135deg, var(--teal), var(--cyan));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1;
    margin-bottom: 0.4rem;
}
.mc-lbl { color: var(--text-mid); font-size: 0.82rem; font-weight: 600; letter-spacing: 0.05em; text-transform: uppercase; }

/* ── INFO CARDS ── */
.info-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--r-md);
    padding: 1.4rem 1.6rem;
    line-height: 1.75;
    color: var(--text-mid);
    margin-bottom: 1rem;
}
.info-card b, .info-card strong { color: var(--text-hi); }

/* ── FORM CARD ── */
.form-section-head {
    font-family: var(--font-head);
    font-size: 0.88rem;
    font-weight: 700;
    letter-spacing: 0.10em;
    text-transform: uppercase;
    color: var(--teal);
    border-left: 3px solid var(--teal);
    padding-left: 0.7rem;
    margin: 1.4rem 0 0.9rem;
}

/* ── Streamlit inputs ── */
.stSelectbox > div > div,
.stNumberInput input,
.stTextInput input {
    background: rgba(4,22,40,0.9) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--r-sm) !important;
    color: var(--text-hi) !important;
    min-height: 46px !important;
    transition: border-color 0.2s;
}
.stSelectbox > div > div:focus-within,
.stTextInput input:focus {
    border-color: var(--border-hi) !important;
    box-shadow: 0 0 0 3px rgba(0,220,200,0.10) !important;
}
.stSlider [data-baseweb="slider"] { padding: 0 0.25rem !important; }
.stRadio [role="radiogroup"] { gap: 0.5rem; }

/* ── PREDICT BUTTON ── */
.stButton > button {
    width: 100% !important;
    border-radius: var(--r-md) !important;
    border: 1px solid var(--border-hi) !important;
    background: linear-gradient(135deg, rgba(0,220,200,0.20), rgba(6,148,162,0.30)) !important;
    color: var(--teal) !important;
    font-family: var(--font-head) !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
    padding: 0.85rem 1.5rem !important;
    box-shadow: 0 0 30px rgba(0,220,200,0.18) !important;
    transition: all 0.25s !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, rgba(0,220,200,0.35), rgba(6,148,162,0.50)) !important;
    box-shadow: 0 0 50px rgba(0,220,200,0.35) !important;
    transform: translateY(-1px) !important;
}

/* ── RESULT BOX ── */
.result-wrap {
    border-radius: var(--r-lg);
    padding: clamp(1.6rem,4vw,2.8rem) clamp(1.6rem,4vw,3rem);
    text-align: center;
    margin-top: 1.4rem;
    position: relative; overflow: hidden;
    border: 2px solid transparent;
}
.result-fatal   { border-color: rgba(248,113,113,0.65); background: rgba(248,113,113,0.08); }
.result-serious { border-color: rgba(251,191,36,0.65);  background: rgba(251,191,36,0.08);  }
.result-minor   { border-color: rgba(74,222,128,0.65);  background: rgba(74,222,128,0.08);  }
.result-emoji   { font-size: 4rem; line-height: 1; margin-bottom: 0.5rem; }
.result-label {
    font-family: var(--font-mono);
    font-size: 0.75rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    margin-bottom: 0.3rem;
    opacity: 0.7;
}
.result-title {
    font-family: var(--font-head);
    font-size: clamp(1.9rem, 4vw, 3.2rem);
    font-weight: 800;
    margin: 0.2rem 0 0.6rem;
    letter-spacing: -0.02em;
}
.result-fatal   .result-title { color: var(--red);   }
.result-serious .result-title { color: var(--amber); }
.result-minor   .result-title { color: var(--green); }
.result-sub { color: var(--text-mid); font-size: 0.98rem; }

/* ── CONFIDENCE BARS ── */
.conf-bar-wrap { text-align: left; margin-top: 1.6rem; }
.conf-row { margin-bottom: 0.7rem; }
.conf-meta { display: flex; justify-content: space-between; margin-bottom: 0.3rem; font-size: 0.85rem; }
.conf-name { color: var(--text-hi); font-weight: 600; }
.conf-pct  { color: var(--teal); font-family: var(--font-mono); font-weight: 600; }
.conf-track { height: 8px; border-radius: 999px; background: rgba(255,255,255,0.07); overflow: hidden; }
.conf-fill  { height: 100%; border-radius: 999px; transition: width 0.8s cubic-bezier(.4,0,.2,1); }
.fill-fatal   { background: linear-gradient(90deg, #ef4444, #f87171); }
.fill-serious { background: linear-gradient(90deg, #d97706, #fbbf24); }
.fill-minor   { background: linear-gradient(90deg, #16a34a, #4ade80); }
.fill-other   { background: linear-gradient(90deg, var(--teal), var(--cyan)); }

/* ── CHART ── */
.chart-img img {
    border-radius: var(--r-md) !important;
    border: 1px solid var(--border) !important;
    box-shadow: var(--glow) !important;
    background: rgba(4,22,40,0.5);
}
.chart-head {
    font-family: var(--font-head);
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--text-hi);
    margin-bottom: 0.3rem;
}
.chart-desc { color: var(--text-mid); font-size: 0.86rem; line-height: 1.6; margin-bottom: 0.7rem; }
.chart-missing {
    border: 1px dashed var(--border);
    border-radius: var(--r-md);
    padding: 1.6rem;
    text-align: center;
    color: var(--text-dim);
    font-size: 0.88rem;
    margin-bottom: 1rem;
}

/* ── SECTION HEADING ── */
.sec-head {
    font-family: var(--font-head);
    font-size: clamp(1.4rem,2vw,2rem);
    font-weight: 800;
    color: var(--text-hi);
    margin: 0.2rem 0 0.4rem;
    letter-spacing: -0.02em;
}
.sec-divider {
    border: none;
    border-top: 1px solid var(--border);
    margin: 1.5rem 0;
}

/* ── ABOUT STACK BADGE ── */
.tech-badge {
    display: inline-block;
    background: var(--teal-dim);
    border: 1px solid var(--border-hi);
    color: var(--teal);
    padding: 0.3rem 0.75rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    margin: 0.25rem 0.2rem;
    font-family: var(--font-mono);
}

/* ── TABS ── */
.stTabs [role="tablist"] {
    border-bottom: 1px solid var(--border) !important;
    gap: 0.5rem;
}
.stTabs [role="tab"] {
    font-family: var(--font-body) !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    color: var(--text-mid) !important;
    border-radius: var(--r-sm) var(--r-sm) 0 0 !important;
    padding: 0.55rem 1.1rem !important;
    transition: color 0.2s !important;
}
.stTabs [aria-selected="true"] {
    color: var(--teal) !important;
    border-bottom: 2px solid var(--teal) !important;
    background: var(--teal-dim) !important;
}

/* ── MOBILE ── */
@media(max-width:760px){
    .block-container{ padding: 1.2rem 0.9rem 3rem !important; }
    .hero-wrap{ padding: 1.4rem 1.2rem !important; }
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# MODEL LOADING
# =========================================================
@st.cache_resource(show_spinner=False)
def load_artifacts():
    required = [
        "rf_model.pkl",
        "scaler.pkl",
        "label_encoders.pkl",
        "target_encoder.pkl",
        "feature_names.pkl",
    ]
    missing = [name for name in required if not (MODEL_DIR / name).exists()]
    if missing:
        return None, None, None, None, None, missing, None, None

    model          = joblib.load(MODEL_DIR / "rf_model.pkl")
    scaler         = joblib.load(MODEL_DIR / "scaler.pkl")
    label_encoders = joblib.load(MODEL_DIR / "label_encoders.pkl")
    target_encoder = joblib.load(MODEL_DIR / "target_encoder.pkl")
    feature_names  = list(joblib.load(MODEL_DIR / "feature_names.pkl"))

    model_name = "Random Forest"
    if (MODEL_DIR / "model_name.pkl").exists():
        try:
            model_name = str(joblib.load(MODEL_DIR / "model_name.pkl"))
        except Exception:
            pass

    metrics = None
    if (MODEL_DIR / "model_metrics.pkl").exists():
        try:
            metrics = joblib.load(MODEL_DIR / "model_metrics.pkl")
        except Exception:
            pass

    return model, scaler, label_encoders, target_encoder, feature_names, [], model_name, metrics


model, scaler, le_dict, le_target, feature_names, missing_model_files, model_name, saved_metrics = load_artifacts()


# =========================================================
# HELPER FUNCTIONS  (all original logic preserved)
# =========================================================
def find_chart(*names):
    for name in names:
        p = BASE_DIR / name
        if p.exists():
            return p
    return None


def show_chart(title, description, *filenames):
    path = find_chart(*filenames)
    if path:
        st.markdown(f'<p class="chart-head">{title}</p>', unsafe_allow_html=True)
        if description:
            st.markdown(f'<p class="chart-desc">{description}</p>', unsafe_allow_html=True)
        st.markdown('<div class="chart-img">', unsafe_allow_html=True)
        st.image(str(path), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
        st.markdown('<hr class="sec-divider">', unsafe_allow_html=True)
    else:
        st.markdown(
            f'<div class="chart-missing">📂 <b>{title}</b> — chart file not found.<br>'
            f'<span style="opacity:.6">Run the Jupyter Notebook first to generate this chart.</span></div>',
            unsafe_allow_html=True,
        )


def encoder_options(possible_columns, fallback_options):
    if le_dict:
        for col in possible_columns:
            if col in le_dict:
                return [str(x) for x in le_dict[col].classes_]
    return fallback_options


def first_existing_column(possible_columns, default_name):
    if feature_names:
        for col in possible_columns:
            if col in feature_names or (le_dict and col in le_dict):
                return col
    return default_name


def _as_str(value):
    if value is None:
        return ""
    return str(value).strip()


def _get_any(raw_values, possible_names, default=None):
    """Get a value from raw_values using exact or case-insensitive column aliases."""
    for name in possible_names:
        if name in raw_values:
            return raw_values[name]

    lower_map = {str(k).lower().replace(" ", "_"): v for k, v in raw_values.items()}
    for name in possible_names:
        key = str(name).lower().replace(" ", "_")
        if key in lower_map:
            return lower_map[key]

    return default


def _parse_hour(value, default=8):
    """Convert HH:MM, minutes, or number into an hour value."""
    try:
        if isinstance(value, str) and ":" in value:
            return int(value.split(":")[0]) % 24
        n = float(value)
        if n > 23:
            return int(n // 60) % 24
        return int(n) % 24
    except Exception:
        return default


def _time_period(hour):
    if 5 <= hour <= 11:
        return "Morning"
    if 12 <= hour <= 16:
        return "Afternoon"
    if 17 <= hour <= 20:
        return "Evening"
    return "Night"


def _age_group(age):
    try:
        age = float(age)
    except Exception:
        age = 30
    if age <= 25:
        return "18-25"
    if age <= 35:
        return "26-35"
    if age <= 45:
        return "36-45"
    if age <= 55:
        return "46-55"
    if age <= 70:
        return "56-70"
    return "70+"


def _is_weekend(day):
    return 1 if str(day).strip().lower() in ["saturday", "sunday", "sat", "sun", "5", "6"] else 0


def _pick_existing_class(column_name, candidates):
    """
    Pick a candidate that actually exists in the saved LabelEncoder classes.
    This prevents engineered categorical features from falling back to the first class,
    which can make predictions look unchanged.
    """
    if not le_dict or column_name not in le_dict:
        return candidates[0] if candidates else ""

    classes = [str(x) for x in le_dict[column_name].classes_]
    class_map = {c.lower().strip(): c for c in classes}

    for cand in candidates:
        c = str(cand).strip()
        if c.lower() in class_map:
            return class_map[c.lower()]

    # Try loose contains matching for names like "Rainy_Wet", "Rainy-Wet", etc.
    for cand in candidates:
        c = str(cand).lower().replace("_", " ").replace("-", " ").strip()
        for cls in classes:
            cls_norm = cls.lower().replace("_", " ").replace("-", " ").strip()
            if c and (c == cls_norm or c in cls_norm or cls_norm in c):
                return cls

    return classes[0] if classes else (candidates[0] if candidates else "")


def _infer_feature_value(col, raw_values):
    """
    Build values for engineered features created inside the updated notebook.
    Without this, those features become 0 in the app, so changing inputs may not change
    the predicted Minor / Serious / Fatal result.
    """
    col_l = col.lower().replace(" ", "_")

    district = _get_any(raw_values, ["District", "Location", "City"], "Colombo")
    road_type = _get_any(raw_values, ["Road_Type", "Road Type", "RoadType"], "National Highway")
    time_value = _get_any(raw_values, ["Time_of_Day", "Time", "TimeOfDay"], "08:00")
    day = _get_any(raw_values, ["Day_of_Week", "Day", "DayOfWeek"], "Monday")
    weather = _get_any(raw_values, ["Weather", "Weather_Condition", "Weather Condition"], "Clear")
    light = _get_any(raw_values, ["Light_Condition", "Light Condition", "Light"], "Daylight")
    vehicle = _get_any(raw_values, ["Vehicle_Type", "Vehicle Type", "Vehicle"], "Car")
    surface = _get_any(raw_values, ["Road_Surface", "Road Surface", "Surface"], "Dry")
    gender = _get_any(raw_values, ["Driver_Gender", "Gender", "Driver Gender"], "Male")
    age = float(_get_any(raw_values, ["Driver_Age", "Driver Age", "Age"], 30) or 30)
    casualties = int(_get_any(raw_values, ["Casualties", "Number_of_Casualties", "Casualty_Count"], 1) or 0)
    speed = int(_get_any(raw_values, ["Speed_Limit", "Speed Limit", "Speed"], 50) or 50)
    vehicles = int(_get_any(raw_values, ["Num_Vehicles", "Number_of_Vehicles", "Vehicles_Involved", "Vehicles"], 2) or 1)
    year = int(_get_any(raw_values, ["Year", "Accident_Year"], 2025) or 2025)
    month = int(_get_any(raw_values, ["Month", "Accident_Month"], 6) or 6)

    hour = _parse_hour(time_value)
    minute = 0
    try:
        if isinstance(time_value, str) and ":" in time_value:
            minute = int(time_value.split(":")[1])
    except Exception:
        minute = 0

    # Raw feature aliases
    if col_l in ["district", "location", "city"]:
        return district
    if col_l in ["road_type", "roadtype"]:
        return road_type
    if col_l in ["time_of_day", "time", "timeofday"]:
        return time_value
    if col_l in ["day_of_week", "day", "dayofweek"]:
        return day
    if col_l in ["weather", "weather_condition"]:
        return weather
    if col_l in ["light_condition", "light"]:
        return light
    if col_l in ["vehicle_type", "vehicle"]:
        return vehicle
    if col_l in ["road_surface", "surface"]:
        return surface
    if col_l in ["driver_gender", "gender"]:
        return gender
    if col_l in ["driver_age", "age"]:
        return age
    if col_l in ["casualties", "number_of_casualties", "casualty_count"]:
        return casualties
    if col_l in ["speed_limit", "speed"]:
        return speed
    if col_l in ["num_vehicles", "number_of_vehicles", "vehicles_involved", "vehicles"]:
        return vehicles
    if col_l in ["year", "accident_year"]:
        return year
    if col_l in ["month", "accident_month"]:
        return month

    # Engineered numerical features
    if col_l in ["hour", "accident_hour"]:
        return hour
    if col_l in ["minute"]:
        return minute
    if col_l in ["is_weekend", "weekend"]:
        return _is_weekend(day)
    if col_l in ["speed_x_vehicles", "speed_vehicles", "speed_limit_x_num_vehicles"]:
        return speed * vehicles
    if col_l in ["casualties_per_vehicle", "casualties_per_vehicles"]:
        return casualties / max(vehicles, 1)
    if col_l in ["is_night", "night"]:
        return 1 if (hour >= 20 or hour <= 5) else 0
    if col_l in ["is_rush_hour", "rush_hour"]:
        return 1 if hour in [7, 8, 9, 16, 17, 18, 19] else 0

    # Engineered categorical features
    if col_l in ["time_period", "period_of_day", "day_period"]:
        return _pick_existing_class(col, [_time_period(hour), _time_period(hour).lower()])

    if col_l in ["driver_age_group", "age_group"]:
        ag = _age_group(age)
        return _pick_existing_class(col, [ag, ag.replace("-", "_"), ag.replace("-", " to ")])

    if col_l in ["weather_road_condition", "weather_road_surface", "weather_surface"]:
        candidates = [
            f"{weather}_{surface}", f"{weather}-{surface}", f"{weather} {surface}",
            f"{surface}_{weather}", f"{surface}-{weather}", f"{surface} {weather}",
        ]
        return _pick_existing_class(col, candidates)

    if col_l in ["vehicle_road_type", "vehicle_road", "vehicle_roadtype"]:
        candidates = [
            f"{vehicle}_{road_type}", f"{vehicle}-{road_type}", f"{vehicle} {road_type}",
            f"{road_type}_{vehicle}", f"{road_type}-{vehicle}", f"{road_type} {vehicle}",
        ]
        return _pick_existing_class(col, candidates)

    if col_l in ["weather_light_condition", "weather_light"]:
        candidates = [
            f"{weather}_{light}", f"{weather}-{light}", f"{weather} {light}",
            f"{light}_{weather}", f"{light}-{weather}", f"{light} {weather}",
        ]
        return _pick_existing_class(col, candidates)

    # Unknown engineered feature fallback
    if le_dict and col in le_dict:
        return _pick_existing_class(col, ["Unknown", "Other", "0"])
    return 0


def safe_label_encode(column_name, value):
    le = le_dict[column_name]
    classes = [str(x) for x in le.classes_]
    value = str(value).strip()

    # exact match
    if value in classes:
        return int(le.transform([value])[0])

    # case-insensitive match
    lower_map = {c.lower().strip(): c for c in classes}
    if value.lower() in lower_map:
        return int(le.transform([lower_map[value.lower()]])[0])

    # numeric-looking match, e.g. 1 vs 1.0
    try:
        value_num = float(value)
        for c in classes:
            try:
                if float(c) == value_num:
                    return int(le.transform([c])[0])
            except Exception:
                pass
    except Exception:
        pass

    # final fallback
    return int(le.transform([classes[0]])[0])


def prepare_model_input(raw_values):
    # Build every feature used in training. Raw columns come directly from the form;
    # engineered columns are derived from the current form values.
    row = {}
    for col in feature_names:
        if col in raw_values:
            row[col] = raw_values[col]
        else:
            row[col] = _infer_feature_value(col, raw_values)

    inp = pd.DataFrame([row], columns=feature_names)

    # Encode categorical columns using the saved encoders.
    for col in inp.columns:
        if col in le_dict:
            inp[col] = safe_label_encode(col, inp.loc[0, col])

    # Convert remaining values to numeric.
    for col in inp.columns:
        inp[col] = pd.to_numeric(inp[col], errors="coerce").fillna(0)

    return inp[feature_names]


def decode_prediction(value):
    try:
        return str(le_target.inverse_transform([value])[0])
    except Exception:
        return str(value)


def severity_name_from_value(value):
    text = str(value).strip()
    low  = text.lower()
    if "fatal"   in low: return "Fatal"
    if "serious" in low: return "Serious"
    if "minor"   in low: return "Minor"
    mapping = {"0": "Minor", "0.0": "Minor", "1": "Serious", "1.0": "Serious", "2": "Fatal", "2.0": "Fatal"}
    return mapping.get(text, text)


def readable_prediction(value):
    return severity_name_from_value(decode_prediction(value))


def readable_model_classes():
    if hasattr(model, "classes_"):
        return [severity_name_from_value(decode_prediction(x)) for x in model.classes_]
    return []


def result_class(label):
    low = str(label).lower()
    if "fatal"   in low: return "result-fatal",   "💀", "FATAL ACCIDENT",   "Immediate emergency response required."
    if "serious" in low: return "result-serious",  "🔴", "SERIOUS ACCIDENT", "Urgent medical and police response recommended."
    return                       "result-minor",   "🟡", "MINOR ACCIDENT",   "Standard police response and documentation recommended."


def fill_class(label):
    low = str(label).lower()
    if "fatal"   in low: return "fill-fatal"
    if "serious" in low: return "fill-serious"
    if "minor"   in low: return "fill-minor"
    return "fill-other"


def metric_value(key, fallback="N/A"):
    if isinstance(saved_metrics, dict):
        val = saved_metrics.get(key)
        if isinstance(val, (int, float)):
            return f"{val*100:.1f}%" if val <= 1 else f"{val:.1f}%"
    return fallback


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================
with st.sidebar:
    st.markdown("""
<div class="sidebar-logo">
  <div class="sidebar-logo-icon">🚨</div>
  <div>
    <div class="sidebar-logo-text">AccidentAI</div>
    <div class="sidebar-logo-sub">SL Road Safety · ML System</div>
  </div>
</div>
""", unsafe_allow_html=True)

    st.markdown("---")
    page = st.radio(
        "Navigation",
        ["🏠  Home", "🔮  Predict", "📊  Insights", "📈  Performance", "ℹ️  About"],
        index=0,
        label_visibility="collapsed",
    )
    page_key = page.split("  ", 1)[1] if "  " in page else page

    st.markdown("---")
    st.markdown(
        '<div style="font-size:0.75rem;color:#4a7080;line-height:1.7;">'
        'NIBM HNDSE 25.1<br>Machine Learning CW<br>Sri Lanka Police Traffic Division'
        '</div>',
        unsafe_allow_html=True,
    )


# =========================================================
# HOME PAGE
# =========================================================
if page_key == "Home":
    st.markdown("""
<div class="hero-wrap">
  <div class="hero-chip">🇱🇰 Sri Lanka Road Safety Initiative</div>
  <h1 class="hero-title">Predict Road Accident<br>Severity with ML</h1>
  <p class="hero-sub">
    A data-driven accident severity prediction system designed to support Sri Lanka Police Traffic Division
    in emergency resource allocation and road safety planning.
  </p>
</div>
""", unsafe_allow_html=True)

    # Metric cards
    cards = [
        ("15",                      "Input Features"),
        ("3",                       "Severity Classes"),
        (model_name or "ML",        "Final Model"),
        (metric_value("accuracy"),  "Model Accuracy"),
    ]
    cols = st.columns(4)
    for col, (val, lbl) in zip(cols, cards):
        with col:
            st.markdown(f"""
<div class="mc">
  <div class="mc-val">{val}</div>
  <div class="mc-lbl">{lbl}</div>
</div>""", unsafe_allow_html=True)

    st.markdown('<hr class="sec-divider">', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<p class="sec-head">🎯 Project Goal</p>', unsafe_allow_html=True)
        st.markdown("""
<div class="info-card">
This project predicts whether a road accident is <b>Minor</b>, <b>Serious</b>, or <b>Fatal</b>
using accident-related features such as location, time, road condition, weather, vehicle type,
casualties, and driver information.
</div>""", unsafe_allow_html=True)
    with c2:
        st.markdown('<p class="sec-head">🧠 ML Techniques Used</p>', unsafe_allow_html=True)
        st.markdown("""
<div class="info-card">
Supervised learning models, PCA dimensionality reduction, K-Means clustering, ROC-AUC evaluation,
confusion matrix analysis, and Grid Search hyperparameter tuning are all included in this system.
</div>""", unsafe_allow_html=True)

    st.markdown('<hr class="sec-divider">', unsafe_allow_html=True)
    st.markdown('<p class="sec-head">⚡ Quick Start</p>', unsafe_allow_html=True)

    q1, q2, q3 = st.columns(3)
    steps = [
        ("01", "🔮 Predict", "Go to the Predict page, fill in accident details, and get an instant severity prediction."),
        ("02", "📊 Insights", "Explore EDA charts, risk factor analysis, and feature importance visualisations."),
        ("03", "📈 Performance", "Review model accuracy metrics, confusion matrices, and ROC-AUC curves."),
    ]
    for col, (num, title, desc) in zip([q1, q2, q3], steps):
        with col:
            st.markdown(f"""
<div class="info-card" style="border-top:3px solid var(--teal);">
  <div style="font-family:var(--font-mono);font-size:0.72rem;color:var(--teal);letter-spacing:.15em;margin-bottom:.5rem;">STEP {num}</div>
  <div style="font-family:var(--font-head);font-size:1.05rem;font-weight:700;margin-bottom:.45rem;">{title}</div>
  <div style="font-size:0.88rem;">{desc}</div>
</div>""", unsafe_allow_html=True)


# =========================================================
# PREDICT PAGE
# =========================================================
elif page_key == "Predict":
    st.markdown("""
<div class="hero-wrap">
  <div class="hero-chip">🔮 Real-Time Prediction</div>
  <h1 class="hero-title">Predict Accident Severity</h1>
  <p class="hero-sub">Enter accident details below and generate the predicted severity class instantly.</p>
</div>
""", unsafe_allow_html=True)

    if missing_model_files:
        st.error("Model files missing in /model folder: " + ", ".join(missing_model_files))
        st.info("Run the Jupyter Notebook first (Kernel → Restart & Run All), then restart this app.")
        st.stop()

    # Build option lists
    district_options = encoder_options(["District", "Location", "City"],
        ["Colombo","Gampaha","Kandy","Galle","Matara","Kurunegala","Ratnapura",
         "Badulla","Anuradhapura","Jaffna","Trincomalee","Batticaloa","Hambantota","Kalutara","Ampara"])
    road_type_options = encoder_options(["Road_Type","Road Type","RoadType"],
        ["National Highway","State Highway","Urban Road","Village Road"])
    day_options = encoder_options(["Day_of_Week","Day","DayOfWeek"],
        ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"])
    weather_options = encoder_options(["Weather","Weather_Condition","Weather Condition"],
        ["Clear","Rainy","Foggy","Hazy","Stormy"])
    light_options   = encoder_options(["Light_Condition","Light Condition","Light"],
        ["Daylight","Dark","Dawn","Dusk"])
    surface_options = encoder_options(["Road_Surface","Road Surface","Surface"],
        ["Dry","Wet","Damaged","Under Construction"])
    vehicle_options = encoder_options(["Vehicle_Type","Vehicle Type","Vehicle"],
        ["Two-Wheeler","Auto-Rickshaw","Car","Bus","Truck","Cycle","Pedestrian"])
    gender_options  = encoder_options(["Driver_Gender","Gender","Driver Gender"],
        ["Male","Female"])

    with st.form("prediction_form", clear_on_submit=False):
        col1, col2, col3 = st.columns(3, gap="large")

        with col1:
            st.markdown('<div class="form-section-head">📍 Location &amp; Time</div>', unsafe_allow_html=True)
            district  = st.selectbox("District / Location", district_options)
            road_type = st.selectbox("Road Type", road_type_options)
            hour      = st.slider("Hour (24h)", min_value=0, max_value=23, value=8)
            minute    = st.select_slider("Minute", options=[0, 15, 30, 45], value=0)
            day       = st.selectbox("Day of Week", day_options)
            year      = st.selectbox("Year", [2010, 2011, 2012, 2023, 2024, 2025, 2026])
            month     = st.slider("Month", min_value=1, max_value=12, value=6)

        with col2:
            st.markdown('<div class="form-section-head">🌤️ Road Conditions</div>', unsafe_allow_html=True)
            weather   = st.selectbox("Weather", weather_options)
            light     = st.selectbox("Light Condition", light_options)
            surface   = st.selectbox("Road Surface", surface_options)
            speed     = st.select_slider("Speed Limit (km/h)", options=[30, 50, 70, 100, 120], value=50)
            vehicles  = st.slider("Vehicles Involved", min_value=1, max_value=5, value=2)

        with col3:
            st.markdown('<div class="form-section-head">🚗 Vehicle &amp; Driver</div>', unsafe_allow_html=True)
            vehicle    = st.selectbox("Vehicle Type", vehicle_options)
            age        = st.slider("Driver Age", min_value=18, max_value=70, value=30)
            gender     = st.radio("Driver Gender", gender_options, horizontal=True)
            casualties = st.slider("Casualties", min_value=0, max_value=10, value=1)

        submitted = st.form_submit_button("⚡ Predict Accident Severity")

    if submitted:
        time_of_day = f"{hour:02d}:{minute:02d}"

        district_col   = first_existing_column(["District","Location","City"],                    "District")
        road_type_col  = first_existing_column(["Road_Type","Road Type","RoadType"],              "Road_Type")
        time_col       = first_existing_column(["Time_of_Day","Time","TimeOfDay"],                "Time_of_Day")
        day_col        = first_existing_column(["Day_of_Week","Day","DayOfWeek"],                 "Day_of_Week")
        weather_col    = first_existing_column(["Weather","Weather_Condition","Weather Condition"],"Weather")
        light_col      = first_existing_column(["Light_Condition","Light Condition","Light"],     "Light_Condition")
        vehicle_col    = first_existing_column(["Vehicle_Type","Vehicle Type","Vehicle"],         "Vehicle_Type")
        num_vehicle_col= first_existing_column(["Num_Vehicles","Number_of_Vehicles","Vehicles_Involved","Vehicles"],"Num_Vehicles")
        surface_col    = first_existing_column(["Road_Surface","Road Surface","Surface"],         "Road_Surface")
        age_col        = first_existing_column(["Driver_Age","Driver Age","Age"],                 "Driver_Age")
        gender_col     = first_existing_column(["Driver_Gender","Gender","Driver Gender"],        "Driver_Gender")
        casualties_col = first_existing_column(["Casualties","Number_of_Casualties","Casualty_Count"],"Casualties")
        speed_col      = first_existing_column(["Speed_Limit","Speed Limit","Speed"],             "Speed_Limit")
        year_col       = first_existing_column(["Year","Accident_Year"],                          "Year")
        month_col      = first_existing_column(["Month","Accident_Month"],                        "Month")

        raw_values = {
            district_col:    district,
            road_type_col:   road_type,
            time_col:        time_of_day,
            day_col:         day,
            weather_col:     weather,
            light_col:       light,
            vehicle_col:     vehicle,
            num_vehicle_col: int(vehicles),
            surface_col:     surface,
            age_col:         float(age),
            gender_col:      gender,
            casualties_col:  int(casualties),
            speed_col:       int(speed),
            year_col:        int(year),
            month_col:       int(month),
        }

        try:
            inp    = prepare_model_input(raw_values)
            scaled = scaler.transform(inp)
            pred   = model.predict(scaled)[0]
            label  = readable_prediction(pred)
            css_class, emoji, title, subtitle = result_class(label)

            st.markdown(f"""
<div class="result-wrap {css_class}">
  <div class="result-emoji">{emoji}</div>
  <div class="result-label">Prediction Result</div>
  <div class="result-title">{title}</div>
  <div class="result-sub">{subtitle}</div>
</div>""", unsafe_allow_html=True)

            if hasattr(model, "predict_proba"):
                proba   = model.predict_proba(scaled)[0]
                classes = readable_model_classes()
                st.markdown("""
<div style="margin-top:1.8rem;">
  <div style="font-family:var(--font-head);font-size:1rem;font-weight:700;
              letter-spacing:.06em;text-transform:uppercase;color:var(--text-mid);
              margin-bottom:1rem;">
    📊 Prediction Confidence
  </div>
""", unsafe_allow_html=True)
                for cls, prob in zip(classes, proba):
                    pct = float(prob) * 100
                    fc  = fill_class(cls)
                    st.markdown(f"""
<div class="conf-row">
  <div class="conf-meta">
    <span class="conf-name">{cls}</span>
    <span class="conf-pct">{pct:.1f}%</span>
  </div>
  <div class="conf-track">
    <div class="conf-fill {fc}" style="width:{pct}%"></div>
  </div>
</div>""", unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

        except Exception as exc:
            st.error("Prediction failed. Ensure model files match the current notebook output.")
            st.exception(exc)


# =========================================================
# INSIGHTS PAGE
# =========================================================
elif page_key == "Insights":
    st.markdown("""
<div class="hero-wrap">
  <div class="hero-chip">📊 Data Analysis</div>
  <h1 class="hero-title">Accident Data Insights</h1>
  <p class="hero-sub">Charts generated from the Jupyter Notebook displayed here for interpretation and presentation support.</p>
</div>
""", unsafe_allow_html=True)

    tabs = st.tabs(["📋 EDA", "⚠️ Risk Factors", "🔬 Feature Analysis", "🔵 Unsupervised"])

    with tabs[0]:
        show_chart("Severity Distribution", "Target class distribution before model training.",
                   "chart_01_severity_distribution.png", "chart_01_severity.png")
        show_chart("Dataset Summary", "Preview and structural overview of the accident dataset.",
                   "chart_02_dataset_summary.png", "chart_04_dataset_preview.png")
        show_chart("Missing Values", "Missing value analysis across dataset columns.",
                   "chart_03_missing_values.png", "chart_03_missing.png", "chart_02_missing_values.png")
        show_chart("Outlier Detection", "Boxplots used to inspect possible outliers.",
                   "chart_04_outliers.png", "chart_03_outliers.png")

    with tabs[1]:
        show_chart("Severity by District", "Location-based accident severity analysis for resource allocation.",
                   "chart_05_severity_by_district.png")
        show_chart("Severity by Time", "Time-based accident severity patterns.",
                   "chart_06_severity_by_time.png")
        show_chart("Severity by Vehicle Type", "Vehicle category impact on accident severity.",
                   "chart_07_severity_by_vehicle_type.png")
        show_chart("Severity by Road Surface", "Road condition impact on accident severity.",
                   "chart_08_severity_by_road_surface.png")
        show_chart("Severity by Weather", "Weather condition impact on accident severity.",
                   "chart_09_severity_by_weather.png")
        show_chart("Driver Age vs Severity", "Driver age group relationship with severity.",
                   "chart_10_driver_age_vs_severity.png")

    with tabs[2]:
        show_chart("Correlation Heatmap", "Correlation among encoded features and severity.",
                   "chart_11_correlation.png", "chart_05_correlation.png")
        show_chart("Feature Importance", "Most influential features according to the final tree-based model.",
                   "chart_12_feature_importance.png", "chart_06_feature_importance.png")

    with tabs[3]:
        show_chart("PCA 2D Feature Space", "Dimensionality reduction visualisation.",
                   "chart_13_pca.png", "chart_07_pca.png")
        show_chart("K-Means Clustering", "Cluster analysis and elbow method visualisation.",
                   "chart_14_kmeans.png", "chart_12_kmeans.png")


# =========================================================
# PERFORMANCE PAGE
# =========================================================
elif page_key == "Performance":
    st.markdown("""
<div class="hero-wrap">
  <div class="hero-chip">📈 Model Evaluation</div>
  <h1 class="hero-title">Performance Analysis</h1>
  <p class="hero-sub">Model comparison, confusion matrix, classification report, ROC-AUC and Grid Search results.</p>
</div>
""", unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    for col, key, label in [
        (c1, "accuracy",  "Accuracy"),
        (c2, "precision", "Precision"),
        (c3, "recall",    "Recall"),
        (c4, "f1",        "F1-Score"),
    ]:
        with col:
            st.markdown(f"""
<div class="mc">
  <div class="mc-val">{metric_value(key)}</div>
  <div class="mc-lbl">{label}</div>
</div>""", unsafe_allow_html=True)

    st.markdown('<hr class="sec-divider">', unsafe_allow_html=True)

    show_chart("Model Performance Comparison", "Comparison of trained supervised machine learning models.",
               "chart_15_model_comparison.png", "chart_08_model_comparison.png")
    show_chart("Confusion Matrices", "Correct and incorrect predictions for each severity class.",
               "chart_16_confusion_matrices.png", "chart_09_confusion_matrices.png")
    show_chart("Classification Report", "Precision, recall and F1-score by class.",
               "chart_17_classification_report.png")
    show_chart("ROC-AUC Curves", "ROC-AUC evaluation for multiclass classification.",
               "chart_18_roc_auc.png", "chart_10_roc_auc.png")
    show_chart("Grid Search Results", "Hyperparameter tuning results and best parameter selection.",
               "chart_19_gridsearch.png", "chart_11_gridsearch.png")


# =========================================================
# ABOUT PAGE
# =========================================================
elif page_key == "About":
    st.markdown("""
<div class="hero-wrap">
  <div class="hero-chip">🎓 Project Information</div>
  <h1 class="hero-title">About This Project</h1>
  <p class="hero-sub">Machine Learning for Artificial Intelligence · NIBM HNDSE 25.1</p>
</div>
""", unsafe_allow_html=True)

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown('<p class="sec-head">📋 Project Details</p>', unsafe_allow_html=True)
        st.markdown("""
<div class="info-card">
  <b>Institution:</b> National Institute of Business Management<br>
  <b>Programme:</b> Higher National Diploma in Software Engineering<br>
  <b>Module:</b> Machine Learning for Artificial Intelligence<br>
  <b>Batch:</b> HNDSE 25.1 FT<br>
  <b>Target User:</b> Sri Lanka Police Traffic Division
</div>""", unsafe_allow_html=True)

    with right:
        st.markdown('<p class="sec-head">🛠️ Technology Stack</p>', unsafe_allow_html=True)
        st.markdown("""
<div class="info-card">
  <div style="line-height:2.2;">
    <span class="tech-badge">Python</span>
    <span class="tech-badge">Pandas</span>
    <span class="tech-badge">NumPy</span>
    <span class="tech-badge">Scikit-learn</span>
    <span class="tech-badge">Matplotlib</span>
    <span class="tech-badge">Seaborn</span>
    <span class="tech-badge">Joblib</span>
    <span class="tech-badge">Streamlit</span>
  </div>
</div>""", unsafe_allow_html=True)

    st.markdown('<hr class="sec-divider">', unsafe_allow_html=True)
    st.markdown('<p class="sec-head">✅ Practical Use</p>', unsafe_allow_html=True)
    st.markdown("""
<div class="info-card">
The system supports data-driven emergency planning by identifying accident severity patterns based on
location, time, vehicle type, weather, road surface and driver-related inputs.
It should be used as <b>decision support</b>, not as a replacement for human judgment.
</div>""", unsafe_allow_html=True)
