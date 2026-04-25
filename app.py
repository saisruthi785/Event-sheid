import streamlit as st
import pickle
import numpy as np

st.set_page_config(page_title="Event Shield", page_icon="🛡️", layout="centered")

# ── Theme toggle ──────────────────────────────────────────────
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True

col_brand, col_toggle = st.columns([4, 1])
with col_toggle:
    label = "☀ Light" if st.session_state.dark_mode else "◑ Dark"
    if st.button(label, key="theme_btn"):
        st.session_state.dark_mode = not st.session_state.dark_mode
        st.rerun()

dark = st.session_state.dark_mode

# ── CSS ───────────────────────────────────────────────────────
if dark:
    bg        = "#0a0e1a"
    bg2       = "#131929"
    bg3       = "#0d1625"
    accent    = "#4f46e5"
    border    = "#1e2d45"
    txt       = "#e8eaf0"
    txt2      = "#6b7280"
    txt_acc   = "#a5b4fc"
    tag_d_bg  = "#1a1040"; tag_d_c = "#a78bfa"
    tag_t_bg  = "#052e1a"; tag_t_c = "#34d399"
    rec_vi    = "#160d40"; rec_vi_c = "#c4b5fd"
    rec_vg    = "#052e1a"; rec_vg_c = "#6ee7b7"
    rec_vb    = "#071e36"; rec_vb_c = "#93c5fd"
    warn_bg   = "#1c1505"; warn_c   = "#fbbf24"
    err_bg    = "#1f0a0a"; err_c    = "#f87171"
else:
    bg        = "#f0f2ff"
    bg2       = "#ffffff"
    bg3       = "#ede9fe"
    accent    = "#4338ca"
    border    = "#c7d2fe"
    txt       = "#1e1b4b"
    txt2      = "#6366f1"
    txt_acc   = "#4338ca"
    tag_d_bg  = "#ede9fe"; tag_d_c = "#5b21b6"
    tag_t_bg  = "#d1fae5"; tag_t_c = "#065f46"
    rec_vi    = "#ede9fe"; rec_vi_c = "#4c1d95"
    rec_vg    = "#d1fae5"; rec_vg_c = "#064e3b"
    rec_vb    = "#dbeafe"; rec_vb_c = "#1e3a8a"
    warn_bg   = "#fef3c7"; warn_c   = "#92400e"
    err_bg    = "#fee2e2"; err_c    = "#991b1b"

st.markdown(f"""
<style>
  .stApp {{ background:{bg}; color:{txt}; }}
  section[data-testid="stSidebar"] {{ display:none; }}

  /* all inputs */
  .stSelectbox > div > div,
  .stNumberInput input {{
    background:{bg2} !important;
    border:0.5px solid {border} !important;
    color:{txt} !important;
    border-radius:9px !important;
  }}
  .stSlider > div > div > div {{ background:{accent} !important; }}
  .stSlider [data-baseweb="slider"] > div {{ background:{border} !important; }}

  /* labels */
  label {{ color:{txt2} !important; font-size:12px !important;
           text-transform:uppercase; letter-spacing:0.7px; }}

  /* button */
  .stButton > button {{
    background:{accent} !important; color:#fff !important;
    border:none !important; border-radius:10px !important;
    padding:0.55rem 1.5rem !important; font-size:14px !important;
    font-weight:500 !important;
  }}
  div[data-testid="column"]:last-child .stButton > button {{
    background:{bg2} !important; color:{txt_acc} !important;
    border:0.5px solid {border} !important;
    font-size:12px !important; padding:0.4rem 1rem !important;
    border-radius:20px !important;
  }}

  /* metric cards */
  div[data-testid="metric-container"] {{
    background:{bg2} !important; border:0.5px solid {border} !important;
    border-radius:12px !important; padding:1rem !important;
  }}
  div[data-testid="metric-container"] label {{ color:{txt2} !important; }}
  div[data-testid="metric-container"] div[data-testid="stMetricValue"] {{
    color:{txt_acc} !important; font-size:22px !important;
  }}

  /* divider */
  hr {{ border-color:{border} !important; }}

  /* hide streamlit chrome */
  #MainMenu, footer, header {{ visibility:hidden; }}
</style>
""", unsafe_allow_html=True)

# ── Brand header ──────────────────────────────────────────────
with col_brand:
    st.markdown(f"""
    <div style="display:flex;align-items:center;gap:12px;padding-bottom:4px">
      <div style="background:{accent};border-radius:10px;width:40px;height:40px;
                  display:flex;align-items:center;justify-content:center;font-size:20px">🛡️</div>
      <div>
        <div style="font-size:20px;font-weight:600;color:{txt};letter-spacing:-0.4px">Event Shield</div>
        <div style="font-size:12px;color:{txt2}">Trust & Demand Prediction System</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown(f"<hr style='border-color:{border};margin:12px 0 20px'>", unsafe_allow_html=True)

# ── Load models ───────────────────────────────────────────────
clf         = pickle.load(open("event_demand.pkl", "rb"))
reg         = pickle.load(open("event_price.pkl",  "rb"))
trust_model = pickle.load(open("event_trust.pkl",  "rb"))
le_cat      = pickle.load(open("le_cat.pkl",  "rb"))
le_loc      = pickle.load(open("le_loc.pkl",  "rb"))
le_day      = pickle.load(open("le_day.pkl",  "rb"))
le_dem      = pickle.load(open("le_dem.pkl",  "rb"))
le_trust    = pickle.load(open("le_trust.pkl","rb"))

# ── Inputs ────────────────────────────────────────────────────
c1, c2 = st.columns(2)
with c1:
    category   = st.selectbox("Category", le_cat.classes_)
    day        = st.selectbox("Day", le_day.classes_)
    popularity = st.number_input("Popularity", value=5000, step=500)
with c2:
    location   = st.selectbox("Location", le_loc.classes_)
    rating     = st.slider("Rating", 1.0, 10.0, 7.0, step=0.1)
    duration   = st.number_input("Duration (minutes)", value=120, step=10)

price = st.slider("Ticket Price (₹)", 100, 2000, 500, step=50)

st.markdown("<br>", unsafe_allow_html=True)
predict_btn = st.button("🔍 Predict now", use_container_width=True)

# ── Prediction ────────────────────────────────────────────────
if predict_btn:
    data = np.array([[
        le_cat.transform([category])[0],
        le_loc.transform([location])[0],
        le_day.transform([day])[0],
        rating, popularity, duration, price
    ]])

    demand_label = le_dem.inverse_transform(clf.predict(data))[0]
    price_rec    = int(reg.predict(data)[0])
    trust_label  = le_trust.inverse_transform(trust_model.predict(data))[0]
    diff         = price_rec - price

    st.markdown(f"<hr style='border-color:{border};margin:20px 0 16px'>", unsafe_allow_html=True)

    # Tags row
    d_tag = f"<span style='background:{tag_d_bg};color:{tag_d_c};font-size:11px;padding:3px 12px;border-radius:20px;font-weight:500'>{demand_label} demand</span>"
    t_tag = f"<span style='background:{tag_t_bg};color:{tag_t_c};font-size:11px;padding:3px 12px;border-radius:20px;font-weight:500'>{trust_label}</span>"
    st.markdown(f"""
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:14px">
      <span style="font-size:11px;color:{txt2};text-transform:uppercase;letter-spacing:0.8px">Prediction results</span>
      <div style="display:flex;gap:6px">{d_tag} {t_tag}</div>
    </div>
    """, unsafe_allow_html=True)

    # Metrics
    m1, m2, m3 = st.columns(3)
    m1.metric("Demand level",  demand_label)
    m2.metric("Optimal price", f"₹{price_rec:,}")
    m3.metric("Trust status",  trust_label)

    st.markdown("<br>", unsafe_allow_html=True)

    # Recommendations
    def rec(bg_c, text_c, dot_c, msg):
        return f"""<div style="background:{bg_c};color:{text_c};border-radius:9px;
                   padding:10px 14px;font-size:13px;display:flex;align-items:center;
                   gap:9px;margin-bottom:7px">
                   <div style="width:6px;height:6px;border-radius:50%;
                   background:{dot_c};flex-shrink:0"></div>{msg}</div>"""

    if demand_label == "High":
        st.markdown(rec(rec_vi, rec_vi_c, "#7c3aed",
            "High demand detected — increase price by 10–15% and add more slots"), unsafe_allow_html=True)
    elif demand_label == "Medium":
        st.markdown(rec(rec_vb, rec_vb_c, "#3b82f6",
            "Moderate demand — current pricing looks optimal"), unsafe_allow_html=True)
    else:
        st.markdown(rec(warn_bg, warn_c, "#d97706",
            "Low demand — offer early-bird discounts or run promotions"), unsafe_allow_html=True)

    if trust_label == "Trusted":
        st.markdown(rec(rec_vg, rec_vg_c, "#10b981",
            "Event verified as Trusted — safe to book or promote"), unsafe_allow_html=True)
    else:
        st.markdown(rec(err_bg, err_c, "#ef4444",
            "Event flagged as Risky — verify the source before booking!"), unsafe_allow_html=True)

    if diff != 0:
        direction = "above" if diff > 0 else "below"
        tip = f"Recommended price is ₹{abs(diff):,} {direction} current — {'adjust for more revenue' if diff > 0 else 'you may be overpricing'}"
        st.markdown(rec(rec_vb, rec_vb_c, "#3b82f6", tip), unsafe_allow_html=True)