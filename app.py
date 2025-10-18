import streamlit as st
import pandas as pd
import joblib
from datetime import date
from pathlib import Path

# ------------------ Basic Config ------------------
st.set_page_config(page_title="Hotel Cancellation Predictor", page_icon="🏨", layout="centered")

# ------------------ Load CSS ------------------
css_path = Path("style.css")
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

# ------------------ Header ------------------
st.markdown("<div class='title'>🏨 Hotel Cancellation Predictor</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Simple, smooth, and accurate — estimate your guest’s cancellation probability.</div>", unsafe_allow_html=True)

# ------------------ Load Artifacts ------------------
model = joblib.load("xgb_hotel_model.pkl")
scaler = joblib.load("scaler_for_xgb.pkl")
MODEL_FEATURES = getattr(model, "feature_names_in_", None)
SCALER_FEATURES = getattr(scaler, "feature_names_in_", None)

# ------------------ Helpers ------------------
ALIAS = {
    "month": "arrival_date_month",
    "year": "arrival_date_year",
    "week_number": "arrival_date_week_number",
    "day_of_month": "arrival_date_day_of_month",
}

def align_to(ref_cols, df, fill=0.0):
    out = pd.DataFrame(index=df.index)
    for c in ref_cols:
        out[c] = df[c] if c in df.columns else fill
    return out[ref_cols]

def preprocess_row(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = pd.get_dummies(raw_df, columns=["hotel", "market_segment"])
    if SCALER_FEATURES is not None:
        for expected in SCALER_FEATURES:
            if expected not in df.columns and expected in ALIAS:
                src = ALIAS[expected]
                if src in df.columns:
                    df[expected] = df[src]
        for c in SCALER_FEATURES:
            if c not in df.columns:
                df[c] = 0.0
        df.loc[:, SCALER_FEATURES] = scaler.transform(df[SCALER_FEATURES])
    if MODEL_FEATURES is not None:
        df = align_to(MODEL_FEATURES, df, fill=0.0)
    return df.astype(float)

def predict_row(X: pd.DataFrame):
    y = model.predict(X)[0]
    proba = model.predict_proba(X)[0][1] if hasattr(model, "predict_proba") else None
    return y, proba

def run_prediction(inputs: dict):
    X = preprocess_row(pd.DataFrame([inputs]))
    y, p = predict_row(X)
    prob = f"{p*100:.2f}%" if p is not None else "—"
    st.markdown("---")
    st.markdown("## 🎯 Prediction Result")
    if y == 1:
        st.markdown(
            f"""
            <div class='metric-card'>
              <h3 class='card-title'>⚠️ High Risk of Cancellation</h3>
              <div class='card-sub'>Estimated probability: <b class='warn'>{prob}</b></div>
            </div>
            """, unsafe_allow_html=True
        )
        st.warning("Consider confirming with the guest, adding deposit policies, or offering flexible rebooking.")
    else:
        st.markdown(
            f"""
            <div class='metric-card'>
              <h3 class='card-title'>✅ Reservation Appears Stable</h3>
              <div class='card-sub'>Estimated probability: <b class='good'>{prob}</b></div>
            </div>
            """, unsafe_allow_html=True
        )
        st.info("No immediate action is needed — booking looks safe.")

# ------------------ Simple state defaults ------------------
defaults = {
    "hotel_type": "City Hotel",
    "market_segment": "Corporate",
    "is_repeated_guest": False,
    "booking_changes": 0,
    "arrival_date": date.today(),
    "previous_cancellations": 0,
    "previous_bookings_not_canceled": 0,
    "total_of_special_requests": 0,
    "required_car_parking_spaces": 0,
    "lead_time": 30,
    "days_in_waiting_list": 0,
    "adr": 100.0,
    "adults": 2,
    "children": 0,
    "babies": 0,
    "stays_in_weekend_nights": 0,
    "stays_in_week_nights": 3,
    "_auto_predict": False,
}
for k, v in defaults.items():
    st.session_state.setdefault(k, v)

# ================== ACTION BUTTONS (قبل الويدجتس) ==================
col_a, col_b , col_c, col_d = st.columns([1, 1, 1, 1])
with col_a:
    reset_clicked = st.button("↺ Reset")
with col_b:
    go = st.button("🚀 Predict Now", type="primary")
with col_c:
    test_high_risk = st.button("🧪 Test High-Risk", type="secondary")
with col_d:
    test_low_risk = st.button("🧩 Test Low-Risk", type="secondary")

if reset_clicked:
    for k, v in defaults.items():
        st.session_state[k] = v
    st.rerun()

if test_high_risk:
    st.session_state.update({
        "hotel_type": "City Hotel",
        "market_segment": "Online TA",
        "is_repeated_guest": False,
        "booking_changes": 5,
        "arrival_date": date.today(),
        "previous_cancellations": 4,
        "previous_bookings_not_canceled": 0,
        "total_of_special_requests": 0,
        "required_car_parking_spaces": 0,
        "lead_time": 180,
        "days_in_waiting_list": 10,
        "adr": 500.0,
        "adults": 1,
        "children": 0,
        "babies": 0,
        "stays_in_weekend_nights": 0,
        "stays_in_week_nights": 1,
        "_auto_predict": True,
    })
    st.rerun()

if test_low_risk:
    st.session_state.update({
        "hotel_type": "Resort Hotel",
        "market_segment": "Corporate",
        "is_repeated_guest": True,
        "booking_changes": 0,
        "arrival_date": date.today(),
        "previous_cancellations": 0,
        "previous_bookings_not_canceled": 10,
        "total_of_special_requests": 2,
        "required_car_parking_spaces": 1,
        "lead_time": 10,
        "days_in_waiting_list": 0,
        "adr": 150.0,
        "adults": 2,
        "children": 1,
        "babies": 0,
        "stays_in_weekend_nights": 2,
        "stays_in_week_nights": 5,
        "_auto_predict": True,
    })
    st.rerun()

st.markdown("---")

# ------------------ UI Tabs (bound to session_state) ------------------
tab_booking, tab_price, tab_guests = st.tabs(["📅 Booking", "💵 Price", "👨‍👩‍👧 Guests"])

with tab_booking:
    c1, c2 = st.columns(2)
    with c1:
        hotel_opts = ["City Hotel", "Resort Hotel"]
        st.selectbox(
            "Hotel Type",
            hotel_opts,
            index=hotel_opts.index(st.session_state.hotel_type),
            key="hotel_type"
        )
        seg_opts = ["Corporate", "Groups", "Offline TA/TO", "Online TA", "Other"]
        st.selectbox(
            "Market Segment",
            seg_opts,
            index=seg_opts.index(st.session_state.market_segment),
            key="market_segment"
        )
        st.checkbox("Repeated Guest?", key="is_repeated_guest", value=st.session_state.is_repeated_guest)
        st.number_input("Booking Changes", 0, 20, key="booking_changes", value=st.session_state.booking_changes)
    with c2:
        st.date_input("Arrival Date", key="arrival_date", value=st.session_state.arrival_date)
        st.number_input("Previous Cancellations", 0, 50, key="previous_cancellations", value=st.session_state.previous_cancellations)
        st.number_input("Previous Non-Canceled Bookings", 0, 100, key="previous_bookings_not_canceled", value=st.session_state.previous_bookings_not_canceled)
        st.number_input("Special Requests", 0, 10, key="total_of_special_requests", value=st.session_state.total_of_special_requests)
        st.number_input("Parking Spaces", 0, 10, key="required_car_parking_spaces", value=st.session_state.required_car_parking_spaces)

with tab_price:
    c3, c4 = st.columns(2)
    with c3:
        st.number_input("Lead Time (Days)", 0, 1000, key="lead_time", value=st.session_state.lead_time)
        st.number_input("Days in Waiting List", 0, 1000, key="days_in_waiting_list", value=st.session_state.days_in_waiting_list)
    with c4:
        st.number_input("ADR (Average Daily Rate)", 0.0, 10000.0, key="adr", value=float(st.session_state.adr), step=0.01)

with tab_guests:
    c5, c6 = st.columns(2)
    with c5:
        st.number_input("Adults", 1, 20, key="adults", value=st.session_state.adults)
        st.number_input("Children", 0, 20, key="children", value=st.session_state.children)
        st.number_input("Babies", 0, 10, key="babies", value=st.session_state.babies)
    with c6:
        st.number_input("Weekend Nights", 0, 30, key="stays_in_weekend_nights", value=st.session_state.stays_in_weekend_nights)
        st.number_input("Week Nights", 0, 60, key="stays_in_week_nights", value=st.session_state.stays_in_week_nights)

# ------------------ Predict (from current state) ------------------
if go or st.session_state._auto_predict:
    s = st.session_state
    inputs = {
        "hotel": s.hotel_type,
        "market_segment": s.market_segment,
        "is_repeated_guest": 1 if s.is_repeated_guest else 0,
        "booking_changes": s.booking_changes,
        "arrival_date_year": s.arrival_date.year,
        "arrival_date_month": s.arrival_date.month,
        "arrival_date_week_number": s.arrival_date.isocalendar()[1],
        "arrival_date_day_of_month": s.arrival_date.day,
        "previous_cancellations": s.previous_cancellations,
        "previous_bookings_not_canceled": s.previous_bookings_not_canceled,
        "total_of_special_requests": s.total_of_special_requests,
        "required_car_parking_spaces": s.required_car_parking_spaces,
        "lead_time": s.lead_time,
        "days_in_waiting_list": s.days_in_waiting_list,
        "adr": s.adr,
        "adults": s.adults,
        "children": s.children,
        "babies": s.babies,
        "stays_in_weekend_nights": s.stays_in_weekend_nights,
        "stays_in_week_nights": s.stays_in_week_nights,
    }
    run_prediction(inputs)
    st.session_state._auto_predict = False  # stop auto-run

st.markdown("<p class='footer-note'>Made with NOHA & LOLA 💙 — simple, light, and smooth.</p>", unsafe_allow_html=True)
