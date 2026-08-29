# =====================================================================
# ResQFood AI — Intelligent Surplus Food Rescue & Redistribution Network
# Phase 2 Complete National Hackathon Edition
# =====================================================================

import streamlit as st
import pandas as pd
import numpy as np
import pydeck as pdk
from pathlib import Path
from datetime import datetime, timedelta, timezone
from PIL import Image
import json
import io

from db import (
    init_db, create_user, authenticate, add_donation,
    list_available_donations, get_donation, book_donation,
    verify_pickup_and_collect, cancel_donation, mark_delivered,
    get_volunteer_active_rescues, get_volunteer_completed_rescues,
    get_donor_donations, list_hunger_hotspots, add_hunger_hotspot,
    get_stats, get_user_by_id, update_user_location, list_registered_users
)
from ai_engine import (
    haversine_km, calculate_eta_minutes, generate_google_maps_nav_url,
    rescue_priority, priority_label, match_best_beneficiary_hotspot,
    calculate_environmental_impact, predict_daily_surplus,
    get_auto_geolocation, calculate_dynamic_catchment_radius,
    reverse_geocode
)
from food_quality_ai import assess_food_quality, get_food_result_message

try:
    from streamlit_geolocation import streamlit_geolocation
    HAS_STREAMLIT_GEO = True
except Exception:
    HAS_STREAMLIT_GEO = False

# ---------------------------------------------------------------------
# INITIALIZATION & DIRECTORIES
# ---------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

init_db()

# ---------------------------------------------------------------------
# PAGE CONFIG & MODERN DARK THEME CSS
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="ResQFood AI — Zero Waste, Zero Hunger",
    page_icon="🍱",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* Hide Streamlit default header decoration to prevent UI cutoff */
    header[data-testid="stHeader"] {
        background: transparent;
        z-index: 1;
    }
    
    .stApp {
        background: radial-gradient(circle at top right, #0d2818 0%, #081c15 35%, #040d0a 100%);
        color: #f0fdf4;
        font-family: 'Inter', system-ui, -apple-system, sans-serif;
    }
    
    .block-container {
        max-width: 1300px;
        padding-top: 2.5rem;
        padding-bottom: 3rem;
    }

    .hero-banner {
        padding: 2.2rem 2.5rem;
        border-radius: 24px;
        background: linear-gradient(135deg, rgba(34, 197, 94, 0.15) 0%, rgba(16, 185, 129, 0.05) 100%);
        border: 1px solid rgba(74, 222, 128, 0.25);
        box-shadow: 0 20px 40px -15px rgba(0, 0, 0, 0.5);
        margin-bottom: 1.8rem;
    }
    .hero-banner h1 {
        font-size: 2.6rem;
        font-weight: 800;
        background: linear-gradient(90deg, #4ade80, #38bdf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.4rem;
    }

    .custom-card {
        padding: 1.4rem;
        border-radius: 20px;
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.08);
        backdrop-filter: blur(12px);
        margin-bottom: 1.2rem;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .custom-card:hover {
        border-color: rgba(74, 222, 128, 0.35);
    }

    .urgent-card {
        padding: 1.4rem;
        border-radius: 20px;
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.12) 0%, rgba(220, 38, 38, 0.03) 100%);
        border: 1px solid rgba(248, 113, 113, 0.3);
        margin-bottom: 1.2rem;
    }

    .status-card {
        padding: 1.2rem 1.4rem;
        border-radius: 16px;
        background: linear-gradient(135deg, rgba(56, 189, 248, 0.12) 0%, rgba(14, 165, 233, 0.03) 100%);
        border: 1px solid rgba(56, 189, 248, 0.3);
        margin-bottom: 1rem;
    }

    .badge-pill {
        display: inline-block;
        padding: 0.3rem 0.85rem;
        border-radius: 9999px;
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: 0.03em;
        text-transform: uppercase;
    }
    .badge-urgent { background: rgba(239, 68, 68, 0.2); color: #fca5a5; border: 1px solid rgba(248, 113, 113, 0.4); }
    .badge-high { background: rgba(245, 158, 11, 0.2); color: #fcd34d; border: 1px solid rgba(251, 191, 36, 0.4); }
    .badge-medium { background: rgba(16, 185, 129, 0.2); color: #6ee7b7; border: 1px solid rgba(52, 211, 153, 0.4); }
    .badge-otp {
        font-family: monospace;
        font-size: 1.3rem;
        letter-spacing: 0.2em;
        background: rgba(56, 189, 248, 0.15);
        color: #38bdf8;
        padding: 0.4rem 1rem;
        border-radius: 12px;
        border: 1px dashed #38bdf8;
    }

    .metric-box {
        padding: 1.2rem;
        border-radius: 16px;
        background: rgba(0, 0, 0, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.06);
        text-align: center;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 800;
        color: #4ade80;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #94a3b8;
        margin-top: 0.2rem;
    }

    .stButton>button {
        border-radius: 12px;
        font-weight: 600;
        transition: all 0.2s ease;
    }
    .stButton>button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(34, 197, 94, 0.3);
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------
# SESSION STATE & LIVE GEOLOCATION ENGINE
# ---------------------------------------------------------------------
if "user" not in st.session_state:
    st.session_state.user = None

if "show_register" not in st.session_state:
    st.session_state.show_register = False

if "donor_view" not in st.session_state:
    st.session_state.donor_view = "➕ Donate Surplus Food"

if "volunteer_view" not in st.session_state:
    st.session_state.volunteer_view = "📡 Layer 1: Radar (30 km)"

# City and Campus Preset Hubs across India
CITY_PRESETS = {
    "📍 Bengaluru / Bangalore Central": {"city": "Bengaluru Central", "region": "Karnataka", "lat": 12.9716, "lon": 77.5946},
    "🏢 Indiranagar / Koramangala, Bengaluru": {"city": "Koramangala, Bengaluru", "region": "Karnataka", "lat": 12.9352, "lon": 77.6245},
    "🏢 Electronic City Tech Hub, Bengaluru": {"city": "Electronic City, Bengaluru", "region": "Karnataka", "lat": 12.8399, "lon": 77.6770},
    "📍 Hyderabad Central / Abids": {"city": "Hyderabad Central", "region": "Telangana", "lat": 17.3850, "lon": 78.4867},
    "🏢 Gachibowli Financial District, Hyd": {"city": "Gachibowli, Hyderabad", "region": "Telangana", "lat": 17.4401, "lon": 78.3489},
    "🚆 Secunderabad Station Metro": {"city": "Secunderabad", "region": "Telangana", "lat": 17.4344, "lon": 78.5015},
    "🎓 KG Reddy College of Engg (Moinabad)": {"city": "Moinabad (KG Reddy College)", "region": "Telangana", "lat": 17.3458, "lon": 78.2910},
    "🏥 Osmania General Hospital, Hyd": {"city": "Afzal Gunj, Hyderabad", "region": "Telangana", "lat": 17.3780, "lon": 78.4735},
    "📍 Ballari / Bellary Central": {"city": "Ballari Central", "region": "Karnataka", "lat": 15.1394, "lon": 76.9214},
    "📍 New Delhi / NCR Central": {"city": "New Delhi", "region": "Delhi", "lat": 28.6139, "lon": 77.2090},
    "📍 Mumbai Central / Nariman Pt": {"city": "Mumbai Central", "region": "Maharashtra", "lat": 19.0760, "lon": 72.8777},
    "📍 Chennai Central / T Nagar": {"city": "Chennai Central", "region": "Tamil Nadu", "lat": 13.0827, "lon": 80.2707},
    "📍 Pune Central / Hinjewadi": {"city": "Pune Central", "region": "Maharashtra", "lat": 18.5204, "lon": 73.8567},
    "📍 Kolkata Central / Park St": {"city": "Kolkata Central", "region": "West Bengal", "lat": 22.5726, "lon": 88.3639}
}

if "geo_location" not in st.session_state:
    st.session_state.geo_location = get_auto_geolocation()

# Query Param URL Geolocation Override (e.g. ?lat=12.9716&lon=77.5946)
url_lat = st.query_params.get("lat")
url_lon = st.query_params.get("lon")
if url_lat and url_lon and "url_geo_synced" not in st.session_state:
    try:
        st.session_state.geo_location = reverse_geocode(float(url_lat), float(url_lon))
        st.session_state.url_geo_synced = True
    except Exception:
        pass

def sync_browser_location(loc_dict):
    """Syncs browser HTML5 geolocation coordinates into session_state, user profile, and DB."""
    if not loc_dict:
        return
    raw_lat = loc_dict.get("latitude")
    raw_lon = loc_dict.get("longitude")
    if raw_lat is not None and raw_lon is not None:
        try:
            f_lat = float(raw_lat)
            f_lon = float(raw_lon)
            current_lat = st.session_state.geo_location.get("lat")
            current_lon = st.session_state.geo_location.get("lon")
            if (
                current_lat is None
                or abs(f_lat - float(current_lat)) > 0.0001
                or abs(f_lon - float(current_lon)) > 0.0001
                or st.session_state.geo_location.get("source") != "device_gps"
            ):
                geo_info = reverse_geocode(f_lat, f_lon)
                st.session_state.geo_location = geo_info
                if st.session_state.user:
                    update_user_location(st.session_state.user["id"], f_lat, f_lon)
                    st.session_state.user["latitude"] = f_lat
                    st.session_state.user["longitude"] = f_lon
                st.toast(f"🎯 Live GPS Detected: {geo_info['city']}, {geo_info['region']} ({f_lat:.4f}° N, {f_lon:.4f}° E)", icon="📍")
        except Exception:
            pass

geo = st.session_state.geo_location
user_live_lat = float(geo.get("lat", 12.9716))
user_live_lon = float(geo.get("lon", 77.5946))
user_live_city = geo.get("city", "Current City")

# ---------------------------------------------------------------------
# PERSISTENT SESSION SYNC (Preserves login on browser refresh)
# ---------------------------------------------------------------------
url_phone = st.query_params.get("phone")
if st.session_state.user is None and url_phone:
    restored_user = authenticate(url_phone)
    if restored_user:
        if geo.get("lat") and geo.get("lon"):
            update_user_location(restored_user["id"], float(geo["lat"]), float(geo["lon"]))
            restored_user["latitude"] = float(geo["lat"])
            restored_user["longitude"] = float(geo["lon"])
        st.session_state.user = restored_user


def render_live_location_status(show_geo_btn=True):
    """Renders sleek live GPS location status bar with 1-click browser auto-detect, reverse geocoding, and city/campus presets."""
    geo_data = st.session_state.geo_location
    src = geo_data.get("source", "manual")
    src_label = "● LIVE DEVICE GPS" if src == "device_gps" else ("● REVERSE GPS" if src == "osm_reverse" else ("● CITY PRESET" if src == "preset" else "● ACTIVE GPS"))
    src_bg = "rgba(34, 197, 94, 0.2)" if src in ("device_gps", "osm_reverse") else "rgba(56, 189, 248, 0.2)"
    src_color = "#4ade80" if src in ("device_gps", "osm_reverse") else "#38bdf8"
    src_border = "rgba(74, 222, 128, 0.4)" if src in ("device_gps", "osm_reverse") else "rgba(56, 189, 248, 0.4)"

    col_info, col_actions = st.columns([2.4, 1.6])
    with col_info:
        st.markdown(f"""
        <div style="background: rgba(56, 189, 248, 0.08); border: 1px solid rgba(56, 189, 248, 0.25); border-radius: 14px; padding: 0.55rem 1rem; margin-bottom: 0.6rem; display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 0.5rem;">
            <div>
                <span style="color: #38bdf8; font-weight: 700;">📍 Active Location:</span> 
                <span style="color: #f8fafc; font-weight: 700; font-size: 0.98rem;">{geo_data.get('city', 'Current City')}, {geo_data.get('region', '')}</span>
                <span style="color: #94a3b8; font-size: 0.85rem; margin-left: 0.4rem;">({geo_data.get('lat', 12.9716):.4f}° N, {geo_data.get('lon', 77.5946):.4f}° E)</span>
            </div>
            <span style="background: {src_bg}; color: {src_color}; border: 1px solid {src_border}; font-size: 0.72rem; padding: 3px 10px; border-radius: 9999px; font-weight: 800; letter-spacing: 0.04em;">{src_label}</span>
        </div>
        """, unsafe_allow_html=True)

    with col_actions:
        b_c1, b_c2 = st.columns([1.2, 1.2])
        with b_c1:
            if HAS_STREAMLIT_GEO and show_geo_btn:
                # 1-Click Browser HTML5 GPS Detector
                loc = streamlit_geolocation()
                if loc and loc.get("latitude") is not None and loc.get("longitude") is not None:
                    sync_browser_location(loc)
            else:
                if st.button("📍 Detect Live GPS", key="btn_refresh_ip_geo", use_container_width=True):
                    st.session_state.geo_location = get_auto_geolocation()
                    if st.session_state.user:
                        update_user_location(st.session_state.user["id"], st.session_state.geo_location["lat"], st.session_state.geo_location["lon"])
                        st.session_state.user["latitude"] = st.session_state.geo_location["lat"]
                        st.session_state.user["longitude"] = st.session_state.geo_location["lon"]
                    st.rerun()

        with b_c2:
            with st.popover("⚙️ Switch Hub / City"):
                st.markdown("##### 📍 Campus & Metro Switcher")
                st.caption("Instantly position your app at any Indian city or college campus:")
                chosen_preset = st.selectbox("Select City / Campus:", list(CITY_PRESETS.keys()), key="preset_loc_sb_pop")
                if st.button("Apply Selected Hub", key="btn_apply_preset_pop", type="primary", use_container_width=True):
                    sel = dict(CITY_PRESETS[chosen_preset])
                    sel["source"] = "preset"
                    sel["country"] = "India"
                    st.session_state.geo_location = sel
                    if st.session_state.user:
                        update_user_location(st.session_state.user["id"], sel["lat"], sel["lon"])
                        st.session_state.user["latitude"] = sel["lat"]
                        st.session_state.user["longitude"] = sel["lon"]
                    st.toast(f"📍 Location switched to {sel['city']}!", icon="✅")
                    st.rerun()

                st.divider()
                with st.expander("🛠️ Enter Custom Coordinates / Landmark"):
                    cust_city = st.text_input("City / Campus Name:", value=geo_data.get("city", "My Campus"), key="cust_city_inp_pop")
                    cc_l1, cc_l2 = st.columns(2)
                    with cc_l1:
                        cust_lat = st.number_input("Latitude (°N):", value=float(geo_data.get("lat", 12.9716)), format="%.4f", key="cust_lat_inp_pop")
                    with cc_l2:
                        cust_lon = st.number_input("Longitude (°E):", value=float(geo_data.get("lon", 77.5946)), format="%.4f", key="cust_lon_inp_pop")
                    if st.button("Apply Custom GPS", key="btn_apply_custom_pop", use_container_width=True):
                        geo_res = reverse_geocode(float(cust_lat), float(cust_lon))
                        if cust_city.strip() and cust_city != "My Campus":
                            geo_res["city"] = cust_city.strip()
                        geo_res["source"] = "manual"
                        st.session_state.geo_location = geo_res
                        if st.session_state.user:
                            update_user_location(st.session_state.user["id"], float(cust_lat), float(cust_lon))
                            st.session_state.user["latitude"] = float(cust_lat)
                            st.session_state.user["longitude"] = float(cust_lon)
                        st.toast(f"📍 Location set to {geo_res['city']} ({cust_lat:.4f}, {cust_lon:.4f})!", icon="✅")
                        st.rerun()


# ---------------------------------------------------------------------
# AUTHENTICATION & LOGIN / REGISTRATION PAGE
# ---------------------------------------------------------------------
def render_auth_page():
    st.markdown("""
    <div class="hero-banner" style="margin-top: 0.5rem;">
        <span class="badge-pill badge-medium">🌍 UN SDG 2 & 12 • ZERO HUNGER PLATFORM</span>
        <h1>Rescue Food. (ANNADATHA AI).</h1>
        <p style="font-size: 1.15rem; color: #cbd5e1; max-width: 750px; margin-top: 0.5rem;">
            Autonomous surplus food rescue network connecting restaurants & banquets with volunteer responders 
            to feed <b>shelters, roadside communities, and hospital attendants</b> in real-time.
        </p>
    </div>
    """, unsafe_allow_html=True)

    render_live_location_status()

    # Clean Switcher Card
    auth_card = st.container()
    with auth_card:
        top_c1, top_c2 = st.columns([2.5, 1.2])
        with top_c1:
            st.markdown("### 🍱 ResQFood AI Network")
        with top_c2:
            if st.session_state.show_register:
                if st.button("⬅️ Already have an account? Sign In", key="btn_toggle_signin", use_container_width=True):
                    st.session_state.show_register = False
                    st.rerun()
            else:
                if st.button("✨ Create New Account", key="btn_toggle_signup", type="primary", use_container_width=True):
                    st.session_state.show_register = True
                    st.rerun()

    st.write("")

    # VIEW 1: REGISTRATION FLOW
    if st.session_state.show_register:
        st.subheader("✨ Choose Your Account Category")
        st.caption("Click a box below to choose how you want to participate in the ResQFood network:")

        if "reg_role_selected" not in st.session_state:
            st.session_state.reg_role_selected = "donor"

        sel_role = st.session_state.reg_role_selected

        r_col1, r_col2, r_col3 = st.columns(3)
        with r_col1:
            is_donor = (sel_role == "donor")
            card_border = "border: 2px solid #4ade80; background: rgba(74, 222, 128, 0.15);" if is_donor else "border: 1px solid rgba(255, 255, 255, 0.1); background: rgba(255, 255, 255, 0.04);"
            badge_html = '<div style="margin-top: 0.6rem;"><span style="background: #4ade80; color: #040d0a; font-size: 0.75rem; font-weight: 800; padding: 3px 8px; border-radius: 9999px;">✓ SELECTED CATEGORY</span></div>' if is_donor else ''
            st.markdown(f"""
            <div class="custom-card" style="{card_border} min-height: 145px; margin-bottom: 0.5rem;">
                <h3 style="color: #4ade80; margin: 0;">🍱 Food Donor</h3>
                <p style="color: #cbd5e1; font-size: 0.88rem; margin-top: 0.3rem; margin-bottom: 0;">Hotels, restaurants, wedding halls, caterers, hostels, corporate kitchens.</p>
                {badge_html}
            </div>
            """, unsafe_allow_html=True)
            if st.button("Select Food Donor", key="btn_pick_donor", type="primary" if is_donor else "secondary", use_container_width=True):
                st.session_state.reg_role_selected = "donor"
                st.rerun()

        with r_col2:
            is_vol = (sel_role == "volunteer")
            card_border = "border: 2px solid #38bdf8; background: rgba(56, 189, 248, 0.15);" if is_vol else "border: 1px solid rgba(255, 255, 255, 0.1); background: rgba(255, 255, 255, 0.04);"
            badge_html = '<div style="margin-top: 0.6rem;"><span style="background: #38bdf8; color: #040d0a; font-size: 0.75rem; font-weight: 800; padding: 3px 8px; border-radius: 9999px;">✓ SELECTED CATEGORY</span></div>' if is_vol else ''
            st.markdown(f"""
            <div class="custom-card" style="{card_border} min-height: 145px; margin-bottom: 0.5rem;">
                <h3 style="color: #38bdf8; margin: 0;">🚗 Individual Volunteer</h3>
                <p style="color: #cbd5e1; font-size: 0.88rem; margin-top: 0.3rem; margin-bottom: 0;">Students, youth, delivery riders who pick up 10–50 meals via bikes/cars.</p>
                {badge_html}
            </div>
            """, unsafe_allow_html=True)
            if st.button("Select Individual Rescuer", key="btn_pick_vol", type="primary" if is_vol else "secondary", use_container_width=True):
                st.session_state.reg_role_selected = "volunteer"
                st.rerun()

        with r_col3:
            is_org = (sel_role == "organization")
            card_border = "border: 2px solid #f59e0b; background: rgba(245, 158, 11, 0.15);" if is_org else "border: 1px solid rgba(255, 255, 255, 0.1); background: rgba(255, 255, 255, 0.04);"
            badge_html = '<div style="margin-top: 0.6rem;"><span style="background: #f59e0b; color: #040d0a; font-size: 0.75rem; font-weight: 800; padding: 3px 8px; border-radius: 9999px;">✓ SELECTED CATEGORY</span></div>' if is_org else ''
            st.markdown(f"""
            <div class="custom-card" style="{card_border} min-height: 145px; margin-bottom: 0.5rem;">
                <h3 style="color: #f59e0b; margin: 0;">👥 Volunteer Squad / Team</h3>
                <p style="color: #cbd5e1; font-size: 0.88rem; margin-top: 0.3rem; margin-bottom: 0;">Red Cross, RSS Seva, Lions, Rotary, Youth Sanghas with vans for bulk batches (100–500 meals).</p>
                {badge_html}
            </div>
            """, unsafe_allow_html=True)
            if st.button("Select Volunteer Squad", key="btn_pick_org", type="primary" if is_org else "secondary", use_container_width=True):
                st.session_state.reg_role_selected = "organization"
                st.rerun()

        st.write("")
        role_titles = {
            "donor": "🍱 Registering as Food Donor",
            "volunteer": "🚗 Registering as Individual Volunteer Rescuer",
            "organization": "👥 Registering as Volunteer Organization / Squad"
        }
        st.info(f"**Selected Role:** {role_titles[sel_role]}")

        with st.form("registration_form"):
            f_c1, f_c2 = st.columns(2)
            with f_c1:
                name_label = "Kitchen / Hotel / Donor Name" if sel_role == "donor" else ("Your Full Name" if sel_role == "volunteer" else "Organization / Squad / Sangha Name")
                reg_name = st.text_input(name_label, placeholder="e.g. Royal Palace Banquet / Ramesh Kumar / Red Cross Unit", key="r_name")
                reg_phone = st.text_input("Phone Number", placeholder="e.g. 9845012345", key="r_phone")
            with f_c2:
                cur_c = geo.get('city', 'Current City')
                cur_r = geo.get('region', 'India')
                cur_lat = float(geo.get('lat', 12.9716))
                cur_lon = float(geo.get('lon', 77.5946))
                reg_area = st.text_input("Operating City / Zone Landmark", value=f"{cur_c}, {cur_r}", key="r_area")
                st.caption(f"🎯 Auto-Assigned GPS: `{cur_lat:.4f}° N, {cur_lon:.4f}° E` (Active Location: **{cur_c}**)")

            submit_reg = st.form_submit_button(f"Create / Connect {sel_role.title()} Account", type="primary", use_container_width=True)
            if submit_reg:
                if reg_name.strip() and reg_phone.strip():
                    uid, err = create_user(
                        reg_name.strip(),
                        reg_phone.strip(),
                        sel_role,
                        latitude=cur_lat,
                        longitude=cur_lon
                    )
                    if err:
                        st.error(err)
                    else:
                        logged_user = authenticate(reg_phone.strip())
                        if logged_user:
                            logged_user["active_role"] = sel_role
                            st.session_state.user = logged_user
                            st.query_params["phone"] = logged_user["phone"]
                            st.session_state.show_register = False
                            st.toast(f"Account active as {sel_role.title()}! Welcome, {logged_user['name']}.", icon="🍱")
                            st.rerun()
                else:
                    st.warning("Please fill in your name and phone number.")

    # VIEW 2: SIGN IN FLOW
    else:
        st.subheader("🔑 Sign In with Phone")
        c_in1, c_in2 = st.columns([1.4, 1])

        with c_in1:
            phone_input = st.text_input("Enter Registered Phone Number", placeholder="e.g. 9845012345", key="login_phone_input")
            if st.button("Sign In to ResQFood", key="btn_signin_submit", type="primary", use_container_width=True):
                if phone_input.strip():
                    user = authenticate(phone_input.strip())
                    if user:
                        # Auto-update user GPS coordinates to current live location
                        if geo.get("lat") and geo.get("lon"):
                            update_user_location(user["id"], float(geo["lat"]), float(geo["lon"]))
                            user["latitude"] = float(geo["lat"])
                            user["longitude"] = float(geo["lon"])
                        st.session_state.user = user
                        st.query_params["phone"] = user["phone"]
                        st.toast(f"Welcome back, {user['name']}!", icon="👋")
                        st.rerun()
                    else:
                        st.error("No account found with this phone number. Click '✨ Create New Account' above to register.")
                else:
                    st.warning("Please enter your phone number.")

        with c_in2:
            st.markdown("""
            <div class="custom-card" style="padding: 1.2rem;">
                <h4 style="margin-top: 0; color: #4ade80;">💡 Account Persistence</h4>
                <p style="font-size: 0.88rem; color: #cbd5e1; margin-bottom: 0;">
                    Your account is permanently tied to your phone number. Once logged in, your session stays active even when you refresh the page.
                </p>
            </div>
            """, unsafe_allow_html=True)

        recent_users = list_registered_users(limit=6)
        if recent_users:
            st.write("")
            with st.expander("⚡ Quick Sign-In (Recent Registered Accounts)", expanded=False):
                st.caption("Click any existing account to sign in immediately without typing:")
                q_cols = st.columns(min(3, len(recent_users)))
                for idx, r_acc in enumerate(recent_users):
                    with q_cols[idx % len(q_cols)]:
                        if st.button(f"👤 {r_acc['name']}\n📞 {r_acc['phone']} • {r_acc['role'].title()}", key=f"btn_quick_acc_{r_acc['id']}", use_container_width=True):
                            u = authenticate(r_acc["phone"])
                            if u:
                                st.session_state.user = u
                                st.query_params["phone"] = u["phone"]
                                st.rerun()


# =====================================================================
# DONOR WORKSPACE
# =====================================================================
def render_donor_hub(user):
    if st.session_state.get("show_balloons", False):
        st.balloons()
        st.session_state.show_balloons = False

    st.markdown("""
    <div class="hero-banner" style="padding: 1.6rem 2rem;">
        <h2>🍱 Food Donor Command Center</h2>
        <p style="color: #cbd5e1; margin-bottom: 0;">Live on-site camera verification, AI freshness screening, and fraud-proof OTP handshakes.</p>
    </div>
    """, unsafe_allow_html=True)

    render_live_location_status()

    # Persistent Tab Navigation with auto-progression
    donor_tabs = ["➕ Donate Surplus Food", "📋 Active Listings & OTP", "🔮 AI Surplus Forecaster", "🌱 Hero Donor ESG Certificate"]
    if "donor_view" not in st.session_state or st.session_state.donor_view not in donor_tabs:
        st.session_state.donor_view = donor_tabs[0]

    selected_view = st.radio(
        "Donor Navigation:",
        donor_tabs,
        index=donor_tabs.index(st.session_state.donor_view) if st.session_state.donor_view in donor_tabs else 0,
        horizontal=True
    )
    st.session_state.donor_view = selected_view
    st.write("")

    # -----------------------------------------------------------------
    # TAB 1: DONATE SURPLUS FOOD (LIVE ON-SITE CAMERA ONLY)
    # -----------------------------------------------------------------
    if selected_view == "➕ Donate Surplus Food":
        st.subheader("📸 Step 1: Live On-Site Camera Verification")
        st.caption("🔒 **Anti-Fraud Policy:** To guarantee authenticity and prevent fake or recycled stock pictures, food batches must be captured live on-site using your camera.")

        img_col1, img_col2 = st.columns([1.2, 1])

        with img_col1:
            captured_file = st.camera_input("Take a live photo of the prepared surplus food batch", key="donor_live_camera")

        ai_assessment = None
        if captured_file is not None:
            with st.spinner("🤖 Deep Learning Computer Vision analyzing live image for food quality & freshness..."):
                ai_assessment = assess_food_quality(captured_file)

        with img_col2:
            if ai_assessment:
                if ai_assessment["accepted"]:
                    st.success(ai_assessment["message"])
                    st.markdown(f"""
                    <div class="custom-card" style="border-left: 4px solid #4ade80;">
                        <h4 style="margin: 0; color: #4ade80;">✅ AI Quality Audit Passed</h4>
                        <p style="margin-top: 0.4rem; margin-bottom: 0.2rem;"><b>Detected Food:</b> {ai_assessment['label']}</p>
                        <p style="margin-bottom: 0.2rem;"><b>Freshness Index:</b> <span style="color: #4ade80; font-weight: bold;">{ai_assessment['freshness_score']}%</span></p>
                        <p style="margin-bottom: 0.2rem;"><b>Dietary Classification:</b> {ai_assessment['dietary_type']}</p>
                        <p style="margin-bottom: 0;"><b>Safe Consumption Window:</b> ~{ai_assessment['shelf_life_hours']} hours</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.error(ai_assessment["message"])
                    st.warning("⚠️ If this is genuine food, ensure adequate lighting and point camera directly at the food containers.")
            else:
                st.info("👈 Use the live camera to snap a photo of the prepared food batch.")

        st.divider()
        st.subheader("📝 Step 2: Rescue Batch Details")

        with st.form("donor_publish_form"):
            col_a, col_b = st.columns(2)
            with col_a:
                default_name = ai_assessment["label"] if (ai_assessment and ai_assessment["accepted"]) else "Prepared Surplus Meals"
                food_name = st.text_input("Food Item / Dish Name", value=default_name)
                category = st.selectbox("Category", ["Cooked meal", "Rice Dish", "Curry / Dal", "Bread / Roti", "Packaged Food", "Bakery", "Produce / Fruits"])
                dietary = st.selectbox("Dietary Preference", ["Vegetarian (Pure Veg)", "Non-Vegetarian", "Vegan", "Eggitarian", "Mixed"])
                meals = st.number_input("Estimated Meals (Batch Limit: 500)", min_value=1, max_value=500, value=40)

            with col_b:
                prep_time = st.text_input("Preparation Time", value=datetime.now().strftime("%Y-%m-%dT%H:%M"))
                shelf_hours = ai_assessment["shelf_life_hours"] if (ai_assessment and ai_assessment["accepted"]) else 4.0
                default_deadline = (datetime.now() + timedelta(hours=shelf_hours)).strftime("%Y-%m-%dT%H:%M")
                pickup_deadline = st.text_input("Safe Pickup Deadline (ISO format)", value=default_deadline)

                donor_lat = float(user.get("latitude") or geo.get("lat", 12.9716))
                donor_lon = float(user.get("longitude") or geo.get("lon", 77.5946))
                pickup_address = st.text_input("Pickup Address / Landmark", value=f"Main Kitchen, {geo.get('city', 'Local Area')}")
                description = st.text_area("Packaging / Storage Notes", placeholder="Packed in hygienic containers / foil trays. Keep warm.")

            hotspots = list_hunger_hotspots()
            matched_hotspots = match_best_beneficiary_hotspot(donor_lat, donor_lon, int(meals), hotspots)
            target_hotspot_id = None
            if matched_hotspots:
                top_match = matched_hotspots[0]
                st.info(f"💡 **AI Auto-Routing Suggestion:** We recommend directing this batch to **{top_match['name']}** (~{top_match['distance_km']} km away, currently needs ~{top_match['daily_deficit']} meals).")
                target_hotspot_id = top_match["id"]

            submit_donation = st.form_submit_button("🚨 PUBLISH SURPLUS FOOD RESCUE", type="primary", use_container_width=True)

        if submit_donation:
            if not food_name.strip():
                st.error("Food name is required.")
            elif captured_file is None:
                st.error("Please capture a live photo of the food batch using the camera before publishing.")
            elif ai_assessment and not ai_assessment["accepted"]:
                st.error(f"Cannot publish: {ai_assessment['message']}")
            else:
                save_filename = f"donation_{user['id']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                save_path = UPLOAD_DIR / save_filename
                
                if hasattr(captured_file, "getvalue"):
                    save_path.write_bytes(captured_file.getvalue())
                elif hasattr(captured_file, "getbuffer"):
                    save_path.write_bytes(captured_file.getbuffer())

                fresh_score = ai_assessment["freshness_score"] if ai_assessment else 90.0
                donation_id, otp_code = add_donation(
                    donor_id=user["id"],
                    food_name=food_name.strip(),
                    category=category,
                    meals=int(meals),
                    prepared_at=prep_time,
                    pickup_deadline=pickup_deadline,
                    latitude=donor_lat,
                    longitude=donor_lon,
                    description=description,
                    image_path=str(save_path),
                    dietary_type=dietary,
                    freshness_score=fresh_score,
                    pickup_address=pickup_address,
                    target_hotspot_id=target_hotspot_id
                )
                st.session_state.show_balloons = True
                st.session_state.donor_view = "📋 Active Listings & OTP"
                st.rerun()

    # -----------------------------------------------------------------
    # TAB 2: ACTIVE LISTINGS & OTP HANDSHAKE + LIVE IN-TRANSIT TRACKER
    # -----------------------------------------------------------------
    elif selected_view == "📋 Active Listings & OTP":
        act_h1, act_h2 = st.columns([2.5, 1.2])
        with act_h1:
            st.subheader("📋 Your Active Rescue Listings & Live Rescuer Tracker")
        with act_h2:
            if st.button("🔄 Refresh Rescuer Radar", key="btn_refresh_donor_hub", use_container_width=True, help="Fetch latest real-time rescuer bookings and GPS positions"):
                st.rerun()

        donor_listings = get_donor_donations(user["id"])

        # Filter: Active only (Available, Reserved, Collected). Delivered ones moved to ESG certificate dossier.
        active_donor_items = [d for d in donor_listings if d["status"] in ("AVAILABLE", "RESERVED", "COLLECTED")]
        delivered_items = [d for d in donor_listings if d["status"] == "DELIVERED"]

        if delivered_items:
            st.markdown(f"""
            <div style="background: rgba(34, 197, 94, 0.12); border: 1px solid rgba(74, 222, 128, 0.4); border-radius: 12px; padding: 0.8rem 1.2rem; margin-bottom: 1rem;">
                <h4 style="margin: 0; color: #4ade80;">🎉 {len(delivered_items)} Food Batch(es) Successfully Delivered</h4>
                <p style="margin: 0.2rem 0 0 0; font-size: 0.9rem; color: #cbd5e1;">Official photo delivery proofs & ESG impact certificates are ready to view.</p>
            </div>
            """, unsafe_allow_html=True)
            if st.button("🌱 View Hero Donor ESG Certificate & Photo Proofs (Tab 4)", key="btn_donor_to_tab4", type="primary", use_container_width=True):
                st.session_state.donor_view = "🌱 Hero Donor ESG Certificate"
                st.rerun()

        if not active_donor_items:
            st.info("You have no pending active donations right now. Use the '➕ Donate Surplus Food' tab to post a new batch.")
        else:
            for item in active_donor_items:
                is_reserved = item["status"] == "RESERVED"
                is_collected = item["status"] == "COLLECTED"
                card_class = "urgent-card" if is_reserved else ("custom-card" if item["status"] == "AVAILABLE" else "status-card")
                
                with st.container():
                    st.markdown(f'<div class="{card_class}">', unsafe_allow_html=True)
                    c1, c2, c3 = st.columns([2, 1.3, 1.2])
                    with c1:
                        st.markdown(f"### 🍱 #{item['id']} — {item['food_name']}")
                        st.write(f"**{item['meals']} meals** • {item['category']} • {item.get('dietary_type', 'Veg')}")
                        st.caption(f"📍 Pickup Address: {item.get('pickup_address', 'Kitchen Loading Bay')}")
                        if item.get("description"):
                            st.caption(f"📦 **Packaging & Handling:** {item['description']}")
                        d_catchment = calculate_dynamic_catchment_radius(item.get("pickup_deadline", ""))
                        if not d_catchment["is_expired"]:
                            st.markdown(f'<span class="badge-pill" style="background: rgba(56, 189, 248, 0.15); color: {d_catchment["badge_color"]}; border: 1px solid {d_catchment["badge_color"]}; font-size: 0.76rem;">⏳ {d_catchment["remaining_formatted"]} Left • 📍 Active Broadcast: {d_catchment["radius_km"]} km</span>', unsafe_allow_html=True)
                        else:
                            st.markdown('<span class="badge-pill badge-urgent" style="font-size: 0.76rem;">⚠️ SAFE DEADLINE EXPIRED</span>', unsafe_allow_html=True)
                        if item.get("target_name"):
                            st.caption(f"🎯 Target Beneficiary: **{item['target_name']}**")
                    with c2:
                        status_colors = {
                            "AVAILABLE": "badge-medium",
                            "RESERVED": "badge-urgent",
                            "COLLECTED": "badge-high"
                        }
                        badge_style = status_colors.get(item["status"], "badge-medium")
                        st.markdown(f'<span class="badge-pill {badge_style}">{item["status"]}</span>', unsafe_allow_html=True)
                        st.write("")
                        if item.get("volunteer_name"):
                            st.write(f"🚗 Rescuer: **{item['volunteer_name']}**")
                            st.caption(f"📞 Contact: [{item.get('volunteer_phone', 'N/A')}](tel:{item.get('volunteer_phone', '')})")
                            st.caption(f"⭐ Reliability Score: **{item.get('volunteer_reliability', 98.0):.1f}%**")
                    with c3:
                        st.markdown("**🔑 Pickup Handshake OTP:**")
                        otp_val = item.get("otp_code", "1234")
                        st.markdown(f'<span class="badge-otp">{otp_val}</span>', unsafe_allow_html=True)
                        st.caption("🔒 Give this 4-digit OTP to the volunteer only after verifying the food handover.")
                    
                    # -------------------------------------------------------------
                    # LIVE VOLUNTEER IN-TRANSIT TELEMETRY & TRACKING CONSOLE
                    # -------------------------------------------------------------
                    if is_reserved or is_collected:
                        st.markdown("<hr style='border-color: rgba(255,255,255,0.1); margin: 0.8rem 0;'>", unsafe_allow_html=True)
                        v_lat = float(item.get("volunteer_latitude") or (item["latitude"] + 0.012))
                        v_lon = float(item.get("volunteer_longitude") or (item["longitude"] + 0.008))
                        d_lat = float(item["latitude"])
                        d_lon = float(item["longitude"])
                        
                        dist_to_kitchen = haversine_km(v_lat, v_lon, d_lat, d_lon)
                        eta_to_kitchen = calculate_eta_minutes(dist_to_kitchen, item.get("volunteer_role", "bike"))
                        
                        track_c1, track_c2 = st.columns([1.5, 1])
                        with track_c1:
                            if is_reserved:
                                st.markdown(f"""
                                <div style="background: rgba(239, 68, 68, 0.15); border: 1px solid rgba(248, 113, 113, 0.4); border-radius: 12px; padding: 0.8rem 1rem; margin-bottom: 0.6rem;">
                                    <h4 style="margin: 0; color: #fca5a5;">🚗 Rescuer In Transit to Your Kitchen</h4>
                                    <p style="margin: 0.3rem 0; font-size: 1rem; color: #ffffff;">
                                        <b>{item.get('volunteer_name', 'Volunteer')}</b> is en route • 
                                        <b>~{eta_to_kitchen} minutes away</b> ({dist_to_kitchen:.2f} km)
                                    </p>
                                    <span style="font-size: 0.82rem; color: #cbd5e1;">Live GPS Signal Active • Preparing Handover</span>
                                </div>
                                """, unsafe_allow_html=True)
                            else:
                                target_name = item.get("target_name") or "Beneficiary Shelter"
                                t_lat = float(item.get("target_latitude") or d_lat + 0.02)
                                t_lon = float(item.get("target_longitude") or d_lon + 0.02)
                                dist_to_hotspot = haversine_km(d_lat, d_lon, t_lat, t_lon)
                                eta_to_hotspot = calculate_eta_minutes(dist_to_hotspot)
                                st.markdown(f"""
                                <div style="background: rgba(34, 197, 94, 0.15); border: 1px solid rgba(74, 222, 128, 0.4); border-radius: 12px; padding: 0.8rem 1rem; margin-bottom: 0.6rem;">
                                    <h4 style="margin: 0; color: #4ade80;">📦 Food Collected — En Route to Beneficiary</h4>
                                    <p style="margin: 0.3rem 0; font-size: 1rem; color: #ffffff;">
                                        Rescuer has collected the food batch and is driving to <b>{target_name}</b> (ETA: ~{eta_to_hotspot} mins).
                                    </p>
                                    <span style="font-size: 0.82rem; color: #cbd5e1;">Handshake Handover Verified • Audit Event Logged</span>
                                </div>
                                """, unsafe_allow_html=True)

                        with track_c2:
                            # 3D PyDeck Live Radar Map between Donor & Volunteer
                            tracking_points = [
                                {"name": f"Your Kitchen: {item['food_name']}", "lat": d_lat, "lon": d_lon, "color": [245, 158, 11]},
                                {"name": f"Rescuer: {item.get('volunteer_name', 'Volunteer')}", "lat": v_lat, "lon": v_lon, "color": [56, 189, 248]}
                            ]
                            df_track = pd.DataFrame(tracking_points)
                            mid_lat = (d_lat + v_lat) / 2.0
                            mid_lon = (d_lon + v_lon) / 2.0
                            view_track = pdk.ViewState(latitude=mid_lat, longitude=mid_lon, zoom=13, pitch=35)
                            layer_track = pdk.Layer(
                                "ScatterplotLayer",
                                df_track,
                                get_position=["lon", "lat"],
                                get_color="color",
                                get_radius=200,
                                pickable=True,
                                auto_highlight=True
                            )
                            st.pydeck_chart(pdk.Deck(layers=[layer_track], initial_view_state=view_track, tooltip={"text": "{name}"}), use_container_width=True)

                    st.markdown('</div>', unsafe_allow_html=True)


    # -----------------------------------------------------------------
    # TAB 3: AI SURPLUS FORECASTER
    # -----------------------------------------------------------------
    elif selected_view == "🔮 AI Surplus Forecaster":
        st.subheader("🔮 Zero-Waste Kitchen AI Forecaster")
        st.caption("Predict upcoming food surplus before cooking to optimize portion planning and cut kitchen waste at source.")

        fc_col1, fc_col2 = st.columns(2)
        with fc_col1:
            covers = st.number_input("Expected Guest Covers for Tomorrow", min_value=20, max_value=2000, value=250, step=10, key="fc_covers_input")
            day = st.selectbox("Day of the Week", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"], index=5, key="fc_day_select")
            event = st.selectbox("Service Type", ["Regular Dining", "Banquet / Wedding", "Corporate Conference", "Festive Special"], key="fc_event_select")
            cuisine = st.selectbox("Cuisine / Service Format", ["Buffet", "A La Carte", "Fixed Thali", "Bakery / Cafe"], key="fc_cuisine_select")

            predict_btn = st.button("Run AI Waste Prediction", key="fc_predict_btn", type="primary")

        with fc_col2:
            if predict_btn or covers:
                forecast = predict_daily_surplus(covers, day, event, cuisine)
                st.markdown(f"""
                <div class="custom-card" style="border-left: 4px solid #38bdf8;">
                    <h3 style="color: #38bdf8; margin-top: 0;">Forecasted Surplus: {forecast['predicted_surplus_meals']} Meals</h3>
                    <p style="font-size: 1.1rem; margin-bottom: 0.3rem;"><b>Estimated Surplus Margin:</b> {forecast['predicted_percentage']}% of total prep</p>
                    <p style="margin-bottom: 0.3rem;"><b>Recommended Optimal Prep:</b> {forecast['recommended_batch_prep']} Covers</p>
                    <p style="color: #94a3b8; font-size: 0.9rem;"><b>AI Confidence:</b> {forecast['confidence']}%</p>
                    <div style="background: rgba(56, 189, 248, 0.1); padding: 0.8rem; border-radius: 10px; margin-top: 0.8rem;">
                        💡 <b>Proactive Action:</b> {forecast['guidance']}
                    </div>
                </div>
                """, unsafe_allow_html=True)

    # -----------------------------------------------------------------
    # TAB 4: HERO DONOR ESG CERTIFICATE
    # -----------------------------------------------------------------
    elif selected_view == "🌱 Hero Donor ESG Certificate":
        st.subheader("🌱 Hero Donor Environmental & CSR Certificate")
        donor_listings = get_donor_donations(user["id"])
        total_donor_meals = sum(item["meals"] for item in donor_listings if item["status"] in ("COLLECTED", "DELIVERED"))
        impact = calculate_environmental_impact(total_donor_meals)

        st.markdown(f"""
        <div class="custom-card" style="background: linear-gradient(135deg, rgba(34, 197, 94, 0.1) 0%, rgba(6, 78, 59, 0.3) 100%); border: 2px solid #4ade80; padding: 2.5rem; text-align: center; border-radius: 24px;">
            <span class="badge-pill badge-medium" style="font-size: 0.9rem;">OFFICIAL RESQFOOD ESG CERTIFICATE</span>
            <h1 style="color: #4ade80; margin-top: 0.8rem; margin-bottom: 0.2rem;">CERTIFICATE OF ZERO-WASTE IMPACT</h1>
            <p style="color: #e2e8f0; font-size: 1.2rem;">Proudly presented to</p>
            <h2 style="font-size: 2.2rem; color: #ffffff; text-decoration: underline #4ade80;">{user['name']}</h2>
            <p style="color: #cbd5e1; max-width: 600px; margin: 1rem auto;">
                In recognition of exceptional leadership in hunger relief and food waste elimination under UN SDG Goals 2 & 12.
            </p>
            <div style="display: flex; justify-content: space-around; max-width: 700px; margin: 1.5rem auto; text-align: center;">
                <div>
                    <h2 style="color: #4ade80; margin: 0;">{total_donor_meals}</h2>
                    <p style="color: #94a3b8; font-size: 0.85rem; margin: 0;">Meals Rescued</p>
                </div>
                <div>
                    <h2 style="color: #38bdf8; margin: 0;">{impact['co2_saved_kg']} kg</h2>
                    <p style="color: #94a3b8; font-size: 0.85rem; margin: 0;">CO₂e Avoided</p>
                </div>
                <div>
                    <h2 style="color: #a78bfa; margin: 0;">{impact['water_saved_liters']:,.0f} L</h2>
                    <p style="color: #94a3b8; font-size: 0.85rem; margin: 0;">Water Footprint Saved</p>
                </div>
            </div>
            <p style="font-size: 0.85rem; color: #64748b; margin-top: 1.5rem;">Verified by ResQFood Autonomous AI Ledger • {datetime.now().strftime('%B %d, %Y')}</p>
        </div>
        """, unsafe_allow_html=True)

        delivered_items = [d for d in donor_listings if d["status"] == "DELIVERED"]
        if delivered_items:
            st.write("")
            st.subheader("📸 Verified On-Site Delivery Photo Proofs & Audit Dossier")
            st.caption("Official photographic delivery receipts captured on-site by volunteer rescuers upon beneficiary handover.")
            for p in delivered_items:
                st.markdown(f"""<div class="custom-card" style="border-left: 4px solid #10b981; margin-bottom: 0.8rem;">
<div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap;">
<div>
<h4 style="margin: 0; color: #4ade80;">✅ Mission #{p['id']} — {p['food_name']} ({p['meals']} Meals Rescued)</h4>
<p style="margin: 0.25rem 0; font-size: 0.9rem; color: #cbd5e1;">Delivered to: <b>{p.get('target_name', 'Beneficiaries')}</b> • Rescuer: <b>{p.get('volunteer_name', 'Volunteer')}</b> • Time: <code>{p.get('delivered_at', 'Recently')}</code></p>
{f"<p style='color: #94a3b8; font-size: 0.85rem; margin: 0.2rem 0;'>📝 <b>Beneficiary Receipt Notes:</b> <i>{p['beneficiary_notes']}</i></p>" if p.get('beneficiary_notes') else ""}
</div>
<span class="badge-pill badge-medium">✅ AUDITED DELIVERY RECEIPT</span>
</div>
</div>""", unsafe_allow_html=True)
                if p.get("delivery_proof_path") and Path(p["delivery_proof_path"]).exists():
                    proof_c1, proof_c2 = st.columns([1.2, 2.5])
                    with proof_c1:
                        st.image(p["delivery_proof_path"], caption=f"📸 On-Site Delivery Photo Proof for #{p['id']}", width=260)
                    with proof_c2:
                        st.markdown(f"""
                        <div style="background: rgba(16, 185, 129, 0.08); border: 1px solid rgba(16, 185, 129, 0.25); border-radius: 12px; padding: 0.8rem 1rem;">
                            <h5 style="margin: 0; color: #4ade80;">🛡️ Verified Chain of Custody</h5>
                            <p style="font-size: 0.85rem; color: #cbd5e1; margin: 0.3rem 0;">• Handshake OTP verified at kitchen departure.</p>
                            <p style="font-size: 0.85rem; color: #cbd5e1; margin: 0.3rem 0;">• Geotagged photographic proof confirmed at destination.</p>
                            <p style="font-size: 0.85rem; color: #cbd5e1; margin: 0;">• Environmental CO₂e credit recorded in official ESG ledger.</p>
                        </div>
                        """, unsafe_allow_html=True)


# =====================================================================
# MULTI-LAYER VOLUNTEER WORKSPACE (THE 4-LAYER ENGINE)
# =====================================================================
def render_volunteer_hub(user):
    if st.session_state.get("show_balloons", False):
        st.balloons()
        st.session_state.show_balloons = False

    st.markdown("""
    <div class="hero-banner" style="padding: 1.6rem 2rem;">
        <h2>🚗 Volunteer Rescuer Command Center</h2>
        <p style="color: #cbd5e1; margin-bottom: 0;">4-Layer Operation: Radar Discovery ➔ Active Turn-by-Turn Mission ➔ Beneficiary Drop-off ➔ Impact Gamification.</p>
    </div>
    """, unsafe_allow_html=True)

    render_live_location_status()

    # Dynamic Live Volunteer GPS
    base_v_lat = float(user.get("latitude") or geo.get("lat", 12.9716))
    base_v_lon = float(user.get("longitude") or geo.get("lon", 77.5946))

    with st.expander("📍 VOLUNTEER LIVE LOCATION & MULTI-DEVICE SIMULATOR", expanded=False):
        st.info("💡 **Single-Device Testing Note:** When testing both Donor and Volunteer on the same laptop, both share the exact same coordinates. Use the offset below if you want to simulate being a few km away across town.")
        sim_col1, sim_col2 = st.columns([2, 1])
        with sim_col1:
            sim_offset = st.slider("Simulate Distance Offset from Base (km):", min_value=0.0, max_value=15.0, value=0.0, step=0.5, key="v_sim_offset_slider")
            v_lat = base_v_lat + (sim_offset * 0.009)
            v_lon = base_v_lon + (sim_offset * 0.007)
        with sim_col2:
            st.metric("Live GPS Position", f"{v_lat:.4f}, {v_lon:.4f}")
            if st.button("📍 Set to Exact Detected GPS", key="btn_reset_v_gps"):
                st.session_state.geo_location = get_auto_geolocation()
                st.rerun()

    # Persistent Volunteer Tab Radio with auto-progression
    v_tabs = [
        "📡 Layer 1: Radar (30 km)",
        "🚀 Layer 2: Active Mission & Nav",
        "🏛️ Layer 3: Direct Drop-off Hotspots",
        "🏆 Layer 4: Volunteer Impact Hub"
    ]
    if "volunteer_view" not in st.session_state or st.session_state.volunteer_view not in v_tabs:
        st.session_state.volunteer_view = v_tabs[0]

    selected_v_view = st.radio(
        "Volunteer Operations:",
        v_tabs,
        index=v_tabs.index(st.session_state.volunteer_view) if st.session_state.volunteer_view in v_tabs else 0,
        horizontal=True
    )
    st.session_state.volunteer_view = selected_v_view
    st.write("")

    # -----------------------------------------------------------------
    # LAYER 1: RADAR DISCOVERY FEED
    # -----------------------------------------------------------------
    if selected_v_view == "📡 Layer 1: Radar (30 km)":
        st.subheader("📡 Real-Time Surplus Food Radar (Within 30 km)")
        donations = list_available_donations()
        hotspots = list_hunger_hotspots()

        if not donations:
            st.info("🟢 No unassigned surplus food in your radar right now. Check back shortly or alert local restaurants!")
        else:
            ranked_feed = []
            for d in donations:
                dist = haversine_km(v_lat, v_lon, d["latitude"], d["longitude"])
                catchment = calculate_dynamic_catchment_radius(d["pickup_deadline"])
                
                # Exclude expired food batches completely
                if catchment["is_expired"]:
                    continue

                if dist <= 45.0:
                    score = rescue_priority(d["meals"], d["prepared_at"], d["pickup_deadline"], dist)
                    is_reachable = (dist <= catchment["radius_km"])
                    ranked_feed.append((d, dist, score, catchment, is_reachable))

            ranked_feed.sort(key=lambda x: (-x[2], x[1]))

            f1, f2, f3 = st.columns([1.8, 1.2, 1.2])
            with f1:
                search_query = st.text_input("🔍 Search food name or donor...", placeholder="e.g. Biryani, Rice, Hotel", key="v_search_input")
            with f2:
                filter_critical = st.checkbox("Show Critical Only (>50 Score)", key="v_filter_critical_chk")
            with f3:
                filter_reachable = st.checkbox("🛡️ Enforce Time-Decay Catchment", value=True, help="Only displays food where your travel ETA fits within the safe consumption window.", key="v_filter_reachable_chk")

            if not ranked_feed:
                st.info(f"🟢 No active surplus food found within reach of your current position ({v_lat:.4f}, {v_lon:.4f}).")

            for d, dist, score, catchment, is_reachable in ranked_feed:
                if filter_critical and score < 50:
                    continue
                if filter_reachable and not is_reachable:
                    continue
                if search_query and search_query.lower() not in d["food_name"].lower() and search_query.lower() not in d["donor_name"].lower():
                    continue

                badge_text, badge_color = priority_label(score)
                card_style = "urgent-card" if (score >= 75 or catchment["is_hyper_local"]) else "custom-card"

                matched = match_best_beneficiary_hotspot(d["latitude"], d["longitude"], d["meals"], hotspots)
                recommended_hotspot = matched[0] if matched else None

                with st.container():
                    st.markdown(f'<div class="{card_style}">', unsafe_allow_html=True)
                    
                    if catchment["is_hyper_local"]:
                        st.markdown(f"""
                        <div style="background: rgba(239, 68, 68, 0.2); border: 1px dashed #ef4444; border-radius: 8px; padding: 0.35rem 0.8rem; margin-bottom: 0.6rem; font-size: 0.84rem; color: #fca5a5; font-weight: 700;">
                            ⚡ HYPER-LOCAL FLASH RESCUE: Only {catchment['remaining_formatted']} remaining! Reachable perimeter shrunk to {catchment['radius_km']} km.
                        </div>
                        """, unsafe_allow_html=True)

                    c1, c2, c3 = st.columns([2.2, 1.2, 1.2])

                    with c1:
                        st.markdown(f"### 🍱 {d['food_name']}")
                        st.write(f"**{d['meals']} meals** • {d['category']} • {d.get('dietary_type', 'Vegetarian')}")
                        st.caption(f"📍 Donor: **{d['donor_name']}** ({dist:.1f} km away • ~{calculate_eta_minutes(dist)} min transit)")
                        if d.get("description"):
                            st.caption(f"📦 **Packaging & Storage Notes:** {d['description']}")
                        
                        # Catchment Radius & Reachability Badge
                        reach_badge = f'<span class="badge-pill" style="background: rgba(16,185,129,0.15); color: #34d399; border: 1px solid #10b981; font-size: 0.76rem;">✅ IN REACH ({dist:.1f} km &le; {catchment["radius_km"]} km)</span>' if is_reachable else f'<span class="badge-pill" style="background: rgba(239,68,68,0.15); color: #f87171; border: 1px solid #ef4444; font-size: 0.76rem;">⚠️ OUT OF REACH ({dist:.1f} km &gt; {catchment["radius_km"]} km)</span>'
                        st.markdown(f"""
                        <div style="margin-top: 0.3rem;">
                            <span class="badge-pill" style="background: rgba(255,255,255,0.06); color: {catchment['badge_color']}; border: 1px solid {catchment['badge_color']}; font-size: 0.76rem;">⏳ {catchment['remaining_formatted']} LEFT</span>
                            <span class="badge-pill" style="background: rgba(56,189,248,0.12); color: #38bdf8; border: 1px solid rgba(56,189,248,0.4); font-size: 0.76rem;">📍 RADIUS: {catchment['radius_km']} KM</span>
                            {reach_badge}
                        </div>
                        """, unsafe_allow_html=True)
                        
                        if recommended_hotspot:
                            st.markdown(f"🎯 **Target Beneficiary:** {recommended_hotspot['name']} (*{recommended_hotspot['category'].replace('_', ' ').title()}*)")

                    with c2:
                        st.metric("AI Priority Score", f"{score}/100")
                        st.markdown(f'<span class="badge-pill" style="background: rgba(255,255,255,0.08); color: {badge_color}; border: 1px solid {badge_color};">{badge_text}</span>', unsafe_allow_html=True)
                        st.caption(f"Perimeter: **{catchment['tier']}**")

                    with c3:
                        st.write("")
                        if is_reachable:
                            if st.button("🔒 ACCEPT MISSION", key=f"claim_btn_{d['id']}", type="primary", use_container_width=True):
                                hotspot_id = recommended_hotspot["id"] if recommended_hotspot else None
                                ok, msg = book_donation(d["id"], user["id"], target_hotspot_id=hotspot_id, volunteer_lat=v_lat, volunteer_lon=v_lon)
                                if ok:
                                    st.session_state.volunteer_view = "🚀 Layer 2: Active Mission & Nav"
                                    st.success("🎉 Mission Accepted! Live telemetry broadcast to donor...")
                                    st.rerun()
                                else:
                                    st.error(msg)
                        else:
                            st.button("⛔ BEYOND SAFE TRANSIT", key=f"unavail_btn_{d['id']}", disabled=True, use_container_width=True, help="Your transit travel ETA would exceed the safe food shelf-life.")
                            st.caption("🔒 Blocked by AI Food Safety Protocol")
                    st.markdown('</div>', unsafe_allow_html=True)

    # -----------------------------------------------------------------
    # LAYER 2: ACTIVE MISSION & TURN-BY-TURN NAVIGATION
    # -----------------------------------------------------------------
    elif selected_v_view == "🚀 Layer 2: Active Mission & Nav":
        st.subheader("🚀 Active Rescue Mission Console")
        active_missions = get_volunteer_active_rescues(user["id"])

        if not active_missions:
            st.info("You currently have no active rescue missions booked. Select a listing from Layer 1 Radar to begin!")
        else:
            for mission in active_missions:
                is_reserved = mission["status"] == "RESERVED"
                is_collected = mission["status"] == "COLLECTED"

                st.markdown(f"""
                <div class="custom-card" style="border: 2px solid #38bdf8; background: rgba(56, 189, 248, 0.04);">
                    <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;">
                        <h3 style="margin: 0; color: #38bdf8;">Mission #{mission['id']}: {mission['food_name']} ({mission['meals']} Meals)</h3>
                        <span class="badge-pill badge-urgent">{'STAGE 1: EN ROUTE TO PICKUP' if is_reserved else 'STAGE 2: EN ROUTE TO BENEFICIARY'}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                m_col1, m_col2 = st.columns([1.5, 1])

                with m_col1:
                    donor_nav_url = generate_google_maps_nav_url(v_lat, v_lon, mission["latitude"], mission["longitude"])
                    hotspot_lat = float(mission.get("hotspot_latitude") or base_v_lat + 0.02)
                    hotspot_lon = float(mission.get("hotspot_longitude") or base_v_lon + 0.02)
                    hotspot_nav_url = generate_google_maps_nav_url(mission["latitude"], mission["longitude"], hotspot_lat, hotspot_lon)

                    route_data = [
                        {"name": "You (Volunteer Rescuer)", "lat": v_lat, "lon": v_lon, "color": [74, 222, 128]},
                        {"name": f"Donor: {mission['donor_name']}", "lat": mission["latitude"], "lon": mission["longitude"], "color": [245, 158, 11]},
                        {"name": f"Target: {mission.get('hotspot_name', 'Beneficiary')}", "lat": hotspot_lat, "lon": hotspot_lon, "color": [56, 189, 248]}
                    ]
                    df_map = pd.DataFrame(route_data)

                    mid_mission_lat = (v_lat + mission["latitude"]) / 2.0
                    mid_mission_lon = (v_lon + mission["longitude"]) / 2.0
                    view_state = pdk.ViewState(
                        latitude=mid_mission_lat,
                        longitude=mid_mission_lon,
                        zoom=12.5,
                        pitch=30
                    )
                    layer = pdk.Layer(
                        "ScatterplotLayer",
                        df_map,
                        get_position=["lon", "lat"],
                        get_color="color",
                        get_radius=240,
                        pickable=True
                    )
                    st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view_state, tooltip={"text": "{name}"}))

                    st.markdown(f"""
                    🔗 **Direct GPS Navigation Links:**
                    - <a href="{donor_nav_url}" target="_blank" style="text-decoration: none;"><button style="background: #10b981; color: white; border: none; padding: 0.6rem 1.2rem; border-radius: 10px; cursor: pointer; font-weight: bold; margin-right: 0.5rem; margin-bottom: 0.5rem;">🚀 Start Google Maps Navigation to Donor</button></a>
                    - <a href="{hotspot_nav_url}" target="_blank" style="text-decoration: none;"><button style="background: #0284c7; color: white; border: none; padding: 0.6rem 1.2rem; border-radius: 10px; cursor: pointer; font-weight: bold;">🏛️ Navigation to Beneficiary Hotspot</button></a>
                    """, unsafe_allow_html=True)

                with m_col2:
                    st.markdown("#### 📞 Contact Details")
                    st.write(f"**Donor:** {mission['donor_name']} • 📞 `{mission['donor_phone']}`")
                    st.write(f"**Pickup Address:** {mission.get('pickup_address', 'Main Entrance')}")
                    if mission.get("description"):
                        st.info(f"📦 **Packaging & Storage Notes:** {mission['description']}")
                    if mission.get("hotspot_name"):
                        st.write(f"**Beneficiary:** {mission['hotspot_name']}")
                        st.write(f"**Hotspot Contact:** {mission.get('hotspot_contact', 'Coordinator')} • 📞 `{mission.get('hotspot_phone', 'N/A')}`")

                    st.divider()

                    if is_reserved:
                        st.markdown("#### 🔒 Step 1: Enter Donor Handshake OTP")
                        st.caption("Ask the donor for the 4-digit OTP shown on their screen to receive the food.")
                        entered_otp = st.text_input("Enter 4-Digit Donor OTP", max_chars=4, key=f"otp_input_{mission['id']}")

                        if st.button("🤝 Receive Food & Verify Handshake", key=f"verify_otp_btn_{mission['id']}", type="primary", use_container_width=True):
                            if entered_otp.strip():
                                ok, msg = verify_pickup_and_collect(mission["id"], user["id"], entered_otp.strip())
                                if ok:
                                    st.success(msg)
                                    st.rerun()
                                else:
                                    st.error(msg)
                            else:
                                st.warning("Please enter the 4-digit OTP.")

                        if st.button("❌ Cancel This Mission", key=f"can_mission_btn_{mission['id']}", use_container_width=True):
                            ok, msg = cancel_donation(mission["id"], user["id"])
                            if ok:
                                st.warning(msg)
                                st.rerun()

                    elif is_collected:
                        st.markdown("#### 📸 Step 2: Beneficiary Delivery Proof")
                        st.caption("Capture a live camera photo of the food delivery at the beneficiary hotspot.")
                        del_photo = st.camera_input("Take Live Delivery Photo", key=f"del_cam_{mission['id']}")
                        del_notes = st.text_input("Beneficiary Receipt Notes", placeholder="e.g. 40 packets handed to hospital attendants", key=f"notes_input_{mission['id']}")

                        if st.button("🎉 MARK MISSION DELIVERED", key=f"deliver_btn_{mission['id']}", type="primary", use_container_width=True):
                            proof_path = ""
                            if del_photo:
                                save_file = UPLOAD_DIR / f"delivery_{mission['id']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                                if hasattr(del_photo, "getvalue"):
                                    save_file.write_bytes(del_photo.getvalue())
                                proof_path = str(save_file)

                            ok, msg = mark_delivered(mission["id"], user["id"], proof_image_path=proof_path, beneficiary_notes=del_notes)
                            if ok:
                                st.session_state.show_balloons = True
                                st.session_state.volunteer_view = "🏆 Layer 4: Volunteer Impact Hub"
                                st.rerun()
                            else:
                                st.error(msg)

    # -----------------------------------------------------------------
    # LAYER 3: DIRECT STREET & NGO DROP-OFF DIRECTORY
    # -----------------------------------------------------------------
    elif selected_v_view == "🏛️ Layer 3: Direct Drop-off Hotspots":
        st.subheader("🏛️ Direct Community Hunger Hotspots (No Phone Required by Beneficiaries)")
        st.caption("Verified street clusters, hospital attendants, and shelters where surplus food can be distributed directly.")

        hotspots = list_hunger_hotspots()
        h_col1, h_col2 = st.columns([2, 1])

        with h_col1:
            for h in hotspots:
                dist = haversine_km(v_lat, v_lon, h["latitude"], h["longitude"])
                nav_link = generate_google_maps_nav_url(v_lat, v_lon, h["latitude"], h["longitude"])
                with st.container():
                    st.markdown(f"""
                    <div class="custom-card">
                        <div style="display: flex; justify-content: space-between; align-items: flex-start;">
                            <div>
                                <h4 style="margin: 0; color: #38bdf8;">📍 {h['name']}</h4>
                                <p style="margin: 0.3rem 0; font-size: 0.9rem;"><b>Category:</b> {h['category'].replace('_', ' ').title()} • <b>Estimated People:</b> ~{h['estimated_people']}</p>
                                <p style="color: #94a3b8; font-size: 0.85rem; margin: 0;">Address: {h.get('address', 'N/A')} • Contact: {h.get('contact_person', 'N/A')} ({h.get('contact_phone', 'N/A')})</p>
                            </div>
                            <div style="text-align: right;">
                                <span style="font-size: 1.2rem; font-weight: bold; color: #f59e0b;">{h.get('daily_deficit', 40)} Meals</span>
                                <p style="color: #94a3b8; font-size: 0.8rem; margin: 0.2rem 0;">📍 {dist:.1f} km away</p>
                                <a href="{nav_link}" target="_blank"><button style="background: #0284c7; color: white; border: none; padding: 0.35rem 0.75rem; border-radius: 8px; font-size: 0.82rem; cursor: pointer; font-weight: 600;">🧭 Route Here</button></a>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

        with h_col2:
            st.markdown("#### ➕ Report New Hunger Hotspot")
            st.caption("Found roadside families or hospital areas in need of food? Add them to the AI network.")
            with st.form("add_hotspot_form"):
                h_name = st.text_input("Hotspot / Community Name", placeholder="e.g. Hospital Attendants Zone", key="new_h_name")
                h_cat = st.selectbox("Category", ["hospital_attendants", "street_homeless", "slum_cluster", "orphanage", "night_shelter", "old_age_home"], key="new_h_cat")
                h_people = st.number_input("Estimated Number of Hungry People", min_value=5, max_value=500, value=35, key="new_h_people")
                h_addr = st.text_input("Exact Address / Landmark", key="new_h_addr")
                h_contact = st.text_input("Local Coordinator / Volunteer Contact", key="new_h_contact")
                h_phone = st.text_input("Contact Phone Number", key="new_h_phone")

                sub_hotspot = st.form_submit_button("Register Hunger Hotspot", type="primary", use_container_width=True)
                if sub_hotspot:
                    if h_name.strip():
                        add_hunger_hotspot(
                            h_name.strip(),
                            h_cat,
                            v_lat,
                            v_lon,
                            int(h_people),
                            h_addr,
                            h_contact,
                            h_phone,
                            reported_by=user["id"]
                        )
                        st.success("Hotspot added to the global dispatch network!")
                        st.rerun()

    # -----------------------------------------------------------------
    # LAYER 4: VOLUNTEER IMPACT HUB & GAMIFICATION
    # -----------------------------------------------------------------
    elif selected_v_view == "🏆 Layer 4: Volunteer Impact Hub":
        st.subheader("🏆 Rescuer Leaderboard & Impact Portfolio")
        completed = get_volunteer_completed_rescues(user["id"])
        total_rescues = len(completed)
        total_meals_delivered = sum(item["meals"] for item in completed)

        badge_title = "🥇 Master Food Hero" if total_rescues >= 5 else ("🥈 Silver Rescuer" if total_rescues >= 2 else "🥉 Certified Rescuer")

        st.markdown(f"""
        <div class="custom-card" style="border: 2px solid #4ade80; background: linear-gradient(135deg, rgba(74, 222, 128, 0.1) 0%, rgba(16, 185, 129, 0.02) 100%);">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div>
                    <h2 style="color: #4ade80; margin: 0;">{user['name']}</h2>
                    <p style="color: #cbd5e1; margin-top: 0.2rem;">Volunteer Rank: <b>{badge_title}</b></p>
                </div>
                <div style="text-align: right;">
                    <h2 style="color: #38bdf8; margin: 0;">{user.get('reliability_score', 98.0):.1f}%</h2>
                    <p style="color: #94a3b8; margin: 0; font-size: 0.85rem;">Reliability Rating</p>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        k1, k2, k3 = st.columns(3)
        with k1:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value">{total_rescues}</div>
                <div class="metric-label">Completed Rescue Missions</div>
            </div>
            """, unsafe_allow_html=True)
        with k2:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value">{total_meals_delivered}</div>
                <div class="metric-label">Meals Transported to Needy</div>
            </div>
            """, unsafe_allow_html=True)
        with k3:
            v_impact = calculate_environmental_impact(total_meals_delivered)
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value">{v_impact['co2_saved_kg']} kg</div>
                <div class="metric-label">CO₂ Emissions Prevented</div>
            </div>
            """, unsafe_allow_html=True)

        if completed:
            st.write("")
            st.markdown("### 📜 Your Completed Rescue History")
            for c_item in completed:
                st.markdown(f"""<div class="custom-card" style="border-left: 4px solid #38bdf8; margin-bottom: 0.6rem;">
<div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;">
<div>
<h4 style="margin: 0; color: #38bdf8;">🍱 Mission #{c_item['id']} — {c_item['food_name']} ({c_item['meals']} Meals)</h4>
<p style="margin: 0.2rem 0; font-size: 0.88rem; color: #cbd5e1;">Donor: <b>{c_item.get('donor_name', 'Donor')}</b> ➔ Delivered to: <b>{c_item.get('hotspot_name', 'Beneficiaries')}</b></p>
{f"<p style='color: #94a3b8; font-size: 0.84rem; margin: 0.2rem 0;'>📝 <b>Receipt Notes:</b> <i>{c_item['beneficiary_notes']}</i></p>" if c_item.get('beneficiary_notes') else ""}
</div>
<span class="badge-pill badge-medium">✅ DELIVERED & AUDITED</span>
</div>
</div>""", unsafe_allow_html=True)


# =====================================================================
# GLOBAL IMPACT DASHBOARD & LIVE MAP
# =====================================================================
def render_dashboard_page(user):
    st.markdown("""
    <div class="hero-banner">
        <span class="badge-pill badge-medium">📊 REAL-TIME IMPACT INTELLIGENCE</span>
        <h1>ResQFood Global Analytics</h1>
        <p style="color: #cbd5e1;">Live telemetry tracking food waste diversion, hunger alleviation, and greenhouse gas mitigation.</p>
    </div>
    """, unsafe_allow_html=True)

    render_live_location_status()

    stats = get_stats()
    available_donations_list = list_available_donations()
    available_batches_count = len(set(d["donor_id"] for d in available_donations_list))
    env = calculate_environmental_impact(stats["meals_rescued"])

    # KPI Metrics Row with exact Live Available Food count
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f"""
        <div class="metric-box" style="border-color: rgba(74, 222, 128, 0.4);">
            <div class="metric-value" style="color: #4ade80;">🍱 {available_batches_count} Available</div>
            <div class="metric-label">⚡ Active Food Listings Right Now</div>
        </div>
        """, unsafe_allow_html=True)
    with m2:
        st.markdown(f"""
        <div class="metric-box">
            <div class="metric-value">🎉 {stats['meals_rescued']}</div>
            <div class="metric-label">Total Meals Rescued & Served</div>
        </div>
        """, unsafe_allow_html=True)
    with m3:
        st.markdown(f"""
        <div class="metric-box">
            <div class="metric-value" style="color: #38bdf8;">🌱 {env['co2_saved_kg']} kg</div>
            <div class="metric-label">CO₂e Emissions Prevented</div>
        </div>
        """, unsafe_allow_html=True)
    with m4:
        st.markdown(f"""
        <div class="metric-box">
            <div class="metric-value" style="color: #f59e0b;">🏛️ {stats['hotspots_count']}</div>
            <div class="metric-label">Active Street & NGO Hotspots</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.subheader("🗺️ Live 3D Food Rescue & Hunger Radar")

    hotspots = list_hunger_hotspots()
    donations = list_available_donations()

    map_points = []
    perimeter_rings = []

    for h in hotspots:
        map_points.append({
            "name": f"🏛️ Hotspot: {h['name']} ({h['category']})",
            "lat": h["latitude"],
            "lon": h["longitude"],
            "color": [56, 189, 248, 220],
            "radius": 260
        })

    for d in donations:
        d_catchment = calculate_dynamic_catchment_radius(d.get("pickup_deadline", ""))
        radius_display = d_catchment["radius_km"]
        map_points.append({
            "name": f"🍱 {d['food_name']} ({d['meals']} meals) • ⏳ {d_catchment['remaining_formatted']} Left • 📍 Active Catchment: {radius_display} km",
            "lat": d["latitude"],
            "lon": d["longitude"],
            "color": [245, 158, 11, 240] if not d_catchment["is_hyper_local"] else [239, 68, 68, 255],
            "radius": 320
        })
        # Add Dynamic Catchment Reachability Ring on Map
        perimeter_rings.append({
            "name": f"📍 Catchment Perimeter for {d['food_name']}: {radius_display} km",
            "lat": d["latitude"],
            "lon": d["longitude"],
            "radius_meters": radius_display * 1000.0,
            "fill_color": [245, 158, 11, 25] if not d_catchment["is_hyper_local"] else [239, 68, 68, 40],
            "line_color": [245, 158, 11, 180] if not d_catchment["is_hyper_local"] else [239, 68, 68, 220]
        })

    # Dynamic Center View State
    if map_points:
        df_all = pd.DataFrame(map_points)
        df_rings = pd.DataFrame(perimeter_rings)
        
        center_lat = float(user.get("latitude") or geo.get("lat", df_all["lat"].mean()))
        center_lon = float(user.get("longitude") or geo.get("lon", df_all["lon"].mean()))
        view_state = pdk.ViewState(latitude=center_lat, longitude=center_lon, zoom=11.8, pitch=40)
        
        # Point Markers
        layer_col = pdk.Layer(
            "ColumnLayer",
            df_all,
            get_position=["lon", "lat"],
            get_elevation=300,
            elevation_scale=1,
            radius=160,
            get_fill_color="color",
            pickable=True,
            auto_highlight=True
        )

        # Dynamic Shrinking Catchment Perimeter Rings
        layer_rings = pdk.Layer(
            "ScatterplotLayer",
            df_rings,
            get_position=["lon", "lat"],
            get_radius="radius_meters",
            get_fill_color="fill_color",
            get_line_color="line_color",
            get_line_width=3,
            stroked=True,
            filled=True,
            pickable=True
        )

        st.pydeck_chart(pdk.Deck(layers=[layer_rings, layer_col], initial_view_state=view_state, tooltip={"text": "{name}"}))


# =====================================================================
# MAIN APP ROUTING & SIDEBAR
# =====================================================================
if st.session_state.user is None:
    render_auth_page()
else:
    user = st.session_state.user

    with st.sidebar:
        st.markdown("### 🍱 ResQFood AI")
        st.write(f"Logged in as: **{user['name']}**")
        curr_city = geo.get('city', 'Active Hub')
        curr_lat = user.get('latitude', geo.get('lat', 12.9716))
        curr_lon = user.get('longitude', geo.get('lon', 77.5946))
        st.caption(f"📍 **{curr_city}** (`{curr_lat:.4f}, {curr_lon:.4f}`)")
        
        with st.popover("⚙️ Change Campus/City Location"):
            st.markdown("##### 📍 Location & Campus Switcher")
            sb_pick = st.selectbox("Select Hub / Campus:", list(CITY_PRESETS.keys()), key="sidebar_loc_picker")
            if st.button("Apply New GPS Hub", key="btn_apply_sb_hub", type="primary", use_container_width=True):
                sel_p = dict(CITY_PRESETS[sb_pick])
                sel_p["source"] = "preset"
                sel_p["country"] = "India"
                st.session_state.geo_location = sel_p
                update_user_location(user["id"], sel_p["lat"], sel_p["lon"])
                st.session_state.user["latitude"] = sel_p["lat"]
                st.session_state.user["longitude"] = sel_p["lon"]
                st.toast(f"📍 GPS updated to {sel_p['city']}!", icon="✅")
                st.rerun()

            st.divider()
            with st.expander("🛠️ Custom GPS / City"):
                c_city = st.text_input("City Name:", value=curr_city, key="sb_cust_city")
                c_lat = st.number_input("Latitude (°N):", value=float(curr_lat), format="%.4f", key="sb_cust_lat")
                c_lon = st.number_input("Longitude (°E):", value=float(curr_lon), format="%.4f", key="sb_cust_lon")
                if st.button("Apply Custom GPS", key="btn_sb_cust_gps", use_container_width=True):
                    g_res = reverse_geocode(float(c_lat), float(c_lon))
                    if c_city.strip() and c_city != "Active Hub":
                        g_res["city"] = c_city.strip()
                    g_res["source"] = "manual"
                    st.session_state.geo_location = g_res
                    update_user_location(user["id"], float(c_lat), float(c_lon))
                    st.session_state.user["latitude"] = float(c_lat)
                    st.session_state.user["longitude"] = float(c_lon)
                    st.toast(f"📍 GPS set to {g_res['city']} ({c_lat:.4f}, {c_lon:.4f})!", icon="✅")
                    st.rerun()

        user_roles = user.get("roles", [user.get("role", "donor")])
        role_labels = {
            "donor": "🍱 Food Donor",
            "volunteer": "🚗 Individual Volunteer",
            "organization": "👥 Volunteer Squad",
            "admin": "👑 Administrator"
        }

        # Show user's registered role badges
        st.markdown("""
        <div style="background: rgba(255, 255, 255, 0.05); padding: 0.6rem 0.8rem; border-radius: 10px; border: 1px solid rgba(255, 255, 255, 0.1); margin: 0.6rem 0;">
            <span style="color: #94a3b8; font-size: 0.75rem; text-transform: uppercase;">Your Registered Roles:</span><br>
        """ + "".join([f'<span class="badge-pill badge-medium" style="margin: 2px 2px; font-size: 0.75rem;">{role_labels.get(r, r.title())}</span>' for r in user_roles]) + """
        </div>
        """, unsafe_allow_html=True)

        st.divider()

        # Build Navigation Menu dynamically based on the exact roles this user has registered
        nav_options = ["Dashboard & Map"]
        if "donor" in user_roles or user.get("role") == "admin":
            nav_options.append("Donor Hub")
        if ("volunteer" in user_roles) or ("organization" in user_roles) or user.get("role") == "admin":
            nav_options.append("Volunteer Console")

        if "active_nav_tab" not in st.session_state or st.session_state.active_nav_tab not in nav_options:
            st.session_state.active_nav_tab = nav_options[0]

        nav_choice = st.radio(
            "Navigation Menu:",
            nav_options,
            index=nav_options.index(st.session_state.active_nav_tab) if st.session_state.active_nav_tab in nav_options else 0
        )
        st.session_state.active_nav_tab = nav_choice

        # Optional: Add another role to current user account (Max 3 roles per phone)
        unregistered_roles = [r for r in ["donor", "volunteer", "organization"] if r not in user_roles]
        if unregistered_roles:
            st.divider()
            with st.expander(f"➕ Add Another Role ({len(user_roles)}/3 Active)"):
                st.caption("You can register up to 3 roles (Donor, Volunteer, Squad) under this same account:")
                new_role_pick = st.selectbox("Select role to activate:", unregistered_roles, format_func=lambda x: role_labels.get(x, x), key="add_role_pick_sb")
                if st.button("✨ Activate This Role", key="btn_add_role_now", type="primary", use_container_width=True):
                    create_user(user["name"], user["phone"], new_role_pick, latitude=user.get("latitude"), longitude=user.get("longitude"))
                    refreshed = authenticate(user["phone"])
                    if refreshed:
                        refreshed["active_role"] = new_role_pick
                        st.session_state.user = refreshed
                        st.toast(f"✅ Added {role_labels.get(new_role_pick)} role to your navigation!", icon="🎉")
                        st.rerun()

        st.divider()
        if st.button("🚪 Sign Out", key="sidebar_signout_btn", use_container_width=True):
            st.query_params.clear()
            st.session_state.user = None
            st.rerun()

    if nav_choice == "Dashboard & Map":
        render_dashboard_page(user)
    elif nav_choice == "Donor Hub":
        render_donor_hub(user)
    elif nav_choice == "Volunteer Console":
        render_volunteer_hub(user)