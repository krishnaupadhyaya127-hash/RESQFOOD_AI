# ResQFood AI — Phase 2 National Hackathon Edition 🍱

AI-Powered Autonomous Surplus Food Rescue & Redistribution Network (UN SDG 2: Zero Hunger & SDG 12: Responsible Consumption).

---

## 🌟 Key Features & AI Capabilities

1. **AI Food Quality & Freshness Screening (food_quality_ai.py)**:
   - Live camera capture and upload verification.
   - Food vs Non-Food fraud/spam classification.
   - Freshness Index Scoring (1–100%) and auto-dietary categorization (Vegetarian, Non-Vegetarian, Vegan, Bakery, Cooked Meals).
   - Safe consumption window estimation in hours.

2. **AI Rescue Priority & Dynamic Catchment Perimeter (ai_engine.py)**:
   - Dynamic 0–100 urgency score factoring in spoilage decay rate, batch volume, proximity, and local deficit.
   - **Dynamic Time-Decay Catchment Radius**: As food deadline reduces, the reachability perimeter dynamically contracts (30 km City-Wide $\rightarrow$ 20 km Zonal $\rightarrow$ 12 km District $\rightarrow$ 6 km Ward $\rightarrow$ 2.5 km Hyper-Local Flash) to mathematically guarantee that dispatched volunteers arrive before safe shelf life expires!

3. **Multi-Layer Volunteer Rescue Radar**:
   - **Layer 1: Radar Feed**: Real-time reachability feed with Time-Decay Catchment filtering, countdown timers, and hyper-local flash alerts.
   - **Layer 2: Active In-Transit Console**: 3D interactive PyDeck route map + **1-Click Google Maps Voice Navigation**.
   - **Layer 3: Secure Handshake**: 4-Digit Pickup Handshake OTP between donor and volunteer to eliminate fraud.
   - **Layer 4: Direct Street & NGO Drop-off**: Direct distribution to roadside hunger clusters, hospital patient attendants, slum communities, or verified orphanages without requiring beneficiaries to own smartphones!
   - **Layer 5: Volunteer Gamification**: Reliability rating, rescue badges (Master Food Hero), and leaderboard.

4. **Zero-Waste Restaurant AI Surplus Forecaster**:
   - Machine learning forecasting for kitchen managers to estimate surplus before cooking based on covers, day of week, and event types.

5. **Live ESG Environmental Impact Analytics**:
   - Real-time CO2e greenhouse gas mitigation, water footprint savings, and landfill methane avoidance.
   - Downloadable/Shareable **Hero Donor ESG Certificate**.

---

## 🚀 How to Run

1. Activate your virtual environment:
   `ash
   .venv\\Scripts\\activate
   `
2. Install dependencies:
   `ash
   pip install -r requirements.txt
   `
3. Launch the Streamlit application:
   `ash
   streamlit run app.py
   `