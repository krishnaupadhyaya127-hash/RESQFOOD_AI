# ============================================================
# ResQFood AI - Database & Storage Layer (Phase 2 Full Edition)
# ============================================================

import sqlite3
from pathlib import Path
from datetime import datetime, timezone, timedelta
import hashlib
import random

DB_PATH = Path(__file__).resolve().parent / "food_rescue.db"


def now():
    """Returns current UTC timestamp in ISO 8601 string."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def get_conn():
    """Establishes an SQLite connection with Row factory and foreign keys enabled."""
    conn = sqlite3.connect(DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db():
    """Initializes and automatically migrates database tables."""
    conn = get_conn()
    cur = conn.cursor()

    # Users Table
    cur.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        phone TEXT NOT NULL,
        password_hash TEXT NOT NULL,
        role TEXT NOT NULL CHECK(role IN ('donor', 'volunteer', 'organization', 'admin')),
        latitude REAL,
        longitude REAL,
        reliability_score REAL DEFAULT 95.0,
        total_rescues INTEGER DEFAULT 0,
        created_at TEXT NOT NULL
    )
    """)

    # User Roles Table
    cur.execute("""
    CREATE TABLE IF NOT EXISTS user_roles (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        role TEXT NOT NULL CHECK(role IN ('donor', 'volunteer', 'organization', 'admin')),
        created_at TEXT NOT NULL,
        UNIQUE(user_id, role),
        FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
    )
    """)

    # Hunger Hotspots (For roadside, hospital attendants, slum clusters who don't have phones)
    cur.execute("""
    CREATE TABLE IF NOT EXISTS hunger_hotspots (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        category TEXT NOT NULL CHECK(category IN ('street_homeless', 'hospital_attendants', 'slum_cluster', 'orphanage', 'night_shelter', 'old_age_home')),
        latitude REAL NOT NULL,
        longitude REAL NOT NULL,
        estimated_people INTEGER NOT NULL DEFAULT 30,
        address TEXT,
        contact_person TEXT,
        contact_phone TEXT,
        daily_deficit INTEGER DEFAULT 40,
        is_verified INTEGER DEFAULT 1,
        reported_by INTEGER,
        created_at TEXT NOT NULL
    )
    """)

    # Donations Table
    cur.execute("""
    CREATE TABLE IF NOT EXISTS donations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        donor_id INTEGER NOT NULL,
        food_name TEXT NOT NULL,
        category TEXT NOT NULL,
        dietary_type TEXT DEFAULT 'Vegetarian',
        meals INTEGER NOT NULL,
        prepared_at TEXT NOT NULL,
        pickup_deadline TEXT NOT NULL,
        latitude REAL NOT NULL,
        longitude REAL NOT NULL,
        pickup_address TEXT,
        description TEXT,
        image_path TEXT,
        freshness_score REAL DEFAULT 90.0,
        otp_code TEXT NOT NULL DEFAULT '1234',
        status TEXT NOT NULL DEFAULT 'AVAILABLE' CHECK(status IN ('AVAILABLE', 'RESERVED', 'COLLECTED', 'DELIVERED', 'CANCELLED')),
        booked_by INTEGER,
        target_hotspot_id INTEGER,
        target_type TEXT DEFAULT 'street_hotspot',
        delivery_proof_path TEXT,
        beneficiary_notes TEXT,
        created_at TEXT NOT NULL,
        booked_at TEXT,
        collected_at TEXT,
        delivered_at TEXT,
        FOREIGN KEY(donor_id) REFERENCES users(id),
        FOREIGN KEY(booked_by) REFERENCES users(id),
        FOREIGN KEY(target_hotspot_id) REFERENCES hunger_hotspots(id)
    )
    """)

    # Rescue Audit Events Table
    cur.execute("""
    CREATE TABLE IF NOT EXISTS rescue_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        donation_id INTEGER NOT NULL,
        volunteer_id INTEGER,
        event_type TEXT NOT NULL,
        note TEXT,
        created_at TEXT NOT NULL,
        FOREIGN KEY(donation_id) REFERENCES donations(id),
        FOREIGN KEY(volunteer_id) REFERENCES users(id)
    )
    """)

    conn.commit()

    # --------------------------------------------------------
    # AUTOMATIC COLUMN MIGRATION (Fixes "no such column" error)
    # --------------------------------------------------------
    # Donations Table Migrations
    existing_don_cols = {col["name"] for col in cur.execute("PRAGMA table_info(donations)").fetchall()}
    required_don_cols = {
        "target_hotspot_id": "INTEGER",
        "dietary_type": "TEXT DEFAULT 'Vegetarian'",
        "pickup_address": "TEXT",
        "freshness_score": "REAL DEFAULT 90.0",
        "otp_code": "TEXT DEFAULT '1234'",
        "target_type": "TEXT DEFAULT 'street_hotspot'",
        "delivery_proof_path": "TEXT",
        "beneficiary_notes": "TEXT"
    }
    for col_name, col_type in required_don_cols.items():
        if col_name not in existing_don_cols:
            try:
                cur.execute(f"ALTER TABLE donations ADD COLUMN {col_name} {col_type}")
            except Exception:
                pass

    # Users Table Migrations
    existing_user_cols = {col["name"] for col in cur.execute("PRAGMA table_info(users)").fetchall()}
    required_user_cols = {
        "reliability_score": "REAL DEFAULT 95.0",
        "total_rescues": "INTEGER DEFAULT 0"
    }
    for col_name, col_type in required_user_cols.items():
        if col_name not in existing_user_cols:
            try:
                cur.execute(f"ALTER TABLE users ADD COLUMN {col_name} {col_type}")
            except Exception:
                pass

    conn.commit()

    # Seed initial Hunger Hotspots and Demo Data if empty
    _seed_demo_data(cur, conn)

    conn.close()


def _seed_demo_data(cur, conn):
    """Populates realistic demonstration hotspots and test users for hackathon judging."""
    sample_hotspots = [
        # Bengaluru & Karnataka Metro Hotspots
        ("Victoria Hospital Attendants Waiting Shed (Bengaluru)", "hospital_attendants", 12.9634, 77.5750, 95, "Near Fort / City Market Gate 2", "Ward Social Worker Kumar", "9845112211", 90),
        ("KSR Bengaluru City Railway Station Shelter", "street_homeless", 12.9784, 77.5695, 80, "Platform 1 Exit, Sangolli Rayanna Metro Hub", "ResQ Volunteer Ananya", "9845223311", 75),
        ("Koramangala Labor Transit Community", "slum_cluster", 12.9352, 77.6245, 120, "Ejipura Inner Ring Road Shelter Cluster", "Community Lead Karthik", "9845334411", 110),
        ("Shivajinagar Night Shelter for Elders (Bengaluru)", "night_shelter", 12.9850, 77.6050, 50, "Near Russell Market South Gate", "Trustee Manjunath", "9845445511", 45),
        ("Indiranagar Labor Camp & Ashraya Home", "orphanage", 12.9719, 77.6412, 60, "100 Feet Road, Near Domlur Bridge", "Sister Theresa", "9845556611", 55),
        ("Electronic City Construction Labor Colony", "slum_cluster", 12.8399, 77.6770, 130, "Phase 1 Toll Road Colony", "Site Lead Venkat", "9845667711", 120),
        # Hyderabad & Telangana Metro Hotspots
        ("Osmania General Hospital Attendants Zone", "hospital_attendants", 17.3780, 78.4735, 85, "Afzal Gunj, Gate 3 Attendants Shed", "Ward Social Worker Ramesh", "9845112233", 80),
        ("Secunderabad Station North Footpath Shelter", "street_homeless", 17.4344, 78.5015, 60, "Platform 10 Exit, Under Metro Pillar 114", "NGO Volunteer Priya", "9845223344", 60),
        ("Gandhi Nagar & Musheerabad Slum Community", "slum_cluster", 17.4190, 78.4980, 140, "Block C Community Hall, Near Water Tank", "Community Elder Ananth", "9845334455", 120),
        ("Sneha Ashraya Child Care & Orphanage", "orphanage", 17.3920, 78.4710, 50, "Nampally Station Road, Opp Gandhi Bhavan", "Sister Mary", "9845445566", 50),
        ("Karuna Night Shelter for Elders (Charminar)", "night_shelter", 17.3616, 78.4747, 45, "Near Mecca Masjid South Gate", "Trustee Manjunath", "9845556677", 40),
        ("LB Nagar Transit & Labor Cluster", "slum_cluster", 17.3457, 78.5522, 75, "Near Ring Road Flyover Junction", "Field Organizer Suresh", "9845667788", 70),
        ("Gachibowli Construction Labor Camp", "slum_cluster", 17.4401, 78.3489, 110, "Near Financial District Service Road", "Site Welfare Lead Rajesh", "9845778899", 100),
        ("Moinabad & Chevella Rural Welfare Center", "slum_cluster", 17.3458, 78.2910, 65, "Near Bus Station Junction", "Community Organizer Raju", "9845889900", 55),
        # New Delhi & NCR Hotspots
        ("AIIMS Delhi Patient Attendants Open Shelter", "hospital_attendants", 28.5672, 77.2100, 150, "Ansari Nagar, Gate 2 Rain Basera", "Seva Volunteer Rohit", "9811223344", 140),
        ("New Delhi Railway Station Paharganj Shelter", "street_homeless", 28.6430, 77.2195, 90, "Paharganj Exit, Rain Basera 4", "NGO Coordinator Sunita", "9811334455", 85),
        # Mumbai Hotspots
        ("KEM Hospital Parel Patient Attendants Shed", "hospital_attendants", 19.0025, 72.8425, 120, "Acharya Donde Marg, Gate 4", "Social Welfare Lead Deepak", "9820112233", 110),
        ("CSMT Mumbai Heritage Station Footpath Cluster", "street_homeless", 18.9400, 72.8350, 75, "Platform 18 Outstation Exit", "NGO Lead Farhan", "9820223344", 70),
        # Bellary & Regional Hotspots
        ("Victoria Govt Hospital Attendants Area (Ballari)", "hospital_attendants", 15.1432, 76.9250, 65, "Near Trauma Ward & OPD, Gate 2", "Ward Coordinator Ramesh", "9845112233", 60),
        ("Ballari Railway Station Footpath Cluster", "street_homeless", 15.1380, 76.9180, 45, "Platform 4 Exit, Under Flyover", "Social Worker Priya", "9845223344", 45),
        ("Gandhi Nagar Slum Community Hall (Ballari)", "slum_cluster", 15.1510, 76.9320, 110, "Block C, Near Water Tank", "Community Elder Ananth", "9845334455", 90)
    ]
    for name, cat, lat, lon, est, addr, cp, ph, defc in sample_hotspots:
        existing = cur.execute("SELECT id FROM hunger_hotspots WHERE name=?", (name,)).fetchone()
        if not existing:
            cur.execute("""
                INSERT INTO hunger_hotspots (name, category, latitude, longitude, estimated_people, address, contact_person, contact_phone, daily_deficit, is_verified, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
            """, (name, cat, lat, lon, est, addr, cp, ph, defc, now()))
    conn.commit()


# ============================================================
# USER & AUTHENTICATION
def normalize_phone(phone: str) -> str:
    """Normalizes phone numbers by stripping country codes, spaces, dashes."""
    if not phone:
        return ""
    digits = "".join(ch for ch in str(phone) if ch.isdigit())
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    elif len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]
    return digits if digits else phone.strip()


def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def create_user(name, phone, role, latitude=None, longitude=None):
    """Creates a new user or adds a new role to an existing user."""
    conn = get_conn()
    cur = conn.cursor()
    clean_name = name.strip()
    clean_phone = normalize_phone(phone)
    raw_phone = phone.strip()
    clean_role = role.strip().lower()

    if clean_role not in {"donor", "volunteer", "organization", "admin"}:
        conn.close()
        return None, "Invalid account type."

    try:
        # Search by both normalized and raw phone
        existing = cur.execute(
            "SELECT id, name FROM users WHERE phone=? OR phone=? LIMIT 1",
            (clean_phone, raw_phone)
        ).fetchone()

        if existing:
            user_id = existing["id"]
            # Ensure phone is updated to normalized format
            cur.execute("UPDATE users SET phone=? WHERE id=?", (clean_phone, user_id))

            # Add role if not already associated
            role_exists = cur.execute(
                "SELECT id FROM user_roles WHERE user_id=? AND role=?",
                (user_id, clean_role)
            ).fetchone()
            if not role_exists:
                cur.execute(
                    "INSERT INTO user_roles(user_id, role, created_at) VALUES (?, ?, ?)",
                    (user_id, clean_role, now())
                )

            # Update name if provided and not empty
            if clean_name and clean_name != existing["name"]:
                cur.execute("UPDATE users SET name=? WHERE id=?", (clean_name, user_id))

            # Update coordinates if provided
            if latitude is not None and longitude is not None:
                cur.execute("UPDATE users SET latitude=?, longitude=? WHERE id=?", (latitude, longitude, user_id))

            conn.commit()
            conn.close()
            return user_id, None

        # Insert new user
        cur.execute("""
            INSERT INTO users(name, phone, password_hash, role, latitude, longitude, reliability_score, total_rescues, created_at)
            VALUES (?, ?, '', ?, ?, ?, 98.0, 0, ?)
        """, (clean_name, clean_phone, clean_role, latitude, longitude, now()))
        user_id = cur.lastrowid

        cur.execute("INSERT INTO user_roles(user_id, role, created_at) VALUES (?, ?, ?)", (user_id, clean_role, now()))
        conn.commit()
        conn.close()
        return user_id, None

    except Exception as e:
        conn.rollback()
        conn.close()
        return None, f"Error creating user: {e}"


def authenticate(phone):
    """Finds user by normalized or raw phone and returns user dict with available roles."""
    if not phone:
        return None
    conn = get_conn()
    clean_phone = normalize_phone(phone)
    raw_phone = str(phone).strip()

    row = conn.execute(
        "SELECT * FROM users WHERE phone=? OR phone=? LIMIT 1",
        (clean_phone, raw_phone)
    ).fetchone()

    if not row:
        conn.close()
        return None

    user = dict(row)
    roles = conn.execute("SELECT role FROM user_roles WHERE user_id=?", (user["id"],)).fetchall()
    conn.close()

    user["roles"] = [r["role"] for r in roles] if roles else [user["role"]]
    user["active_role"] = user["roles"][0]
    return user


def list_registered_users(limit=10):
    """Returns a list of registered users for quick access / demo testing."""
    conn = get_conn()
    rows = conn.execute("SELECT id, name, phone, role, created_at FROM users ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_user_by_id(user_id):
    conn = get_conn()
    row = conn.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


# ============================================================
# DONATIONS & RESCUE OPERATIONS
# ============================================================

def generate_otp():
    """Generates a 4-digit secure numeric pickup OTP."""
    return f"{random.randint(1000, 9999)}"


def add_donation(
    donor_id,
    food_name,
    category,
    meals,
    prepared_at,
    pickup_deadline,
    latitude,
    longitude,
    description="",
    image_path="",
    dietary_type="Vegetarian",
    freshness_score=90.0,
    pickup_address="",
    target_hotspot_id=None
):
    conn = get_conn()
    cur = conn.cursor()
    otp_code = generate_otp()

    cur.execute("""
        INSERT INTO donations (
            donor_id, food_name, category, dietary_type, meals,
            prepared_at, pickup_deadline, latitude, longitude, pickup_address,
            description, image_path, freshness_score, otp_code,
            status, target_hotspot_id, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'AVAILABLE', ?, ?)
    """, (
        donor_id, food_name, category, dietary_type, meals,
        prepared_at, pickup_deadline, latitude, longitude, pickup_address,
        description, image_path, freshness_score, otp_code,
        target_hotspot_id, now()
    ))

    donation_id = cur.lastrowid

    cur.execute("""
        INSERT INTO rescue_events (donation_id, event_type, note, created_at)
        VALUES (?, 'CREATED', 'Surplus food rescue listing published', ?)
    """, (donation_id, now()))

    conn.commit()
    conn.close()
    return donation_id, otp_code


def list_available_donations():
    conn = get_conn()
    rows = conn.execute("""
        SELECT d.*, u.name AS donor_name, u.phone AS donor_phone
        FROM donations d
        JOIN users u ON u.id=d.donor_id
        WHERE d.status='AVAILABLE'
        ORDER BY d.created_at DESC
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_donation(donation_id):
    conn = get_conn()
    row = conn.execute("""
        SELECT d.*, u.name AS donor_name, u.phone AS donor_phone,
               h.name AS hotspot_name, h.address AS hotspot_address, h.category AS hotspot_category
        FROM donations d
        JOIN users u ON u.id=d.donor_id
        LEFT JOIN hunger_hotspots h ON h.id=d.target_hotspot_id
        WHERE d.id=?
    """, (donation_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def update_user_location(user_id, latitude, longitude):
    """Updates user's real-time GPS coordinates."""
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("UPDATE users SET latitude=?, longitude=? WHERE id=?", (latitude, longitude, user_id))
    conn.commit()
    conn.close()


def get_donor_donations(donor_id):
    """Fetches donor listings with full volunteer tracking telemetry and target hotspot metadata."""
    conn = get_conn()
    rows = conn.execute("""
        SELECT d.*, 
               u.name AS volunteer_name, 
               u.phone AS volunteer_phone,
               u.latitude AS volunteer_latitude,
               u.longitude AS volunteer_longitude,
               u.reliability_score AS volunteer_reliability,
               u.role AS volunteer_role,
               h.name AS target_name,
               h.address AS target_address,
               h.latitude AS target_latitude,
               h.longitude AS target_longitude
        FROM donations d
        LEFT JOIN users u ON u.id=d.booked_by
        LEFT JOIN hunger_hotspots h ON h.id=d.target_hotspot_id
        WHERE d.donor_id=?
        ORDER BY d.created_at DESC
    """, (donor_id,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def book_donation(donation_id, volunteer_id, target_hotspot_id=None, volunteer_lat=None, volunteer_lon=None):
    """Assigns donation to volunteer and records initial volunteer GPS coordinate for donor tracking."""
    conn = get_conn()
    cur = conn.cursor()

    cur.execute("""
        UPDATE donations
        SET status='RESERVED', booked_by=?, booked_at=?, target_hotspot_id=COALESCE(?, target_hotspot_id)
        WHERE id=? AND status='AVAILABLE'
    """, (volunteer_id, now(), target_hotspot_id, donation_id))

    if cur.rowcount != 1:
        conn.rollback()
        conn.close()
        return False, "This donation is no longer available or was booked by another rescuer."

    # Update volunteer's live GPS if provided
    if volunteer_lat is not None and volunteer_lon is not None:
        cur.execute("UPDATE users SET latitude=?, longitude=? WHERE id=?", (volunteer_lat, volunteer_lon, volunteer_id))

    cur.execute("""
        INSERT INTO rescue_events (donation_id, volunteer_id, event_type, note, created_at)
        VALUES (?, ?, 'BOOKED', 'Volunteer accepted the rescue mission', ?)
    """, (donation_id, volunteer_id, now()))

    conn.commit()
    conn.close()
    return True, "Rescue mission booked! Check Active Mission Console for directions."


def verify_pickup_and_collect(donation_id, volunteer_id, entered_otp):
    """Verifies donor OTP handshake before releasing food."""
    conn = get_conn()
    cur = conn.cursor()

    donation = cur.execute("SELECT * FROM donations WHERE id=? AND booked_by=?", (donation_id, volunteer_id)).fetchone()
    if not donation:
        conn.close()
        return False, "Rescue mission not found."

    if donation["status"] != "RESERVED":
        conn.close()
        return False, f"Cannot collect: current status is {donation['status']}."

    # Validate OTP
    saved_otp = str(donation["otp_code"]) if "otp_code" in donation.keys() else "1234"
    if saved_otp.strip() != str(entered_otp).strip():
        conn.close()
        return False, "❌ Incorrect Donor Handshake OTP! Please request the 4-digit OTP shown on the donor's screen."

    cur.execute("""
        UPDATE donations
        SET status='COLLECTED', collected_at=?
        WHERE id=?
    """, (now(), donation_id))

    cur.execute("""
        INSERT INTO rescue_events (donation_id, volunteer_id, event_type, note, created_at)
        VALUES (?, ?, 'COLLECTED', 'Secure OTP Handshake verified. Food in transit.', ?)
    """, (donation_id, volunteer_id, now()))

    conn.commit()
    conn.close()
    return True, "✅ Handshake Verified! Food collected and marked IN TRANSIT to beneficiary hotspot."


def cancel_donation(donation_id, volunteer_id):
    conn = get_conn()
    cur = conn.cursor()

    cur.execute("""
        UPDATE donations
        SET status='AVAILABLE', booked_by=NULL, booked_at=NULL
        WHERE id=? AND booked_by=? AND status='RESERVED'
    """, (donation_id, volunteer_id))

    if cur.rowcount != 1:
        conn.rollback()
        conn.close()
        return False, "Unable to cancel rescue."

    cur.execute("""
        INSERT INTO rescue_events (donation_id, volunteer_id, event_type, note, created_at)
        VALUES (?, ?, 'CANCELLED', 'Volunteer cancelled rescue mission', ?)
    """, (donation_id, volunteer_id, now()))

    conn.commit()
    conn.close()
    return True, "Rescue cancelled. Food returned to available pool."


def mark_delivered(donation_id, volunteer_id, proof_image_path="", beneficiary_notes=""):
    """Marks donation as delivered to beneficiary/hotspot, updating volunteer stats."""
    conn = get_conn()
    cur = conn.cursor()

    donation = cur.execute("SELECT meals FROM donations WHERE id=? AND booked_by=?", (donation_id, volunteer_id)).fetchone()
    if not donation:
        conn.close()
        return False, "Donation not found."

    cur.execute("""
        UPDATE donations
        SET status='DELIVERED', delivered_at=?, delivery_proof_path=?, beneficiary_notes=?
        WHERE id=? AND booked_by=? AND status='COLLECTED'
    """, (now(), proof_image_path, beneficiary_notes, donation_id, volunteer_id))

    if cur.rowcount != 1:
        conn.rollback()
        conn.close()
        return False, "Unable to mark as delivered. Status must be COLLECTED first."

    # Update volunteer rescue count & reward points
    cur.execute("""
        UPDATE users
        SET total_rescues = total_rescues + 1,
            reliability_score = MIN(100.0, reliability_score + 0.5)
        WHERE id=?
    """, (volunteer_id,))

    cur.execute("""
        INSERT INTO rescue_events (donation_id, volunteer_id, event_type, note, created_at)
        VALUES (?, ?, 'DELIVERED', 'Successfully delivered to beneficiaries', ?)
    """, (donation_id, volunteer_id, now()))

    conn.commit()
    conn.close()
    return True, "🎉 Delivery complete! Beneficiaries fed and impact logged."


def get_volunteer_active_rescues(volunteer_id):
    conn = get_conn()
    rows = conn.execute("""
        SELECT d.*, u.name AS donor_name, u.phone AS donor_phone,
               h.name AS hotspot_name, h.address AS hotspot_address, h.category AS hotspot_category,
               h.latitude AS hotspot_latitude, h.longitude AS hotspot_longitude, h.contact_person AS hotspot_contact,
               h.contact_phone AS hotspot_phone
        FROM donations d
        JOIN users u ON u.id=d.donor_id
        LEFT JOIN hunger_hotspots h ON h.id=d.target_hotspot_id
        WHERE d.booked_by=? AND d.status IN ('RESERVED', 'COLLECTED')
        ORDER BY d.booked_at DESC
    """, (volunteer_id,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_volunteer_completed_rescues(volunteer_id):
    conn = get_conn()
    rows = conn.execute("""
        SELECT d.*, u.name AS donor_name, h.name AS hotspot_name
        FROM donations d
        JOIN users u ON u.id=d.donor_id
        LEFT JOIN hunger_hotspots h ON h.id=d.target_hotspot_id
        WHERE d.booked_by=? AND d.status='DELIVERED'
        ORDER BY d.delivered_at DESC
    """, (volunteer_id,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ============================================================
# HUNGER HOTSPOTS & VULNERABLE COMMUNITIES
# ============================================================

def list_hunger_hotspots():
    """Returns list of registered hunger hotspots & street distribution points."""
    conn = get_conn()
    rows = conn.execute("""
        SELECT * FROM hunger_hotspots
        ORDER BY daily_deficit DESC, estimated_people DESC
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def add_hunger_hotspot(name, category, latitude, longitude, estimated_people, address, contact_person, contact_phone, reported_by=None):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO hunger_hotspots (name, category, latitude, longitude, estimated_people, address, contact_person, contact_phone, daily_deficit, is_verified, reported_by, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
    """, (name, category, latitude, longitude, estimated_people, address, contact_person, contact_phone, estimated_people, reported_by, now()))
    hotspot_id = cur.lastrowid
    conn.commit()
    conn.close()
    return hotspot_id


def get_hotspot_by_id(hotspot_id):
    conn = get_conn()
    row = conn.execute("SELECT * FROM hunger_hotspots WHERE id=?", (hotspot_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


# ============================================================
# GLOBAL IMPACT METRICS
# ============================================================

def get_stats():
    conn = get_conn()

    meals_rescued = conn.execute("""
        SELECT COALESCE(SUM(meals), 0) AS total FROM donations WHERE status IN ('COLLECTED', 'DELIVERED')
    """).fetchone()["total"]

    meals_delivered = conn.execute("""
        SELECT COALESCE(SUM(meals), 0) AS total FROM donations WHERE status='DELIVERED'
    """).fetchone()["total"]

    active_donations = conn.execute("""
        SELECT COUNT(*) AS total FROM donations WHERE status='AVAILABLE'
    """).fetchone()["total"]

    total_missions = conn.execute("""
        SELECT COUNT(*) AS total FROM donations WHERE status='DELIVERED'
    """).fetchone()["total"]

    volunteers_count = conn.execute("""
        SELECT COUNT(DISTINCT user_id) AS total FROM user_roles WHERE role='volunteer'
    """).fetchone()["total"]

    hotspots_count = conn.execute("""
        SELECT COUNT(*) AS total FROM hunger_hotspots
    """).fetchone()["total"]

    conn.close()

    return {
        "meals_rescued": int(meals_rescued),
        "meals_delivered": int(meals_delivered),
        "active_donations": int(active_donations),
        "total_missions": int(total_missions),
        "volunteers_count": int(volunteers_count),
        "hotspots_count": int(hotspots_count)
    }