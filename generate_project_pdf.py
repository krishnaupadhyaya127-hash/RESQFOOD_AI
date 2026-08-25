import sys
import os
from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether, HRFlowable
)
from reportlab.pdfgen import canvas

class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_header_footer(num_pages)
            super().showPage()
        super().save()

    def draw_header_footer(self, page_count):
        self.saveState()
        self.setFont("Helvetica-Bold", 8)
        self.setFillColor(colors.HexColor("#64748b"))
        
        # Header (pages > 1)
        if self._pageNumber > 1:
            self.drawString(54, 750, "ResQFood AI (ANNADATHA AI) — Comprehensive Project Specification & System Documentation")
            self.setStrokeColor(colors.HexColor("#e2e8f0"))
            self.setLineWidth(0.5)
            self.line(54, 742, 558, 742)
        
        # Footer
        self.setFont("Helvetica", 8)
        self.drawString(54, 36, "National Level Hackathon Final Project • Confidential & Proprietary Document")
        page_str = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(558, 36, page_str)
        self.setStrokeColor(colors.HexColor("#e2e8f0"))
        self.setLineWidth(0.5)
        self.line(54, 48, 558, 48)
        
        self.restoreState()


def build_pdf(filename="ResQFood_AI_Project_Documentation.pdf"):
    doc = SimpleDocTemplate(
        filename,
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54
    )

    styles = getSampleStyleSheet()

    # Custom Color Palette
    PRIMARY = colors.HexColor("#0f766e")       # Deep Teal / Emerald
    PRIMARY_DARK = colors.HexColor("#064e3b")  # Dark Forest
    SECONDARY = colors.HexColor("#0284c7")     # Modern Blue
    ACCENT = colors.HexColor("#d97706")        # Amber Accent
    DARK_TEXT = colors.HexColor("#0f172a")     # Slate 900
    MUTED_TEXT = colors.HexColor("#475569")    # Slate 600
    LIGHT_BG = colors.HexColor("#f8fafc")      # Slate 50
    CARD_BG = colors.HexColor("#f0fdf4")       # Light Emerald tint
    BORDER_COLOR = colors.HexColor("#cbd5e1")  # Border

    # Typography Styles
    title_style = ParagraphStyle(
        'DocTitle',
        fontName='Helvetica-Bold',
        fontSize=24,
        leading=28,
        textColor=PRIMARY_DARK,
        spaceAfter=4
    )
    
    subtitle_style = ParagraphStyle(
        'DocSubtitle',
        fontName='Helvetica',
        fontSize=12,
        leading=16,
        textColor=SECONDARY,
        spaceAfter=15
    )

    h1_style = ParagraphStyle(
        'Header1',
        fontName='Helvetica-Bold',
        fontSize=14,
        leading=18,
        textColor=PRIMARY,
        spaceBefore=14,
        spaceAfter=6,
        keepWithNext=True
    )

    h2_style = ParagraphStyle(
        'Header2',
        fontName='Helvetica-Bold',
        fontSize=11,
        leading=15,
        textColor=SECONDARY,
        spaceBefore=10,
        spaceAfter=4,
        keepWithNext=True
    )

    body_style = ParagraphStyle(
        'BodyDark',
        fontName='Helvetica',
        fontSize=9.5,
        leading=13.5,
        textColor=DARK_TEXT,
        spaceAfter=6
    )

    bullet_style = ParagraphStyle(
        'BulletText',
        fontName='Helvetica',
        fontSize=9,
        leading=13,
        textColor=DARK_TEXT,
        leftIndent=14,
        firstLineIndent=-10,
        spaceAfter=3
    )

    code_style = ParagraphStyle(
        'CodeStyle',
        fontName='Courier-Bold',
        fontSize=8.5,
        leading=11,
        textColor=PRIMARY_DARK
    )

    badge_style = ParagraphStyle(
        'Badge',
        fontName='Helvetica-Bold',
        fontSize=8,
        leading=10,
        textColor=colors.white
    )

    story = []

    # -------------------------------------------------------------
    # COVER / HEADER BANNER
    # -------------------------------------------------------------
    story.append(Paragraph("🍱 ResQFood AI (ANNADATHA AI)", title_style))
    story.append(Paragraph("Autonomous Surplus Food Rescue, Verification & Dynamic Redistribution Network", subtitle_style))
    story.append(Paragraph("<b>National Level Hackathon Finalist Project — Complete Architecture & Specification Dossier</b>", ParagraphStyle('Meta', fontName='Helvetica-Bold', fontSize=9.5, textColor=MUTED_TEXT, spaceAfter=8)))
    
    meta_table_data = [
        [
            Paragraph("<b>Target UN SDGs:</b> SDG 2 (Zero Hunger) & SDG 12 (Responsible Consumption)", body_style),
            Paragraph("<b>Core Language:</b> Python 3.9+", body_style)
        ],
        [
            Paragraph("<b>Framework:</b> Streamlit 1.40+ (Reactive UI & PyDeck)", body_style),
            Paragraph("<b>AI Subsystems:</b> CV Freshness Screening + Time-Decay Radar", body_style)
        ]
    ]
    meta_table = Table(meta_table_data, colWidths=[250, 250])
    meta_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), CARD_BG),
        ('BOX', (0, 0), (-1, -1), 1, colors.HexColor("#86efac")),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#bbf7d0")),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 10))

    # -------------------------------------------------------------
    # 1. PROJECT AIM & VISION
    # -------------------------------------------------------------
    story.append(Paragraph("1. Project Aim, Problem Statement & Global Vision", h1_style))
    story.append(Paragraph(
        "<b>The Problem:</b> Over 40% of prepared food in urban catering, banquet halls, hotels, and college cafeterias is discarded daily, while millions of vulnerable individuals—roadside homeless families, daily wage labor clusters, and hospital patient attendants—suffer acute malnutrition. Traditional food donation suffers from three fatal bottlenecks: (1) high latency in volunteer dispatch causing food to spoil before pickup, (2) fraud/fake stock uploads without quality verification, and (3) a digital divide where roadside beneficiaries lack smartphones to request aid.",
        body_style
    ))
    story.append(Paragraph(
        "<b>The ResQFood AI Solution:</b> ResQFood AI creates an autonomous, zero-friction rescue bridge. It combines <b>Deep Learning Computer Vision</b> for live food quality screening, a mathematically rigorous <b>Dynamic Time-Decay Catchment Perimeter</b> that guarantees volunteers arrive before food expires, a <b>4-Digit OTP Handshake</b> eliminating fraud, and a <b>Direct Hunger Hotspot Directory</b> that feeds non-digital communities without requiring smartphones.",
        body_style
    ))
    story.append(Spacer(1, 8))

    # -------------------------------------------------------------
    # 2. FILE & FOLDER DIRECTORY BREAKDOWN
    # -------------------------------------------------------------
    story.append(Paragraph("2. Complete Directory Structure & File-by-File Breakdown", h1_style))
    story.append(Paragraph("The codebase is architected into modular, highly decoupled functional layers:", body_style))

    file_table_data = [
        [
            Paragraph("<b>File / Folder</b>", ParagraphStyle('TH', fontName='Helvetica-Bold', fontSize=9, textColor=colors.white)),
            Paragraph("<b>Type / Role</b>", ParagraphStyle('TH', fontName='Helvetica-Bold', fontSize=9, textColor=colors.white)),
            Paragraph("<b>Technical Functionality & Responsibilities</b>", ParagraphStyle('TH', fontName='Helvetica-Bold', fontSize=9, textColor=colors.white))
        ],
        [
            Paragraph("<code>app.py</code>", code_style),
            Paragraph("Frontend & Controller", body_style),
            Paragraph("Main application entry point. Implements Streamlit reactive UI, modern glassmorphic dark theme CSS, session state management, role-based donor/volunteer hubs, 3D PyDeck maps, campus GPS switcher, and Google Maps voice nav deep links.", body_style)
        ],
        [
            Paragraph("<code>ai_engine.py</code>", code_style),
            Paragraph("Routing & Math Engine", body_style),
            Paragraph("Core algorithmic engine. Computes Haversine distance, traffic ETA, Dynamic Time-Decay Catchment Radius (30km ➔ 2.5km), 4-Factor AI Rescue Priority Score (0–100), Hunger Hotspot ranking, ESG carbon/water savings, and Kitchen Surplus ML Regression.", body_style)
        ],
        [
            Paragraph("<code>food_quality_ai.py</code>", code_style),
            Paragraph("Computer Vision Engine", body_style),
            Paragraph("AI Quality & Anti-Fraud Screening. Features OpenCV Haar Cascade face detector, YCbCr skin tone analyzer, MobileNetV3 deep learning classification (ImageNet-1k), HSV/RGB color texture heuristics, Freshness Index calculation (1–100%), and safe shelf-life estimation.", body_style)
        ],
        [
            Paragraph("<code>db.py</code>", code_style),
            Paragraph("Data & Persistence Layer", body_style),
            Paragraph("SQLite database layer. Implements schemas for users, multi-roles, donations, hunger hotspots, and audit events. Provides automatic table/column migrations, OTP handshake verification, and demo data seeding.", body_style)
        ],
        [
            Paragraph("<code>food_ai.py</code>", code_style),
            Paragraph("Legacy HuggingFace Module", body_style),
            Paragraph("Alternative Hugging Face transformers pipeline module for image classification (kept for modularity/comparison).", body_style)
        ],
        [
            Paragraph("<code>requirements.txt</code>", code_style),
            Paragraph("Package Dependencies", body_style),
            Paragraph("Pins all required libraries: streamlit, pandas, numpy, scikit-learn, pillow, pydeck, requests, etc.", body_style)
        ],
        [
            Paragraph("<code>uploads/</code>", code_style),
            Paragraph("Storage Directory", body_style),
            Paragraph("Stores live donor camera images and geotagged volunteer delivery proof receipts.", body_style)
        ],
        [
            Paragraph("<code>.streamlit/</code>", code_style),
            Paragraph("Configuration", body_style),
            Paragraph("Streamlit server settings, theme parameters, and upload configurations.", body_style)
        ]
    ]

    file_table = Table(file_table_data, colWidths=[105, 95, 304])
    file_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), PRIMARY),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
        ('BOX', (0, 0), (-1, -1), 1, PRIMARY),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('LEFTPADDING', (0, 0), (-1, -1), 5),
        ('RIGHTPADDING', (0, 0), (-1, -1), 5),
    ]))
    story.append(file_table)
    story.append(Spacer(1, 10))

    # -------------------------------------------------------------
    # 3. KEY TECHNOLOGIES, LANGUAGES, FRAMEWORKS & TOOLS
    # -------------------------------------------------------------
    story.append(Paragraph("3. Technology Stack, Frameworks & Infrastructure", h1_style))
    
    tech_table_data = [
        [
            Paragraph("<b>Domain / Layer</b>", ParagraphStyle('TH2', fontName='Helvetica-Bold', fontSize=8.5, textColor=colors.white)),
            Paragraph("<b>Technology / Tool</b>", ParagraphStyle('TH2', fontName='Helvetica-Bold', fontSize=8.5, textColor=colors.white)),
            Paragraph("<b>Purpose in ResQFood AI</b>", ParagraphStyle('TH2', fontName='Helvetica-Bold', fontSize=8.5, textColor=colors.white))
        ],
        [
            Paragraph("<b>Programming Language</b>", body_style),
            Paragraph("Python 3.9+", code_style),
            Paragraph("Universal programming language powering full stack, data processing, CV, and algorithms.", body_style)
        ],
        [
            Paragraph("<b>Frontend Framework</b>", body_style),
            Paragraph("Streamlit (v1.40+)", code_style),
            Paragraph("Reactive, stateful single-page web application architecture with session persistence.", body_style)
        ],
        [
            Paragraph("<b>Styling & UX</b>", body_style),
            Paragraph("Custom Vanilla CSS", code_style),
            Paragraph("Dark-mode glassmorphism, responsive grid cards, badge pills, and hover animations.", body_style)
        ],
        [
            Paragraph("<b>Computer Vision & DL</b>", body_style),
            Paragraph("PyTorch & MobileNetV3", code_style),
            Paragraph("Deep Neural Network for ImageNet-1k food vs non-food object classification.", body_style)
        ],
        [
            Paragraph("<b>Face & Biometric Filter</b>", body_style),
            Paragraph("OpenCV Haar Cascades", code_style),
            Paragraph("Detects and blocks human selfies/faces to enforce strictly food photo uploads.", body_style)
        ],
        [
            Paragraph("<b>Image Processing</b>", body_style),
            Paragraph("PIL (Pillow) & NumPy", code_style),
            Paragraph("YCbCr skin tone analysis, HSV color distribution, and brightness/contrast auditing.", body_style)
        ],
        [
            Paragraph("<b>Geospatial 3D Maps</b>", body_style),
            Paragraph("PyDeck & Deck.gl", code_style),
            Paragraph("High-performance WebGL 3D maps displaying scatter points, routes, and catchment rings.", body_style)
        ],
        [
            Paragraph("<b>Voice Navigation</b>", body_style),
            Paragraph("Google Maps Protocol", code_style),
            Paragraph("1-Click turn-by-turn live voice navigation deep links for volunteer drivers.", body_style)
        ],
        [
            Paragraph("<b>Database Layer</b>", body_style),
            Paragraph("SQLite3 (Embedded SQL)", code_style),
            Paragraph("ACID-compliant relational store with foreign key enforcement and row factory.", body_style)
        ],
        [
            Paragraph("<b>Geolocation Services</b>", body_style),
            Paragraph("Multi-Tier IP APIs", code_style),
            Paragraph("Live client GPS auto-detection via ip-api, ipwhois, and freeipapi fallback.", body_style)
        ],
        [
            Paragraph("<b>PDF Generation</b>", body_style),
            Paragraph("ReportLab 5.0+", code_style),
            Paragraph("Engine for generating enterprise-grade technical documentation and audit reports.", body_style)
        ]
    ]

    tech_table = Table(tech_table_data, colWidths=[115, 125, 264])
    tech_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), SECONDARY),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
        ('BOX', (0, 0), (-1, -1), 1, SECONDARY),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
        ('TOPPADDING', (0, 0), (-1, -1), 3.5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3.5),
        ('LEFTPADDING', (0, 0), (-1, -1), 5),
        ('RIGHTPADDING', (0, 0), (-1, -1), 5),
    ]))
    story.append(tech_table)
    story.append(Spacer(1, 10))

    # -------------------------------------------------------------
    # 4. AI MODELS & ALGORITHMIC INNOVATIONS
    # -------------------------------------------------------------
    story.append(Paragraph("4. Core AI Models & Algorithmic Innovations", h1_style))

    story.append(Paragraph("A. Multi-Tier Computer Vision Food Quality Screening Pipeline", h2_style))
    story.append(Paragraph(
        "To prevent fraudulent or spam donations, ResQFood executes a 4-tier live vision audit in real time:",
        body_style
    ))
    story.append(Paragraph("• <b>Tier 1 (Face & Selfie Rejection):</b> OpenCV Haar Cascade Classifiers (Frontal, Profile, Alt2) detect human faces with >99% confidence and immediately block submissions.", bullet_style))
    story.append(Paragraph("• <b>Tier 2 (Skin / Body Area Filter):</b> Converts image to YCbCr color space and computes skin pixel mask (Cr: 133–173, Cb: 77–127). If skin ratio exceeds 20%, upload is rejected.", bullet_style))
    story.append(Paragraph("• <b>Tier 3 (Deep Object Recognition):</b> Pretrained MobileNetV3 Neural Network extracts Top-5 ImageNet-1k classes to verify dishes vs non-food objects (clothing, rooms, screens, furniture).", bullet_style))
    story.append(Paragraph("• <b>Tier 4 (Freshness Index & Dietary Heuristics):</b> Analyzes HSV saturation and RGB color variance to calculate a 1–100% Freshness Index and estimate safe consumption hours (3.5 to 6.0 hrs).", bullet_style))

    story.append(Spacer(1, 4))
    story.append(Paragraph("B. Dynamic Time-Decay Catchment Perimeter Algorithm", h2_style))
    story.append(Paragraph(
        "Unlike static 10km radius models, ResQFood uses a dynamic time-decay function where the broadcast radius automatically contracts as the safe pickup deadline counts down:",
        body_style
    ))
    
    decay_data = [
        [Paragraph("<b>Remaining Time Window</b>", ParagraphStyle('T', fontName='Helvetica-Bold', fontSize=8.5, textColor=colors.white)), Paragraph("<b>Dynamic Catchment Radius</b>", ParagraphStyle('T', fontName='Helvetica-Bold', fontSize=8.5, textColor=colors.white)), Paragraph("<b>Perimeter Tier & Tactical Behavior</b>", ParagraphStyle('T', fontName='Helvetica-Bold', fontSize=8.5, textColor=colors.white))],
        [Paragraph("> 3.0 Hours", body_style), Paragraph("<b>30.0 km</b>", body_style), Paragraph("City-Wide Discovery: Open to distant volunteer squads and vans.", body_style)],
        [Paragraph("2.0 - 3.0 Hours", body_style), Paragraph("<b>20.0 km</b>", body_style), Paragraph("Zonal Catchment: Standard regional dispatch.", body_style)],
        [Paragraph("1.0 - 2.0 Hours", body_style), Paragraph("<b>12.0 km</b>", body_style), Paragraph("District Perimeter: Restricted to medium-distance rescuers.", body_style)],
        [Paragraph("45 min - 1.0 Hour", body_style), Paragraph("<b>6.0 km</b>", body_style), Paragraph("Local Ward Perimeter: Prioritizes immediate local rescuers.", body_style)],
        [Paragraph("< 45 Minutes", body_style), Paragraph("<b>2.5 km (Flash)</b>", body_style), Paragraph("<b>[FLASH ALERT]</b> Emergency dispatch to nearby responders only.", body_style)],
        [Paragraph("<= 0 Minutes", body_style), Paragraph("<b>0.0 km (Closed)</b>", body_style), Paragraph("<b>[AUTO-CLOSED]</b> Food removed from radar to uphold food safety.", body_style)]
    ]
    decay_table = Table(decay_data, colWidths=[120, 110, 274])
    decay_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), ACCENT),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
        ('BOX', (0, 0), (-1, -1), 1, ACCENT),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
        ('LEFTPADDING', (0, 0), (-1, -1), 5),
        ('RIGHTPADDING', (0, 0), (-1, -1), 5),
    ]))
    story.append(decay_table)
    story.append(Spacer(1, 6))

    story.append(Paragraph("C. AI Multi-Factor Rescue Priority Score (0-100)", h2_style))
    story.append(Paragraph(
        "The system ranks food listings using a weighted urgency formula:<br/>"
        "<code>Score = 100 * [ 0.35(Urgency Decay) + 0.25(Quantity Impact) + 0.20(Proximity) + 0.20(Community Deficit) ]</code>",
        body_style
    ))

    story.append(Spacer(1, 4))
    story.append(Paragraph("D. Zero-Waste Kitchen ML Forecaster & Empirical ESG Calculator", h2_style))
    story.append(Paragraph(
        "• <b>Kitchen Forecaster:</b> Multi-variate heuristic regression model predicting surplus meal percentage from expected covers, day of week, service type (buffet vs a-la-carte), and banquet events.<br/>"
        "• <b>ESG Carbon Ledger:</b> 1 Meal = 0.40 kg food -> 1.0 kg CO2e greenhouse gas avoided, 1,000 Liters water saved, and 0.056 kg methane prevented from decomposing in landfills.",
        body_style
    ))
    story.append(Spacer(1, 8))

    # -------------------------------------------------------------
    # 5. USER ROLES & END-TO-END WORKFLOW
    # -------------------------------------------------------------
    story.append(Paragraph("5. User Roles & Complete End-to-End Operational Lifecycle", h1_style))

    story.append(Paragraph("1. Food Donor (Hotels, Banquets, Restaurants, Hostels, Caterers):", h2_style))
    story.append(Paragraph("• Snaps live camera photo of surplus food on-site (AI audits quality, freshness, and food safety).<br/>• Enters dish details, meal count, preparation time, and packaging notes.<br/>• Receives unique <b>4-digit Handshake OTP</b> and tracks approaching volunteer on live 3D radar.<br/>• Obtains downloadable <b>Official Hero Donor ESG Certificate</b> with verified photo audit proofs.", bullet_style))

    story.append(Paragraph("2. Volunteer Rescuer (4-Layer Dispatch Console):", h2_style))
    story.append(Paragraph("• <b>Layer 1 (Radar Discovery):</b> Filter real-time listings within dynamically computed reachable radius.<br/>• <b>Layer 2 (Active Mission Console):</b> Interactive 3D PyDeck map + 1-Click Google Maps Voice Navigation.<br/>• <b>Layer 3 (Secure Handshake & Drop-Off):</b> Enters 4-digit donor OTP at pickup; captures live delivery photo proof at shelter.<br/>• <b>Layer 4 (Impact Hub & Gamification):</b> Tracks rescue count, reliability score (up to 100%), and earns badges (Master Food Hero).", bullet_style))

    story.append(Paragraph("3. Direct Hunger Hotspots (No Smartphone Barrier for Needy):", h2_style))
    story.append(Paragraph("• Pre-registered and verified distribution points: Osmania General Hospital Attendants, Railway Shelters, Slum Communities, and Orphanages. Food is routed directly without requiring recipients to have internet or mobile devices.", bullet_style))
    story.append(Spacer(1, 8))

    # -------------------------------------------------------------
    # 6. SECURITY & FRAUD PREVENTION ARCHITECTURE
    # -------------------------------------------------------------
    story.append(Paragraph("6. Security, Anti-Fraud & Reliability Architecture", h1_style))
    
    security_points = [
        ("Live Camera Enforcement", "Blocks static gallery image uploads to ensure fresh on-site food batches."),
        ("Biometric Face Rejection", "OpenCV cascade detector prevents users from uploading selfies or non-food images."),
        ("Cryptographic OTP Handshake", "4-Digit secret code prevents false pickup claims; food status changes only upon verification."),
        ("Photographic Delivery Proof", "Volunteers capture geotagged delivery photos with beneficiary receipt notes."),
        ("Immutable Event Audit Trail", "All state transitions (CREATED, BOOKED, COLLECTED, DELIVERED, CANCELLED) logged in rescue_events.")
    ]
    for title, desc in security_points:
        story.append(Paragraph(f"• <b>{title}:</b> {desc}", bullet_style))

    story.append(Spacer(1, 10))

    # -------------------------------------------------------------
    # 7. DEPLOYMENT READINESS
    # -------------------------------------------------------------
    story.append(Paragraph("7. Cloud Deployment & Production Readiness", h1_style))
    story.append(Paragraph(
        "ResQFood AI is fully production-ready for deployment on <b>Streamlit Community Cloud</b>, <b>Hugging Face Spaces</b>, or <b>Docker/Render</b>. It features automatic database seeding, zero hard-crash dependencies, responsive mobile layout, and persistent session state.",
        body_style
    ))
    story.append(Spacer(1, 15))

    # Sign-off box
    sign_table = Table([[
        Paragraph("<b>ResQFood AI (ANNADATHA AI)</b> — <i>Autonomous Zero-Waste, Zero-Hunger Technology</i><br/>Submitted for National Level Hackathon Final Evaluation • Ready for Deployment Phase", ParagraphStyle('Sign', fontName='Helvetica', fontSize=9, textColor=PRIMARY_DARK, alignment=1))
    ]], colWidths=[504])
    sign_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), CARD_BG),
        ('BOX', (0, 0), (-1, -1), 1, PRIMARY),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER')
    ]))
    story.append(sign_table)

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"PDF successfully generated at: {filename}")

if __name__ == "__main__":
    out_pdf = "ResQFood_AI_Project_Documentation.pdf"
    if len(sys.argv) > 1:
        out_pdf = sys.argv[1]
    build_pdf(out_pdf)
