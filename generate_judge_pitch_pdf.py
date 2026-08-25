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
            self.drawString(54, 750, "ResQFood AI (ANNADATHA AI) — National Hackathon Final Pitch & Judge Evaluation Deck")
            self.setStrokeColor(colors.HexColor("#e2e8f0"))
            self.setLineWidth(0.5)
            self.line(54, 742, 558, 742)
        
        # Footer
        self.setFont("Helvetica-Bold", 8)
        self.drawString(54, 36, "CONFIDENTIAL & PROPRIETARY • NATIONAL HACKATHON FINALIST PRESENTATION")
        page_str = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(558, 36, page_str)
        self.setStrokeColor(colors.HexColor("#e2e8f0"))
        self.setLineWidth(0.5)
        self.line(54, 48, 558, 48)
        
        self.restoreState()


def build_judge_pitch_pdf(filename="ResQFood_AI_Judge_Pitch_Deck.pdf"):
    doc = SimpleDocTemplate(
        filename,
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54
    )

    # Custom Palette
    PRIMARY = colors.HexColor("#065f46")      # Deep Emerald Green
    PRIMARY_LIGHT = colors.HexColor("#10b981")# Bright Green
    SECONDARY = colors.HexColor("#0284c7")    # Modern Tech Blue
    ACCENT = colors.HexColor("#d97706")       # Amber Accent
    CRITICAL = colors.HexColor("#dc2626")     # Red Accent
    DARK_TEXT = colors.HexColor("#0f172a")    # Slate 900
    MUTED_TEXT = colors.HexColor("#475569")   # Slate 600
    LIGHT_BG = colors.HexColor("#f8fafc")     # Light Slate
    CARD_BG = colors.HexColor("#f0fdf4")      # Light Emerald Tint
    BORDER_COLOR = colors.HexColor("#cbd5e1") # Slate Border
    HIGHLIGHT_BG = colors.HexColor("#eff6ff")  # Light Blue Tint

    title_style = ParagraphStyle(
        'DocTitle',
        fontName='Helvetica-Bold',
        fontSize=22,
        leading=26,
        textColor=PRIMARY,
        spaceAfter=3
    )
    
    subtitle_style = ParagraphStyle(
        'DocSubtitle',
        fontName='Helvetica',
        fontSize=11,
        leading=15,
        textColor=SECONDARY,
        spaceAfter=12
    )

    h1_style = ParagraphStyle(
        'Header1',
        fontName='Helvetica-Bold',
        fontSize=13,
        leading=17,
        textColor=PRIMARY,
        spaceBefore=12,
        spaceAfter=5,
        keepWithNext=True
    )

    h2_style = ParagraphStyle(
        'Header2',
        fontName='Helvetica-Bold',
        fontSize=10.5,
        leading=14,
        textColor=SECONDARY,
        spaceBefore=8,
        spaceAfter=3,
        keepWithNext=True
    )

    body_style = ParagraphStyle(
        'BodyDark',
        fontName='Helvetica',
        fontSize=9,
        leading=13,
        textColor=DARK_TEXT,
        spaceAfter=5
    )

    script_dialogue = ParagraphStyle(
        'ScriptDialogue',
        fontName='Helvetica-Oblique',
        fontSize=8.5,
        leading=12.5,
        textColor=colors.HexColor("#1e293b"),
        leftIndent=12,
        spaceAfter=4
    )

    bullet_style = ParagraphStyle(
        'BulletText',
        fontName='Helvetica',
        fontSize=8.8,
        leading=12.5,
        textColor=DARK_TEXT,
        leftIndent=12,
        firstLineIndent=-8,
        spaceAfter=3
    )

    qa_q_style = ParagraphStyle(
        'QAQuestion',
        fontName='Helvetica-Bold',
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#1e3a8a"),
        spaceBefore=6,
        spaceAfter=2,
        keepWithNext=True
    )

    qa_a_style = ParagraphStyle(
        'QAAnswer',
        fontName='Helvetica',
        fontSize=8.8,
        leading=12.5,
        textColor=DARK_TEXT,
        leftIndent=10,
        spaceAfter=6
    )

    story = []

    # =============================================================
    # BANNER / TITLE
    # =============================================================
    story.append(Paragraph("🍱 ResQFood AI (ANNADATHA AI)", title_style))
    story.append(Paragraph("Autonomous Surplus Food Rescue & Dynamic Redistribution Network — Pitch Master Guide", subtitle_style))
    
    meta_table_data = [
        [
            Paragraph("<b>Target UN SDGs:</b> SDG 2 (Zero Hunger) & SDG 12 (Responsible Consumption)", body_style),
            Paragraph("<b>Core Innovation:</b> Dynamic Time-Decay Catchment + 7-Gate Anti-Fraud CV", body_style)
        ],
        [
            Paragraph("<b>Judging Category:</b> AI / Social Good / Sustainable Smart Cities", body_style),
            Paragraph("<b>Live URL:</b> Deployed on Streamlit Cloud with Live Indian Geolocation", body_style)
        ]
    ]
    meta_table = Table(meta_table_data, colWidths=[250, 250])
    meta_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), CARD_BG),
        ('BOX', (0, 0), (-1, -1), 1, colors.HexColor("#86efac")),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#bbf7d0")),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 8))

    # =============================================================
    # 1. THE 30-SECOND ELEVATOR PITCH (EXACT WORDS)
    # =============================================================
    story.append(Paragraph("1. The 30-Second Opening Elevator Pitch (Verbatim Script)", h1_style))
    story.append(Paragraph(
        "<i>\"Respected Judges, in India today, over 40% of prepared food in wedding halls, caterers, and restaurants is thrown into landfills, while right outside government hospitals and railway stations, thousands of daily-wage families and patient attendants sleep hungry.</i><br/><br/>"
        "<i>Traditional donation fails because food spoils in urban traffic before volunteers arrive, fake uploads flood platforms, and the needy don't own smartphones.</i><br/><br/>"
        "<i>We built <b>ResQFood AI</b>: an autonomous rescue ecosystem featuring a mathematical <b>Dynamic Time-Decay Catchment Perimeter</b> that guarantees volunteers arrive before food expires, a <b>7-Gate Computer Vision engine</b> that verifies real 3D food texture on-site, a fraud-proof <b>4-Digit OTP handshake</b>, and a <b>Direct Street Hotspot Directory</b> that feeds non-digital communities without phones.\"</i>",
        script_dialogue
    ))
    story.append(Spacer(1, 6))

    # =============================================================
    # 2. THE 4 KILLER DIFFERENTIATORS (WHY WE WIN)
    # =============================================================
    story.append(Paragraph("2. The 4 Killer Technical Differentiators (Why We Outperform Existing Apps)", h1_style))

    diff_table_data = [
        [
            Paragraph("<b>Core Innovation</b>", ParagraphStyle('TH', fontName='Helvetica-Bold', fontSize=8.5, textColor=colors.white)),
            Paragraph("<b>How It Works Mathematically / Technically</b>", ParagraphStyle('TH', fontName='Helvetica-Bold', fontSize=8.5, textColor=colors.white)),
            Paragraph("<b>Unfair Advantage Over Competitors</b>", ParagraphStyle('TH', fontName='Helvetica-Bold', fontSize=8.5, textColor=colors.white))
        ],
        [
            Paragraph("<b>1. Dynamic Time-Decay Catchment Radius</b>", body_style),
            Paragraph("Broadcast perimeter dynamically shrinks as deadline counts down:<br/><b>>3h:</b> 30 km (City) | <b>2-3h:</b> 20 km | <b>1-2h:</b> 12 km | <b><45m:</b> 2.5 km (Flash Emergency) | <b><=0m:</b> 0 km (Auto-Closed)", body_style),
            Paragraph("Mathematically guarantees that volunteers' travel ETA never exceeds safe food shelf-life. Eliminates spoiled food delivery!", body_style)
        ],
        [
            Paragraph("<b>2. 7-Gate Anti-Fraud CV Engine</b>", body_style),
            Paragraph("Multi-tier rejection: 3 Haar face cascades + YCbCr skin mask + MobileNetV3 deep learning + <b>Laplacian 3D roughness texture analysis (Var >= 35, Edges >= 2.5%, Patch Variance)</b>.", body_style),
            Paragraph("Rejects selfies, blank surfaces, and photos of food displayed on mobile/laptop screens. Accepts strictly genuine physical food.", body_style)
        ],
        [
            Paragraph("<b>3. Zero-Smartphone Hotspot Routing</b>", body_style),
            Paragraph("Algorithmic matching ranks hunger clusters (Osmania Hospital attendants, railway footpaths, orphanages) by proximity and daily meal deficit.", body_style),
            Paragraph("Solves the digital divide: Beneficiaries do not need apps, internet, or phones to receive surplus meals.", body_style)
        ],
        [
            Paragraph("<b>4. End-to-End Chain of Custody & ESG</b>", body_style),
            Paragraph("4-Digit donor OTP verified at kitchen pickup + geotagged photo proof at beneficiary delivery + automated ESG carbon & water savings certificate.", body_style),
            Paragraph("Fraud-proof accountability. Donors get official ESG certificates for CSR tax credits and sustainability reporting.", body_style)
        ]
    ]

    diff_table = Table(diff_table_data, colWidths=[110, 230, 160])
    diff_table.setStyle(TableStyle([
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
    story.append(diff_table)
    story.append(Spacer(1, 8))

    # =============================================================
    # 3. STEP-BY-STEP 3-MINUTE LIVE DEMO SCRIPT
    # =============================================================
    story.append(Paragraph("3. Step-by-Step 3-Minute Live Demo Walkthrough (Exact Presentation Flow)", h1_style))

    demo_steps = [
        ("Minute 1: The Donor Experience", "Show Donor Hub ➔ Click Live Camera", 
         "\"Watch what happens if I take a selfie or show a laptop screen—our CV instantly blocks it. But when I point at real prepared food, the AI audits texture roughness, computes a 94% Freshness Score, auto-detects vegetarian dietary type, and generates a 4-Digit Handshake OTP.\""),
        ("Minute 2: The Volunteer Discovery & Catchment", "Switch to Volunteer Console ➔ Layer 1 Radar", 
         "\"Notice our Radar feed. As food reaches the 45-minute mark, our Dynamic Catchment Perimeter shrinks from 30 km down to 2.5 km Flash Rescue, guaranteeing that only responders who can physically reach the kitchen before spoilage can accept the batch. With 1-click, the volunteer gets Google Maps turn-by-turn voice navigation.\""),
        ("Minute 3: Handshake, Drop-off & ESG Impact", "Enter Handshake OTP ➔ Deliver & Show Certificate", 
         "\"At the kitchen, the volunteer enters the 4-digit OTP shown on the donor's screen. Food is now IN TRANSIT. At the hospital attendants zone, the volunteer captures a geotagged delivery photo. Immediately, the donor receives an audited ESG Impact Certificate showing exact CO2 avoided and liters of water conserved.\"")
    ]

    for title, action, voiceover in demo_steps:
        story.append(Paragraph(f"<b>{title}</b> (Action: <i>{action}</i>)", h2_style))
        story.append(Paragraph(f"<b>Speaking Script:</b> {voiceover}", script_dialogue))

    story.append(Spacer(1, 8))

    # =============================================================
    # 4. TOUGH JUDGE QUESTIONS & BULLETPROOF ANSWERS (Q&A CHEATSHEET)
    # =============================================================
    story.append(Paragraph("4. Anticipated Judge Q&A & Bulletproof Rebuttals", h1_style))

    qa_pairs = [
        ("Q1: How is ResQFood AI different from Feeding India or Robin Hood Army?",
         "Feeding India and Robin Hood Army rely on manual WhatsApp coordination, which has 2 to 4 hours of human latency, leading to food spoilage. ResQFood AI is autonomous: it validates food quality via computer vision in seconds, dynamically filters volunteers by travel ETA vs shelf-life decay, and eliminates fraud through OTP handshakes."),
        
        ("Q2: Why did you build custom CV texture analysis instead of calling GPT-4 Vision?",
         "Two critical engineering reasons: First, latency and offline capability—our lightweight MobileNetV3 + OpenCV pipeline executes locally in under 300 milliseconds with zero API cost. Second, LLM vision models hallucinate on mobile phone screenshots of food. Our 3D Laplacian texture variance (threshold >= 35) and patch roughness mathematically distinguish real 3D physical food from flat 2D glass displays."),
        
        ("Q3: What if the food was already contaminated or spoiled before being donated?",
         "We implement a multi-layered food safety protocol: (1) Live camera verification requires visible culinary texture, (2) Mandatory preparation timestamp and safe shelf-life ceiling (max 4-6 hours for cooked food), and (3) Dynamic Time-Decay Catchment that auto-closes listings the moment the consumption deadline expires."),
        
        ("Q4: How do you solve the digital divide for roadside hungry people who have no phones?",
         "We pre-register and geocode verified Hunger Hotspots: government hospital attendant sheds (e.g. Osmania General Hospital), railway footpaths, and orphanages. Rescuers route surplus food directly to these physical coordinate zones without the recipient ever needing an app or smartphone."),
        
        ("Q5: What is the business model and incentive for hotels and caterers?",
         "Corporate kitchens receive automated, verifiable ESG Environmental Certificates with precise CO2e mitigation and water savings metrics. These certificates are directly usable for mandatory CSR reporting, green business tax credits, and brand reputation enhancement, while reducing commercial waste disposal fees.")
    ]

    for q, a in qa_pairs:
        story.append(Paragraph(f"<b>{q}</b>", qa_q_style))
        story.append(Paragraph(f"<b>Strong Response:</b> {a}", qa_a_style))

    story.append(Spacer(1, 8))

    # =============================================================
    # 5. TECHNICAL ARCHITECTURE SUMMARY
    # =============================================================
    story.append(Paragraph("5. Technical Architecture & Component Summary", h1_style))

    arch_data = [
        [Paragraph("<b>Component</b>", ParagraphStyle('T', fontName='Helvetica-Bold', fontSize=8.5, textColor=colors.white)), Paragraph("<b>Technologies Used</b>", ParagraphStyle('T', fontName='Helvetica-Bold', fontSize=8.5, textColor=colors.white)), Paragraph("<b>Operational Function</b>", ParagraphStyle('T', fontName='Helvetica-Bold', fontSize=8.5, textColor=colors.white))],
        [Paragraph("Frontend UI & Maps", body_style), Paragraph("Streamlit 1.40+ • PyDeck • CSS", code_style := ParagraphStyle('C', fontName='Courier', fontSize=8, textColor=PRIMARY)), Paragraph("Reactive dark-glassmorphic dashboard, 3D route radar, campus GPS switcher.", body_style)],
        [Paragraph("AI Vision & Texture", body_style), Paragraph("PyTorch • MobileNetV3 • OpenCV", code_style), Paragraph("7-gate anti-fraud: face cascade, YCbCr skin, 3D Laplacian roughness, ImageNet-1k.", body_style)],
        [Paragraph("Mathematical Routing", body_style), Paragraph("Haversine • Time-Decay Algorithms", code_style), Paragraph("Dynamic catchment radius (30km ➔ 2.5km), AI priority score (0–100), traffic ETA.", body_style)],
        [Paragraph("Database & Security", body_style), Paragraph("SQLite3 • ACID • Row Factory", code_style), Paragraph("Role-based auth, 4-digit OTP handshake, immutable rescue audit logs.", body_style)],
        [Paragraph("Impact Analytics", body_style), Paragraph("ESG Carbon Ledger • ML Forecaster", code_style), Paragraph("CO2e and water savings computation, kitchen surplus heuristic regression.", body_style)]
    ]
    arch_table = Table(arch_data, colWidths=[105, 145, 250])
    arch_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), SECONDARY),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
        ('BOX', (0, 0), (-1, -1), 1, SECONDARY),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
        ('TOPPADDING', (0, 0), (-1, -1), 3.5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3.5),
        ('LEFTPADDING', (0, 0), (-1, -1), 5),
        ('RIGHTPADDING', (0, 0), (-1, -1), 5),
    ]))
    story.append(arch_table)
    story.append(Spacer(1, 12))

    # Sign-off box
    sign_table = Table([[
        Paragraph("<b>ResQFood AI (ANNADATHA AI)</b> — <i>Built for National Level Hackathon Final Evaluation</i><br/>Zero Hunger • Zero Food Waste • Transparent Autonomous AI Logistics", ParagraphStyle('Sign', fontName='Helvetica-Bold', fontSize=9, textColor=PRIMARY, alignment=1))
    ]], colWidths=[500])
    sign_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), CARD_BG),
        ('BOX', (0, 0), (-1, -1), 1, PRIMARY),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER')
    ]))
    story.append(sign_table)

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Judge Pitch PDF generated at: {filename}")

if __name__ == "__main__":
    out_pdf = "ResQFood_AI_Judge_Pitch_Deck.pdf"
    if len(sys.argv) > 1:
        out_pdf = sys.argv[1]
    build_judge_pitch_pdf(out_pdf)
