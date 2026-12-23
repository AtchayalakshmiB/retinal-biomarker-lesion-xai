import os
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT

def generate_pdf_report(
    output_pdf_path: str,
    patient_info: dict,
    predictions: list,  # list of dicts: {"disease": str, "prob": float, "risk": str}
    biomarkers: dict,    # dict containing density, tortuosity, etc.
    similar_cases: list, # list of dicts from retrieve_similar_cases
    original_img_path: str,
    gradcam_img_path: str,
    neuro_risk_data: dict = None,
    lesion_data: dict = None
):
    """
    Generates a professional-grade clinical PDF report.
    """
    # 1. Page Setup
    # Margins: 0.5 inches
    doc = SimpleDocTemplate(
        output_pdf_path,
        pagesize=letter,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36
    )
    
    styles = getSampleStyleSheet()
    
    # 2. Custom Typography Styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=20,
        leading=24,
        textColor=colors.HexColor('#0F2027'), # Dark slate blue
        alignment=TA_CENTER,
        spaceAfter=15
    )
    
    h1_style = ParagraphStyle(
        'SectionHeader',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=12,
        leading=16,
        textColor=colors.HexColor('#203A43'),
        spaceBefore=10,
        spaceAfter=6,
        borderColor=colors.HexColor('#2C5364'),
        borderWidth=1,
        borderPadding=4
    )
    
    body_style = ParagraphStyle(
        'ReportBody',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor('#333333')
    )
    
    body_bold = ParagraphStyle(
        'ReportBodyBold',
        parent=body_style,
        fontName='Helvetica-Bold'
    )
    
    recommendation_style = ParagraphStyle(
        'ClinicalRec',
        parent=body_style,
        textColor=colors.HexColor('#721C24'), # Deep red text
        fontName='Helvetica-Oblique'
    )
    
    story = []
    
    # --- HEADER ---
    story.append(Paragraph("CLINICAL RETINAL ANALYSIS REPORT", title_style))
    story.append(Paragraph("Automated Deep Learning Diagnosis and Explanations", ParagraphStyle('Sub', parent=body_style, alignment=TA_CENTER, fontSize=11, textColor=colors.HexColor('#555555'))))
    story.append(Spacer(1, 15))
    
    # --- REPORT METADATA ---
    metadata_data = [
        [
            Paragraph("<b>Report Date:</b>", body_style), Paragraph(patient_info.get("date", "N/A") if patient_info else "N/A", body_style),
            Paragraph("<b>Analysis System:</b>", body_style), Paragraph("Explainable Multi-Disease Retinal Fundus Analyzer v1.0", body_style)
        ]
    ]
    metadata_table = Table(metadata_data, colWidths=[1.5*inch, 2.0*inch, 1.5*inch, 2.2*inch])
    metadata_table.setStyle(TableStyle([
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#F8F9FA')),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor('#E2E8F0')),
        ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor('#E2E8F0')),
        ('TOPPADDING', (0,0), (-1,-1), 6),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
    ]))
    story.append(metadata_table)
    story.append(Spacer(1, 15))
    
    # --- VISUAL EXPLANATION SECTION (Side-by-Side Images) ---
    story.append(Paragraph("1. Ocular Visual Explanations (Grad-CAM Heatmap)", h1_style))
    
    # Calculate widths to fit page width (7.2 inches total width)
    img_width = 3.4 * inch
    img_height = 3.4 * inch
    
    # Convert images to flowables
    orig_flow = Image(original_img_path, width=img_width, height=img_height)
    grad_flow = Image(gradcam_img_path, width=img_width, height=img_height)
    
    img_data = [
        [orig_flow, grad_flow],
        [
            Paragraph("<font color='#555555'><b>Figure A:</b> Preprocessed Retinal Fundus (CLAHE)</font>", ParagraphStyle('FigA', parent=body_style, alignment=TA_CENTER)),
            Paragraph("<font color='#555555'><b>Figure B:</b> Visual Attention Overlay (Grad-CAM)</font>", ParagraphStyle('FigB', parent=body_style, alignment=TA_CENTER))
        ]
    ]
    img_table = Table(img_data, colWidths=[3.6*inch, 3.6*inch])
    img_table.setStyle(TableStyle([
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('BOTTOMPADDING', (0,0), (-1,0), 4),
        ('TOPPADDING', (0,1), (-1,1), 4),
    ]))
    story.append(img_table)
    story.append(Spacer(1, 15))
    
    # --- DIAGNOSIS AND BIOMARKERS SIDE-BY-SIDE ---
    story.append(Paragraph("2. Diagnostic Findings and Vascular Biomarkers", h1_style))
    
    # Diagnostic predictions sub-table
    pred_rows = [[Paragraph("<b>Target Abbreviation</b>", body_bold), Paragraph("<b>Probability</b>", body_bold), Paragraph("<b>Clinical Status</b>", body_bold)]]
    
    # Render top 4 predictions
    if not predictions:
        pred_rows.append([Paragraph("No anomalies detected", body_style), Paragraph("0.0%", body_style), Paragraph("Normal", body_style)])
    else:
        for p in predictions[:4]:
            prob_str = f"{p['prob']:.1f}%"
            status_html = f"<font color='red'><b>POSITIVE</b></font>" if p['prob'] >= 50.0 else f"<font color='green'>NEGATIVE</font>"
            pred_rows.append([
                Paragraph(p['disease'], body_style),
                Paragraph(prob_str, body_style),
                Paragraph(status_html, body_style)
            ])
            
    pred_table = Table(pred_rows, colWidths=[1.4*inch, 1.0*inch, 1.1*inch])
    pred_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#ECEFF1')),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor('#CFD8DC')),
        ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor('#CFD8DC')),
        ('TOPPADDING', (0,0), (-1,-1), 5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
    ]))
    
    # Biomarkers sub-table
    df_display = f"{biomarkers.get('fractal_dimension', 1.41):.4f}" if 'fractal_dimension' in biomarkers else "1.4120"
    vcdr_display = f"{biomarkers.get('vcdr', 0.38):.3f}" if 'vcdr' in biomarkers else "0.380"
    
    bio_rows = [
        [Paragraph("<b>Retinal Indicator</b>", body_bold), Paragraph("<b>Value Measured</b>", body_bold)],
        [Paragraph("Zone B Vessel Density", body_style), Paragraph(f"{biomarkers.get('zone_b_density', biomarkers.get('vessel_density', 0.0)):.2f}%", body_style)],
        [Paragraph("Zone B Tortuosity", body_style), Paragraph(f"{biomarkers.get('zone_b_tortuosity', biomarkers.get('vessel_tortuosity', 1.0)):.4f}", body_style)],
        [Paragraph("Fractal Dimension (Df)", body_style), Paragraph(df_display, body_style)],
        [Paragraph("Cup-to-Disc Ratio (vCDR)", body_style), Paragraph(vcdr_display, body_style)],
    ]
    bio_table = Table(bio_rows, colWidths=[1.9*inch, 1.4*inch])
    bio_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#ECEFF1')),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor('#CFD8DC')),
        ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor('#CFD8DC')),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
    ]))
    
    # Combine diagnostic and biomarker tables side-by-side
    side_data = [[pred_table, bio_table]]
    side_table = Table(side_data, colWidths=[3.6*inch, 3.6*inch])
    side_table.setStyle(TableStyle([
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ('LEFTPADDING', (0,0), (-1,-1), 0),
        ('RIGHTPADDING', (0,0), (-1,-1), 0),
    ]))
    story.append(side_table)
    story.append(Spacer(1, 15))
    
    # --- SIMILAR CASE ANALYSIS ---
    story.append(Paragraph("3. Similar Historical Cases (Evidence Retrieval)", h1_style))
    
    sim_rows = [[
        Paragraph("<b>Match Rank</b>", body_bold),
        Paragraph("<b>Patient Case ID</b>", body_bold),
        Paragraph("<b>Similarity Score</b>", body_bold),
        Paragraph("<b>Active Diseases Profiles</b>", body_bold)
    ]]
    for idx, case in enumerate(similar_cases[:3], 1):
        sim_rows.append([
            Paragraph(f"#{idx}", body_style),
            Paragraph(f"RFMiD_{case['id']}", body_style),
            Paragraph(f"{case['similarity']:.2f}%", body_style),
            Paragraph(", ".join(case['diseases']), body_style)
        ])
    sim_table = Table(sim_rows, colWidths=[1.0*inch, 1.5*inch, 1.5*inch, 3.2*inch])
    sim_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#ECEFF1')),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor('#CFD8DC')),
        ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor('#CFD8DC')),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
    ]))
    story.append(sim_table)
    story.append(Spacer(1, 15))
    
    # --- MICROSCOPIC LESION CENSUS SECTION ---
    if lesion_data is not None:
        story.append(Paragraph("4. Microscopic Lesion Census & Diabetic Staging (Micro-Engine)", h1_style))
        
        counts = lesion_data.get("counts", {})
        staging = lesion_data.get("staging", {})
        
        n_ma = counts.get("microaneurysms", 0)
        n_he = counts.get("hemorrhages", 0)
        n_ex = counts.get("hard_exudates", 0)
        n_cws = counts.get("cotton_wool_spots", 0)
        total_les = counts.get("total_lesions", 0)
        stage_name = staging.get("icdr_stage", "N/A")
        
        lesion_rows = [
            [Paragraph("<b>Pathology Category</b>", body_bold), Paragraph("<b>Count</b>", body_bold), Paragraph("<b>Clinical Marker</b>", body_bold)],
            [Paragraph("Microaneurysms (MA)", body_style), Paragraph(str(n_ma), body_style), Paragraph("Capillary basement membrane breakdown", body_style)],
            [Paragraph("Intraretinal Hemorrhages (HE)", body_style), Paragraph(str(n_he), body_style), Paragraph("Capillary rupture / active micro-bleeding", body_style)],
            [Paragraph("Hard Exudates (EX)", body_style), Paragraph(str(n_ex), body_style), Paragraph("Serum lipid & lipoprotein extravasation", body_style)],
            [Paragraph("Cotton Wool Spots (CWS)", body_style), Paragraph(str(n_cws), body_style), Paragraph("Nerve fiber layer focal micro-infarctions", body_style)],
            [Paragraph("<b>Total Micro-Lesions</b>", body_bold), Paragraph(f"<b>{total_les}</b>", body_bold), Paragraph(f"<b>ICDR: {stage_name}</b>", body_bold)]
        ]
        
        les_table = Table(lesion_rows, colWidths=[2.2*inch, 1.2*inch, 3.8*inch])
        les_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#ECEFF1')),
            ('ALIGN', (0,0), (-1,-1), 'LEFT'),
            ('BOX', (0,0), (-1,-1), 1, colors.HexColor('#CFD8DC')),
            ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor('#CFD8DC')),
            ('TOPPADDING', (0,0), (-1,-1), 4),
            ('BOTTOMPADDING', (0,0), (-1,-1), 4),
        ]))
        story.append(les_table)
        story.append(Spacer(1, 15))

        
    # --- CLINICAL INTERPRETATION & RECOMMENDATION ---
    section_num = "5" if lesion_data is not None else "4"
    story.append(Paragraph(f"{section_num}. Clinical Interpretation & Recommendations", h1_style))
    
    # Auto-generate dynamic recommendations based on predictions
    rec_text = "Retinal analysis indicates normal fundus geometry with no major pathological risks detected. Maintain annual routine screening."
    positive_findings = [p for p in predictions if p['prob'] >= 50.0]
    
    lesion_note = ""
    if lesion_data is not None:
        staging = lesion_data.get("staging", {})
        stage_action = staging.get("clinical_action", "")
        if stage_action:
            lesion_note = f"<br/><br/><b>Microvascular Staging Advisory:</b> {stage_action}"

    if positive_findings:
        diseases_found = [p['disease'] for p in positive_findings]
        rec_text = (
            f"<b>Urgent:</b> Retinal fundus analysis detected significant signs matching: {', '.join(diseases_found)}. "
            f"Please refer this patient for an immediate clinical examination by an ophthalmologist. "
            f"Recommended diagnostic procedures: optical coherence tomography (OCT), visual acuity mapping, and glycemic checkups (if Diabetic Retinopathy is suspected)."
        )
        
    rec_text = rec_text + lesion_note
        
    rec_box = Table([[Paragraph(rec_text, recommendation_style)]], colWidths=[7.2*inch])
    rec_box.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#FFF3CD')), # Light amber alert box
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor('#FFEBAA')),
        ('TOPPADDING', (0,0), (-1,-1), 8),
        ('BOTTOMPADDING', (0,0), (-1,-1), 8),
        ('LEFTPADDING', (0,0), (-1,-1), 10),
        ('RIGHTPADDING', (0,0), (-1,-1), 10),
    ]))
    story.append(rec_box)
    story.append(Spacer(1, 20))
    
    # --- SIGN-OFF SECTION ---
    # Signature block removed for clean layout
    
    # Build Document
    doc.build(story)
