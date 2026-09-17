import io
import xml.sax.saxutils as saxutils
from datetime import datetime

from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

from utils.text_utils import highlight_query_terms, split_doc_metadata


def generate_pdf_report(
    query, std_results, see_results, std_time, see_time,
    real_speedup, pruned_count, total_count, logs, t0_thresh, t6_thresh
):
    """
    Generates a full-text PDF Evaluation Benchmark Report with query highlighting.
    Renders full passage text safely across multi-page ReportLab flowables.
    """
    buf = io.BytesIO()
    pdf_doc = SimpleDocTemplate(
        buf, pagesize=letter, leftMargin=36, rightMargin=36, topMargin=36, bottomMargin=36
    )
    
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'DocTitle', parent=styles['Heading1'], fontName='Helvetica-Bold',
        fontSize=18, leading=22, textColor=colors.HexColor('#1E1B4B')
    )
    subtitle_style = ParagraphStyle(
        'DocSub', parent=styles['Normal'], fontName='Helvetica',
        fontSize=10, leading=14, textColor=colors.HexColor('#4B5563')
    )
    section_style = ParagraphStyle(
        'DocSection', parent=styles['Heading2'], fontName='Helvetica-Bold',
        fontSize=12, leading=16, textColor=colors.HexColor('#312E81'), spaceBefore=14, spaceAfter=8
    )
    body_style = ParagraphStyle(
        'DocBody', parent=styles['Normal'], fontName='Helvetica',
        fontSize=9.5, leading=13, textColor=colors.HexColor('#1F2937')
    )
    passage_style = ParagraphStyle(
        'PassageText', parent=styles['Normal'], fontName='Helvetica',
        fontSize=9, leading=13.5, textColor=colors.HexColor('#111827'), spaceBefore=4, spaceAfter=8
    )
    badge_header_style = ParagraphStyle(
        'BadgeHeader', parent=styles['Normal'], fontName='Helvetica-Bold',
        fontSize=9.5, leading=13, textColor=colors.HexColor('#1E1B4B')
    )
    
    safe_query_clean = saxutils.escape(query)
    
    story = [
        Paragraph("SEE Neural Search Engine — Evaluation Benchmark Report", title_style),
        Paragraph(f"Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Model: ms-marco-MiniLM-L-12-v2", subtitle_style),
        Spacer(1, 10),
        HRFlowable(width="100%", thickness=1.5, color=colors.HexColor('#6366F1'), spaceBefore=2, spaceAfter=12),
        Paragraph("1. Executive Summary & Optimization Metrics", section_style)
    ]
    
    kpi_data = [
        [Paragraph("<b>Target Search Query:</b>", body_style), Paragraph(f"<font color='#4F46E5'><b>{safe_query_clean}</b></font>", body_style)],
        [Paragraph("<b>Total Input Passages:</b>", body_style), Paragraph(f"{total_count} document passages", body_style)],
        [Paragraph("<b>Standard Latency:</b>", body_style), Paragraph(f"{std_time:.4f} seconds ({std_time*1000:.1f} ms)", body_style)],
        [Paragraph("<b>SEE Augmented Latency:</b>", body_style), Paragraph(f"<b>{see_time:.4f} seconds</b> ({see_time*1000:.1f} ms) — <b>{real_speedup:.2f}x Faster Acceleration</b>", body_style)],
        [Paragraph("<b>Computation Pruned:</b>", body_style), Paragraph(f"{pruned_count} of {total_count} passages ({(pruned_count/max(total_count,1))*100:.1f}% Early Exit Reduction)", body_style)],
        [Paragraph("<b>Gate Sensitivity:</b>", body_style), Paragraph(f"Gate T0 (Embedding) = {t0_thresh:.2f} | Gate T6 (Contextual) = {t6_thresh:.2f}", body_style)]
    ]
    
    kpi_table = Table(kpi_data, colWidths=[150, 390])
    kpi_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#F8FAFC')),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#E2E8F0')),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
    ]))
    story.append(kpi_table)
    story.append(Spacer(1, 14))
    
    # 2. Top Surviving Relevant Document Passages (FULL TEXT)
    story.append(Paragraph("2. Top Surviving Relevant Document Passages (Full Text)", section_style))
    story.append(Spacer(1, 4))
    
    top_results = see_results[:15]
    if len(top_results) > 0:
        for rank, (doc_item, score) in enumerate(top_results, 1):
            source, page_info, clean_body = split_doc_metadata(doc_item)
            
            # Clean XML special characters for safe ReportLab rendering
            clean_body_xml = saxutils.escape(clean_body)
            highlighted_doc = highlight_query_terms(clean_body_xml, query, mode="pdf")
            
            badge_color = '#D97706' if rank == 1 else ('#475569' if rank == 2 else ('#B45309' if rank == 3 else '#4F46E5'))
            source_label = f"📄 {saxutils.escape(source)}" if source else "📄 Document Passage"
            if page_info:
                source_label += f" • {saxutils.escape(page_info)}"
                
            header_cell = [
                [Paragraph(f"<font color='{badge_color}'><b>RANK #{rank}</b></font> &nbsp;&nbsp;|&nbsp;&nbsp; <b>{source_label}</b>", badge_header_style),
                 Paragraph(f"<b>Relevance Score: {score:.4f}</b>", badge_header_style)]
            ]
            header_table = Table(header_cell, colWidths=[360, 180])
            header_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#F1F5F9' if rank > 1 else '#EEF2FF')),
                ('BOX', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
                ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                ('TOPPADDING', (0, 0), (-1, -1), 4),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
                ('LEFTPADDING', (0, 0), (-1, -1), 8),
                ('RIGHTPADDING', (0, 0), (-1, -1), 8),
            ]))
            
            story.append(header_table)
            story.append(Spacer(1, 3))
            # Full text paragraph (can break cleanly across page boundaries)
            story.append(Paragraph(highlighted_doc, passage_style))
            story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor('#E2E8F0'), spaceBefore=4, spaceAfter=8))
    else:
        story.append(Paragraph("All documents were filtered out by early exit gates.", body_style))
        story.append(Spacer(1, 10))
    
    story.append(Spacer(1, 8))
    story.append(Paragraph("3. Early Exit Pruning Audit Logs", section_style))
    if logs:
        log_sample = logs[:20]
        log_data = [[Paragraph(f"• {saxutils.escape(l)}", body_style)] for l in log_sample]
        if len(logs) > 20:
            log_data.append([Paragraph(f"<i>...and {len(logs) - 20} additional items pruned by early exit gates.</i>", body_style)])
        log_table = Table(log_data, colWidths=[540])
        log_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#FFF1F2')),
            ('BOX', (0, 0), (-1, -1), 0.5, colors.HexColor('#FECDD3')),
            ('TOPPADDING', (0, 0), (-1, -1), 3),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
        ]))
        story.append(log_table)
    else:
        story.append(Paragraph("No documents were pruned during this benchmark.", body_style))
        
    try:
        pdf_doc.build(story)
    except Exception:
        buf = io.BytesIO()
        pdf_doc = SimpleDocTemplate(buf, pagesize=letter, leftMargin=36, rightMargin=36, topMargin=36, bottomMargin=36)
        simple_story = [
            Paragraph("SEE Neural Search Engine — Summary Report", title_style),
            Paragraph(f"Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", subtitle_style),
            Spacer(1, 10),
            Paragraph(f"Search Query: {safe_query_clean}", body_style),
            Paragraph(f"Total Passages: {total_count} | Pruned: {pruned_count}", body_style),
            Paragraph(f"Standard Time: {std_time:.4f}s | SEE Time: {see_time:.4f}s ({real_speedup:.2f}x Speedup)", body_style)
        ]
        pdf_doc.build(simple_story)
        
    buf.seek(0)
    return buf.getvalue()


