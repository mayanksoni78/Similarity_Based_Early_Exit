import io
from datetime import datetime

from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

from utils.text_utils import highlight_query_terms


def generate_pdf_report(
    query, std_results, see_results, std_time, see_time,
    real_speedup, pruned_count, total_count, logs, t0_thresh, t6_thresh
):
    """
    Generates a full-text PDF Evaluation Benchmark Report with query highlighting.
    Safe against ReportLab LayoutError on large multi-page documents.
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
        fontSize=12, leading=16, textColor=colors.HexColor('#312E81'), spaceBefore=12, spaceAfter=6
    )
    body_style = ParagraphStyle(
        'DocBody', parent=styles['Normal'], fontName='Helvetica',
        fontSize=9, leading=12, textColor=colors.HexColor('#1F2937')
    )
    table_text = ParagraphStyle(
        'TableText', parent=styles['Normal'], fontName='Helvetica',
        fontSize=8.5, leading=12, textColor=colors.HexColor('#111827')
    )
    
    story = [
        Paragraph("SEE Neural Search Engine — Evaluation Benchmark Report", title_style),
        Paragraph(f"Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Model: ms-marco-MiniLM-L-12-v2", subtitle_style),
        Spacer(1, 10),
        HRFlowable(width="100%", thickness=1.5, color=colors.HexColor('#6366F1'), spaceBefore=2, spaceAfter=12),
        Paragraph("1. Executive Summary & KPIs", section_style)
    ]
    
    # Truncate long query for display in summary table
    safe_query = query[:120] + ("..." if len(query) > 120 else "")
    kpi_data = [
        [Paragraph("<b>Target Search Query:</b>", body_style), Paragraph(f"<font color='#4F46E5'><b>{safe_query}</b></font>", body_style)],
        [Paragraph("<b>Total Input Documents:</b>", body_style), Paragraph(f"{total_count} documents", body_style)],
        [Paragraph("<b>Standard Latency:</b>", body_style), Paragraph(f"{std_time:.4f} seconds", body_style)],
        [Paragraph("<b>SEE Augmented Latency:</b>", body_style), Paragraph(f"<b>{see_time:.4f} seconds</b> (Speedup: <b>{real_speedup:.2f}x Faster</b>)", body_style)],
        [Paragraph("<b>Pruned / Dropped Items:</b>", body_style), Paragraph(f"{pruned_count} of {total_count} documents ({(pruned_count/max(total_count,1))*100:.1f}% Compute Saved)", body_style)],
        [Paragraph("<b>Gate Thresholds:</b>", body_style), Paragraph(f"Gate T0 = {t0_thresh:.2f} | Gate T6 = {t6_thresh:.2f}", body_style)]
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
    
    # Top Surviving Document Rankings (Top 20 items max to prevent overflow)
    story.append(Paragraph("2. Top Surviving Document Rankings (Passages with Highlights)", section_style))
    story.append(Spacer(1, 4))
    
    top_results = see_results[:20]
    if len(top_results) > 0:
        for rank, (doc_item, score) in enumerate(top_results, 1):
            # Truncate single passage to max 900 characters to fit safely within page table frames
            truncated_passage = doc_item[:900] + (" ... [truncated for PDF]" if len(doc_item) > 900 else "")
            highlighted_doc = highlight_query_terms(truncated_passage, query, mode="pdf")
            
            badge_color = '#F59E0B' if rank == 1 else ('#64748B' if rank == 2 else ('#B45309' if rank == 3 else '#6366F1'))
            card_data = [
                [Paragraph(f"<font color='{badge_color}'><b>RANK #{rank}</b></font> &nbsp;&nbsp;|&nbsp;&nbsp; <b>Relevance Score: {score:.2f}</b>", body_style)],
                [Paragraph(highlighted_doc, table_text)]
            ]
            doc_card_table = Table(card_data, colWidths=[540])
            doc_card_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#F1F5F9')),
                ('BACKGROUND', (0, 1), (-1, 1), colors.HexColor('#FAF5FF' if rank == 1 else '#FFFFFF')),
                ('BOX', (0, 0), (-1, -1), 0.75, colors.HexColor('#CBD5E1')),
                ('LINEBELOW', (0, 0), (-1, 0), 0.5, colors.HexColor('#E2E8F0')),
                ('TOPPADDING', (0, 0), (-1, -1), 5),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
                ('LEFTPADDING', (0, 0), (-1, -1), 8),
                ('RIGHTPADDING', (0, 0), (-1, -1), 8),
            ]))
            story.append(doc_card_table)
            story.append(Spacer(1, 6))
    else:
        story.append(Paragraph("All documents were filtered by early exit gates.", body_style))
        story.append(Spacer(1, 10))
    
    story.append(Spacer(1, 8))
    story.append(Paragraph("3. Early Exit Pruning Audit Logs", section_style))
    if logs:
        log_sample = logs[:15]
        log_data = [[Paragraph(f"• {l}", table_text)] for l in log_sample]
        if len(logs) > 15:
            log_data.append([Paragraph(f"<i>...and {len(logs) - 15} additional items pruned by early exit gates.</i>", table_text)])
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
        
    pdf_doc.build(story)
    buf.seek(0)
    return buf.getvalue()
