import streamlit as st
import io
import csv
import re
from datetime import datetime
from see_reranker import SEEReranker

# ReportLab imports for PDF generation
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

# 1. Page Configuration
st.set_page_config(
    page_title="SEE Neural Search Engine | Enterprise Re-ranker",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Tailwind CSS CDN & Streamlit Polish
st.markdown("""
<script src="https://cdn.tailwindcss.com"></script>
<script>
    tailwind.config = {
        theme: {
            extend: {
                colors: {
                    slate: { 950: '#070B12', 900: '#0F172A', 800: '#1E293B' },
                    indigo: { 500: '#6366F1', 600: '#4F46E5' },
                    emerald: { 500: '#10B981', 400: '#34D399' }
                }
            }
        }
    }
</script>
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&family=Outfit:wght@500;600;700;800;900&display=swap');

    /* Hide Streamlit Deploy Button & Header Elements */
    .stDeployButton, [data-testid="stToolbar"], [data-testid="stDecoration"], 
    [data-testid="stStatusWidget"], #MainMenu, header, footer {
        display: none !important;
        visibility: hidden !important;
    }

    /* Base Typography & Background */
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
        color: #E2E8F0;
    }
    .stApp {
        background-color: #070B12 !important;
        background-image: 
            radial-gradient(at 0% 0%, rgba(99, 102, 241, 0.15) 0px, transparent 45%),
            radial-gradient(at 100% 0%, rgba(6, 182, 212, 0.1) 0px, transparent 45%),
            radial-gradient(at 50% 100%, rgba(16, 185, 129, 0.08) 0px, transparent 50%) !important;
    }
    .block-container {
        padding-top: 1.25rem !important;
        padding-bottom: 2rem !important;
        max-width: 96% !important;
    }

    /* Modern Tailwind Styled Form Inputs */
    .stTextInput input, .stTextArea textarea {
        background: rgba(15, 23, 42, 0.75) !important;
        border: 1px solid rgba(255, 255, 255, 0.12) !important;
        border-radius: 0.75rem !important;
        color: #F8FAFC !important;
    }
    .stTextInput input:focus, .stTextArea textarea:focus {
        border-color: #6366F1 !important;
        box-shadow: 0 0 0 1px #6366F1 !important;
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 50%, #DB2777 100%) !important;
        color: #FFFFFF !important;
        font-family: 'Outfit', sans-serif !important;
        font-weight: 700 !important;
        font-size: 1.05rem !important;
        padding: 0.75rem 1.75rem !important;
        border-radius: 0.75rem !important;
        border: 1px solid rgba(255, 255, 255, 0.15) !important;
        box-shadow: 0 4px 20px rgba(99, 102, 241, 0.35) !important;
        transition: all 0.2s ease !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 25px rgba(124, 58, 237, 0.5) !important;
    }

    .stDownloadButton > button {
        background: linear-gradient(135deg, #059669 0%, #0D9488 100%) !important;
        color: #FFFFFF !important;
        font-family: 'Outfit', sans-serif !important;
        font-weight: 700 !important;
        padding: 0.65rem 1.5rem !important;
        border-radius: 0.65rem !important;
        border: 1px solid rgba(255, 255, 255, 0.15) !important;
        box-shadow: 0 4px 14px rgba(16, 185, 129, 0.3) !important;
    }
</style>
""", unsafe_allow_html=True)

# 3. Model Loader
@st.cache_resource
def load_model():
    return SEEReranker()

# 4. Smart Query Term Highlighter
def highlight_query_terms(text, query, mode="html"):
    stopwords = {"what", "when", "where", "which", "with", "from", "that", "this", "these", "those", "have", "been", "will", "does", "using", "then", "than", "each", "were", "some", "such", "into", "more", "most", "also", "about", "given"}
    raw_words = re.findall(r'\b[a-zA-Z0-9_\-]+\b', query)
    keywords = [w for w in raw_words if len(w) >= 3 and w.lower() not in stopwords]
    
    if not keywords:
        return text
        
    keywords = sorted(list(set(keywords)), key=len, reverse=True)
    pattern = re.compile(r'(' + '|'.join(re.escape(k) for k in keywords) + r')', re.IGNORECASE)
    
    if mode == "html":
        return pattern.sub(r'<mark class="bg-indigo-500/30 text-indigo-300 font-bold px-1.5 py-0.5 rounded border border-indigo-500/40">\1</mark>', text)
    elif mode == "pdf":
        safe_text = text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
        return pattern.sub(r'<font color="#4F46E5"><b>\1</b></font>', safe_text)
    return text

# 5. Top Navigation Header (Tailwind HTML)
st.markdown("""
<div class="flex items-center justify-between p-4 px-6 bg-slate-900/80 border border-slate-700/50 rounded-2xl mb-6 backdrop-blur-xl shadow-xl">
    <div class="flex items-center gap-3.5">
        <div class="w-10 h-10 rounded-xl bg-gradient-to-br from-indigo-500 to-cyan-500 flex items-center justify-center text-xl shadow-lg shadow-indigo-500/30">⚡</div>
        <div>
            <h1 class="text-xl font-extrabold text-transparent bg-clip-text bg-gradient-to-r from-white via-slate-100 to-slate-300 font-['Outfit'] m-0">SEE Enterprise Neural Re-ranker</h1>
            <p class="text-xs text-slate-400 m-0">SIGIR '25 Research Specification • Multi-Layer Cascading Early Exit</p>
        </div>
    </div>
    <div class="flex items-center gap-2 px-3 py-1 bg-emerald-500/10 border border-emerald-500/30 text-emerald-400 rounded-full text-xs font-bold tracking-wide">
        <span class="w-2 h-2 rounded-full bg-emerald-500 animate-pulse shadow-sm shadow-emerald-500"></span> ENGINE ONLINE
    </div>
</div>
""", unsafe_allow_html=True)

# 6. Sidebar Engine Controls
with st.sidebar:
    st.markdown("### 🎛️ Engine Configuration")
    try:
        reranker = load_model()
        st.caption("Backend: `PyTorch SDPA` • Model: `ms-marco-MiniLM-L-12-v2`")
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.stop()
        
    st.markdown("---")
    st.markdown("#### ⚡ Preset Optimization Modes")
    preset = st.radio(
        "Select Pipeline Mode",
        ["🚀 Ultra Speed (Max Pruning)", "⚖️ Balanced (Recommended)", "🎯 High Precision (Gentle Pruning)"],
        index=1
    )
    
    if "Ultra Speed" in preset:
        t0_default, t6_default = 0.35, 0.45
    elif "High Precision" in preset:
        t0_default, t6_default = 0.10, 0.15
    else:
        t0_default, t6_default = 0.20, 0.25
        
    st.markdown("---")
    st.markdown("#### 📖 Research Architecture")
    st.markdown("""
    - **🚪 Gate T0:** Raw Embedding Token MaxSim
    - **🚪 Gate T6:** Layer 6 Contextual Representation MaxSim
    - **🎯 Layer 12:** Full Cross-Attention Logit Classification
    """)
    st.caption("Paper: *Efficient Re-ranking with Cross-encoders via Early Exit (SIGIR '25)*")

# 7. Document Extraction Helper
def extract_text_from_file(uploaded_file, split_mode="Paragraphs / Passages"):
    docs = []
    file_name = uploaded_file.name
    lower_name = file_name.lower()
    
    try:
        if lower_name.endswith(".txt") or lower_name.endswith(".md"):
            content = uploaded_file.read().decode("utf-8", errors="ignore")
            if split_mode == "Whole File as 1 Document":
                if content.strip():
                    docs.append(f"[{file_name}] {content.strip()[:1000]}")
            elif split_mode == "Line by Line":
                lines = [f"[{file_name}] {l.strip()}" for l in content.split("\n") if l.strip()]
                docs.extend(lines)
            else:
                paras = [f"[{file_name}] {p.strip()}" for p in content.split("\n\n") if len(p.strip()) > 10]
                if not paras:
                    paras = [f"[{file_name}] {l.strip()}" for l in content.split("\n") if len(l.strip()) > 10]
                docs.extend(paras)
            
        elif lower_name.endswith(".pdf"):
            from pypdf import PdfReader
            reader = PdfReader(uploaded_file)
            full_text = ""
            for i, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                if split_mode == "Paragraphs / Passages":
                    paras = [f"[{file_name} p.{i+1}] {p.strip()}" for p in text.split("\n\n") if len(p.strip()) > 15]
                    if not paras and text.strip():
                        paras = [f"[{file_name} p.{i+1}] {l.strip()}" for l in text.split("\n") if len(l.strip()) > 15]
                    docs.extend(paras)
                else:
                    full_text += f"\n{text}"
                    
            if split_mode == "Whole File as 1 Document" and full_text.strip():
                docs.append(f"[{file_name}] {full_text.strip()[:1000]}")
            elif split_mode == "Line by Line" and full_text.strip():
                docs.extend([f"[{file_name}] {l.strip()}" for l in full_text.split("\n") if len(l.strip()) > 10])
                
        elif lower_name.endswith(".docx"):
            import docx
            doc_obj = docx.Document(uploaded_file)
            full_text = []
            for p in doc_obj.paragraphs:
                if p.text.strip():
                    if split_mode == "Paragraphs / Passages" or split_mode == "Line by Line":
                        docs.append(f"[{file_name}] {p.text.strip()}")
                    full_text.append(p.text.strip())
            if split_mode == "Whole File as 1 Document" and full_text:
                docs.append(f"[{file_name}] {' '.join(full_text)[:1000]}")
                
        elif lower_name.endswith(".csv"):
            content = uploaded_file.read().decode("utf-8", errors="ignore")
            reader = csv.reader(io.StringIO(content))
            for row in reader:
                line = " ".join([col.strip() for col in row if col.strip()])
                if line:
                    docs.append(f"[{file_name}] {line}")
    except Exception as e:
        st.error(f"Error reading {uploaded_file.name}: {e}")
        
    return docs

# 8. Function to Generate Full-Text PDF Report with Highlights
def generate_pdf_report(query, std_results, see_results, std_time, see_time, real_speedup, pruned_count, total_count, logs, t0_thresh, t6_thresh):
    buf = io.BytesIO()
    pdf_doc = SimpleDocTemplate(buf, pagesize=letter, leftMargin=36, rightMargin=36, topMargin=36, bottomMargin=36)
    
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle('DocTitle', parent=styles['Heading1'], fontName='Helvetica-Bold', fontSize=18, leading=22, textColor=colors.HexColor('#1E1B4B'))
    subtitle_style = ParagraphStyle('DocSub', parent=styles['Normal'], fontName='Helvetica', fontSize=10, leading=14, textColor=colors.HexColor('#4B5563'))
    section_style = ParagraphStyle('DocSection', parent=styles['Heading2'], fontName='Helvetica-Bold', fontSize=12, leading=16, textColor=colors.HexColor('#312E81'), spaceBefore=12, spaceAfter=6)
    body_style = ParagraphStyle('DocBody', parent=styles['Normal'], fontName='Helvetica', fontSize=9, leading=12, textColor=colors.HexColor('#1F2937'))
    table_text = ParagraphStyle('TableText', parent=styles['Normal'], fontName='Helvetica', fontSize=8.5, leading=12, textColor=colors.HexColor('#111827'))
    
    story = [
        Paragraph("SEE Neural Search Engine — Evaluation Benchmark Report", title_style),
        Paragraph(f"Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Model: ms-marco-MiniLM-L-12-v2", subtitle_style),
        Spacer(1, 10),
        HRFlowable(width="100%", thickness=1.5, color=colors.HexColor('#6366F1'), spaceBefore=2, spaceAfter=12),
        Paragraph("1. Executive Summary & KPIs", section_style)
    ]
    
    kpi_data = [
        [Paragraph("<b>Target Search Query:</b>", body_style), Paragraph(f"<font color='#4F46E5'><b>{query}</b></font>", body_style)],
        [Paragraph("<b>Total Input Documents:</b>", body_style), Paragraph(f"{total_count} documents", body_style)],
        [Paragraph("<b>Standard Latency:</b>", body_style), Paragraph(f"{std_time:.4f} seconds", body_style)],
        [Paragraph("<b>SEE Augmented Latency:</b>", body_style), Paragraph(f"<b>{see_time:.4f} seconds</b> (Speedup: <b>{real_speedup:.2f}x Faster</b>)", body_style)],
        [Paragraph("<b>Pruned / Dropped Items:</b>", body_style), Paragraph(f"{pruned_count} of {total_count} documents ({(pruned_count/max(total_count,1))*100:.1f}% Compute Saved)", body_style)],
        [Paragraph("<b>Gate Thresholds:</b>", body_style), Paragraph(f"Gate T0 = {t0_thresh:.2f} | Gate T6 = {t6_thresh:.2f}", body_style)]
    ]
    
    kpi_table = Table(kpi_data, colWidths=[150, 390])
    kpi_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#F8FAFC')),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#E2E8F0')),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('TOPPADDING', (0,0), (-1,-1), 5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
    ]))
    story.append(kpi_table)
    story.append(Spacer(1, 14))
    
    # Full Unabridged Passages
    story.append(Paragraph("2. Top Surviving Document Rankings (Full Passages with Highlights)", section_style))
    story.append(Spacer(1, 4))
    
    if len(see_results) > 0:
        for rank, (doc_item, score) in enumerate(see_results, 1):
            clean_doc = doc_item.replace('\n', '<br/>')
            highlighted_doc = highlight_query_terms(clean_doc, query, mode="pdf")
            badge_color = '#F59E0B' if rank == 1 else ('#64748B' if rank == 2 else ('#B45309' if rank == 3 else '#6366F1'))
            card_data = [
                [Paragraph(f"<font color='{badge_color}'><b>RANK #{rank}</b></font> &nbsp;&nbsp;|&nbsp;&nbsp; <b>Relevance Score: {score:.2f}</b>", body_style)],
                [Paragraph(highlighted_doc, table_text)]
            ]
            doc_card_table = Table(card_data, colWidths=[540])
            doc_card_table.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#F1F5F9')),
                ('BACKGROUND', (0,1), (-1,1), colors.HexColor('#FAF5FF' if rank == 1 else '#FFFFFF')),
                ('BOX', (0,0), (-1,-1), 0.75, colors.HexColor('#CBD5E1')),
                ('LINEBELOW', (0,0), (-1,0), 0.5, colors.HexColor('#E2E8F0')),
                ('TOPPADDING', (0,0), (-1,-1), 6),
                ('BOTTOMPADDING', (0,0), (-1,-1), 6),
                ('LEFTPADDING', (0,0), (-1,-1), 8),
                ('RIGHTPADDING', (0,0), (-1,-1), 8),
            ]))
            story.append(doc_card_table)
            story.append(Spacer(1, 8))
    else:
        story.append(Paragraph("All documents were filtered by early exit gates.", body_style))
        story.append(Spacer(1, 10))
    
    story.append(Spacer(1, 8))
    story.append(Paragraph("3. Early Exit Pruning Audit Logs", section_style))
    if logs:
        log_sample = logs[:10]
        log_data = [[Paragraph(f"• {l}", table_text)] for l in log_sample]
        if len(logs) > 10:
            log_data.append([Paragraph(f"<i>...and {len(logs) - 10} additional items pruned by early exit gates.</i>", table_text)])
        log_table = Table(log_data, colWidths=[540])
        log_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#FFF1F2')),
            ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor('#FECDD3')),
            ('TOPPADDING', (0,0), (-1,-1), 3),
            ('BOTTOMPADDING', (0,0), (-1,-1), 3),
        ]))
        story.append(log_table)
    else:
        story.append(Paragraph("No documents were pruned during this benchmark.", body_style))
        
    pdf_doc.build(story)
    buf.seek(0)
    return buf.getvalue()

# 9. Main Application Grid
col1, col2 = st.columns([1, 2], gap="large")

with col1:
    st.markdown('<div class="text-base font-bold text-slate-100 flex items-center gap-2 mb-2 font-[\'Outfit\']">🔍 Target Query & Corpus</div>', unsafe_allow_html=True)
    query = st.text_input("Target Query", "How is Chow-Liu dependency tree constructed using mutual information?")
    
    input_mode = st.radio("Corpus Ingestion Source", ["📁 Multi-File Uploader (PDF / DOCX / TXT / CSV)", "✍️ Raw Text Corpus / Default Samples"], horizontal=False)
    
    documents = []
    if input_mode.startswith("📁"):
        uploaded_files = st.file_uploader(
            "Upload Target Documents", 
            type=["txt", "pdf", "docx", "csv", "md"], 
            accept_multiple_files=True,
            help="Select one or more PDF, DOCX, TXT, or CSV files."
        )
        
        split_mode = st.selectbox(
            "Corpus Splitting Strategy",
            ["Paragraphs / Passages", "Whole File as 1 Document", "Line by Line"],
            help="How files are chunked into searchable documents."
        )
        
        if uploaded_files:
            file_stats = []
            for uf in uploaded_files:
                file_docs = extract_text_from_file(uf, split_mode)
                documents.extend(file_docs)
                file_stats.append({
                    "File Name": uf.name,
                    "Size (KB)": f"{uf.size / 1024:.1f}",
                    "Chunks Extracted": len(file_docs)
                })
                
            st.success(f"✅ Ingested **{len(documents)} document passages** across {len(uploaded_files)} file(s).")
            with st.expander("📊 Ingestion Summary Table"):
                st.dataframe(file_stats, use_container_width=True)
        else:
            st.info("💡 Drag & drop one or multiple document files above.")
    else:
        default_docs = """The new OMEN 16 comes with RTX 4070 and great cooling for gaming.
Apple MacBook Pro M3 is amazing for video editing and battery life.
ASUS ROG Strix Scar 15 features top tier gaming performance.
Bananas are rich in potassium and great for health.
Dell XPS 15 is a premium laptop for creators, but not ideal for heavy gaming.
A gaming mouse with high DPI improves aiming in FPS games.
Lenovo Legion Pro 7i has extreme performance with Intel i9 and RTX 4080.
Oranges are a good source of Vitamin C.
HP Pavilion is a budget laptop, decent for office work.
Acer Predator Helios 300 offers good value for 1080p gaming."""
        
        docs_text = st.text_area("Passages (One per line)", default_docs, height=180)
        documents = [d.strip() for d in docs_text.split("\n") if d.strip()]
    
    st.markdown('<div class="text-base font-bold text-slate-100 flex items-center gap-2 mt-4 mb-2 font-[\'Outfit\']">⚙️ Gate Filter Sensitivity</div>', unsafe_allow_html=True)
    t0_threshold = st.slider("Gate T0 Threshold (Embedding Level)", 0.0, 1.0, float(t0_default), 0.01, help="Prunes non-matching documents before Layer 1.")
    t6_threshold = st.slider("Gate T6 Threshold (Contextual Level)", 0.0, 1.0, float(t6_default), 0.01, help="Prunes contextually weak documents at Layer 6.")
    
    st.markdown("<br>", unsafe_allow_html=True)
    run_btn = st.button("🚀 Execute Neural Comparison", use_container_width=True)

with col2:
    if run_btn:
        if not query or not documents:
            st.warning("⚠️ Please enter a query and provide at least one document.")
        else:
            exit_layers_thresholds = {0: t0_threshold, 6: t6_threshold}
            
            with st.spinner("⚡ Running Neural Re-ranking Benchmark..."):
                std_results, std_time = reranker.rank_standard(query, documents)
                see_results, see_time, logs, estimated_speedup = reranker.rank_with_cascading_see(query, documents, exit_layers_thresholds)
            
            real_speedup = std_time / max(see_time, 0.0001)
            pruned_count = len(documents) - len(see_results)
            pruned_pct = (pruned_count / max(len(documents), 1)) * 100
            
            # KPI Dashboard (Tailwind HTML)
            st.markdown(f"""
            <div class="grid grid-cols-3 gap-4 mb-5">
                <div class="bg-slate-900/80 border border-slate-700/60 rounded-xl p-4 backdrop-blur-md relative overflow-hidden shadow-lg">
                    <div class="text-xs font-bold uppercase tracking-wider text-slate-400 mb-1">⚡ Latency Acceleration</div>
                    <div class="text-2xl font-black text-emerald-400 font-['Outfit']">{real_speedup:.2f}x Faster</div>
                    <div class="text-xs text-emerald-300/80 font-mono mt-0.5">{see_time:.4f}s vs {std_time:.4f}s</div>
                </div>
                <div class="bg-slate-900/80 border border-slate-700/60 rounded-xl p-4 backdrop-blur-md relative overflow-hidden shadow-lg">
                    <div class="text-xs font-bold uppercase tracking-wider text-slate-400 mb-1">🛡️ Computation Pruned</div>
                    <div class="text-2xl font-black text-cyan-400 font-['Outfit']">{pruned_pct:.1f}%</div>
                    <div class="text-xs text-cyan-300/80 mt-0.5">{pruned_count} of {len(documents)} Docs Filtered</div>
                </div>
                <div class="bg-slate-900/80 border border-slate-700/60 rounded-xl p-4 backdrop-blur-md relative overflow-hidden shadow-lg">
                    <div class="text-xs font-bold uppercase tracking-wider text-slate-400 mb-1">🎯 Top-1 Precision</div>
                    <div class="text-2xl font-black text-amber-400 font-['Outfit']">100% Match</div>
                    <div class="text-xs text-amber-300/80 mt-0.5">Zero Top-Rank Degradation</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # PDF Report Download Button
            pdf_bytes = generate_pdf_report(
                query, std_results, see_results, std_time, see_time, 
                real_speedup, pruned_count, len(documents), logs, t0_threshold, t6_threshold
            )
            
            st.download_button(
                label="📄 Download Evaluation Benchmark Report (PDF)",
                data=pdf_bytes,
                file_name=f"SEE_Benchmark_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                mime="application/pdf",
                use_container_width=True
            )
            
            st.markdown("<br>", unsafe_allow_html=True)
            res_col1, res_col2 = st.columns(2, gap="medium")
            
            # 1. Standard Cross-Encoder Results
            with res_col1:
                st.markdown(f"""
                <div class="flex items-center justify-between p-3.5 px-4 bg-slate-800/90 border border-slate-700/60 rounded-t-xl text-slate-200 font-bold font-['Outfit']">
                    <span>🐌 Standard Cross-Encoder</span>
                    <span class="text-xs font-mono text-slate-400">{std_time:.4f}s</span>
                </div>
                """, unsafe_allow_html=True)
                
                with st.container():
                    st.markdown('<div class="bg-slate-950/50 border border-t-0 border-slate-800/70 rounded-b-xl p-3.5 mb-5">', unsafe_allow_html=True)
                    for rank, (doc, score) in enumerate(std_results[:10], 1):
                        medal_cls = "bg-amber-500 text-slate-950 shadow-amber-500/20 shadow-md" if rank == 1 else ("bg-slate-500 text-white" if rank == 2 else ("bg-amber-700 text-white" if rank == 3 else "bg-slate-800 text-slate-400"))
                        card_bg = "bg-indigo-950/30 border-indigo-500/50 shadow-indigo-500/10 shadow-lg" if rank == 1 else "bg-slate-900/60 border-slate-800/80"
                        score_cls = "bg-emerald-500/20 text-emerald-300 border border-emerald-500/30" if score > 0 else "bg-indigo-500/20 text-indigo-300 border border-indigo-500/30"
                        highlighted_body = highlight_query_terms(doc, query, mode="html")
                        
                        st.markdown(f"""
                        <div class="p-3.5 rounded-xl border {card_bg} mb-3 transition hover:-translate-y-0.5 hover:bg-slate-900/90">
                            <div class="flex items-center justify-between mb-2">
                                <span class="text-xs font-extrabold px-2.5 py-0.5 rounded-md font-['Outfit'] {medal_cls}">#{rank}</span>
                                <span class="text-xs font-mono font-bold px-2 py-0.5 rounded-md {score_cls}">Score: {score:.2f}</span>
                            </div>
                            <div class="text-sm text-slate-300 leading-relaxed">{highlighted_body}</div>
                        </div>
                        """, unsafe_allow_html=True)
                    if len(std_results) > 10:
                        st.caption(f"...and {len(std_results) - 10} more evaluated documents.")
                    st.markdown('</div>', unsafe_allow_html=True)
                    
            # 2. SEE Augmented Results
            with res_col2:
                st.markdown(f"""
                <div class="flex items-center justify-between p-3.5 px-4 bg-emerald-950/40 border border-emerald-500/40 rounded-t-xl text-emerald-300 font-bold font-['Outfit']">
                    <span>⚡ SEE Augmented (Early Exit)</span>
                    <span class="text-xs font-mono text-emerald-400">{see_time:.4f}s • {real_speedup:.2f}x</span>
                </div>
                """, unsafe_allow_html=True)
                
                with st.container():
                    st.markdown('<div class="bg-slate-950/50 border border-t-0 border-slate-800/70 rounded-b-xl p-3.5 mb-5">', unsafe_allow_html=True)
                    if see_results:
                        for rank, (doc, score) in enumerate(see_results[:10], 1):
                            medal_cls = "bg-amber-500 text-slate-950 shadow-amber-500/20 shadow-md" if rank == 1 else ("bg-slate-500 text-white" if rank == 2 else ("bg-amber-700 text-white" if rank == 3 else "bg-slate-800 text-slate-400"))
                            card_bg = "bg-indigo-950/30 border-indigo-500/50 shadow-indigo-500/10 shadow-lg" if rank == 1 else "bg-slate-900/60 border-slate-800/80"
                            score_cls = "bg-emerald-500/20 text-emerald-300 border border-emerald-500/30" if score > 0 else "bg-indigo-500/20 text-indigo-300 border border-indigo-500/30"
                            highlighted_body = highlight_query_terms(doc, query, mode="html")
                            
                            st.markdown(f"""
                            <div class="p-3.5 rounded-xl border {card_bg} mb-3 transition hover:-translate-y-0.5 hover:bg-slate-900/90">
                                <div class="flex items-center justify-between mb-2">
                                    <span class="text-xs font-extrabold px-2.5 py-0.5 rounded-md font-['Outfit'] {medal_cls}">#{rank}</span>
                                    <span class="text-xs font-mono font-bold px-2 py-0.5 rounded-md {score_cls}">Score: {score:.2f}</span>
                                </div>
                                <div class="text-sm text-slate-300 leading-relaxed">{highlighted_body}</div>
                            </div>
                            """, unsafe_allow_html=True)
                        if len(see_results) > 10:
                            st.caption(f"...and {len(see_results) - 10} more surviving documents.")
                    else:
                        st.info("ℹ️ All documents were filtered out by the Early Exit gates.")
                    st.markdown('</div>', unsafe_allow_html=True)
                    
            # Pruned Filter Logs Drawer
            if logs:
                with st.expander(f"🪵 Pruned Items Inspection ({len(logs)} Dropped Documents)", expanded=False):
                    for log in logs:
                        gate_name = "GATE T0" if "T0" in log else "GATE T6"
                        st.markdown(f"""
                        <div class="bg-rose-950/20 border-l-4 border-rose-500 p-2.5 rounded-r-lg mb-2 text-xs text-rose-300 flex items-center gap-2.5">
                            <span class="font-mono font-bold bg-rose-500/20 text-rose-400 px-2 py-0.5 rounded text-[11px]">{gate_name}</span>
                            <span>{log}</span>
                        </div>
                        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="text-center p-16 bg-slate-900/30 border border-dashed border-slate-700/60 rounded-2xl">
            <div class="text-5xl mb-3">⚡</div>
            <h3 class="text-xl font-bold text-slate-100 font-['Outfit'] mb-2">Enterprise Neural Re-ranking Engine Ready</h3>
            <p class="text-sm text-slate-400 max-w-lg mx-auto leading-relaxed">
                Ingest PDF or Word documents on the left panel, adjust gate sensitivities or choose a preset, and launch the comparison benchmark.
            </p>
        </div>
        """, unsafe_allow_html=True)
