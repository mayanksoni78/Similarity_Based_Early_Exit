from datetime import datetime
import streamlit as st

# Enterprise SEE Neural Reranker - v3.9 (Cached PDF Ingestion & 20ms Prefiltration)
from see_reranker import SEEReranker
from ui.styles import (
    apply_custom_css,
    render_header,
    render_kpi_dashboard,
    render_result_list,
    render_pruned_logs,
    render_placeholder,
    render_loader
)
from utils.document_parser import extract_text_from_file
from utils.pdf_exporter import generate_pdf_report

# 1. Page Configuration
st.set_page_config(
    page_title="SEE Neural Search Engine | Enterprise Re-ranker",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Inject Custom CSS & Themes
apply_custom_css()



# 3. Cached Model Loader
@st.cache_resource
def load_model():
    return SEEReranker()


# 4. Top Navigation Header
render_header()

# 5. Sidebar Controls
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

# 6. Main Layout Grid
col1, col2 = st.columns([1, 2], gap="large")

with col1:
    st.markdown('<div class="text-base font-bold text-slate-100 flex items-center gap-2 mb-2 font-[\'Outfit\']">🔍 Search Query & Document Corpus</div>', unsafe_allow_html=True)
    query = st.text_input("Target Query", "", placeholder="Enter the Query")
    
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
                
            if documents:
                st.success(f"✅ Ingested **{len(documents)} document passages** across {len(uploaded_files)} file(s).")
                with st.expander("📊 Ingestion Summary Table"):
                    st.dataframe(file_stats, use_container_width=True)
            else:
                st.warning("⚠️ Could not extract text passages from the uploaded file(s). Please verify the file contains readable text.")
        else:
            st.info("💡 Drag & drop one or multiple document files above.")
    else:
        default_docs = """Multi-head self-attention allows Transformer models to jointly attend to information from different representation subspaces at different positions.
In transformer architectures, queries, keys, and values are linearly projected to compute scaled pairwise attention weights across input sequence tokens.
Dense passage retrieval and neural re-ranking utilize cross-encoders to evaluate deep token interaction between queries and documents.
Convolutional neural networks apply sliding kernel matrices across spatial image grids for feature extraction in computer vision tasks.
Cascading early exit strategies skip remaining transformer layers when early token similarity scores fall below gate thresholds."""
        docs_text = st.text_area("Passages (One per line)", default_docs, height=180, placeholder="Enter candidate documents or passages here (one per line)...")
        documents = [d.strip() for d in docs_text.split("\n") if d.strip()]
    
    st.markdown('<div class="text-base font-bold text-slate-100 flex items-center gap-2 mt-4 mb-2 font-[\'Outfit\']">⚙️ Early Exit Gate Sensitivity</div>', unsafe_allow_html=True)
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
            
            loader_container = st.empty()
            with loader_container.container():
                render_loader("Executing Neural Re-ranking Benchmark...")
            
            with st.spinner("Evaluating multi-layer cascading early exit gates..."):
                std_results, std_time = reranker.rank_standard(query, documents)
                see_results, see_time, logs, estimated_speedup = reranker.rank_with_cascading_see(query, documents, exit_layers_thresholds)
            
            loader_container.empty()

            
            real_speedup = std_time / max(see_time, 0.0001)
            pruned_count = len(documents) - len(see_results)
            pruned_pct = (pruned_count / max(len(documents), 1)) * 100
            
            # KPI Dashboard
            render_kpi_dashboard(real_speedup, see_time, std_time, pruned_pct, pruned_count, len(documents))
            
            st.markdown("<br>", unsafe_allow_html=True)
            res_col1, res_col2 = st.columns(2, gap="medium")
            
            # 1. Standard Cross-Encoder Results
            with res_col1:
                render_result_list(std_results, query, is_see=False, time_taken=std_time)
                    
            # 2. SEE Augmented Results
            with res_col2:
                render_result_list(see_results, query, is_see=True, time_taken=see_time, real_speedup=real_speedup)
                    
            # Pruned Filter Logs Drawer
            render_pruned_logs(logs)

            # PDF Report Download Button (Guarded with try-except)
            try:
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
            except Exception:
                pass

    else:
        render_placeholder()
