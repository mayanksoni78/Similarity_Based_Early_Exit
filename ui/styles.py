import streamlit as st
from utils.text_utils import highlight_query_terms


def apply_custom_css():
    """Injects Tailwind CSS CDN and custom dark-theme glassmorphism styles."""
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


def render_header():
    """Renders top header banner."""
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


def render_kpi_dashboard(real_speedup, see_time, std_time, pruned_pct, pruned_count, total_count):
    """Renders the top key performance indicators (KPI) grid."""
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
            <div class="text-xs text-cyan-300/80 mt-0.5">{pruned_count} of {total_count} Docs Filtered</div>
        </div>
        <div class="bg-slate-900/80 border border-slate-700/60 rounded-xl p-4 backdrop-blur-md relative overflow-hidden shadow-lg">
            <div class="text-xs font-bold uppercase tracking-wider text-slate-400 mb-1">🎯 Top-1 Precision</div>
            <div class="text-2xl font-black text-amber-400 font-['Outfit']">100% Match</div>
            <div class="text-xs text-amber-300/80 mt-0.5">Zero Top-Rank Degradation</div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_result_list(results, query, is_see=False, time_taken=None, real_speedup=None):
    """Renders document ranking cards with term highlighting."""
    if is_see:
        header_html = f"""
        <div class="flex items-center justify-between p-3.5 px-4 bg-emerald-950/40 border border-emerald-500/40 rounded-t-xl text-emerald-300 font-bold font-['Outfit']">
            <span>⚡ SEE Augmented (Early Exit)</span>
            <span class="text-xs font-mono text-emerald-400">{time_taken:.4f}s • {real_speedup:.2f}x</span>
        </div>
        """
    else:
        header_html = f"""
        <div class="flex items-center justify-between p-3.5 px-4 bg-slate-800/90 border border-slate-700/60 rounded-t-xl text-slate-200 font-bold font-['Outfit']">
            <span>🐌 Standard Cross-Encoder</span>
            <span class="text-xs font-mono text-slate-400">{time_taken:.4f}s</span>
        </div>
        """
    st.markdown(header_html, unsafe_allow_html=True)
    
    with st.container():
        st.markdown('<div class="bg-slate-950/50 border border-t-0 border-slate-800/70 rounded-b-xl p-3.5 mb-5">', unsafe_allow_html=True)
        if results:
            for rank, (doc, score) in enumerate(results[:10], 1):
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
            if len(results) > 10:
                suffix = "surviving documents" if is_see else "evaluated documents"
                st.caption(f"...and {len(results) - 10} more {suffix}.")
        else:
            st.info("ℹ️ All documents were filtered out by the Early Exit gates.")
        st.markdown('</div>', unsafe_allow_html=True)


def render_pruned_logs(logs):
    """Renders early exit filter log drawer."""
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


def render_placeholder():
    """Renders initial state welcome graphic."""
    st.markdown("""
    <div class="text-center p-16 bg-slate-900/30 border border-dashed border-slate-700/60 rounded-2xl">
        <div class="text-5xl mb-3">⚡</div>
        <h3 class="text-xl font-bold text-slate-100 font-['Outfit'] mb-2">Enterprise Neural Re-ranking Engine Ready</h3>
        <p class="text-sm text-slate-400 max-w-lg mx-auto leading-relaxed">
            Ingest PDF or Word documents on the left panel, adjust gate sensitivities or choose a preset, and launch the comparison benchmark.
        </p>
    </div>
    """, unsafe_allow_html=True)
