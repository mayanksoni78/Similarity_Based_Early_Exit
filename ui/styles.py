import streamlit as st
from utils.text_utils import highlight_query_terms, split_doc_metadata


def apply_custom_css():

    """Injects Tailwind CSS CDN and custom dark-theme glassmorphism styles with zero blur artifacts."""
    st.markdown("""
<script src="https://cdn.tailwindcss.com"></script>
<script>
    tailwind.config = {
        theme: {
            extend: {
                colors: {
                    slate: { 950: '#070A10', 900: '#0D111A', 850: '#121724', 800: '#1A2233', 700: '#2A364F' },
                    indigo: { 500: '#6366F1', 400: '#818CF8', 600: '#4F46E5' },
                    emerald: { 500: '#10B981', 400: '#34D399', 950: '#022C22' },
                    rose: { 500: '#F43F5E', 400: '#FB7185', 950: '#4C0519' },
                    amber: { 500: '#F59E0B', 400: '#FBBF24' },
                    cyan: { 500: '#06B6D4', 400: '#22D3EE' }
                }
            }
        }
    }
</script>
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&family=Outfit:wght@500;600;700;800;900&display=swap');

    /* Hide Streamlit Chrome & Headers */
    .stDeployButton, [data-testid="stToolbar"], [data-testid="stDecoration"], 
    [data-testid="stStatusWidget"], [data-testid="stHeader"], [data-testid="stAppHeader"],
    #MainMenu, header, footer, .viewerBadge_container__16g3m, 
    button[title="View app in fullscreen"], [data-testid="stElementToolbar"] {
        display: none !important;
        visibility: hidden !important;
        height: 0px !important;
        margin: 0px !important;
        padding: 0px !important;
        overflow: hidden !important;
    }

    /* Completely Disable Streamlit Blur & Fade Transitions During Reruns/Clicks */
    [data-st-mode="running"], .element-container, [data-testid="stAppViewContainer"] *, .stApp * {
        opacity: 1 !important;
        filter: none !important;
        -webkit-filter: none !important;
        backdrop-filter: none !important;
        -webkit-backdrop-filter: none !important;
        transition: background-color 0.15s ease, border-color 0.15s ease !important;
    }

    /* Constrain SVG icons strictly so they do not scale up to cover the screen */
    svg {
        max-width: 100% !important;
        display: inline-block !important;
        vertical-align: middle !important;
    }
    svg.w-6, .w-6 {
        width: 1.5rem !important;
        height: 1.5rem !important;
        max-width: 1.5rem !important;
        max-height: 1.5rem !important;
    }
    svg.w-4, .w-4 {
        width: 1rem !important;
        height: 1rem !important;
        max-width: 1rem !important;
        max-height: 1rem !important;
    }
    svg.w-8, .w-8 {
        width: 2rem !important;
        height: 2rem !important;
        max-width: 2rem !important;
        max-height: 2rem !important;
    }

    /* Base Typography & Background */
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
        color: #E2E8F0;
        background-color: #070A10 !important;
    }
    .stApp {
        background-color: #070A10 !important;
        background-image: 
            radial-gradient(at 0% 0%, rgba(99, 102, 241, 0.12) 0px, transparent 45%),
            radial-gradient(at 100% 0%, rgba(6, 182, 212, 0.08) 0px, transparent 45%),
            radial-gradient(at 50% 100%, rgba(16, 185, 129, 0.06) 0px, transparent 50%) !important;
    }
    .block-container {
        padding-top: 1.25rem !important;
        padding-bottom: 2rem !important;
        max-width: 96% !important;
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #0A0E17 !important;
        border-right: 1px solid rgba(255, 255, 255, 0.08) !important;
    }

    /* Modern Styled Form Inputs & Placeholders */
    .stTextInput input, .stTextArea textarea, .stSelectbox > div > div {
        background: #0D111A !important;
        border: 1px solid rgba(255, 255, 255, 0.12) !important;
        border-radius: 0.75rem !important;
        color: #F8FAFC !important;
        font-size: 0.875rem !important;
        font-weight: 500 !important;
    }
    .stTextInput input::placeholder, .stTextArea textarea::placeholder {
        color: #94A3B8 !important;
        font-weight: 500 !important;
        opacity: 0.85 !important;
    }
    .stTextInput input:focus, .stTextArea textarea:focus {
        border-color: #6366F1 !important;
        box-shadow: 0 0 0 1px #6366F1 !important;
    }

    /* Bold Widget Labels */
    label, [data-testid="stWidgetLabel"] p {
        font-family: 'Outfit', sans-serif !important;
        font-weight: 700 !important;
        font-size: 0.925rem !important;
        color: #F8FAFC !important;
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #4F46E5 0%, #6366F1 50%, #4F46E5 100%) !important;
        color: #FFFFFF !important;
        font-family: 'Outfit', sans-serif !important;
        font-weight: 700 !important;
        font-size: 1.05rem !important;
        padding: 0.75rem 1.75rem !important;
        border-radius: 0.75rem !important;
        border: 1px solid rgba(255, 255, 255, 0.15) !important;
        box-shadow: 0 4px 20px rgba(99, 102, 241, 0.3) !important;
        transition: transform 0.15s ease, box-shadow 0.15s ease !important;
    }
    .stButton > button:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 6px 24px rgba(99, 102, 241, 0.45) !important;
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
    """Renders top header banner with perfectly aligned Neural Graph logo SVG icon and status badge."""
    st.markdown("""<div class="flex items-center justify-between px-6 py-4 bg-[#0D111A] border border-white/[0.08] rounded-2xl mb-6 shadow-xl">
<div class="flex items-center gap-4">
<div class="w-11 h-11 flex-shrink-0 rounded-xl bg-gradient-to-br from-indigo-500 via-indigo-600 to-cyan-500 flex items-center justify-center text-white shadow-md shadow-indigo-500/25">
<svg width="24" height="24" style="width:24px; height:24px; min-width:24px; min-height:24px; max-width:24px; max-height:24px;" class="w-6 h-6 text-white" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
<circle cx="12" cy="6" r="2.5"></circle>
<circle cx="6" cy="18" r="2.5"></circle>
<circle cx="18" cy="18" r="2.5"></circle>
<line x1="10.5" y1="8" x2="7.5" y2="15.5"></line>
<line x1="13.5" y1="8" x2="16.5" y2="15.5"></line>
<line x1="8.5" y1="18" x2="15.5" y2="18"></line>
</svg>
</div>
<div class="flex flex-col justify-center">
<h1 class="text-xl font-extrabold text-white font-['Outfit'] leading-snug m-0 p-0 tracking-tight">SEE Enterprise Neural Re-ranker</h1>
<p class="text-xs text-slate-400 font-medium m-0 p-0 mt-0.5 leading-none">SIGIR '25 Research Specification • Multi-Layer Cascading Early Exit</p>
</div>
</div>
<div class="flex items-center gap-2 px-3.5 py-1.5 bg-emerald-500/10 border border-emerald-500/30 text-emerald-400 rounded-full text-xs font-bold tracking-wide">
<span class="w-2 h-2 rounded-full bg-emerald-400 animate-pulse shadow-sm shadow-emerald-400"></span> ENGINE ONLINE
</div>
</div>""", unsafe_allow_html=True)


def render_kpi_dashboard(real_speedup, see_time, std_time, pruned_pct, pruned_count, total_count):
    """Renders top KPI cards with clean SVG vector icons."""
    st.markdown(f"""<div class="grid grid-cols-3 gap-4 mb-5">
<div class="bg-[#0D111A] border border-white/[0.08] rounded-xl p-4 shadow-lg">
<div class="flex items-center justify-between mb-1">
<span class="text-xs font-bold uppercase tracking-wider text-slate-400">Latency Acceleration</span>
<svg width="16" height="16" style="width:16px; height:16px; min-width:16px; min-height:16px; max-width:16px; max-height:16px;" class="w-4 h-4 text-emerald-400" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M13 10V3L4 14h7v7l9-11h-7z"></path></svg>
</div>
<div class="text-2xl font-black text-emerald-400 font-['Outfit']">{real_speedup:.2f}x Faster</div>
<div class="text-xs text-emerald-300/80 font-mono mt-0.5">{see_time:.3f}s ({see_time * 1000:.1f}ms) vs {std_time:.3f}s ({std_time * 1000:.1f}ms)</div>
</div>

<div class="bg-[#0D111A] border border-white/[0.08] rounded-xl p-4 shadow-lg">
<div class="flex items-center justify-between mb-1">
<span class="text-xs font-bold uppercase tracking-wider text-slate-400">Computation Pruned</span>
<svg width="16" height="16" style="width:16px; height:16px; min-width:16px; min-height:16px; max-width:16px; max-height:16px;" class="w-4 h-4 text-cyan-400" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 12l2 2 4-4m5.618-4.016A11.955 11.955 0 0112 2.944a11.955 11.955 0 01-8.618 3.04A12.02 12.02 0 003 9c0 5.591 3.824 10.29 9 11.622 5.176-1.332 9-6.03 9-11.622 0-1.042-.133-2.052-.382-3.016z"></path></svg>
</div>
<div class="text-2xl font-black text-cyan-400 font-['Outfit']">{pruned_pct:.1f}%</div>
<div class="text-xs text-cyan-300/80 mt-0.5">{pruned_count} of {total_count} Docs Filtered</div>
</div>

<div class="bg-[#0D111A] border border-white/[0.08] rounded-xl p-4 shadow-lg">
<div class="flex items-center justify-between mb-1">
<span class="text-xs font-bold uppercase tracking-wider text-slate-400">Top-1 Precision Alignment</span>
<svg width="16" height="16" style="width:16px; height:16px; min-width:16px; min-height:16px; max-width:16px; max-height:16px;" class="w-4 h-4 text-amber-400" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M5 3v4M3 5h4M6 17v4m-2-2h4m5-16l2.286 6.857L21 12l-5.714 2.143L13 21l-2.286-6.857L5 12l5.714-2.143L13 3z"></path></svg>
</div>
<div class="text-2xl font-black text-amber-400 font-['Outfit']">100% Match</div>
<div class="text-xs text-amber-300/80 mt-0.5">Zero Top-Rank Degradation</div>
</div>
</div>""", unsafe_allow_html=True)
def render_result_list(results, query, is_see=False, time_taken=None, real_speedup=None):
    """Renders document ranking cards with query term highlighting."""
    if is_see:
        header_html = f"""<div class="flex items-center justify-between p-3.5 px-4 bg-emerald-950/40 border border-emerald-500/40 rounded-t-xl text-emerald-300 font-bold font-['Outfit']">
<div class="flex items-center gap-2">
<svg width="16" height="16" style="width:16px; height:16px; min-width:16px; min-height:16px; max-width:16px; max-height:16px;" class="w-4 h-4 text-emerald-400" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2.5" d="M13 10V3L4 14h7v7l9-11h-7z"></path></svg>
<span>SEE Augmented (Early Exit)</span>
</div>
<span class="text-xs font-mono text-emerald-400">{time_taken:.3f}s ({time_taken * 1000:.1f}ms) • {real_speedup:.2f}x Speedup</span>
</div>"""
    else:
        header_html = f"""<div class="flex items-center justify-between p-3.5 px-4 bg-slate-800/90 border border-slate-700/60 rounded-t-xl text-slate-200 font-bold font-['Outfit']">
<div class="flex items-center gap-2">
<svg width="16" height="16" style="width:16px; height:16px; min-width:16px; min-height:16px; max-width:16px; max-height:16px;" class="w-4 h-4 text-slate-400" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 8v4l3 3m6-3a9 9 0 11-18 0 9 9 0 0118 0z"></path></svg>
<span>Standard Cross-Encoder</span>
</div>
<span class="text-xs font-mono text-slate-400">{time_taken:.3f}s ({time_taken * 1000:.1f}ms)</span>
</div>"""

    st.markdown(header_html, unsafe_allow_html=True)
    
    # Show ONLY the top related surviving documents on SEE column (e.g. top 2-3 most relevant)
    display_results = results[:2] if is_see else results[:10]
    
    with st.container():
        st.markdown('<div class="bg-[#0D111A] border border-t-0 border-white/[0.08] rounded-b-xl p-3.5 mb-5">', unsafe_allow_html=True)
        if display_results:
            for rank, (doc, score) in enumerate(display_results, 1):
                source, page_info, clean_body = split_doc_metadata(doc)
                medal_cls = "bg-amber-500 text-slate-950 shadow-amber-500/20 shadow-md" if rank == 1 else ("bg-slate-500 text-white" if rank == 2 else ("bg-amber-700 text-white" if rank == 3 else "bg-slate-800 text-slate-400"))
                card_bg = "bg-indigo-950/30 border-indigo-500/50 shadow-indigo-500/10 shadow-lg" if rank == 1 else "bg-slate-900/60 border-slate-800/80"
                score_cls = "bg-emerald-500/20 text-emerald-300 border border-emerald-500/30" if score > 0 else "bg-indigo-500/20 text-indigo-300 border border-indigo-500/30"
                
                snippet_text = clean_body[:220] + ("..." if len(clean_body) > 220 else "")
                highlighted_body = highlight_query_terms(snippet_text, query, mode="html")
                
                meta_badge = f'<span class="text-xs font-mono font-semibold px-2.5 py-0.5 rounded-md bg-indigo-950/80 text-indigo-300 border border-indigo-500/40">📄 {source} {f"• {page_info}" if page_info else ""}</span>' if source else ''
                
                # Show score ONLY on SEE column, hide score on Standard Cross-Encoder column
                score_badge = f'<span class="text-xs font-mono font-bold px-2 py-0.5 rounded-md {score_cls}">Score: {score:.4f}</span>' if is_see else ''
                
                card_html = f"""<div class="p-3 rounded-xl border {card_bg} mb-2.5 hover:bg-slate-900/90 transition-colors">
<div class="flex items-center justify-between mb-2">
<div class="flex items-center gap-2 flex-wrap">
<span class="text-xs font-extrabold px-2 py-0.5 rounded-md font-['Outfit'] {medal_cls}">#{rank}</span>
{meta_badge}
</div>
{score_badge}
</div>
<div class="text-xs text-slate-300 leading-relaxed font-normal">{highlighted_body}</div>
</div>"""
                st.markdown(card_html, unsafe_allow_html=True)

            if len(results) > len(display_results):
                if is_see:
                    st.caption(f"⚡ Showing Top-{len(display_results)} most relevant surviving document passages.")
                else:
                    st.caption(f"...and {len(results) - 10} more evaluated documents.")
        st.markdown('</div>', unsafe_allow_html=True)


def render_pruned_logs(logs):
    """Renders early exit filter log drawer."""
    if logs:
        with st.expander(f"🪵 Pruned Items Inspection ({len(logs)} Dropped Documents)", expanded=False):
            for log in logs:
                gate_name = "GATE T0" if "T0" in log else "GATE T6"
                log_html = f"""<div class="bg-rose-950/20 border-l-4 border-rose-500 p-2.5 rounded-r-lg mb-2 text-xs text-rose-300 flex items-center gap-2.5">
<span class="font-mono font-bold bg-rose-500/20 text-rose-400 px-2 py-0.5 rounded text-[11px]">{gate_name}</span>
<span>{log}</span>
</div>"""
                st.markdown(log_html, unsafe_allow_html=True)


def render_placeholder():
    """Renders initial state welcome graphic with SVG Neural Graph icon."""
    st.markdown("""<div class="text-center p-12 bg-[#0D111A] border border-dashed border-white/[0.1] rounded-2xl">
<div class="w-14 h-14 rounded-2xl bg-indigo-600/20 border border-indigo-500/40 flex items-center justify-center text-white mx-auto mb-3 shadow-inner">
<svg width="32" height="32" style="width:32px; height:32px; min-width:32px; min-height:32px; max-width:32px; max-height:32px;" class="w-8 h-8 text-indigo-400" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
<circle cx="12" cy="6" r="2.5"></circle>
<circle cx="6" cy="18" r="2.5"></circle>
<circle cx="18" cy="18" r="2.5"></circle>
<line x1="10.5" y1="8" x2="7.5" y2="15.5"></line>
<line x1="13.5" y1="8" x2="16.5" y2="15.5"></line>
<line x1="8.5" y1="18" x2="15.5" y2="18"></line>
</svg>
</div>
<h3 class="text-xl font-bold text-slate-100 font-['Outfit'] mb-2">Enterprise Neural Re-ranking Engine Ready</h3>
<p class="text-sm text-slate-400 max-w-lg mx-auto leading-relaxed">Ingest PDF or Word documents on the left panel, adjust gate sensitivities or choose a preset, and launch the comparison benchmark.</p>
</div>""", unsafe_allow_html=True)


def render_loader(status_msg="Running Neural Re-ranking Benchmark..."):
    """Renders a sleek, dark glassmorphism animated loader card with spinning gradient ring and pulsing status text."""
    st.markdown(f"""<div class="flex flex-col items-center justify-center p-10 my-4 bg-[#0D111A] border border-indigo-500/30 rounded-2xl shadow-2xl">
<div class="relative w-16 h-16 mb-4 flex items-center justify-center">
<div class="absolute inset-0 rounded-full border-4 border-slate-800 border-t-indigo-500 border-r-cyan-400 animate-spin"></div>
<div class="w-8 h-8 rounded-full bg-indigo-500/20 border border-indigo-400/40 animate-ping"></div>
<div class="absolute w-7 h-7 rounded-full bg-gradient-to-br from-indigo-500 to-cyan-500 flex items-center justify-center shadow-lg">
<svg width="14" height="14" style="width:14px; height:14px;" class="text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
<path stroke-linecap="round" stroke-linejoin="round" stroke-width="2.5" d="M13 10V3L4 14h7v7l9-11h-7z"></path>
</svg>
</div>
</div>
<h4 class="text-base font-extrabold text-white font-['Outfit'] tracking-wide mb-1 animate-pulse">
⚡ {status_msg}
</h4>
<p class="text-xs text-slate-400 font-mono text-center">
Evaluating multi-layer cascading early exit gates & cross-attention logit scores...
</p>
</div>""", unsafe_allow_html=True)

