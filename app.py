import streamlit as st
import time
from see_reranker import SEEReranker

st.set_page_config(page_title="AI Reranker: SEE vs Standard", layout="wide")

@st.cache_resource
def load_model():
    return SEEReranker()

st.title("Similarity-based Early Exit (SEE) Demo")
st.markdown("Comparing a standard Cross-Encoder vs one augmented with **T0 & T6 Early Exit Filters** based on the SIGIR '25 Paper.")

# Load model (cached)
try:
    reranker = load_model()
    st.sidebar.success("Model Loaded Successfully!")
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Input Data")
    query = st.text_input("Search Query", "Best gaming laptop for high performance")
    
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
    
    docs_text = st.text_area("Documents (One per line)", default_docs, height=250)
    
    st.subheader("Filter Settings (SEE)")
    t0_threshold = st.slider("T0 Filter Threshold", 0.0, 1.0, 0.15, help="Filters out completely irrelevant documents before Layer 1. (Shallow Matching)")
    t6_threshold = st.slider("T6 Filter Threshold", 0.0, 1.0, 0.35, help="Filters out contextually irrelevant documents at Layer 6. (Deep Context)")
    
    run_btn = st.button("Run Comparison 🚀", use_container_width=True)

if run_btn:
    documents = [d.strip() for d in docs_text.split("\n") if d.strip()]
    if not query or not documents:
        st.warning("Please enter a query and at least one document.")
    else:
        st.markdown("---")
        res_col1, res_col2 = st.columns(2)
        
        with res_col1:
            st.header("🐌 Standard Cross-Encoder")
            with st.spinner("Running standard 12-layer model..."):
                std_results, std_time = reranker.rank_standard(query, documents)
            
            st.success(f"Completed in {std_time:.4f} seconds")
            for rank, (doc, score) in enumerate(std_results, 1):
                st.markdown(f"**{rank}.** {doc} *(Score: {score:.2f})*")
                
        with res_col2:
            st.header("⚡ SEE Augmented (T0 + T6)")
            with st.spinner("Running with Early Exits..."):
                see_results, see_time, logs = reranker.rank_with_see(query, documents, t0_threshold, t6_threshold)
            
            speedup = std_time / see_time if see_time > 0 else 0
            
            if speedup > 1:
                st.success(f"Completed in {see_time:.4f} seconds (Speedup: **{speedup:.2f}x**)")
            else:
                st.warning(f"Completed in {see_time:.4f} seconds (No speedup due to overhead with small data)")
                
            st.subheader("Results")
            if see_results:
                for rank, (doc, score) in enumerate(see_results, 1):
                    st.markdown(f"**{rank}.** {doc} *(Score: {score:.2f})*")
            else:
                st.info("All documents were filtered out by the Early Exit gates!")
                
            st.subheader("Filter Logs (Dropped Documents)")
            if logs:
                for log in logs:
                    st.error(log)
            else:
                st.write("No documents were dropped.")
