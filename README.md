# ⚡ Similarity-based Early Exit (SEE) for Neural Re-ranking

An interactive Proof-of-Concept (PoC) implementation of the research paper:  
**"Efficient Re-ranking with Cross-encoders via Early Exit"** *(SIGIR '25)*.

---

## 📖 Overview

Standard Transformer Cross-Encoders (like BERT or RoBERTa) achieve state-of-the-art accuracy in Information Retrieval (IR) and Semantic Search by calculating cross-attention across all words in a query and document. However, they are **computationally expensive and slow** because every document must pass through all 12+ transformer layers.

This project implements **Cascading Early Exits (SEE)**:
- **🚪 Layer $T_0$ Gate (Shallow Matching):** Filters out completely irrelevant documents at the raw embedding stage before entering the heavy transformer layers.
- **🚪 Layer $T_6$ Gate (Deep Context Matching):** Catches tricky false-positives halfway through the transformer (Layer 6) once contextual meaning is formed.
- **🎯 Final Scoring (Layer 12):** Only high-potential candidate documents complete all 12 layers, resulting in up to **3.5x faster re-ranking** with almost zero loss in precision.

---

## ✨ Features

- ⚡ **Real-Time Model Comparison:** Side-by-side performance & latency comparison between the **Standard 12-Layer Cross-Encoder** vs. the **SEE-Augmented Pipeline**.
- 📁 **Multi-Format Document Uploads:** Upload multiple files at once (**PDF, DOCX, TXT, CSV, Markdown**).
- 📄 **Automated PDF Benchmark Export:** One-click download of professional, publication-ready PDF evaluation reports.
- 🧩 **Flexible Document Splitting:**
  - *Passages / Paragraphs:* Automatically splits large documents & PDFs into searchable chunks.
  - *Whole File as 1 Document:* Perfect for ranking multiple resumes, articles, or essays.
  - *Line-by-Line:* Ideal for question-answer pairs or sentence lists.
- 🎛️ **Interactive Sliders:** Live control over $T_0$ and $T_6$ threshold sensitivity.
- 🪵 **Detailed Drop Logs:** Transparent view of which documents got eliminated at which layer and why.
- 🚀 **Hardware-Agnostic:** Runs smoothly on laptops (CPU) as well as dedicated NVIDIA GPUs (CUDA auto-detected).

---

## 🛠️ Tech Stack & Model Details

- **Model:** `cross-encoder/ms-marco-MiniLM-L-12-v2` (Pre-trained on Microsoft MS MARCO search dataset).
- **Frameworks:** PyTorch, Hugging Face Transformers, Streamlit, PyPDF, Python-Docx.

---

## 📂 Project Structure

```text
AI_Project/
├── app.py              # Interactive Streamlit Web UI & File Processor
├── see_reranker.py     # Core SEE early-exit engine & MaxSim math implementation
├── requirements.txt    # Python dependencies
└── README.md           # Documentation and usage guide
```

---

## 🚀 Quickstart Guide

Follow these simple steps to install and run the project locally.

### 1. Prerequisites
- **Python 3.8 to 3.12** installed on your system.
- *(Recommended)* Git installed.

---

### 2. Download / Clone the Repository
Open your terminal or command prompt:
```bash
git clone https://github.com/your-username/AI_Project.git
cd AI_Project
```

---

### 3. Install Dependencies
Install all required libraries using `pip`:
```bash
python -m pip install -r requirements.txt
```

---

### 4. Launch the Web Application
Start the Streamlit application:
```bash
python -m streamlit run app.py
```

The application will automatically launch in your default web browser at:
👉 **`http://localhost:8501`**

---

## 🖥️ How to Use the App

1. **Enter Search Query:** Type any question, keyword, or concept (e.g., *"What is Chow-Liu dependency tree?"*).
2. **Select Document Source:**
   - **📁 Upload Multiple Files:** Drag & drop PDFs, Word docs (.docx), or text files. Choose how to split them (Paragraphs, Whole file, or Lines).
   - **✍️ Paste Text:** Paste raw text or use the pre-loaded sample documents.
3. **Adjust Filter Thresholds:**
   - **$T_0$ Threshold (0.0 to 1.0):** Higher values filter aggressively at the entrance.
   - **$T_6$ Threshold (0.0 to 1.0):** Higher values filter aggressively at Layer 6.
4. **Click "Run Comparison 🚀":**
   - View top-ranked documents on both engines.
   - See the **Estimated Speedup ($SU_e$)** achieved.
   - Check the **Filter Logs** to see which irrelevant items were rejected early.

---

## 🔬 Mathematical Principle (How SEE Works)

At any exit layer $l \in \{0, 6\}$, we compute the **MaxSim** similarity between query token representations $\mathbf{q}$ and document token representations $\mathbf{d}$:

$$\text{MaxSim}(\mathbf{q}, \mathbf{d}) = \sum_{i=1}^{|q|} \max_{j=1}^{|d|} \cos(\mathbf{e}_{q, i}^{(l)}, \mathbf{e}_{d, j}^{(l)})$$

- If $\text{Normalized-MaxSim} < \tau_l$, the document is **pruned immediately**.
- The **Estimated Speedup ($SU_e$)** is calculated by the ratio of total possible layer evaluations to the actual evaluated layers:

$$SU_e = \frac{N \times L}{\sum_{i=1}^N \text{layers}(d_i)}$$

Where $N$ is the number of candidate documents and $L = 12$ is the total transformer depth.

---

## 📜 Citation & Credits
Based on concepts from the research paper:
> **Efficient Re-ranking with Cross-encoders via Early Exit (SEE)**  
> *ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR '25)*

---

## 📄 License
This project is open-source and available under the **MIT License**.
