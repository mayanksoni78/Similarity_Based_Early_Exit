import io
import csv
import streamlit as st
from utils.text_utils import clean_pdf_text_artifacts

@st.cache_data(show_spinner=False)
def parse_file_cached(file_name: str, file_bytes: bytes, split_mode: str = "Paragraphs / Passages") -> list:
    """
    Cached document parser: Parses PDF/DOCX/TXT bytes ONCE and caches result in memory.
    Merges small adjacent PDF blocks into clean 250-500 character reading passages.
    """
    docs = []
    lower_name = file_name.lower()
    
    if lower_name.endswith((".txt", ".md")):
        content = file_bytes.decode("utf-8", errors="ignore")
        clean_content = clean_pdf_text_artifacts(content)
        if split_mode == "Whole File as 1 Document":
            if clean_content.strip():
                docs.append(f"[{file_name}] {clean_content.strip()[:1500]}")
        elif split_mode == "Line by Line":
            lines = [f"[{file_name}] {l.strip()}" for l in clean_content.split("\n") if len(l.strip()) > 15]
            docs.extend(lines)
        else:
            paras = [f"[{file_name}] {p.strip()}" for p in clean_content.split("\n\n") if len(p.strip()) > 25]
            if not paras:
                paras = [f"[{file_name}] {l.strip()}" for l in clean_content.split("\n") if len(l.strip()) > 25]
            docs.extend(paras)
            
    elif lower_name.endswith(".pdf"):
        import pymupdf  # Fast C++ PyMuPDF engine
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
        
        full_text = ""
        for page_num, page in enumerate(doc, 1):
            if split_mode == "Paragraphs / Passages":
                blocks = page.get_text("blocks")
                current_passage = ""
                for b in blocks:
                    if len(b) >= 5 and b[4]:
                        raw_b_text = b[4].replace("\n", " ").strip()
                        clean_b_text = clean_pdf_text_artifacts(raw_b_text)
                        # Skip tiny header/footer noise (< 25 chars)
                        if len(clean_b_text) < 25:
                            continue
                            
                        if current_passage:
                            current_passage += " " + clean_b_text
                        else:
                            current_passage = clean_b_text
                            
                        # Accumulate adjacent blocks into coherent passages (~250-500 chars)
                        if len(current_passage) >= 250:
                            docs.append(f"[{file_name} p.{page_num}] {current_passage}")
                            current_passage = ""
                            
                if current_passage and len(current_passage) >= 35:
                    docs.append(f"[{file_name} p.{page_num}] {current_passage}")
            else:
                raw_text = page.get_text("text") or ""
                text = clean_pdf_text_artifacts(raw_text)
                if text.strip():
                    full_text += f"\n{text}"
                    
        if split_mode == "Whole File as 1 Document" and full_text.strip():
            docs.append(f"[{file_name}] {full_text.strip()[:2000]}")
        elif split_mode == "Line by Line" and full_text.strip():
            docs.extend([f"[{file_name}] {l.strip()}" for l in full_text.split("\n") if len(l.strip()) > 20])

    elif lower_name.endswith(".docx"):
        import docx
        doc_obj = docx.Document(io.BytesIO(file_bytes))
        full_text = []
        for p in doc_obj.paragraphs:
            clean_p = clean_pdf_text_artifacts(p.text)
            if len(clean_p) > 20:
                if split_mode in ("Paragraphs / Passages", "Line by Line"):
                    docs.append(f"[{file_name}] {clean_p}")
                full_text.append(clean_p)
        if split_mode == "Whole File as 1 Document" and full_text:
            docs.append(f"[{file_name}] {' '.join(full_text)[:1500]}")
            
    elif lower_name.endswith(".csv"):
        content = file_bytes.decode("utf-8", errors="ignore")
        reader = csv.reader(io.StringIO(content))
        for row in reader:
            line = " ".join([col.strip() for col in row if col.strip()])
            if len(line) > 15:
                docs.append(f"[{file_name}] {line}")
                
    return docs


def extract_text_from_file(uploaded_file, split_mode="Paragraphs / Passages"):
    """
    Ultra-fast document text extraction supporting TXT, MD, PDF, DOCX, and CSV.
    Uses cached bytes in Streamlit memory to prevent re-parsing 30MB files on UI reruns.
    """
    try:
        uploaded_file.seek(0)
        file_bytes = uploaded_file.read()
        return parse_file_cached(uploaded_file.name, file_bytes, split_mode)
    except Exception as e:
        st.error(f"Error reading {uploaded_file.name}: {e}")
        return []

