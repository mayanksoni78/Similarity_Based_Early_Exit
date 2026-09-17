import io
import csv
import streamlit as st
from utils.text_utils import clean_pdf_text_artifacts

def extract_text_from_file(uploaded_file, split_mode="Paragraphs / Passages"):
    """
    Ultra-fast document text extraction supporting TXT, MD, PDF, DOCX, and CSV.
    Uses high-performance PyMuPDF C++ bindings for instant PDF parsing with artifact cleaning.
    """
    docs = []
    file_name = uploaded_file.name
    lower_name = file_name.lower()
    
    try:
        try:
            uploaded_file.seek(0)
        except Exception:
            pass

        if lower_name.endswith((".txt", ".md")):
            content = uploaded_file.read().decode("utf-8", errors="ignore")
            clean_content = clean_pdf_text_artifacts(content)
            if split_mode == "Whole File as 1 Document":
                if clean_content.strip():
                    docs.append(f"[{file_name}] {clean_content.strip()[:1000]}")
            elif split_mode == "Line by Line":
                lines = [f"[{file_name}] {l.strip()}" for l in clean_content.split("\n") if l.strip()]
                docs.extend(lines)
            else:
                paras = [f"[{file_name}] {p.strip()}" for p in clean_content.split("\n\n") if len(p.strip()) > 10]
                if not paras:
                    paras = [f"[{file_name}] {l.strip()}" for l in clean_content.split("\n") if len(l.strip()) > 10]
                docs.extend(paras)
            
        elif lower_name.endswith(".pdf"):
            import pymupdf  # Fast C++ PyMuPDF engine
            file_bytes = uploaded_file.read()
            doc = pymupdf.open(stream=file_bytes, filetype="pdf")
            
            full_text = ""
            for page_num, page in enumerate(doc, 1):
                if split_mode == "Paragraphs / Passages":
                    blocks = page.get_text("blocks")
                    for b in blocks:
                        # b is (x0, y0, x1, y1, "text", block_no, block_type)
                        if len(b) >= 5 and b[4]:
                            raw_b_text = b[4].replace("\n", " ").strip()
                            clean_b_text = clean_pdf_text_artifacts(raw_b_text)
                            if len(clean_b_text) >= 15:
                                docs.append(f"[{file_name} p.{page_num}] {clean_b_text}")
                else:
                    raw_text = page.get_text("text") or ""
                    text = clean_pdf_text_artifacts(raw_text)
                    if text.strip():
                        full_text += f"\n{text}"
                        
            if split_mode == "Whole File as 1 Document" and full_text.strip():
                docs.append(f"[{file_name}] {full_text.strip()[:1500]}")
            elif split_mode == "Line by Line" and full_text.strip():
                docs.extend([f"[{file_name}] {l.strip()}" for l in full_text.split("\n") if len(l.strip()) > 10])

                
        elif lower_name.endswith(".docx"):
            import docx
            doc_obj = docx.Document(uploaded_file)
            full_text = []
            for p in doc_obj.paragraphs:
                if p.text.strip():
                    if split_mode in ("Paragraphs / Passages", "Line by Line"):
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
