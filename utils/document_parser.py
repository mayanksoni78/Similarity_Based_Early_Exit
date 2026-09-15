import io
import csv
import streamlit as st

def extract_text_from_file(uploaded_file, split_mode="Paragraphs / Passages"):
    """
    Ultra-fast document text extraction supporting TXT, MD, PDF, DOCX, and CSV.
    Uses high-performance PyMuPDF C++ bindings for instant PDF parsing.
    """
    docs = []
    file_name = uploaded_file.name
    lower_name = file_name.lower()
    
    try:
        if lower_name.endswith((".txt", ".md")):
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
            # pyrefly: ignore [missing-import]
            import pymupdf  # Fast C++ PyMuPDF engine
            file_bytes = uploaded_file.read()
            doc = pymupdf.open(stream=file_bytes, filetype="pdf")
            
            full_text = ""
            for page_num, page in enumerate(doc, 1):
                text = page.get_text("text") or ""
                if not text.strip():
                    continue
                
                if split_mode == "Paragraphs / Passages":
                    paras = [f"[{file_name} p.{page_num}] {p.strip()}" for p in text.split("\n\n") if len(p.strip()) > 15]
                    if not paras:
                        paras = [f"[{file_name} p.{page_num}] {l.strip()}" for l in text.split("\n") if len(l.strip()) > 15]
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
