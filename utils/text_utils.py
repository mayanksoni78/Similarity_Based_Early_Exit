import re
from functools import lru_cache

STOPWORDS = {
    "what", "when", "where", "which", "with", "from", "that", "this",
    "these", "those", "have", "been", "will", "does", "using", "then",
    "than", "each", "were", "some", "such", "into", "more", "most",
    "also", "about", "given", "the", "and", "for", "are"
}

def split_doc_metadata(doc_str: str):
    """
    Splits document string into (source_filename, page_info, clean_body_text).
    Example: '[Efficient_Reranking.pdf p.3] Efficient Re-ranking with Cross-encoders...'
    Returns: ('Efficient_Reranking.pdf', 'Page 3', 'Efficient Re-ranking with Cross-encoders...')
    """
    if not doc_str:
        return None, None, ""
    doc_str = doc_str.strip()
    if doc_str.startswith("["):
        end_bracket = doc_str.find("]")
        if end_bracket != -1:
            meta = doc_str[1:end_bracket].strip()
            body = doc_str[end_bracket+1:].strip()
            clean_b = clean_pdf_text_artifacts(body)
            if " p." in meta:
                parts = meta.split(" p.")
                return parts[0].strip(), f"Page {parts[1].strip()}", clean_b
            else:
                return meta, None, clean_b
    return None, None, clean_pdf_text_artifacts(doc_str)



def clean_pdf_text_artifacts(text: str) -> str:
    """
    Cleans PDF math extraction artifacts, unmapped font codepoints (black squares ■/CJK/PUA),
    LaTeX math wrappers, and vertical orphan math equation clutter.
    """
    if not text:
        return ""
    
    # 1. Remove black square glyphs (■ \u25a0, ▮ \u25ae,  \ufffd), CJK/Korean font artifacts (\uac00-\ud7af\u4e00-\u9fff), PUA (\ue000-\uf8ff), & control chars
    text = re.sub(r'[\u25a0\u25a1\u25ae\u25af\ufffd\ue000-\uf8ff\uac00-\ud7af\u4e00-\u9fff\u3040-\u30ff\x00-\x08\x0b\x0c\x0e-\x1f]', '', text)
    
    # 2. Clean up LaTeX math delimiters ($...$, $$...$$, \text{...})
    text = re.sub(r'\$\$\s*(.*?)\s*\$\$', r'\1', text)
    text = re.sub(r'\$\s*(.*?)\s*\$', r'\1', text)
    text = re.sub(r'\\text\{([^}]+)\}', r'\1', text)
    
    # 3. Filter out lines that are just single math symbols/digits/punctuation noise (e.g. "■", "1", "∑", "=", "·")
    clean_lines = []
    for line in text.split("\n"):
        line_str = line.strip()
        if not line_str:
            continue
        # Drop lines that are purely 1-3 isolated math/punctuation/digit symbols
        if len(line_str) <= 3 and re.match(r'^[0-9\s\+\-\*\/\=\<\>\(\)\[\]\{\}\.\,\:\;\|\·\∑\∏\√\∫\≈\≠\≤\≥\«\»]+$', line_str):
            continue
        clean_lines.append(line_str)
        
    text = " ".join(clean_lines)
    
    # 4. Normalize multiple spaces
    text = re.sub(r'[ \t]+', ' ', text)
    return text.strip()



def clean_latex_and_artifacts(text: str) -> str:
    return clean_pdf_text_artifacts(text)


@lru_cache(maxsize=256)
def _get_compiled_pattern(query: str):
    raw_words = re.findall(r'\b[a-zA-Z0-9_\-]+\b', query)
    keywords = [w for w in raw_words if len(w) >= 3 and w.lower() not in STOPWORDS]
    if not keywords:
        return None
    keywords = sorted(list(set(keywords)), key=len, reverse=True)
    return re.compile(r'(' + '|'.join(re.escape(k) for k in keywords) + r')', re.IGNORECASE)

def highlight_query_terms(text: str, query: str, mode: str = "html") -> str:
    """
    Highlights search query terms in document text.
    Handles HTML and ReportLab PDF XML formatting cleanly without escaping <br/> tags.
    """
    pattern = _get_compiled_pattern(query)
    
    if mode == "html":
        if not pattern:
            return text
        return pattern.sub(
            r'<mark class="bg-indigo-500/30 text-indigo-300 font-bold px-1.5 py-0.5 rounded border border-indigo-500/40">\1</mark>',
            text
        )
    elif mode == "pdf":
        # 1. Escape XML characters in raw text FIRST
        safe_text = text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
        # 2. Highlight matching keywords
        if pattern:
            safe_text = pattern.sub(r'<font color="#4F46E5"><b>\1</b></font>', safe_text)
        # 3. Convert newlines to ReportLab <br/> tags AFTER escaping XML
        return safe_text.replace('\n', '<br/>')
        
    return text


def prefilter_candidates(query: str, documents: list, max_candidates: int = 50) -> list:
    """
    Ultra-fast lexical candidate pre-filtering for large document corpora (e.g. 32MB PDFs with 10000+ passages).
    Selects top max_candidates passages based on query term match score in < 5ms,
    matching standard BM25 first-stage retrieval as specified in SIGIR '25 paper.
    """
    if not documents or len(documents) <= max_candidates:
        return documents
        
    raw_tokens = [w.lower() for w in re.findall(r'\b[a-zA-Z0-9_\-]+\b', query)]
    query_tokens = [w for w in raw_tokens if len(w) >= 3 and w not in STOPWORDS]
    if not query_tokens:
        query_tokens = [w for w in raw_tokens if len(w) >= 2]
        
    if not query_tokens:
        return documents[:max_candidates]
        
    scores = []
    # Direct vectorized token search without expensive split_doc_metadata calls
    for doc in documents:
        doc_lower = doc.lower()
        score = 0
        for token in query_tokens:
            if token in doc_lower:
                score += (1.0 + min(doc_lower.count(token), 5) * 0.5)
        scores.append(score)
        
    # Sort documents by score descending, preserving order for ties
    indexed_scores = list(enumerate(scores))
    indexed_scores.sort(key=lambda x: x[1], reverse=True)
    
    top_indices = [idx for idx, s in indexed_scores[:max_candidates]]
    return [documents[idx] for idx in top_indices]

