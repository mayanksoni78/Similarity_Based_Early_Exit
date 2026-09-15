import re
from functools import lru_cache

STOPWORDS = {
    "what", "when", "where", "which", "with", "from", "that", "this",
    "these", "those", "have", "been", "will", "does", "using", "then",
    "than", "each", "were", "some", "such", "into", "more", "most",
    "also", "about", "given", "the", "and", "for", "are"
}

def clean_latex_and_artifacts(text: str) -> str:
    """
    Cleans raw LaTeX math delimiters ($QP = y$ -> QP = y) and PDF/notebook extraction artifacts.
    """
    if not text:
        return text
    # 1. Strip $$ ... $$ block math delimiters
    text = re.sub(r'\$\$\s*(.*?)\s*\$\$', r'\1', text)
    # 2. Strip $ ... $ inline math delimiters
    text = re.sub(r'\$\s*(.*?)\s*\$', r'\1', text)
    # 3. Clean up \text{...} LaTeX wrappers
    text = re.sub(r'\\text\{([^}]+)\}', r'\1', text)
    # 4. Clean up excess tabs and spaces
    text = re.sub(r'[ \t]+', ' ', text)
    return text.strip()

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
