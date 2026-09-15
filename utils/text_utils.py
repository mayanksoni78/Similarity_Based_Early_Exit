import re
from functools import lru_cache

STOPWORDS = {
    "what", "when", "where", "which", "with", "from", "that", "this",
    "these", "those", "have", "been", "will", "does", "using", "then",
    "than", "each", "were", "some", "such", "into", "more", "most",
    "also", "about", "given", "the", "and", "for", "are"
}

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
    Highlights search query terms in document text using cached compiled regex patterns.
    """
    pattern = _get_compiled_pattern(query)
    if not pattern:
        return text
        
    if mode == "html":
        return pattern.sub(
            r'<mark class="bg-indigo-500/30 text-indigo-300 font-bold px-1.5 py-0.5 rounded border border-indigo-500/40">\1</mark>',
            text
        )
    elif mode == "pdf":
        safe_text = text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
        return pattern.sub(r'<font color="#4F46E5"><b>\1</b></font>', safe_text)
    return text
