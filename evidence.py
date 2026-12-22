"""Source retrieval and simple, deterministic citation verification."""
import io
import json
import re

import requests
from pypdf import PdfReader

CONTEXT_LIMIT = 36_000
CHUNK_SIZE = 2400
STOP_WORDS = set("the a an is are was were can could you i my me to of in on for "
                 "this that it and or with what how why explain about give please "
                 "tell more details example summarize pdf document".split())


def normalize(text):
    return " ".join(text.split())


def tokens(text):
    return set(re.findall(r"\w+", text.lower())) - STOP_WORDS


def extract_pdf(data):
    """Extract once on upload. Store text with real page numbers."""
    if len(data) > 20 * 1024 * 1024:
        raise ValueError("PDF exceeds 20 MB. Split it into smaller files.")
    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted:
        raise ValueError("Password-protected PDFs are not supported.")
    if len(reader.pages) > 300:
        raise ValueError("Use a PDF with at most 300 pages.")
    chunks = []
    total = 0
    for page_number, page in enumerate(reader.pages, 1):
        text = normalize(page.extract_text() or "")
        total += len(text)
        if total > 1_000_000:
            raise ValueError("Too much extracted text. Split the PDF into sections.")
        # A small overlap avoids losing sentences at boundaries.
        for start in range(0, len(text), CHUNK_SIZE - 200):
            part = text[start:start + CHUNK_SIZE]
            if part.strip():
                chunks.append({"page": page_number, "text": part})
            if start + CHUNK_SIZE >= len(text):
                break
    if not chunks:
        raise ValueError("No readable text. This may be a scanned PDF; OCR it first.")
    return chunks


def pdf_sources(document, question, previous_question=""):
    chunks = document["chunks"]
    total = sum(len(chunk["text"]) + 100 for chunk in chunks)
    broad = bool(re.search(
        r"\b(summari[sz]\w*|summary|overview|whole|entire)\b|"
        r"\b(?:explain|describe)\s+(?:the|this|my)\s+(?:pdf|document|file)\b",
        question.lower()))
    pages = re.search(r"\bpages?\s+(\d+)(?:\s*[-–]\s*(\d+))?", question.lower())
    if pages:
        first = int(pages[1])
        last = int(pages[2] or first)
        matching = [chunk for chunk in chunks if first <= chunk["page"] <= last]
        selected = matching[:14]
        scope = f"Requested pages {first}–{last}; " + (
            "partial excerpts." if len(matching) > len(selected) else "readable text.")
    elif total <= CONTEXT_LIMIT:
        selected = chunks
        scope = "All extracted text from the PDF."
    elif broad:
        # Spread the context across the full PDF, not just its first pages.
        count = min(14, len(chunks))
        indices = sorted({round(i * (len(chunks) - 1) / max(1, count - 1))
                          for i in range(count)})
        selected = [chunks[index] for index in indices]
        scope = ("Large PDF: overview of sampled excerpts across the document, "
                 "not a complete summary. Ask about specific pages for detail.")
    else:
        query = tokens(question)
        previous = tokens(previous_question)
        scored = sorted(range(len(chunks)),
                        key=lambda i: (3 * len(query & tokens(chunks[i]["text"])) +
                                       len(previous & tokens(chunks[i]["text"])), -i),
                        reverse=True)
        selected = [chunks[i] for i in sorted(scored[:14])]
        scope = "Large PDF: selected relevant excerpts; other pages were not examined."

    sources = [{"id": f"S{i}", "label": f'{document["name"]} · page {chunk["page"]}',
                "text": chunk["text"], "url": ""}
               for i, chunk in enumerate(selected, 1)]
    return sources, scope


def wikipedia_sources(question, previous_question=""):
    """Free educational lookup; not a full-web or live-news search engine."""
    query = question.strip()
    if len(tokens(query)) <= 2 and previous_question:
        query = previous_question + " " + query
    query = re.sub(r"^(please\s+|can you\s+|what is\s+|who is\s+|"
                   r"explain\s+|tell me about\s+|search wikipedia for\s+|"
                   r"search wikipedia\s+)+", "", query, flags=re.I)
    response = requests.get(
        "https://en.wikipedia.org/w/api.php",
        params={"action": "query", "generator": "search", "gsrsearch": query[:300],
                "gsrnamespace": 0, "gsrlimit": 4, "prop": "extracts|info",
                "exintro": 1, "explaintext": 1, "inprop": "url", "format": "json"},
        headers={"User-Agent": "ThinkFlow/1.0 (educational local chatbot; Python requests)"},
        timeout=15)
    response.raise_for_status()
    payload = response.json()
    if "error" in payload:
        raise ValueError("Wikipedia returned an error.")
    articles = sorted(payload.get("query", {}).get("pages", {}).values(),
                      key=lambda article: article.get("index", 999))
    sources = []
    for article in articles:
        text = normalize(article.get("extract", ""))[:4500]
        url = article.get("fullurl", "")
        if text and url.startswith("https://en.wikipedia.org/wiki/"):
            sources.append({"id": f"S{len(sources)+1}", "label": article["title"],
                            "text": text, "url": url})
    return sources


def verify_blocks(raw_answer, sources):
    """Every answer block needs a real, exact supporting excerpt.

    This verifies source IDs and quote existence, not semantic entailment.
    """
    try:
        payload = json.loads(raw_answer)
        blocks = payload["blocks"]
        if not isinstance(blocks, list) or not blocks:
            return None
        by_id = {source["id"]: source for source in sources}
        paragraphs, citations = [], []
        for block in blocks:
            text, quote = block["text"].strip(), normalize(block["quote"])
            source = by_id[block["source"]]
            if (not text or len(quote) < 12 or len(quote) > 400 or
                    quote not in normalize(source["text"])):
                return None
            paragraphs.append(f'{text} [{source["id"]}]')
            citations.append({"id": source["id"], "label": source["label"],
                              "url": source["url"], "quote": quote})
        return "\n\n".join(paragraphs), citations
    except (KeyError, TypeError, ValueError, AttributeError):
        return None


class VerifiedBlockStream:
    """Read completed JSON objects from a streamed blocks array.

    Never display a partially generated or unsupported paragraph. The complete
    response is validated again before saving the final answer.
    """
    def __init__(self, sources, emit):
        self.sources = sources
        self.emit = emit
        self.buffer = ""
        self.position = None
        self.count = 0
        self.decoder = json.JSONDecoder()

    def feed(self, chunk):
        self.buffer += chunk
        if self.position is None:
            header = re.match(r'\s*\{\s*"blocks"\s*:\s*\[', self.buffer)
            if not header:
                return
            self.position = header.end()
        while self.position < len(self.buffer):
            while (self.position < len(self.buffer) and
                   self.buffer[self.position] in " \t\n\r,"):
                self.position += 1
            if self.position >= len(self.buffer) or self.buffer[self.position] == "]":
                return
            try:
                block, end = self.decoder.raw_decode(self.buffer, self.position)
            except json.JSONDecodeError:
                return  # More text is needed to finish this object.
            self.position = end
            verified = verify_blocks(json.dumps({"blocks": [block]}), self.sources)
            if verified:
                paragraph, _ = verified
                self.emit(("\n\n" if self.count else "") + paragraph)
                self.count += 1
