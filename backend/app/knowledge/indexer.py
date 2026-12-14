from __future__ import annotations

import math
import re
from collections import Counter

from app.knowledge.models import (
    ConceptEdge,
    ConceptNode,
    EvidenceSpan,
    KnowledgeBase,
    SourceDocument,
    SpanType,
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")
_FORMULA_RE = re.compile(r"\$\$[^$]+\$\$|\$[^$\n]+\$")
_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with",
    "by", "from", "is", "are", "was", "were", "be", "been", "being", "that", "this",
    "these", "those", "it", "its", "as", "into", "if", "then", "than", "so", "such",
    "can", "will", "not", "no", "we", "you", "they", "their", "our", "which", "when",
    "where", "while", "what", "how", "why", "does", "do", "did", "have", "has", "had",
}


def tokenize(text: str) -> list[str]:
    """Bilingual (EN + CJK) lightweight tokenizer."""
    tokens = [t.lower() for t in _TOKEN_RE.findall(text)]
    return [t for t in tokens if len(t) > 1 or "\u4e00" <= t <= "\u9fff" if t not in _STOPWORDS]


def _classify_span_type(text: str, section: str) -> SpanType:
    low = f"{section} {text}".lower()
    if any(k in low for k in ["pitfall", "misconception", "common error", "trap", "warning", "误区", "陷阱"]):
        return "pitfall"
    if any(k in low for k in ["example", "worked", "case study", "suppose", "consider a", "例题", "案例"]):
        return "example"
    if any(k in low for k in ["theorem", "law", "lemma", "equation", "formula", "theorem", "定理", "定律"]):
        return "theorem"
    if any(k in low for k in ["defined as", "definition", "refers to", "denotes", "定义"]):
        return "definition"
    if any(k in low for k in ["mechanism", "because", "therefore", "implies", "drives", "causes", "机制", "因果"]):
        return "mechanism"
    return "general"


def split_document_into_spans(
    doc_id: str,
    title: str,
    raw_content: str,
    concept_keywords: dict[str, list[str]] | None = None,
) -> list[EvidenceSpan]:
    """Split markdown/text document into fine-grained citable spans anchored by section."""
    spans: list[EvidenceSpan] = []
    current_section = "Overview"
    buf: list[str] = []
    seq = 0

    def _flush() -> None:
        nonlocal seq
        body = " ".join(line.strip() for line in buf if line.strip()).strip()
        buf.clear()
        if not body or len(body) < 20:
            return
        # Split overly long paragraphs into <= 420-char windows on sentence boundaries
        parts: list[str] = []
        if len(body) <= 460:
            parts.append(body)
        else:
            sentences = re.split(r"(?<=[.!?。！？])\s+", body)
            acc = ""
            for s in sentences:
                if acc and len(acc) + len(s) + 1 > 440:
                    parts.append(acc.strip())
                    acc = s
                else:
                    acc = f"{acc} {s}".strip()
            if acc:
                parts.append(acc.strip())

        for part in parts:
            seq += 1
            sid = f"{doc_id}#S{seq}"
            linked: list[str] = []
            if concept_keywords:
                low = f"{current_section} {part}".lower()
                for cid, kws in concept_keywords.items():
                    if any(kw.lower() in low for kw in kws):
                        linked.append(cid)
            spans.append(
                EvidenceSpan(
                    span_id=sid,
                    doc_id=doc_id,
                    doc_title=title,
                    section=current_section,
                    text=part,
                    span_type=_classify_span_type(part, current_section),
                    concept_ids=linked,
                    formulas=_FORMULA_RE.findall(part),
                )
            )

    for raw_line in raw_content.splitlines():
        line = raw_line.strip()
        if re.match(r"^#{1,4}\s+", line):
            _flush()
            current_section = re.sub(r"^#{1,4}\s+", "", line).strip()
        elif not line:
            _flush()
        else:
            buf.append(line)
    _flush()
    return spans


def build_kb_from_raw_document(
    *,
    kb_id: str,
    name: str,
    domain: str,
    description: str,
    doc_id: str,
    doc_title: str,
    raw_content: str,
    source_ref: str = "User Upload",
) -> KnowledgeBase:
    """Automatically build a CPEG KnowledgeBase from an uploaded Markdown/TXT/PDF text."""
    spans = split_document_into_spans(doc_id, doc_title, raw_content)

    # Group spans by heading to derive concepts automatically
    section_spans: dict[str, list[EvidenceSpan]] = {}
    section_order: list[str] = []
    for sp in spans:
        if sp.section not in section_spans:
            section_spans[sp.section] = []
            section_order.append(sp.section)
        section_spans[sp.section].append(sp)

    concepts: list[ConceptNode] = []
    edges: list[ConceptEdge] = []
    prev_cid: str | None = None

    for idx, sec in enumerate(section_order):
        sec_list = section_spans[sec]
        slug = re.sub(r"[^a-z0-9]+", "_", sec.lower()).strip("_") or f"topic_{idx+1}"
        cid = f"{kb_id}_{slug}"[:48]
        for sp in sec_list:
            if cid not in sp.concept_ids:
                sp.concept_ids.append(cid)

        formulas = []
        pitfalls = []
        for sp in sec_list:
            formulas.extend(sp.formulas)
            if sp.span_type == "pitfall":
                pitfalls.append(sp.text[:180])

        summary = sec_list[0].text[:240]
        concepts.append(
            ConceptNode(
                concept_id=cid,
                name=sec,
                domain=domain,
                summary=summary,
                difficulty_base=round(-0.6 + 1.4 * (idx / max(1, len(section_order) - 1)), 2),
                key_formulas=list(dict.fromkeys(formulas))[:6],
                common_misconceptions=pitfalls[:3]
                or [f"Applying {sec} without checking its governing boundary conditions."],
                evidence_span_ids=[sp.span_id for sp in sec_list],
            )
        )
        if prev_cid is not None:
            edges.append(
                ConceptEdge(
                    source_id=prev_cid,
                    target_id=cid,
                    relation="prerequisite_of",
                    bridge_explanation=f"{concepts[-2].name} provides foundational principles applied in {sec}.",
                    evidence_span_ids=[section_spans[section_order[idx - 1]][-1].span_id, sec_list[0].span_id],
                )
            )
        prev_cid = cid

    # Add cross-concept edges for non-adjacent concepts sharing significant vocabulary
    concept_tokens: dict[str, set[str]] = {}
    for c in concepts:
        joined = " ".join(sp.text for sp in spans if c.concept_id in sp.concept_ids)
        concept_tokens[c.concept_id] = set(tokenize(joined))

    for i in range(len(concepts)):
        for j in range(i + 2, len(concepts)):
            c1, c2 = concepts[i], concepts[j]
            overlap = concept_tokens[c1.concept_id] & concept_tokens[c2.concept_id]
            if len(overlap) >= 4:
                shared_terms = ", ".join(sorted(overlap)[:5])
                edges.append(
                    ConceptEdge(
                        source_id=c1.concept_id,
                        target_id=c2.concept_id,
                        relation="couples_with",
                        bridge_explanation=f"{c1.name} and {c2.name} share coupled mechanisms ({shared_terms}).",
                        evidence_span_ids=(c1.evidence_span_ids[:1] + c2.evidence_span_ids[:1]),
                    )
                )

    doc = SourceDocument(
        doc_id=doc_id,
        title=doc_title,
        domain=domain,
        source_ref=source_ref,
        raw_content=raw_content,
        spans=spans,
    )
    return KnowledgeBase(
        kb_id=kb_id,
        name=name,
        domain=domain,
        description=description,
        documents=[doc],
        concepts=concepts,
        edges=edges,
    )


class HybridLexicalIndex:
    """In-memory BM25 + TF-IDF cosine hybrid index over EvidenceSpans (fast, deterministic, zero external deps)."""

    def __init__(self, spans: list[EvidenceSpan]) -> None:
        self.spans = spans
        self.n = len(spans)
        self.doc_tokens: list[list[str]] = []
        self.doc_tf: list[Counter[str]] = []
        self.df: Counter[str] = Counter()
        self.doc_lens: list[int] = []

        for sp in spans:
            toks = tokenize(f"{sp.section} {sp.text} {' '.join(sp.concept_ids)}")
            self.doc_tokens.append(toks)
            tf = Counter(toks)
            self.doc_tf.append(tf)
            self.doc_lens.append(max(1, len(toks)))
            for term in tf:
                self.df[term] += 1

        self.avg_dl = sum(self.doc_lens) / max(1, self.n)
        self.idf: dict[str, float] = {
            term: math.log((self.n - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in self.df.items()
        }
        self.tfidf_norms: list[float] = []
        for tf in self.doc_tf:
            sq = sum(((1.0 + math.log(cnt)) * self.idf.get(t, 0.0)) ** 2 for t, cnt in tf.items())
            self.tfidf_norms.append(math.sqrt(sq) or 1.0)

    def search(self, query: str, top_k: int = 6) -> list[tuple[EvidenceSpan, float]]:
        q_toks = tokenize(query)
        if not q_toks or not self.spans:
            return [(sp, 0.1) for sp in self.spans[:top_k]]

        q_tf = Counter(q_toks)
        q_vec = {t: (1.0 + math.log(c)) * self.idf.get(t, 0.5) for t, c in q_tf.items()}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

        k1, b = 1.5, 0.75
        scored: list[tuple[int, float]] = []
        for idx in range(self.n):
            tf = self.doc_tf[idx]
            dl = self.doc_lens[idx]
            bm25 = 0.0
            dot = 0.0
            for term, q_cnt in q_tf.items():
                if term not in tf:
                    continue
                f = tf[term]
                idf = self.idf.get(term, 0.5)
                bm25 += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / self.avg_dl))
                d_w = (1.0 + math.log(f)) * idf
                dot += d_w * q_vec[term]
            cosine = dot / (self.tfidf_norms[idx] * q_norm)
            # Blend normalized BM25 and TF-IDF cosine
            combined = 0.6 * (bm25 / (bm25 + 2.5)) + 0.4 * cosine
            if combined > 0:
                scored.append((idx, combined))

        scored.sort(key=lambda x: x[1], reverse=True)
        if not scored:
            return [(sp, 0.05) for sp in self.spans[:top_k]]
        return [(self.spans[i], round(s, 4)) for i, s in scored[:top_k]]
