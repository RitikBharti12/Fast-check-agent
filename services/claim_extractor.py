from __future__ import annotations

import re
from collections import OrderedDict

from models.schemas import ExtractedClaim
from utils.json_utils import parse_json_object
from utils.text import chunk_text, split_into_sentences, truncate


FACT_PATTERNS = [
    r"\b\d+(?:\.\d+)?\s?%",
    r"\$|USD|EUR|INR|revenue|profit|valuation|market cap|ARR|MRR",
    r"\b(?:19|20)\d{2}\b",
    r"\b\d+(?:\.\d+)?\s?(?:million|billion|trillion|crore|lakh|x|times)\b",
    r"\b(?:increased|decreased|grew|declined|reduced|rose|fell|surpassed|reached|ranked)\b",
    r"\b(?:founded|launched|released|acquired|merged|announced)\b",
    r"\b(?:fastest|largest|smallest|first|only|best|leading|most|least)\b",
]

REJECT_PATTERNS = [
    r"\bet\s+al\.",
    r"\([12][0-9]{3}[a-z]?\)",
    r"\bdoi\b|10\.\d{4,9}/[-._;()/:A-Z0-9]+",
    r"\barxiv\b|\bissn\b|\bisbn\b|\bjournal\b|\bproceedings\b|\bconference\b",
    r"\bvol\.?\s*\d+|\bno\.?\s*\d+|\bpp\.?\s*\d+",
    r"^\s*(references|bibliography|works cited)\s*$",
    r"^\s*(https?://|www\.)\S+\s*$",
    r"^[A-Z][A-Za-z'-]+,\s+[A-Z]\.",
]

CITATION_DENSITY_PATTERNS = [
    r"\[[0-9,\s-]{1,20}\]",
    r"\([A-Z][A-Za-z'-]+(?:\s+and\s+[A-Z][A-Za-z'-]+)?(?:,\s*|\s+)[12][0-9]{3}[a-z]?\)",
]

MEASURABLE_CONTEXT = (
    "market",
    "users",
    "customers",
    "revenue",
    "profit",
    "sales",
    "valuation",
    "funding",
    "growth",
    "adoption",
    "penetration",
    "share",
    "population",
    "traffic",
    "downloads",
    "accuracy",
    "latency",
    "performance",
    "benchmark",
    "speed",
    "ranked",
    "largest",
    "first",
    "crossed",
    "reached",
    "increased",
    "decreased",
    "grew",
    "founded",
    "launched",
    "released",
    "incorporated",
    "headquartered",
)

FALLBACK_CONTEXT = (
    "company",
    "market",
    "population",
    "users",
    "revenue",
    "growth",
    "launched",
    "launch",
    "founded",
    "released",
    "crossed",
    "reached",
    "announced",
    "acquired",
    "headquartered",
    "valuation",
    "internet penetration",
)

CATEGORY_HINTS = {
    "financial": r"\$|USD|revenue|profit|valuation|funding|market cap|ARR|MRR",
    "date": r"\b(?:19|20)\d{2}\b|founded|launched|released|announced",
    "benchmark": r"benchmark|latency|accuracy|throughput|performance|faster|slower",
    "growth": r"increased|decreased|grew|declined|growth|CAGR|rose|fell",
    "statistic": r"%|survey|respondents|users|adoption|market share",
}


class ClaimExtractor:
    def __init__(self, openai_api_key: str = "", model: str = "gpt-4o-mini") -> None:
        self.openai_api_key = openai_api_key
        self.model = model

    def extract(self, text: str, max_claims: int = 30) -> list[ExtractedClaim]:
        filtered_text = self._remove_reference_sections(text)
        candidates = self._regex_candidates(filtered_text, max_claims=max(max_claims * 5, 40))
        candidates = self.filter_strong_claims(candidates, limit=max_claims * 2)
        fallback_claims = []
        if len(candidates) < 3:
            fallback_claims = self._fallback_candidates(filtered_text, max_claims=max(max_claims * 3, 20))
        llm_claims = self._llm_extract(filtered_text, candidates, max_claims) if self.openai_api_key else []
        merged = self._dedupe(llm_claims + candidates + fallback_claims, strict=False)
        if len(merged) >= 3:
            merged = self.filter_strong_claims(merged, strict=False)
        merged = self._rank_by_strength(merged)
        return merged[:max_claims]

    def filter_strong_claims(
        self,
        claims: list[ExtractedClaim],
        limit: int | None = None,
        strict: bool = True,
    ) -> list[ExtractedClaim]:
        threshold = 4 if strict else 2
        ranked = self._rank_by_strength(
            [
                claim
                for claim in claims
                if not self._is_rejected_claim(claim.claim)
                and self._claim_strength(claim.claim) >= threshold
                and (strict or self._is_fallback_factual_claim(claim.claim) or self._claim_strength(claim.claim) >= 4)
            ]
        )
        return ranked[:limit] if limit else ranked

    def _regex_candidates(self, text: str, max_claims: int) -> list[ExtractedClaim]:
        sentences = split_into_sentences(text)
        claims: list[ExtractedClaim] = []

        for sentence in sentences:
            normalized = re.sub(r"\s+", " ", sentence).strip()
            normalized = re.sub(r"^\[Page\s+\d+\]\s*", "", normalized)
            if len(normalized) < 25 or len(normalized) > 450:
                continue
            if self._is_rejected_claim(normalized):
                continue
            if not any(re.search(pattern, normalized, flags=re.IGNORECASE) for pattern in FACT_PATTERNS):
                continue
            if self._claim_strength(normalized) < 4:
                continue

            metric_match = re.search(
                r"(\$?\d+(?:\.\d+)?\s?(?:%|million|billion|trillion|crore|lakh|x|times)?|(?:19|20)\d{2})",
                normalized,
                flags=re.IGNORECASE,
            )
            claims.append(
                ExtractedClaim(
                    claim=normalized,
                    entity=self._guess_entity(normalized),
                    metric=metric_match.group(1) if metric_match else "",
                    date=self._guess_date(normalized),
                    category=self._guess_category(normalized),
                    reason="Matched factual language containing numbers, dates, metrics, or benchmarks.",
                    search_query=self._build_search_query(normalized),
                )
            )
            if len(claims) >= max_claims:
                break

        return claims

    def _fallback_candidates(self, text: str, max_claims: int) -> list[ExtractedClaim]:
        claims: list[ExtractedClaim] = []
        for sentence in split_into_sentences(text):
            normalized = re.sub(r"\s+", " ", sentence).strip()
            normalized = re.sub(r"^\[Page\s+\d+\]\s*", "", normalized)
            if len(normalized) < 22 or len(normalized) > 260:
                continue
            if self._is_rejected_claim(normalized):
                continue
            if not self._is_fallback_factual_claim(normalized):
                continue

            metric_match = re.search(
                r"(\$?\d+(?:\.\d+)?\s?(?:%|million|billion|trillion|crore|lakh|x|times)?|(?:19|20)\d{2})",
                normalized,
                flags=re.IGNORECASE,
            )
            claims.append(
                ExtractedClaim(
                    claim=normalized,
                    entity=self._guess_entity(normalized),
                    metric=metric_match.group(1) if metric_match else "",
                    date=self._guess_date(normalized),
                    category=self._guess_category(normalized),
                    reason="Fallback factual claim with named entity and date or measurable business context.",
                    search_query=self._build_search_query(normalized),
                )
            )
            if len(claims) >= max_claims:
                break
        return claims

    def _llm_extract(
        self,
        text: str,
        candidates: list[ExtractedClaim],
        max_claims: int,
    ) -> list[ExtractedClaim]:
        try:
            from openai import OpenAI

            client = OpenAI(api_key=self.openai_api_key)
            candidate_text = "\n".join(f"- {claim.claim}" for claim in candidates[:80])
            chunks = chunk_text(text, max_chars=5500)[:3]
            source_text = "\n\n".join(chunks)

            prompt = self._format_extraction_prompt(
                candidate_text=candidate_text,
                source_text=truncate(source_text, 15000),
                max_claims=max_claims,
            )
            response = client.chat.completions.create(
                model=self.model,
                temperature=0.1,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a precise claim extraction engine for fact-checking pipelines.",
                    },
                    {"role": "user", "content": prompt},
                ],
            )
            raw = response.choices[0].message.content or "[]"
            payload = parse_json_object(raw, [])
            claims = []
            for item in payload if isinstance(payload, list) else []:
                if not isinstance(item, dict) or not item.get("claim"):
                    continue
                claim_text = str(item.get("claim", "")).strip()
                if self._is_rejected_claim(claim_text) or (
                    self._claim_strength(claim_text) < 4 and not self._is_fallback_factual_claim(claim_text)
                ):
                    continue
                claims.append(
                    ExtractedClaim(
                        claim=claim_text,
                        entity=str(item.get("entity", "")).strip(),
                        metric=str(item.get("metric", "")).strip(),
                        date=str(item.get("date", "")).strip(),
                        category=str(item.get("category", "general")).strip() or "general",
                        reason=str(item.get("reason", "")).strip(),
                        search_query=str(item.get("search_query", "")).strip()
                        or self._build_search_query(str(item.get("claim", ""))),
                    )
                )
            return claims
        except Exception:
            return []

    def _format_extraction_prompt(self, candidate_text: str, source_text: str, max_claims: int) -> str:
        template = """
Extract factual claims that can be checked against live web sources.

Extract ONLY measurable factual claims containing percentages, statistics, financial numbers,
growth metrics, dates with business/market context, rankings, technical benchmark numbers,
or measurable real-world statements.

Return only a JSON array. Each item must have:
claim, entity, metric, date, category, reason, search_query

Rules:
- Preserve the exact original claim wording.
- Do not include vague opinions or purely promotional copy.
- Do not include citations, bibliography entries, author names, literature review text, related-work text, publication metadata, URLs-only lines, or references such as "Smith et al. (2020)".
- Every claim must contain a number, percentage, currency, ranking, measurable metric, or a named entity with a concrete date/year or founding/launch/growth/population context.
- Keep search_query concise and optimized for web search.
- Build search_query from the entity, metric, year/date, and key measurable phrase.
- Limit to the {max_claims} most check-worthy claims.

Regex candidates:
{candidate_text}

Document excerpt:
{source_text}
"""
        return template.format(candidate_text=candidate_text, source_text=source_text, max_claims=max_claims)

    def _dedupe(self, claims: list[ExtractedClaim], strict: bool = True) -> list[ExtractedClaim]:
        deduped: OrderedDict[str, ExtractedClaim] = OrderedDict()
        for claim in claims:
            if self._is_rejected_claim(claim.claim):
                continue
            if strict and self._claim_strength(claim.claim) < 4:
                continue
            if not strict and self._claim_strength(claim.claim) < 2 and not self._is_fallback_factual_claim(claim.claim):
                continue
            key = re.sub(r"\W+", " ", claim.claim.lower()).strip()[:180]
            if key and key not in deduped:
                if not claim.search_query:
                    claim.search_query = self._build_search_query(claim.claim)
                deduped[key] = claim
        return list(deduped.values())

    def _rank_by_strength(self, claims: list[ExtractedClaim]) -> list[ExtractedClaim]:
        return sorted(claims, key=lambda claim: self._claim_strength(claim.claim), reverse=True)

    def _claim_strength(self, sentence: str) -> int:
        if self._is_rejected_claim(sentence):
            return -10

        score = 0
        if re.search(r"\b\d+(?:\.\d+)?\s?%", sentence):
            score += 4
        if re.search(r"\b(?:19|20)\d{2}\b", sentence):
            score += 1
        if re.search(r"\$|USD|EUR|INR|revenue|profit|valuation|market cap|ARR|MRR", sentence, re.IGNORECASE):
            score += 4
        if re.search(r"\b\d+(?:\.\d+)?\s?(?:million|billion|trillion|crore|lakh|x|times)\b", sentence, re.IGNORECASE):
            score += 4
        if re.search(r"\b(?:top|ranked|rank|number\s+one|no\.\s*1|#\s*1)\b", sentence, re.IGNORECASE):
            score += 3
        if re.search(
            r"\b(?:increased|decreased|grew|declined|reduced|rose|fell|surpassed|reached|ranked|founded|launched|released|acquired)\b",
            sentence,
            re.IGNORECASE,
        ):
            score += 2
        if re.search(r"\b(?:fastest|largest|smallest|first|only|best|leading|most|least)\b", sentence, re.IGNORECASE):
            score += 1
        if any(term in sentence.lower() for term in MEASURABLE_CONTEXT):
            score += 2
        if self._is_fallback_factual_claim(sentence):
            score += 2
        if re.search(r"\b(?:study|paper|article|authors|research|literature|methodology|hypothesis)\b", sentence, re.IGNORECASE):
            score -= 3
        if len(sentence) > 240:
            score -= 1
        return score

    def _is_rejected_claim(self, sentence: str) -> bool:
        text = sentence.strip()
        lowered = text.lower()
        if not text:
            return True
        if self._contains_hindi(text):
            return True
        if self._looks_like_header_or_footer(text):
            return True
        if any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in REJECT_PATTERNS):
            return True
        if sum(len(re.findall(pattern, text, flags=re.IGNORECASE)) for pattern in CITATION_DENSITY_PATTERNS) >= 2:
            return True
        if lowered.startswith(("references", "bibliography", "works cited", "appendix", "acknowledgement")):
            return True
        if lowered.count("http") >= 1 and len(text.split()) < 8:
            return True
        if re.search(r"\bet\s+al\b", lowered):
            return True
        if re.search(r"\([12][0-9]{3}[a-z]?\)", text) and not any(term in lowered for term in MEASURABLE_CONTEXT):
            return True
        if not re.search(r"\d|%|\$|usd|eur|inr|million|billion|trillion|crore|lakh|rank|top|first|largest", lowered):
            return True
        return False

    def _is_fallback_factual_claim(self, sentence: str) -> bool:
        text = sentence.strip()
        lowered = text.lower()
        if self._contains_hindi(text) or self._looks_like_header_or_footer(text):
            return False
        if any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in REJECT_PATTERNS):
            return False
        has_named_entity = bool(re.search(r"\b[A-Z][A-Za-z0-9&.'-]{1,}(?:\s+[A-Z][A-Za-z0-9&.'-]{1,}){0,4}\b", text))
        has_year = bool(re.search(r"\b(?:19|20)\d{2}\b", text))
        has_number = bool(re.search(r"\d|%|\$|usd|eur|inr|million|billion|trillion|crore|lakh", lowered))
        has_context = any(term in lowered for term in FALLBACK_CONTEXT)
        has_action = bool(
            re.search(
                r"\b(?:is|was|were|has|had|reached|crossed|launched|founded|released|grew|increased|reported|announced|ranked)\b",
                lowered,
            )
        )
        if not has_named_entity or not has_action:
            return False
        return (has_year and has_context) or (has_number and has_context) or bool(
            re.search(r"\b[A-Z][A-Za-z0-9&.'-]+\s+was\s+founded\s+in\s+(?:19|20)\d{2}\b", text)
        )

    def _contains_hindi(self, text: str) -> bool:
        return bool(re.search(r"[\u0900-\u097F]", text))

    def _looks_like_header_or_footer(self, text: str) -> bool:
        lowered = text.lower().strip()
        if len(text.split()) <= 3:
            return True
        if re.fullmatch(r"(page\s*)?\d+\s*(of\s*\d+)?", lowered):
            return True
        if lowered in {"abstract", "introduction", "conclusion", "references", "table of contents"}:
            return True
        if re.fullmatch(r"[A-Z\s]{3,40}", text) and not re.search(r"\d|%|\$", text):
            return True
        return False

    def _remove_reference_sections(self, text: str) -> str:
        markers = [
            r"\n\s*references\s*\n",
            r"\n\s*bibliography\s*\n",
            r"\n\s*works cited\s*\n",
        ]
        cut = len(text)
        for marker in markers:
            match = re.search(marker, text, flags=re.IGNORECASE)
            if match:
                cut = min(cut, match.start())
        return text[:cut]

    def _guess_entity(self, sentence: str) -> str:
        match = re.match(r"([A-Z][A-Za-z0-9&.,' -]{2,80})\s+(?:is|was|has|had|reported|grew|increased)", sentence)
        if match:
            return match.group(1).strip(" ,.")
        return sentence.split(" by ")[0].split(" in ")[0][:80].strip(" ,.")

    def _guess_date(self, sentence: str) -> str:
        match = re.search(r"\b(?:19|20)\d{2}\b", sentence)
        return match.group(0) if match else ""

    def _guess_category(self, sentence: str) -> str:
        for category, pattern in CATEGORY_HINTS.items():
            if re.search(pattern, sentence, flags=re.IGNORECASE):
                return category
        return "general"

    def _build_search_query(self, claim: str) -> str:
        query = re.sub(r"\([^)]*\bet\s+al\.[^)]*\)", " ", claim, flags=re.IGNORECASE)
        query = re.sub(r"\[[0-9,\s-]+\]", " ", query)
        query = re.sub(r"[^\w\s%$.-]", " ", query)
        query = re.sub(r"\s+", " ", query).strip()
        return f"{query[:150]} official source latest data"
