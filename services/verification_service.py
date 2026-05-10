from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

from models.schemas import EvidenceSource, ExtractedClaim, VerificationResult, VerificationStatus
from services.search_service import SearchService
from utils.json_utils import parse_json_object
from utils.text import truncate


class VerificationService:
    _verification_cache: dict[tuple[str, str, int, str], VerificationResult] = {}
    _cache_lock = Lock()

    def __init__(
        self,
        openai_api_key: str = "",
        tavily_api_key: str = "",
        serpapi_api_key: str = "",
        model: str = "gpt-4o-mini",
    ) -> None:
        self.openai_api_key = openai_api_key
        self.model = model
        self.search_service = SearchService(tavily_api_key=tavily_api_key, serpapi_api_key=serpapi_api_key)

    def verify_claims(
        self,
        claims: list[ExtractedClaim],
        max_sources: int = 3,
        search_timeout: int = 10,
        max_workers: int = 5,
        progress_callback=None,
    ) -> list[VerificationResult]:
        if not claims:
            return []

        results: list[VerificationResult | None] = [None] * len(claims)
        workers = max(1, min(max_workers, len(claims)))

        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_map = {
                executor.submit(self._verify_one, claim, max_sources, search_timeout): idx
                for idx, claim in enumerate(claims)
            }
            completed = 0
            for future in as_completed(future_map):
                idx = future_map[future]
                completed += 1
                try:
                    results[idx] = future.result()
                except Exception as exc:
                    results[idx] = self._unknown_result(
                        claims[idx],
                        [],
                        f"Verification failed gracefully: {exc}",
                    )
                if progress_callback:
                    progress_callback(completed, len(claims), claims[idx].claim)

        return [result for result in results if result is not None]

    def _verify_one(self, claim: ExtractedClaim, max_sources: int, search_timeout: int) -> VerificationResult:
        if not self._is_strong_claim(claim.claim):
            return self._unknown_result(claim, [], "Skipped before web search because the claim was too weak or vague.")

        cache_key = (
            claim.claim.strip().lower(),
            (claim.search_query or claim.claim).strip().lower(),
            max_sources,
            self.model,
        )
        with self._cache_lock:
            if cache_key in self._verification_cache:
                return self._verification_cache[cache_key]

        sources = self.search_service.search(
            claim.search_query or claim.claim,
            max_results=max_sources,
            timeout=search_timeout,
        )
        result = self._verify_with_llm(claim, sources) if self.openai_api_key else self._unknown_result(claim, sources)

        with self._cache_lock:
            self._verification_cache[cache_key] = result
        return result

    def _verify_claims_sequential(
        self,
        claims: list[ExtractedClaim],
        max_sources: int,
        search_timeout: int,
        progress_callback=None,
    ) -> list[VerificationResult]:
        results = []
        for index, claim in enumerate(claims, start=1):
            if progress_callback:
                progress_callback(index, len(claims), claim.claim)
            results.append(self._verify_one(claim, max_sources=max_sources, search_timeout=search_timeout))
        return results

    def _verify_with_llm(self, claim: ExtractedClaim, sources: list[EvidenceSource]) -> VerificationResult:
        if not sources:
            return self._unknown_result(claim, sources, "No live web evidence was retrieved.")

        try:
            from openai import OpenAI

            evidence_text = "\n\n".join(
                [
                    f"Source {idx}\nTitle: {source.title}\nURL: {source.url}\n"
                    f"Credibility: {source.credibility}\nPublished: {source.published_date or 'unknown'}\n"
                    f"Snippet: {truncate(source.snippet, 900)}"
                    for idx, source in enumerate(sources, start=1)
                ]
            )
            prompt = self._format_verification_prompt(claim, evidence_text)
            client = OpenAI(api_key=self.openai_api_key)
            response = client.chat.completions.create(
                model=self.model,
                temperature=0,
                messages=[
                    {
                        "role": "system",
                        "content": "You verify claims against provided source evidence and return strict JSON.",
                    },
                    {"role": "user", "content": prompt},
                ],
            )
            raw = response.choices[0].message.content or "{}"
            payload = parse_json_object(raw, {})
            status = self._coerce_status(str(payload.get("status", "UNKNOWN")))
            confidence = int(float(payload.get("confidence", 0) or 0))
            confidence = max(0, min(100, confidence))
            if sources and confidence == 0:
                confidence = 35 if status == VerificationStatus.UNKNOWN else 55
            return VerificationResult(
                claim=claim,
                status=status,
                confidence=confidence,
                correct_fact=str(payload.get("correct_fact", "")).strip(),
                evidence_summary=str(payload.get("evidence_summary", "")).strip(),
                reasoning=str(payload.get("reasoning", "")).strip(),
                sources=sources,
            )
        except Exception as exc:
            return self._unknown_result(claim, sources, f"Verification failed gracefully: {exc}")

    def _format_verification_prompt(self, claim: ExtractedClaim, evidence_text: str) -> str:
        template = """
You are a rigorous fact-checking analyst. Verify the claim only using the evidence below.

Claim:
{claim_text}

Extracted metadata:
- entity: {entity}
- metric: {metric}
- date: {date}
- category: {category}

Evidence:
{evidence_text}

Return only one JSON object with:
status: one of VERIFIED, INACCURATE, FALSE, UNKNOWN
confidence: integer 0-100
correct_fact: concise corrected real fact for INACCURATE or FALSE, or empty string for VERIFIED/UNKNOWN
evidence_summary: 2-4 sentence summary citing source titles
reasoning: concise explanation of why the status was chosen

Classification policy:
- VERIFIED means the key entity, metric/date, and context match reliable evidence.
- INACCURATE means the claim is close but contains a wrong number, date, scope, or outdated framing.
- FALSE means reliable evidence directly contradicts the core claim.
- UNKNOWN means retrieved evidence is insufficient, weak, unrelated, or cannot verify the measurable part.
- Always provide a corrected real fact when source evidence supports one.
- Confidence should be 75-100 for strong evidence, 45-74 for partial or mixed evidence, 20-44 for weak evidence, and 0 only when no evidence exists.
"""
        values = {
            "claim_text": claim.claim,
            "entity": claim.entity,
            "metric": claim.metric,
            "date": claim.date,
            "category": claim.category,
            "evidence_text": evidence_text,
        }
        return template.format(**values)

    def _unknown_result(
        self,
        claim: ExtractedClaim,
        sources: list[EvidenceSource],
        message: str = "OpenAI API key is missing, so automated reasoning could not run.",
    ) -> VerificationResult:
        summary = message
        if sources:
            titles = ", ".join(source.title for source in sources[:3])
            summary = f"{message} Retrieved candidate sources: {titles}."
        return VerificationResult(
            claim=claim,
            status=VerificationStatus.UNKNOWN,
            confidence=0 if not sources else 30,
            correct_fact="",
            evidence_summary=summary,
            reasoning=message,
            sources=sources,
        )

    def _coerce_status(self, value: str) -> VerificationStatus:
        normalized = value.strip().upper().replace("_", " ")
        for status in VerificationStatus:
            if normalized == status.value:
                return status
        return VerificationStatus.UNKNOWN

    def _is_strong_claim(self, sentence: str) -> bool:
        if re.search(r"\bet\s+al\.|\([12][0-9]{3}[a-z]?\)|\bdoi\b|\barxiv\b", sentence, re.IGNORECASE):
            return False
        score = 0
        if re.search(r"\b\d+(?:\.\d+)?\s?%", sentence):
            score += 3
        if re.search(r"\b(?:19|20)\d{2}\b", sentence):
            score += 2
        if re.search(r"\$|USD|EUR|INR|revenue|profit|valuation|market cap|ARR|MRR", sentence, re.IGNORECASE):
            score += 3
        if re.search(r"\b\d+(?:\.\d+)?\s?(?:million|billion|trillion|crore|lakh|x|times)\b", sentence, re.IGNORECASE):
            score += 3
        if re.search(
            r"\b(?:increased|decreased|grew|declined|reduced|rose|fell|reached|ranked|founded|launched|released|acquired)\b",
            sentence,
            re.IGNORECASE,
        ):
            score += 2
        return score >= 2
