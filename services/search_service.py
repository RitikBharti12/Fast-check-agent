from __future__ import annotations

import os
from threading import Lock
from urllib.parse import urlparse

import requests

from models.schemas import EvidenceSource
from utils.text import truncate


HIGH_TRUST_DOMAINS = (
    ".gov",
    ".edu",
    ".int",
    "sec.gov",
    "who.int",
    "worldbank.org",
    "imf.org",
    "oecd.org",
    "un.org",
    "europa.eu",
    "nist.gov",
    "census.gov",
    "bls.gov",
    "federalreserve.gov",
    "openai.com",
    "microsoft.com",
    "google.com",
    "amazon.com",
    "apple.com",
    "nvidia.com",
    "statista.com",
    "datareportal.com",
    "ourworldindata.org",
    "pewresearch.org",
    "mckinsey.com",
    "gartner.com",
    "idc.com",
    "reuters.com",
    "apnews.com",
    "bbc.com",
    "bloomberg.com",
    "economist.com",
    "ft.com",
)

LOW_TRUST_DOMAINS = (
    "medium.com",
    "substack.com",
    "reddit.com",
    "quora.com",
    "pinterest.com",
    "slideshare.net",
    "scribd.com",
    "researchgate.net",
    "academia.edu",
)


class SearchService:
    _cache: dict[tuple[str, int, str], list[EvidenceSource]] = {}
    _cache_lock = Lock()

    def __init__(self, tavily_api_key: str = "", serpapi_api_key: str = "") -> None:
        self.tavily_api_key = tavily_api_key or os.getenv("TAVILY_API_KEY", "")
        self.serpapi_api_key = serpapi_api_key or os.getenv("SERPAPI_API_KEY", "")

    def search(self, query: str, max_results: int = 5, timeout: int = 10) -> list[EvidenceSource]:
        cache_key = (query.strip().lower(), max_results, "tavily" if self.tavily_api_key else "serpapi")
        with self._cache_lock:
            if cache_key in self._cache:
                return self._cache[cache_key]

        if self.tavily_api_key:
            sources = self._search_tavily(query, max_results, timeout=timeout)
            if sources:
                with self._cache_lock:
                    self._cache[cache_key] = sources
                return sources
        if self.serpapi_api_key:
            sources = self._search_serpapi(query, max_results, timeout=timeout)
            with self._cache_lock:
                self._cache[cache_key] = sources
            return sources
        with self._cache_lock:
            self._cache[cache_key] = []
        return []

    def _search_tavily(self, query: str, max_results: int, timeout: int) -> list[EvidenceSource]:
        try:
            response = requests.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": self.tavily_api_key,
                    "query": query,
                    "search_depth": "advanced",
                    "include_answer": True,
                    "include_raw_content": False,
                    "max_results": max(max_results * 3, 8),
                },
                timeout=timeout,
            )
            response.raise_for_status()
            data = response.json()
            results = data.get("results", [])
            answer = data.get("answer", "")
            sources = [self._source_from_tavily(item) for item in results]
            sources = self._filter_and_rank_sources(sources)
            if answer and sources:
                sources[0].snippet = f"{truncate(answer, 700)}\n\n{sources[0].snippet}"
            return sources[:max_results]
        except Exception:
            return []

    def _source_from_tavily(self, item: dict) -> EvidenceSource:
        url = str(item.get("url", ""))
        return EvidenceSource(
            title=str(item.get("title", "Untitled source")),
            url=url,
            snippet=truncate(str(item.get("content", "")), 1000),
            score=float(item.get("score", 0.0) or 0.0),
            published_date=str(item.get("published_date", "") or ""),
            credibility=self._credibility(url),
        )

    def _search_serpapi(self, query: str, max_results: int, timeout: int) -> list[EvidenceSource]:
        try:
            response = requests.get(
                "https://serpapi.com/search.json",
                params={"q": query, "api_key": self.serpapi_api_key, "num": max_results},
                timeout=timeout,
            )
            response.raise_for_status()
            data = response.json()
            organic = data.get("organic_results", [])[: max(max_results * 3, 8)]
            sources = [
                EvidenceSource(
                    title=str(item.get("title", "Untitled source")),
                    url=str(item.get("link", "")),
                    snippet=truncate(str(item.get("snippet", "")), 1000),
                    score=0.5,
                    published_date=str(item.get("date", "") or ""),
                    credibility=self._credibility(str(item.get("link", ""))),
                )
                for item in organic
                if item.get("link")
            ]
            return self._filter_and_rank_sources(sources)[:max_results]
        except Exception:
            return []

    def _filter_and_rank_sources(self, sources: list[EvidenceSource]) -> list[EvidenceSource]:
        filtered = []
        for source in sources:
            if not source.url:
                continue
            hostname = (urlparse(source.url).hostname or "").lower().removeprefix("www.")
            if any(hostname.endswith(domain) or domain in hostname for domain in LOW_TRUST_DOMAINS):
                continue
            if source.url.lower().split("?")[0].endswith(".pdf") and source.credibility != "high":
                continue
            if not source.snippet.strip():
                continue
            filtered.append(source)

        return sorted(
            filtered,
            key=lambda item: (
                item.credibility == "high",
                not item.url.lower().split("?")[0].endswith(".pdf"),
                item.score,
            ),
            reverse=True,
        )

    def _credibility(self, url: str) -> str:
        hostname = urlparse(url).hostname or ""
        hostname = hostname.lower().removeprefix("www.")
        if any(hostname.endswith(domain) or domain in hostname for domain in HIGH_TRUST_DOMAINS):
            return "high"
        if any(hostname.endswith(domain) or domain in hostname for domain in LOW_TRUST_DOMAINS):
            return "low"
        return "standard"
