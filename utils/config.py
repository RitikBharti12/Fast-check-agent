from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class AppConfig:
    openai_api_key: str = ""
    tavily_api_key: str = ""
    serpapi_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    sqlite_path: str = "reports/fact_checks.sqlite3"
    max_pdf_mb: int = 50
    max_claims: int = 10
    search_results_per_claim: int = 3


def get_config() -> AppConfig:
    return AppConfig(
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        tavily_api_key=os.getenv("TAVILY_API_KEY", ""),
        serpapi_api_key=os.getenv("SERPAPI_API_KEY", ""),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        sqlite_path=os.getenv("SQLITE_PATH", "reports/fact_checks.sqlite3"),
        max_pdf_mb=int(os.getenv("MAX_PDF_MB", "50")),
        max_claims=int(os.getenv("MAX_CLAIMS", "10")),
        search_results_per_claim=int(os.getenv("SEARCH_RESULTS_PER_CLAIM", "3")),
    )
