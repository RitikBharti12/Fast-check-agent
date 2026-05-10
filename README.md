# Fact-Check Agent

A simple Streamlit app for the assessment workflow:

1. Upload a PDF.
2. Extract factual claims: statistics, dates, financial figures, technical figures, and percentages.
3. Verify each extracted claim using live web data.
4. Show `VERIFIED`, `INACCURATE`, `FALSE`, or `UNKNOWN`.
5. Show corrected real facts for inaccurate or false claims.
6. Show source links.
7. Download a PDF report.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Add keys to `.env`:

```bash
OPENAI_API_KEY=sk-your-key
TAVILY_API_KEY=tvly-your-key
```

Run:

```bash
python -m streamlit run app.py
```

## Deployment

Deploy on Streamlit Cloud with:

- Repository root: `fact-check-agent`
- Main file: `app.py`
- Secrets:

```toml
OPENAI_API_KEY = "sk-your-key"
TAVILY_API_KEY = "tvly-your-key"
```

## Project Structure

```text
app.py
requirements.txt
.env.example
models/schemas.py
services/claim_extractor.py
services/pdf_processor.py
services/search_service.py
services/verification_service.py
services/report_service.py
utils/config.py
utils/json_utils.py
utils/text.py
```

The app is optimized for trap PDFs with fake, outdated, or manipulated statistics. It rejects citations, bibliography entries, author/year references, and vague academic text before web search. It scans the first 8 pages by default, verifies the top 10 strongest measurable claims, uses Tavily live search, and keeps source links in the results and report.

# Fast-check-agent
