from __future__ import annotations

from collections import Counter
from html import escape
from pathlib import Path

import streamlit as st

from models.schemas import DocumentRun
from services.claim_extractor import ClaimExtractor
from services.pdf_processor import PDFProcessingError, PDFProcessor
from services.report_service import ReportService
from services.verification_service import VerificationService
from utils.config import get_config


st.set_page_config(page_title="Fact-Check Agent", layout="wide")


STATUS_COLORS = {
    "VERIFIED": "#16a34a",
    "INACCURATE": "#f59e0b",
    "FALSE": "#dc2626",
    "UNKNOWN": "#64748b",
}


def apply_simple_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --card: rgba(15, 23, 42, 0.72);
            --border: rgba(148, 163, 184, 0.22);
            --muted: #94a3b8;
            --text: #e5e7eb;
            --blue: #2563eb;
        }
        .stApp {
            background:
                radial-gradient(circle at 10% 0%, rgba(37, 99, 235, 0.20), transparent 28%),
                linear-gradient(135deg, #020617 0%, #0f172a 52%, #111827 100%);
        }
        .block-container {
            max-width: 1120px;
            padding-top: 2rem;
            padding-bottom: 2rem;
        }
        .app-header {
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 1.45rem 1.55rem;
            margin-bottom: 1rem;
            background: linear-gradient(180deg, rgba(15, 23, 42, 0.86), rgba(15, 23, 42, 0.62));
            box-shadow: 0 18px 46px rgba(2, 6, 23, 0.22);
        }
        .eyebrow {
            color: #93c5fd;
            font-size: .78rem;
            font-weight: 800;
            letter-spacing: .11em;
            text-transform: uppercase;
            margin-bottom: .35rem;
        }
        .app-header h1 {
            margin: 0;
            font-size: clamp(2.1rem, 4vw, 3.15rem);
            line-height: 1.05;
            letter-spacing: 0;
        }
        .app-header p {
            margin: .65rem 0 0;
            color: var(--muted);
            max-width: 760px;
            font-size: 1rem;
        }
        .feature-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: .75rem;
            margin: 1rem 0 1.15rem;
        }
        .feature-card, .upload-panel, .summary-card {
            border: 1px solid var(--border);
            border-radius: 12px;
            background: var(--card);
            backdrop-filter: blur(16px);
        }
        .feature-card {
            padding: .9rem 1rem;
            min-height: 92px;
        }
        .feature-card strong { display: block; color: var(--text); margin-bottom: .25rem; }
        .feature-card span { color: var(--muted); font-size: .9rem; }
        .upload-panel {
            padding: 1rem 1.1rem 1.15rem;
            margin: .85rem 0 1.25rem;
        }
        .section-label {
            font-size: .84rem;
            font-weight: 800;
            letter-spacing: .06em;
            text-transform: uppercase;
            color: #bfdbfe;
            margin-bottom: .25rem;
        }
        .helper-copy {
            color: var(--muted);
            margin-bottom: .9rem;
            font-size: .94rem;
        }
        .summary-grid {
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: .75rem;
            margin: 1rem 0 1.1rem;
        }
        .summary-card {
            padding: .9rem .95rem;
        }
        .summary-card .label {
            color: var(--muted);
            font-size: .76rem;
            text-transform: uppercase;
            letter-spacing: .08em;
        }
        .summary-card .value {
            font-size: 1.55rem;
            font-weight: 850;
            margin-top: .18rem;
        }
        .table-shell {
            border: 1px solid var(--border);
            border-radius: 12px;
            overflow-x: auto;
            background: rgba(15, 23, 42, 0.62);
            margin-top: .5rem;
        }
        table.fact-table {
            width: 100%;
            border-collapse: collapse;
            font-size: .92rem;
            min-width: 1040px;
        }
        table.fact-table th, table.fact-table td {
            border-bottom: 1px solid rgba(148, 163, 184, 0.28);
            padding: .82rem .78rem;
            vertical-align: top;
        }
        table.fact-table th {
            text-align: left;
            background: rgba(37, 99, 235, 0.14);
            color: #dbeafe;
            font-size: .78rem;
            letter-spacing: .04em;
            text-transform: uppercase;
        }
        .status-pill {
            display: inline-block;
            border-radius: 999px;
            color: white;
            padding: .22rem .62rem;
            font-size: .76rem;
            font-weight: 700;
            white-space: nowrap;
        }
        .correct-fact {
            color: #e5e7eb;
            font-weight: 650;
        }
        .confidence-track {
            min-width: 96px;
        }
        .confidence-bar {
            width: 100%;
            height: 7px;
            background: rgba(148, 163, 184, 0.25);
            border-radius: 999px;
            overflow: hidden;
            margin-top: .32rem;
        }
        .confidence-fill {
            height: 100%;
            border-radius: 999px;
        }
        .source-list a {
            display: block;
            margin-bottom: .25rem;
            word-break: break-word;
            color: #93c5fd;
            text-decoration: none;
        }
        .source-list a:hover { text-decoration: underline; }
        .footer {
            color: var(--muted);
            text-align: center;
            padding: 1.4rem 0 .2rem;
            font-size: .86rem;
        }
        div.stButton > button {
            font-weight: 800;
            border-radius: 10px;
            min-height: 2.8rem;
        }
        div.stDownloadButton > button {
            border-radius: 10px;
            font-weight: 750;
        }
        @media (max-width: 820px) {
            .feature-grid, .summary-grid { grid-template-columns: 1fr; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def cached_extract_pdf_text(pdf_bytes: bytes, max_mb: int, max_pages: int | None) -> tuple[str, int]:
    processor = PDFProcessor(max_mb=max_mb)
    return processor.extract_text(pdf_bytes, max_pages=max_pages)


def render_raw_candidate_debug() -> None:
    candidates = st.session_state.get("raw_candidate_claims", [])
    with st.expander("Show extracted raw candidate claims"):
        if candidates:
            for index, claim in enumerate(candidates, start=1):
                st.write(f"{index}. {claim}")
        else:
            st.caption("Run a fact check to see extracted candidate claims.")


def render_header() -> None:
    st.markdown(
        """
        <div class="app-header">
            <div class="eyebrow">Automated PDF Claim Verification</div>
            <h1>Fact-Check Agent</h1>
            <p>Upload a marketing or research PDF to identify outdated or false claims.<br>
            Each claim is checked against live web evidence and summarized in a downloadable report.</p>
        </div>
        <div class="feature-grid">
            <div class="feature-card"><strong>Extract factual claims</strong><span>Find measurable statistics, dates, financial figures, and technical numbers.</span></div>
            <div class="feature-card"><strong>Verify with live web data</strong><span>Search trusted web sources and compare evidence against each claim.</span></div>
            <div class="feature-card"><strong>Generate evidence-backed reports</strong><span>Export a clean PDF report with status, correction, confidence, and sources.</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_example_section() -> None:
    st.markdown(
        """
        <div class="upload-panel">
            <div class="section-label">Test Document Guidance</div>
            <div class="helper-copy">Best test documents include PDFs with statistics, dates, financial figures, or technical claims.</div>
            <div class="helper-copy">For faster results, scan fewer pages and fewer claims.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_summary_cards(run: DocumentRun) -> None:
    counts = Counter(result.status.value for result in run.results)
    total = len(run.results)
    avg_confidence = round(sum(result.confidence for result in run.results) / max(total, 1))
    cards = [
        ("Total claims", total),
        ("Verified", counts.get("VERIFIED", 0)),
        ("Inaccurate", counts.get("INACCURATE", 0)),
        ("False", counts.get("FALSE", 0)),
        ("Avg confidence", f"{avg_confidence}%"),
    ]
    html = ['<div class="summary-grid">']
    for label, value in cards:
        html.append(f'<div class="summary-card"><div class="label">{escape(str(label))}</div><div class="value">{escape(str(value))}</div></div>')
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)


def render_results_table(run: DocumentRun) -> None:
    rows = []
    for result in run.results:
        status = result.status.value
        color = STATUS_COLORS.get(status, "#64748b")
        sources = "".join(
            f'<a href="{escape(source.url)}" target="_blank">{escape(source.title or source.url)}</a>'
            for source in result.sources
        )
        confidence = max(0, min(100, int(result.confidence)))
        correct_fact = result.correct_fact or ("No correction needed." if status == "VERIFIED" else "")
        rows.append(
            "<tr>"
            f"<td>{escape(result.claim.claim)}</td>"
            f'<td><span class="status-pill" style="background:{color}">{escape(status)}</span></td>'
            f'<td class="correct-fact">{escape(correct_fact)}</td>'
            f'<td><div class="confidence-track"><strong>{confidence}%</strong><div class="confidence-bar"><div class="confidence-fill" style="width:{confidence}%;background:{color}"></div></div></div></td>'
            f'<td class="source-list">{sources}</td>'
            f"<td>{escape(result.evidence_summary or '')}</td>"
            "</tr>"
        )

    st.markdown(
        """
        <div class="table-shell">
        <table class="fact-table">
            <thead>
                <tr>
                    <th>Original Claim</th>
                    <th>Status</th>
                    <th>Correct Fact</th>
                    <th>Confidence</th>
                    <th>Sources</th>
                    <th>Evidence Summary</th>
                </tr>
            </thead>
            <tbody>
        """
        + "\n".join(rows)
        + """
            </tbody>
        </table>
        </div>
        """,
        unsafe_allow_html=True,
    )


def validate_configuration(config) -> bool:
    missing = []
    if not config.openai_api_key:
        missing.append("OPENAI_API_KEY")
    if not config.tavily_api_key:
        missing.append("TAVILY_API_KEY")

    if missing:
        st.warning("Add " + ", ".join(missing) + " to your .env file, then restart the app.")
        return False
    return True


def run_fact_check(uploaded_file, pages_to_scan: str, max_claims: int, config) -> DocumentRun | None:
    if uploaded_file is None:
        st.warning("Upload a PDF to begin.")
        return None
    if not validate_configuration(config):
        return None

    max_pages = None if pages_to_scan == "All" else int(pages_to_scan)
    progress = st.progress(0, text="Extracting text from PDF...")
    status = st.empty()

    try:
        processor = PDFProcessor(max_mb=config.max_pdf_mb)
        pdf_bytes = processor.validate(uploaded_file, uploaded_file.name)
        text, scanned_pages = cached_extract_pdf_text(pdf_bytes, config.max_pdf_mb, max_pages)
        progress.progress(25, text="Identifying factual claims...")
        status.info(f"Scanned {scanned_pages} page(s). Extracting statistics, dates, financial figures, technical figures, and percentages.")

        extractor = ClaimExtractor(openai_api_key=config.openai_api_key, model=config.openai_model)
        claims = extractor.extract(text, max_claims=max_claims)
        st.session_state["raw_candidate_claims"] = [claim.claim for claim in claims]
        if not claims:
            st.warning(
                "No measurable factual claims found. Try a PDF containing statistics, dates, financial figures, or technical claims."
            )
            return None

        progress.progress(45, text="Searching live web sources...")
        verifier = VerificationService(
            openai_api_key=config.openai_api_key,
            tavily_api_key=config.tavily_api_key,
            serpapi_api_key=config.serpapi_api_key,
            model=config.openai_model,
        )

        def update_progress(done: int, total: int, _claim: str) -> None:
            progress.progress(45 + int(done / max(total, 1) * 45), text=f"Comparing evidence for claim {done}/{total}...")

        results = verifier.verify_claims(
            claims,
            max_sources=3,
            search_timeout=10,
            progress_callback=update_progress,
        )

        progress.progress(95, text="Preparing final report...")
        run = DocumentRun(
            filename=uploaded_file.name,
            text_chars=len(text),
            claims_found=len(claims),
            results=results,
        )
        progress.progress(100, text="Fact check complete.")
        status.success(f"Verified {len(results)} extracted claim(s).")
        st.session_state["run"] = run
        return run
    except PDFProcessingError as exc:
        st.error(str(exc))
    except Exception as exc:
        st.error(f"Fact check failed: {exc}")
    return None


def main() -> None:
    apply_simple_styles()
    render_header()
    render_example_section()
    config = get_config()

    with st.container(border=True):
        st.markdown('<div class="section-label">Upload and Run</div>', unsafe_allow_html=True)
        st.caption("Each claim is checked against live web evidence.")
        uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])

        col1, col2, col3 = st.columns([1, 1, 1])
        with col1:
            pages_to_scan = st.selectbox("Pages to scan", ["5", "8", "15", "All"], index=1)
        with col2:
            max_claims = st.slider("Maximum claims", min_value=5, max_value=30, value=10, step=5)
        with col3:
            st.write("")
            st.write("")
            run_clicked = st.button("Run Fact Check", type="primary", width="stretch")

        render_raw_candidate_debug()

    run = st.session_state.get("run")
    if run_clicked:
        run = run_fact_check(uploaded_file, pages_to_scan, max_claims, config)

    if run:
        render_summary_cards(run)
        st.markdown("### Results Table")
        render_results_table(run)

        report_service = ReportService()
        safe_name = Path(run.filename).stem.replace(" ", "_")
        st.download_button(
            "Download Report",
            report_service.to_pdf_bytes(run),
            file_name=f"{safe_name}_fact_check_report.pdf",
            mime="application/pdf",
            width="content",
        )

    st.markdown(
        '<div class="footer">Built for automated fact-checking assessment | PDF Claim Verification</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
