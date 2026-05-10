from __future__ import annotations

import io

from models.schemas import DocumentRun


class ReportService:
    def to_pdf_bytes(self, run: DocumentRun) -> bytes:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import inch
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=letter, rightMargin=44, leftMargin=44, topMargin=44, bottomMargin=44)
        styles = getSampleStyleSheet()
        styles.add(ParagraphStyle(name="Small", fontSize=8, leading=10))
        styles.add(ParagraphStyle(name="Status", fontSize=9, leading=11, textColor=colors.HexColor("#111827")))

        story = [
            Paragraph("Fact-Check Agent Verification Report", styles["Title"]),
            Paragraph(f"Document: {run.filename}", styles["Normal"]),
            Paragraph(f"Generated: {run.created_at}", styles["Normal"]),
            Spacer(1, 0.18 * inch),
        ]

        story.append(Spacer(1, 0.24 * inch))

        for idx, result in enumerate(run.results, start=1):
            story.append(Paragraph(f"{idx}. {result.claim.claim}", styles["Heading3"]))
            story.append(Paragraph(f"Status: {result.status.value} | Confidence: {result.confidence}%", styles["Status"]))
            if result.correct_fact:
                story.append(Paragraph(f"Correct fact: {result.correct_fact}", styles["Normal"]))
            story.append(Paragraph(f"Evidence: {result.evidence_summary}", styles["Normal"]))
            for source in result.sources[:5]:
                story.append(Paragraph(f"Source: {source.title} - {source.url}", styles["Small"]))
            story.append(Spacer(1, 0.16 * inch))

        doc.build(story)
        buffer.seek(0)
        return buffer.read()
