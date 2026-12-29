"""Build the M9 technical report PDF from the markdown source."""

from __future__ import annotations

from pathlib import Path

from fpdf import FPDF

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "M9_technical_report.md"
OUTPUT = ROOT / "docs" / "M9_technical_report.pdf"
FONT_CANDIDATES = (
    Path(r"C:\Windows\Fonts\arial.ttf"),
    Path(r"C:\Windows\Fonts\calibri.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
)


class ReportPDF(FPDF):
    def footer(self) -> None:
        self.set_y(-15)
        self.set_font(self.font_family, size=9)
        self.cell(0, 10, f"DroneGuard AI technical report  |  page {self.page_no()}", align="C")


def _font_path() -> Path | None:
    for path in FONT_CANDIDATES:
        if path.is_file():
            return path
    return None


def build() -> Path:
    pdf = ReportPDF()
    pdf.set_auto_page_break(auto=True, margin=18)
    font_path = _font_path()
    if font_path is not None:
        pdf.add_font("ReportFont", fname=str(font_path))
        family = "ReportFont"
    else:
        family = "Helvetica"
    pdf.add_page()
    pdf.set_font(family, size=12)

    def write_block(text: str, size: int, height: float) -> None:
        pdf.set_x(pdf.l_margin)
        pdf.set_font(family, size=size)
        pdf.multi_cell(pdf.epw, height, text)

    for raw_line in SOURCE.read_text(encoding="utf-8").splitlines():
        line = raw_line.rstrip()
        if not line:
            pdf.ln(4)
            continue
        if set(line) <= {"|", "-", " "}:
            continue
        if line.startswith("# "):
            write_block(line[2:], 18, 10)
            pdf.ln(2)
            continue
        if line.startswith("## "):
            pdf.ln(2)
            write_block(line[3:], 14, 8)
            pdf.ln(1)
            continue
        if line.startswith("|"):
            write_block(line.replace("|", " ").strip(), 10, 6)
            continue
        text = line[2:] if line.startswith("- ") else line
        write_block(text, 12, 6)
    pdf.set_font(family, size=12)
    pdf.output(str(OUTPUT))
    return OUTPUT


if __name__ == "__main__":
    print(build())
