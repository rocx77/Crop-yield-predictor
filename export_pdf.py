import sys
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
from reportlab.lib import utils
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_LEFT


def md_to_paragraphs(md_text: str):
	lines = md_text.splitlines()
	paras = []
	buf = []
	for line in lines:
		if line.strip() == "":
			if buf:
				paras.append("<br/>".join(buf))
				buf = []
			continue
		# Very small subset of markdown to HTML-like
		if line.startswith("# "):
			paras.append(f"<b><font size=16>{line[2:].strip()}</font></b>")
		elif line.startswith("## "):
			paras.append(f"<b><font size=13>{line[3:].strip()}</font></b>")
		elif line.startswith("- "):
			buf.append("• " + line[2:].strip())
		else:
			buf.append(line)
	if buf:
		paras.append("<br/>".join(buf))
	return paras


def export(md_path: str, pdf_path: str):
	with open(md_path, "r", encoding="utf-8") as f:
		md = f.read()

	doc = SimpleDocTemplate(pdf_path, pagesize=A4,
		leftMargin=2*cm, rightMargin=2*cm, topMargin=2*cm, bottomMargin=2*cm)
	styles = getSampleStyleSheet()
	style = ParagraphStyle(
		name='Body',
		parent=styles['Normal'],
		fontName='Helvetica',
		fontSize=10.5,
		leading=14,
		alignment=TA_LEFT,
	)

	flow = []
	for para in md_to_paragraphs(md):
		flow.append(Paragraph(para, style))
		flow.append(Spacer(1, 8))

	doc.build(flow)
	print(f"Exported PDF: {pdf_path}")


def main():
	if len(sys.argv) < 3:
		print("Usage: python export_pdf.py <input.md> <output.pdf>")
		sys.exit(1)
	export(sys.argv[1], sys.argv[2])


if __name__ == "__main__":
	main()


