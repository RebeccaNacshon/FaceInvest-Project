"""Render the Markdown tutorial as a simple, readable PDF without extra packages."""

from pathlib import Path
import argparse
import textwrap


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "faceinvest_learning_guide.md"
DESTINATION = ROOT / "docs" / "faceinvest_learning_guide.pdf"


def escape_pdf(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def pdf_lines(markdown: str) -> list[tuple[str, str]]:
    """Turn Markdown into labelled lines; labels control font and spacing."""
    lines: list[tuple[str, str]] = []
    in_code_block = False
    for raw_line in markdown.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("```"):
            in_code_block = not in_code_block
            continue
        if not stripped:
            lines.append(("", "space"))
            continue
        if in_code_block or raw_line.startswith("    "):
            style, width, content = "code", 80, raw_line.strip()
        elif stripped.startswith("# "):
            style, width, content = "title", 48, stripped[2:]
        elif stripped.startswith("## "):
            style, width, content = "heading", 64, stripped[3:]
        elif stripped.startswith("### "):
            style, width, content = "subheading", 70, stripped[4:]
        elif stripped.startswith("- "):
            style, width, content = "body", 76, "- " + stripped[2:]
        else:
            style, width, content = "body", 82, stripped
        for wrapped in textwrap.wrap(content, width=width, break_long_words=False) or [""]:
            lines.append((wrapped, style))
    return lines


def page_stream(lines: list[tuple[str, str]], page_number: int) -> str:
    commands = ["BT", "/F1 9 Tf", "48 798 Td"]
    for text, style in lines:
        if style == "space":
            commands.append("0 -8 Td")
            continue
        font, size, leading = {
            "title": ("F2", 20, 28),
            "heading": ("F2", 14, 21),
            "subheading": ("F2", 11, 17),
            "code": ("F3", 8.5, 12),
            "body": ("F1", 9.5, 14),
        }[style]
        commands.extend([f"/{font} {size} Tf", f"({escape_pdf(text)}) Tj", f"0 -{leading} Td"])
    commands.extend(["/F1 8 Tf", f"(FaceInvest incremental tutorial | Page {page_number}) Tj", "ET"])
    return "\n".join(commands)


def write_pdf(source: Path, destination: Path) -> None:
    # Keep headings with following content when possible; 45 visual lines fit A4.
    all_lines = pdf_lines(source.read_text(encoding="utf-8"))
    pages = [all_lines[index:index + 45] for index in range(0, len(all_lines), 45)]
    objects: list[str] = ["<< /Type /Catalog /Pages 2 0 R >>", ""]
    page_ids: list[int] = []
    for index, page in enumerate(pages):
        page_id = 3 + index * 2
        content_id = page_id + 1
        page_ids.append(page_id)
        stream = page_stream(page, index + 1)
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
            f"/Resources << /Font << /F1 {3 + len(pages) * 2} 0 R "
            f"/F2 {4 + len(pages) * 2} 0 R /F3 {5 + len(pages) * 2} 0 R >> >> "
            f"/Contents {content_id} 0 R >>"
        )
        objects.append(f"<< /Length {len(stream.encode('latin-1', 'replace'))} >>\nstream\n{stream}\nendstream")
    objects[1] = "<< /Type /Pages /Kids [" + " ".join(f"{item} 0 R" for item in page_ids) + f"] /Count {len(pages)} >>"
    objects.extend([
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>",
    ])
    output = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, obj in enumerate(objects, start=1):
        offsets.append(len(output))
        output.extend(f"{number} 0 obj\n{obj}\nendobj\n".encode("latin-1", "replace"))
    xref = len(output)
    output.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    output.extend("".join(f"{offset:010d} 00000 n \n" for offset in offsets[1:]).encode())
    output.extend(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    destination.write_bytes(output)


parser = argparse.ArgumentParser(description="Render a FaceInvest Markdown guide as a PDF.")
parser.add_argument("source", nargs="?", type=Path, default=SOURCE)
parser.add_argument("destination", nargs="?", type=Path, default=DESTINATION)
args = parser.parse_args()

write_pdf(args.source, args.destination)
print(f"Created {args.destination}")
