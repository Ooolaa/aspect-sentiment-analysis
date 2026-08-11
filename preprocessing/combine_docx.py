"""
combine_docx.py
Combines multiple .docx files into a single output document.
Requires: pip install python-docx
"""

from docx import Document
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import copy
import os


def add_page_break(doc):
    """Insert a page break between documents."""
    paragraph = doc.add_paragraph()
    run = paragraph.add_run()
    br = OxmlElement("w:br")
    br.set(qn("w:type"), "page")
    run._r.append(br)


def combine_docx_files(input_files: list[str], output_file: str) -> None:
    """
    Merge a list of .docx files into one document.

    Args:
        input_files: Ordered list of .docx file paths to combine.
        output_file: Path for the merged output .docx file.
    """
    if not input_files:
        raise ValueError("No input files provided.")

    # Start with the first document as the base
    base_doc = Document(input_files[0])
    print(f"[1/{len(input_files)}] Loaded base: {input_files[0]}")

    for idx, filepath in enumerate(input_files[1:], start=2):
        if not os.path.exists(filepath):
            print(f"  WARNING: File not found, skipping — {filepath}")
            continue

        # Add a page break before each appended document
        add_page_break(base_doc)

        src_doc = Document(filepath)
        print(f"[{idx}/{len(input_files)}] Appending:  {filepath}")

        # Copy every block-level element from the source into the base document
        for element in src_doc.element.body:
            # Skip the final <w:sectPr> of the source (page layout of last section)
            if element.tag == qn("w:sectPr"):
                continue
            imported = copy.deepcopy(element)
            base_doc.element.body.append(imported)

    base_doc.save(output_file)
    print(f"\n✅ Done! Combined file saved to: {output_file}")


# ── Configuration ────────────────────────────────────────────────────────────

INPUT_FILES = [
    "brooking_part01.docx",
    "brooking_part02.docx",
    "brooking_part03.docx",
    "brooking_part04.docx",
    "brooking_part05.docx",
    "brooking_part06.docx",
    "brooking_part07.docx",
    "brooking_part08.docx",
    "brooking_part09.docx",
    "brooking_part10.docx",
    "brooking_part11.docx",
    "brooking_part12.docx",
    "brooking_part13.docx",
    "brooking_part14.docx",
    "brooking_part15.docx",
    "brooking_part16.docx",
    "brooking_part17.docx",
    "brooking_part18.docx",
    "brooking_part19.docx",
]

OUTPUT_FILE = "brooking_combined.docx"

# ── Run ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    combine_docx_files(INPUT_FILES, OUTPUT_FILE)