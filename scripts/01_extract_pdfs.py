"""
Assignment 1A - Step 1 (part 1): PDF -> raw .txt extraction, page by page.

Domain: IT Helpdesk & Incident Resolution Bot (Enterprise ITSM / DevOps)
Sources (all free, open-license / public-domain, no login required):
  - NIST SP 800-61r2  : Computer Security Incident Handling Guide
  - NIST SP 800-40r4  : Guide to Enterprise Patch Management Planning
  - NIST SP 800-128   : Guide for Security-Focused Configuration Management
  - NIST SP 800-46r2  : Guide to Enterprise Telework, Remote Access, and BYOD (VPN) Security
  - NIST SP 800-63-3  : Digital Identity Guidelines (authentication / account lockout / MFA)
  - Ubuntu Server Guide (latest, Canonical, CC BY-SA 3.0) : Linux server administration

NIST Special Publications are U.S. government works and are in the public domain
(17 U.S.C. 105). The Ubuntu Server Guide is distributed by Canonical under
CC BY-SA 3.0. Both are legally redistributable for this educational exercise.

This script extracts text page-by-page from each PDF (one page = one
`pdfplumber` page.extract_text() call) and writes ONE raw .txt file per
source PDF into domain_corpus_raw/, with explicit page-boundary markers
("<<<PAGE n>>>") preserved so later steps can chunk the document into
paragraph-level units without losing provenance.

A MAX_PAGES_PER_PDF cap keeps the overall corpus (and therefore CPT
training time on a free T4) within a sane bound for an assignment-scale
run; the cap is applied to the *front matter + body*, skipping very long
back-matter (appendices/glossaries) that add little new domain language.
"""
import pathlib
import pdfplumber

PDF_DIR = pathlib.Path("pdfs")
OUT_DIR = pathlib.Path("domain_corpus_raw")
OUT_DIR.mkdir(exist_ok=True)

MAX_PAGES_PER_PDF = 70  # keep per-document length bounded for a T4-scale CPT run

def extract_pdf(pdf_path: pathlib.Path) -> tuple[str, int, int]:
    pages_text = []
    with pdfplumber.open(pdf_path) as pdf:
        total_pages = len(pdf.pages)
        n_pages = min(total_pages, MAX_PAGES_PER_PDF)
        for i in range(n_pages):
            page = pdf.pages[i]
            # default x_tolerance (3) merges adjacent-but-distinct words in this
            # PDF's font encoding (observed empirically: whole sentences lost all
            # spaces, e.g. "Ifwefindafile..."); x_tolerance=1 preserves real word
            # boundaries correctly across all 6 source PDFs.
            text = page.extract_text(x_tolerance=1) or ""
            pages_text.append(f"<<<PAGE {i + 1}>>>\n{text.strip()}")
    full_text = "\n\n".join(pages_text)
    return full_text, n_pages, total_pages

def main():
    pdf_files = sorted(PDF_DIR.glob("*.pdf"))
    print(f"Found {len(pdf_files)} source PDFs in {PDF_DIR}/\n")
    report = []
    for pdf_path in pdf_files:
        text, n_pages, total_pages = extract_pdf(pdf_path)
        out_path = OUT_DIR / (pdf_path.stem + ".txt")
        out_path.write_text(text, encoding="utf-8")
        n_chars = len(text)
        report.append((pdf_path.name, total_pages, n_pages, n_chars))
        print(f"  {pdf_path.name:55s} pages_total={total_pages:4d} pages_used={n_pages:3d} chars={n_chars:8d} -> {out_path}")

    print("\n=== Step 1a summary: raw extraction ===")
    print(f"{'file':55s} {'total_pages':>12s} {'pages_used':>11s} {'chars':>9s}")
    for name, total_pages, n_pages, n_chars in report:
        print(f"{name:55s} {total_pages:12d} {n_pages:11d} {n_chars:9d}")
    print(f"\nTotal raw documents (PDFs) extracted: {len(report)}")
    print(f"Total raw characters: {sum(r[3] for r in report):,}")

if __name__ == "__main__":
    main()
