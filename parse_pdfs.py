import os
try:
    import fitz
except ImportError:
    import subprocess
    subprocess.check_call([os.sys.executable, "-m", "pip", "install", "PyMuPDF"])
    import fitz

def extract(pdf, out):
    if not os.path.exists(pdf):
        print(f"File {pdf} not found")
        return
    try:
        doc = fitz.open(pdf)
        text = "\n".join([page.get_text() for page in doc])
        with open(out, 'w', encoding='utf-8') as f:
            f.write(text)
        print(f"Extracted {pdf} to {out}")
    except Exception as e:
        print(f"Error extracting {pdf}: {e}")

extract('Die_Rev.pdf', 'die_rev_text.txt')
extract('capston_review..pdf', 'capston_review_text.txt')
