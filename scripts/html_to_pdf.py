import sys
from playwright.sync_api import sync_playwright

html_path, pdf_path = sys.argv[1], sys.argv[2]
url = "file:///" + html_path.replace("\\", "/")

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page()
    page.goto(url, wait_until="networkidle")
    page.pdf(path=pdf_path, format="A4", print_background=True, margin={"top": "0.5in", "bottom": "0.5in", "left": "0.4in", "right": "0.4in"})
    browser.close()

print("Saved:", pdf_path)
