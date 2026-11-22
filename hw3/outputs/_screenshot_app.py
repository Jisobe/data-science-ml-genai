
import sys
from playwright.sync_api import sync_playwright
url, out, wait_text = sys.argv[1:4]
with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page(viewport={"width": 1400, "height": 1000})
    page.goto(url)
    page.get_by_text(wait_text).first.wait_for(timeout=300_000)
    page.wait_for_timeout(1500)
    page.screenshot(path=out, full_page=True)
    browser.close()
