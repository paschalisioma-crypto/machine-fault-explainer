"""Open the live app in a real (headless) browser, press the wake button if the free
Streamlit host has put it to sleep, and fail if the app does not load.

A plain curl cannot do this: a sleeping app answers with a redirect loop and a
"wake it back up" button that only a browser can press."""
import sys

from playwright.sync_api import sync_playwright

URL = "https://machine-fault-explainer.streamlit.app/"

with sync_playwright() as p:
    page = p.chromium.launch().new_page()
    page.goto(URL, timeout=90_000)
    page.wait_for_timeout(8_000)
    wake = page.get_by_role("button", name="Yes, get this app back up!")
    if wake.count():
        print("App was asleep: waking it")
        wake.click()
        page.wait_for_timeout(5_000)
    app = page.frame_locator("iframe[title='streamlitApp']")
    try:
        app.get_by_text("Machine Fault Explainer").first.wait_for(timeout=180_000)
    except Exception as exc:
        print(f"App did not load: {exc}")
        sys.exit(1)
    print("App is up")
