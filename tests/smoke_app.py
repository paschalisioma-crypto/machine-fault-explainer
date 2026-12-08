"""Headless end-to-end run of the Streamlit app in offline mode (used by CI)."""
import os
import sys

from streamlit.testing.v1 import AppTest

os.environ.pop("GEMINI_API_KEY", None)
APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")

at = AppTest.from_file(APP, default_timeout=60).run()
assert not at.exception, at.exception


def click(label):
    [b for b in at.button if b.label == label][0].click().run()
    assert not at.exception, at.exception


click("Press losing a phase")
click("Analyse and start troubleshooting")
first = [m.value for m in at.markdown if m.value.startswith("**Next check")]
assert first and "fuse" in first[0].lower(), first
click("Looks OK")
click("Fault found")
assert at.success and "contactor" in at.success[0].value.lower(), [s.value for s in at.success]
assert any(b.label.startswith("📄 Download work order") for b in at.get("download_button")), "no PDF button"
assert any(m.label == "Machines tracked" and m.value == "6" for m in at.metric), "forecast tab failed"
print("smoke test passed")
sys.exit(0)
