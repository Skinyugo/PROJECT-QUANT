"""Inline the engine and the data/model bundle into one self-contained page: app/index.html."""
from pathlib import Path
app = Path(__file__).resolve().parents[1] / "app"
html = (app / "app.html").read_text()
html = html.replace("/*__ENGINE__*/", (app / "engine.js").read_text())
html = html.replace("/*__BUNDLE__*/null", (app / "bundle.json").read_text().replace("</", "<\\/"))
(app / "index.html").write_text(html)
print("app/index.html", round(len(html) / 1e6, 2), "MB")
