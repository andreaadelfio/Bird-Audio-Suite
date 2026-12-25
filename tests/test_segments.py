"""docs/assets/app.js: a clip's segments, JSON that anyone may write, reach the page only as numbers."""
import json
import re
import subprocess
from pathlib import Path

APP = Path(__file__).resolve().parent.parent / "docs" / "assets" / "app.js"


def test_segments_are_numbers() -> None:
    source = re.search(r"function clipSegments\(clip\) \{.*?\n\}", APP.read_text(encoding="utf-8"), re.S).group()
    segments = [[1, "2.5", 0.9], [0, 3, '"><iframe srcdoc=x>'], "abc", None]
    script = f"{source}\nconsole.log(JSON.stringify([{json.dumps(segments)}, null, '<b>'].map((segments) => clipSegments({{ segments }}))))"
    out = subprocess.run(["node", "-e", script], check=True, capture_output=True, text=True).stdout
    assert json.loads(out) == [[[1, 2.5, 0.9], [0, 3, 0]], [], []]
