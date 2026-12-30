"""Build the helper's download: exactly the committed files of helper/, and the licence.

    python3 scripts/ops/build_helper_zip.py NEPSE-Quant-Helper.zip

``git archive`` keeps the start file runnable on a Mac and gives the Windows one
Windows line ends (helper/.gitattributes). Links to files of the terminal are
made full addresses, because those files are not in the download.
"""

from __future__ import annotations

import io
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FOLDER = "NEPSE-Quant-Helper/"
SITE = "https://github.com/nlethetech/nepse-quant-terminal/blob/main/"


def build(commit: str = "HEAD") -> bytes:
    made = subprocess.run(["git", "archive", "--format=zip", f"--prefix={FOLDER}", f"{commit}:helper"],
                          cwd=ROOT, check=True, capture_output=True).stdout
    licence = subprocess.run(["git", "show", f"{commit}:LICENSE"], cwd=ROOT, check=True, capture_output=True).stdout
    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(made)) as old, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as new:
        for item in old.infolist():
            data = old.read(item)
            if item.filename == FOLDER + "README.md":
                data = data.replace(b"](../LICENSE)", b"](LICENSE)").replace(b"](../README.md)", f"]({SITE}README.md)".encode())
            new.writestr(item, data)
        new.writestr(FOLDER + "LICENSE", licence)
    return out.getvalue()


if __name__ == "__main__":
    Path(sys.argv[1]).write_bytes(build())
