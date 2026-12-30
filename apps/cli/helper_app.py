"""Start the read-only helper in ``helper/`` and find the shares it saved.

The helper is a program of its own: it has its own window, uses only the
standard library and never imports the terminal (nor the terminal it). It reads
MeroShare and TMS on this computer. When the person presses "Use in my
terminal", it writes one file, :func:`shares_file`, which the terminal can start
a PAPER account from. No login and no key ever comes this way.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HELPER_DIR = Path(__file__).resolve().parents[2] / "helper"
UNSUPPORTED = "The helper works on macOS and Windows only."


def shares_file() -> Path:
    """Where the helper saves the shares (SHARES in helper/nepse_helper/helper.py)."""
    return Path.home() / "NEPSE Quant Helper" / "my shares.csv"


def saved_at() -> int:
    """When the shares were saved last, or 0."""
    try:
        return shares_file().stat().st_mtime_ns
    except OSError:
        return 0


def start() -> subprocess.Popen:
    """Open the helper's window. Its few words for a start that failed come on stdout."""
    if sys.platform not in ("darwin", "win32"):
        raise RuntimeError(UNSUPPORTED)
    if not (HELPER_DIR / "nepse_helper" / "__main__.py").exists():
        raise RuntimeError("The folder 'helper' is missing. Download the terminal again.")
    return subprocess.Popen(
        [sys.executable, "-B", "-m", "nepse_helper", "--from-terminal"],
        cwd=HELPER_DIR,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def run() -> str:
    """For the command line: open the helper, wait until it is closed, and say what to do next."""
    before = saved_at()
    try:
        process = start()
    except (RuntimeError, OSError) as exc:
        return str(exc)
    try:
        said = (process.communicate()[0] or "").strip()
    except KeyboardInterrupt:  # Control-C reaches the helper too: it logs out of TMS and closes
        process.wait()
        said = ""
    if said:
        return said
    if saved_at() != before:
        return f"Your shares are saved in: {shares_file()}\nIn the terminal's Account tab, press OPEN HELPER or paste this path at SEED to start a paper account from them."
    return "The helper is closed. Nothing was saved for the terminal."
