"""Picks the one file with everything that differs between a Mac and Windows."""

import sys

if sys.platform == "darwin":
    from . import system_mac as here
elif sys.platform == "win32":
    from . import system_windows as here
else:
    raise ImportError("The helper works on macOS and Windows only.")

__all__ = ["here"]
