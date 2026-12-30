#!/bin/sh
# Double-click to start. It looks for a Python with a new enough window support and installs nothing.
cd "$(dirname "$0")" || exit 1
for python in /Library/Frameworks/Python.framework/Versions/Current/bin/python3 /usr/local/bin/python3 /opt/homebrew/bin/python3 "$(command -v python3)"
do
    # Apple's own python3 is left alone: where it is not installed, starting it opens an install window,
    # and where it is, its window support is too old.
    [ "$python" = /usr/bin/python3 ] && continue
    [ -x "$python" ] || continue
    if "$python" -c 'import sys, tkinter; sys.exit(sys.version_info < (3, 9) or tkinter.TkVersion < 8.6)' 2>/dev/null
    then
        exec "$python" -B -m nepse_helper
    fi
done
echo "The helper needs Python, and this Mac does not have one that it can use."
echo
echo "1. Open https://www.python.org/downloads/ in your browser."
echo "2. Download Python for macOS, open the file and follow it to the end."
echo "3. Then double-click 'Start the helper.command' again."
echo
echo "You can close this window."
