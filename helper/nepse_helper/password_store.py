"""Logins the person ticked to keep, and the NEPSE Quant key, in the computer's own store.

macOS: Keychain (system_mac.py). Windows: Credential Manager (system_windows.py).
Nothing here writes a file or starts another program, so no password is ever
part of a command line.
"""

import json

from .system import here

MEROSHARE = "MeroShare login"
TMS = "TMS login"
KEY = "NEPSE Quant key"
NAMES = (MEROSHARE, TMS, KEY)


def _store():
    return here.Store()


def save(name, value):
    _store().save(name, json.dumps(value).encode())


def load(name):
    """What was saved under this name, or None."""
    secret = _store().load(name)
    return None if secret is None else json.loads(secret)


def delete(name):
    _store().delete(name)
