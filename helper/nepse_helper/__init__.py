"""A small read-only helper for NEPSE Quant. Start reading at gate.py."""

VERSION = "0.1"


class Stop(Exception):
    """The helper stops here. The text is shown to the person as it is, so it
    must never hold a password, a key or what a website answered."""

    def __init__(self, text, status=0):
        super().__init__(text)
        self.status = status
        self.wrong_login = False  # True when a site said no to this user name and password
