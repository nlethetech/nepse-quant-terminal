"""The list of everything the helper may ask of a website.

MeroShare and NEPSE Quant: every request goes through request() below, which
sends nothing unless the exact site, method and address are in ALLOWED.

TMS: the login page opens in a browser window (tms_window.py). Every request
of that window is held until tms_allows() below says yes. Before login it says
yes to loading the page and to one login for each press of the person. After
login it says yes to the past trades, then to logging out. If TMS does not
understand how the helper asks, TMS's own screen of past trades may load, to
see how it asks. That screen can only read, and it cannot order anything. The window has no way to the internet of its own, only the Tunnel
below, which is a part of this program and ends with it.

No address here places, changes or cancels an order, applies for an IPO, or
changes anything in MeroShare. MeroShare asks for its reading pages with POST,
so two of its POST lines are reads. The third is login.
"""

import http.client
import json
import re
import socket
import ssl
import threading
from pathlib import Path
from urllib.parse import urlsplit

from . import VERSION, Stop

HOSTS = {"MeroShare": "webbackend.cdsc.com.np", "NEPSE Quant": "nepsequant.com"}

ALLOWED = (
    # site, method, address, what it is for
    ("MeroShare", "GET", "/api/meroShare/capital/", "list of DPs, needed to log in"),
    ("MeroShare", "POST", "/api/meroShare/auth/", "login"),
    ("MeroShare", "GET", "/api/meroShare/ownDetail/", "two account numbers that MeroShare's next two pages ask for"),
    ("MeroShare", "POST", "/api/meroShareView/myTransaction/", "read the transaction history"),
    ("MeroShare", "POST", "/api/myPurchase/waccReport/", "read the average cost report"),
    ("NEPSE Quant", "POST", "/api/cli/helper/pair", "connect: the code and the email address the person typed"),
    ("NEPSE Quant", "POST", "/api/cli/helper/pair/yes", "connect: the person said that the account is theirs"),
    ("NEPSE Quant", "POST", "/api/cli/holdings/import/preview-bundle", "send what was shown"),
    ("NEPSE Quant", "POST", "/api/cli/holdings/import/confirm", "save what was sent"),
)

TMS_LOGIN = "/tmsapi/authApi/authenticate"

# TMS. Which of the three applies is decided by how far the window has come.
TMS_BEFORE_LOGIN = (  # the login page itself, and the person pressing Login
    ("GET", r"/(?!tmsapi/).*"),
    ("GET", r"/tmsapi/(?!.*(order|fund|withdraw|transfer|payment)).*"),
    ("POST", TMS_LOGIN),
)
# The login page takes its layout from other websites. The window reaches none of them: the helper answers
# these addresses itself, with its own copy of the first (Bootstrap 4.0.0, MIT licence, unchanged) and with an
# empty sheet for the others. Only where
# TMS's own pages may load.
TMS_LAYOUT = "https://maxcdn.bootstrapcdn.com/bootstrap/4.0.0/css/bootstrap.min.css"
TMS_LAYOUT_FILE = "bootstrap.min.css"
TMS_EMPTY = (
    "https://fonts.googleapis.com/css", "https://fonts.googleapis.com/icon",
    "https://cdnjs.cloudflare.com/ajax/libs/OwlCarousel2/2.3.3/assets/owl.carousel.min.css",
    "https://cdnjs.cloudflare.com/ajax/libs/highcharts/6.1.1/css/highcharts.css",
    "https://cdnjs.cloudflare.com/ajax/libs/flag-icon-css/3.3.0/css/flag-icon.min.css",
    "https://unpkg.com/ngx-bootstrap/datepicker/bs-datepicker.css",
)
TMS_TRADES = "/tmsapi/orderTradeApi/tradebook-history/client/%s?fromDate=%s&toDate=%s"
TMS_PAST = r"/tmsapi/orderTradeApi/tradebook-history/client/[0-9]+"
# What may stand behind the question mark: dates, which page of the list, how it is sorted. Nothing else.
TMS_WORDS = (r"(?:(?:fromDate|toDate|startDate|endDate)=[0-9](?:[0-9TZ:./-]|%20|%2B){7,40}"
             r"|(?:page|size|limit|offset|pageNo|pageNumber|pageSize|pageIndex)=[0-9]{0,5}"
             r"|(?:sort|sortBy|sortOrder|sortDir|orderBy|direction)=[a-z0-9_.,-]{0,40})")
# The first and the last day have to be there, each exactly once. Without them the answer could be only a part.
TMS_BOTH_DAYS = "".join(r"(?=(?:[^&]*&)*(?:%s)=)(?!(?:[^&]*&)*(?:%s)=[^&]*&(?:[^&]*&)*(?:%s)=)" % (day, day, day)
                        for day in ("fromDate|startDate", "toDate|endDate"))
TMS_READING = (("GET", TMS_PAST + r"\?" + TMS_BOTH_DAYS + TMS_WORDS + "(?:&" + TMS_WORDS + ")*"),)
TMS_MOST_TRIES = 3  # so often the past trades are asked for in one login, at most
# TMS's own screen of past trades, only when TMS did not understand the helper's own question. It is stopped when it
# asks for the trades: the helper looks at how it asks, and then asks the same way itself under TMS_READING.
TMS_HISTORY = "/tms/me/trade-book-history"
# What that screen may load, one by one. Everything else is stopped and written into the list of addresses.
TMS_FILE = r"[a-z0-9_.-]+\.(?:js|css|json|woff2?|ttf|otf|eot|svg|png|jpe?g|gif|ico)(?:\?[a-z0-9_.=-]{0,40})?"
TMS_SCREEN = (
    ("GET", TMS_HISTORY),
    ("GET", "/" + TMS_FILE),  # the program of the page, in pieces
    ("GET", r"/assets/(?:[a-z0-9_.-]+/)*" + TMS_FILE),
    ("GET", r"/tmsapi/systemoptions(?:/(?:cached/)?(?-i:[A-Z][A-Z0-9_]{0,60}))?"),
    ("GET", "/tmsapi/user/frlist"),
    ("GET", "/tmsapi/member/memberCode"),
    ("GET", "/tmsapi/security-qa/configured"),
    ("GET", "/tmsapi/notification/count/[0-9]+"),
    ("GET", "/tmsapi/dashboard/businessDate"),
    ("GET", "/tmsapi/dnaApi/exchange/sessionCheck"),
    ("GET", "/tmsapi/markettypes/currentSession"),
)
TMS_LOGOUT = "/tmsapi/authApi/authenticate/logout"  # where the Log Out button of TMS goes, with nothing in it
TMS_LEAVING = (("POST", TMS_LOGOUT),)
TMS_LEAVING_BY_HAND = TMS_SCREEN + TMS_LEAVING  # when TMS did not confirm the logout and the person presses Logout there

# Off at every start. While it is off, nothing goes to NEPSE Quant but the two
# connecting lines, and those only while the person is connecting the helper.
sending_is_on = False
connecting = False
CONNECTING = ("/api/cli/helper/pair", "/api/cli/helper/pair/yes")

LARGEST_ANSWER = 10_000_000


class NotAllowed(Exception):
    """Something asked for a request that is not on the list. Nothing was sent."""


def check(site, method, address):
    if (site, method, address) not in [rule[:3] for rule in ALLOWED]:
        raise NotAllowed("Not on the list of allowed requests. Nothing was sent.")
    if site == "NEPSE Quant" and not (connecting if address in CONNECTING else sending_is_on):
        raise NotAllowed("Sending is switched off. Nothing was sent.")


def not_proven(site):
    """For a certificate problem: what it means and what to do."""
    return ("This computer could not make sure that it is really talking to %s, so nothing was sent. Check that the "
            "computer's date and time are right, and try on another internet connection." % site)


def tms_host(broker):
    if not re.fullmatch(r"[0-9]{2,3}", broker):
        raise Stop("The broker number is two or three digits, for example 05 or 19.")
    return "tms%s.nepsetms.com.np" % broker


def tms_allows(rules, host, method, url):
    """May the TMS window send this? Only to the chosen broker's own address."""
    if not url.startswith("https://%s/" % host):
        return False
    parts = urlsplit(url)
    address = parts.path + ("?" + parts.query if parts.query else "")
    if ".." in address or "#" in url or ";" in parts.path or "%" in parts.path or "//" in parts.path:
        return False
    return any(method == m and re.fullmatch(pattern, address, 0 if m == "POST" else re.IGNORECASE) for m, pattern in rules)


def tms_answer_here(rules, method, url):
    """The style that the helper itself gives for this address, or None. Such a request goes nowhere."""
    if rules not in (TMS_BEFORE_LOGIN, TMS_SCREEN, TMS_LEAVING_BY_HAND) or method != "GET":
        return None
    if url == TMS_LAYOUT:
        return (Path(__file__).parent / TMS_LAYOUT_FILE).read_bytes()
    return b"" if url.split("?")[0] in TMS_EMPTY else None


def _reach(host):
    return socket.create_connection((host, 443), timeout=20)


class Tunnel:
    """The TMS window's only way out. It carries the window's encrypted requests to the broker's address.

    The browser forgets to hold requests when the helper ends by force. This way
    out ends in the same moment, so nothing can slip through then. It is open to
    this computer only, and leads to the broker's website and nowhere else."""

    def __init__(self, host):
        self.host, self.closed, self.lines, self.lock = host, False, [], threading.Lock()
        self.door = socket.create_server(("127.0.0.1", 0))
        self.door.settimeout(0.3)
        self.port = self.door.getsockname()[1]
        threading.Thread(target=self._wait, daemon=True).start()

    def _wait(self):
        while not self.closed:
            try:
                threading.Thread(target=self._serve, args=(self.door.accept()[0],), daemon=True).start()
            except OSError:  # nobody came yet, or the door is closed
                pass

    def _keep(self, line):
        with self.lock:
            self.lines.append(line)
            if self.closed:
                line.close()

    def _serve(self, window):
        self._keep(window)
        try:
            window.settimeout(30)
            asked = b""
            while b"\r\n\r\n" not in asked and len(asked) < 10_000:
                more = window.recv(4096)
                if not more:
                    return
                asked += more
            if asked.split(b"\r\n")[0] != b"CONNECT %s:443 HTTP/1.1" % self.host.encode():
                window.sendall(b"HTTP/1.1 403 Not allowed\r\n\r\n")
                return
            broker = _reach(self.host)
            self._keep(broker)
            window.sendall(b"HTTP/1.1 200 OK\r\n\r\n")
            for line in (window, broker):
                line.settimeout(None)
            threading.Thread(target=self._carry, args=(broker, window), daemon=True).start()
            self._carry(window, broker)
        except OSError:
            pass
        finally:
            self._hang_up(window)

    def _carry(self, one, other):
        try:
            while not self.closed:
                piece = one.recv(1 << 16)
                if not piece or self.closed:
                    break
                other.sendall(piece)
        except OSError:
            pass
        self._hang_up(one)
        self._hang_up(other)

    @staticmethod
    def _hang_up(line):
        try:
            line.shutdown(socket.SHUT_RDWR)  # also wakes the thread that reads from it
        except OSError:
            pass
        line.close()

    def close(self):
        with self.lock:
            self.closed = True
        self.door.close()
        for line in self.lines:
            self._hang_up(line)


def _connect(host):
    return http.client.HTTPSConnection(host, timeout=30, context=ssl.create_default_context())


def request(site, method, address, body=None, token=None):
    """Send one allowed request, once. Returns (answer headers, answer).

    It says honestly what it is (User-Agent), follows no redirects and never
    tries again. Any answer but a plain success stops the helper."""
    check(site, method, address)
    headers = {"User-Agent": "nepse-readonly-helper/" + VERSION, "Accept": "application/json"}
    if token:
        headers["Authorization"] = token
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    connection = _connect(HOSTS[site])
    try:
        connection.request(method, address, body=data, headers=headers)
        answer = connection.getresponse()
        content = answer.read(LARGEST_ANSWER + 1)
    except ssl.SSLCertVerificationError:
        raise Stop(not_proven(site) + " If you use the Python from python.org, open its folder in Applications and "
                   "double-click 'Install Certificates.command' once.") from None
    except (OSError, http.client.HTTPException):
        raise Stop("No proper answer from %s. Check your internet and try later." % site) from None
    finally:
        connection.close()
    status = answer.status
    if status == 401:
        raise Stop("%s did not accept the login or key." % site, status)
    if status == 403:
        raise Stop("%s refused this program (403). The helper does not try to get round that." % site, status)
    if status != 200:
        raise Stop("%s gave an answer the helper does not expect (%d)." % (site, status), status)
    try:
        if len(content) > LARGEST_ANSWER:
            raise ValueError
        return answer.headers, json.loads(content)
    except ValueError:
        raise Stop("%s answered with something the helper does not know. The site may have changed." % site) from None
