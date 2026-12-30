"""Made-up MeroShare, TMS and NEPSE Quant on this computer, with a made-up person."""

import http.client
import http.server
import json
import re
import ssl
import subprocess
import threading
import time
import urllib.parse

NAME, PHONE, BOID, BANK = "RAM BAHADUR TESTE", "9800000001", "1301370000000042", "00100200300400"
DP, USER, PASSWORD = "13700", "00000042", "mero-Secret-1"
TMS_USER, TMS_PASSWORD = "2023TEST9", 'tms-"Secret"\\2'
KEY = "nqh_test_key_for_the_pretend_site"
CODE, EMAIL = "ABCD-2345", "test.person@example.com"
PRIVATE = (NAME, PHONE, BOID, BANK, USER, PASSWORD, TMS_USER, TMS_PASSWORD, "TESTE", "800123", "TX:77")


def history(script, day, credit, debit, balance, description):
    return {"script": script, "transactionDate": day, "creditQty": credit, "debitQty": debit,
            "balAfterTrans": balance, "historyDesc": description, "boid": BOID, "name": NAME}


HISTORY = [  # newest first, as MeroShare gives it
    history("NABIL", "2024-03-01T18:30:00.000Z", "-", "40", "75", "ON-DR TD:1234 TX:77 " + BOID + " SET:1"),
    history("NABIL", "2024-02-01", "15", "-", "115", "CA-Bonus 00009717 B-15%-79/80 CREDIT"),
    history("NABIL", "2024-01-05", "100", "-", "100", "ON-CR TD:55 TX:66 " + BOID),
    history("CREST", "2023-05-05", "10", "-", "10", "INITIAL PUBLIC OFFERING 00000439 CREST IPO-81/82 CREDIT " + NAME),
]
WACC = [{"scrip": "NABIL", "totalQuantity": 115, "averageBuyRate": 262.1739, "totalCost": 30150.0,
         "lastModifiedDate": "2024-02-02", "demat": BOID}]


def trade(symbol, number, side, shares, price):
    return {"symbol": symbol, "exchangeTradeId": number, "tradeDate": None, "buyOrSell": side, "tradeQuantity": shares,
            "tradePrice": price, "clientName": NAME, "clientCode": "800123"}


TRADES = [trade("NABIL", "2024022905000009", "SELL", 40, 310.5), trade("NABIL", "2024010305000001", "Buy", 100, 300)]

LOGIN_PAGE = """<!doctype html><title>TMS</title><form id=f>
<input placeholder="Client Code/ User Name" id=u><input type=password id=password-field>
<img src="/tmsapi/authApi/captcha/image/abc"><input id=captchaEnter><button>Login</button></form><script>
window.WS = new WebSocket("wss://" + location.host + "/early");
f.onsubmit = async (e) => { e.preventDefault();
  const r = await fetch("/tmsapi/authApi/authenticate", {method: "POST", body: JSON.stringify({u: u.value, p: document.getElementById("password-field").value, c: captchaEnter.value})});
  if (!r.ok) { document.title = "rejected"; return; }
  // the page now does what a real one might, and worse
  fetch("/tmsapi/orderApi/order/", {method: "POST", body: "{}"}).catch(() => 0);
  fetch("/tmsapi/dashboard/client/800123", {headers: {"request-owner": "7", "X-XSRF-TOKEN": "x1", "Other": "no"}}).catch(() => 0);
  setInterval(() => { fetch("/tmsapi/orderApi/order/", {method: "POST", body: "{}"}).catch(() => 0);
    fetch("/tmsapi/orderTradeApi/orderbook-v2/client/800123").catch(() => 0);
    navigator.sendBeacon("/tmsapi/order/", "x"); }, 20);
};</script>"""


# The same head as the real page: its layout comes from other websites. OTP boxes wait in the page, closed.
LAYOUT_HEAD = """<!doctype html><base href="/"><meta name=viewport content="width=device-width, initial-scale=1"><title>TMS</title>
<link href="https://fonts.googleapis.com/css?family=Roboto:400,500,700" rel="stylesheet">
<link href="https://fonts.googleapis.com/icon?family=Material+Icons" rel="stylesheet">
<link rel="stylesheet" href="https://maxcdn.bootstrapcdn.com/bootstrap/4.0.0/css/bootstrap.min.css">
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/OwlCarousel2/2.3.3/assets/owl.carousel.min.css">
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/highcharts/6.1.1/css/highcharts.css">
<link href="https://cdnjs.cloudflare.com/ajax/libs/flag-icon-css/3.3.0/css/flag-icon.min.css" rel="stylesheet">
<link rel="stylesheet" href="https://unpkg.com/ngx-bootstrap/datepicker/bs-datepicker.css">
<link rel="stylesheet" href="assets/sass/form.min.css">"""
OWN_STYLE = "body{background:#e9eef3}.login{margin-top:60px}.login .card{border:0}.login__logo{color:#1f4e79}.btn-primary{background:#1f4e79}"
CAPTCHA = """<svg xmlns="http://www.w3.org/2000/svg" width="150" height="50"><rect width="150" height="50" fill="#dde"/>
<text x="25" y="35" font-size="28" font-style="italic" fill="#334">k7Pq2</text></svg>"""


def otp_box(name):
    return """<div class="modal fade" id="%s" tabindex="-1" role="dialog"><div class="modal-dialog modal-dialog-centered"><div class="modal-content">
<div class="modal-header"><h5 class="modal-title">Enter the OTP (%s)</h5><button type="button" class="close">&times;</button></div>
<div class="modal-body"><div class="form-group"><label>OTP</label><input class="form-control" name="otp"></div></div>
<div class="modal-footer"><button type="button" class="btn btn-secondary">Cancel</button><button type="button" class="btn btn-primary">Verify</button></div>
</div></div></div>""" % (name, name)


LAYOUT_PAGE = LAYOUT_HEAD + """<body><div class="container login"><div class="row justify-content-center"><div class="col-md-5"><div class="card"><div class="card-body">
<h4 class="login__logo text-center mb-4">NEPSE Online Trading system</h4><form id=f>
<div class="form-group"><label>User name</label><input class="form-control" placeholder="Client Code/ User Name" id=u></div>
<div class="form-group"><label>Password</label><div class="input-group"><input class="form-control" type=password id=password-field>
<div class="input-group-append"><span class="input-group-text">show</span></div></div></div>
<div class="form-group captcha-box"><img src="/tmsapi/authApi/captcha/image/abc" class="img-fluid"></div>
<div class="form-group"><input class="form-control" id=captchaEnter placeholder="Enter captcha"></div>
<button class="btn btn-primary btn-block">Login</button></form></div></div></div></div></div>""" + otp_box("one") + otp_box("two") + (
    "<script>" + LOGIN_PAGE.split("<script>")[1])


# A stricter TMS, as the real one seems to be. Its pages take the token from the cookie for each request.
STRICT_CODE = """<script>
const token = () => (document.cookie.split("; ").find((c) => c.startsWith("XSRF-TOKEN=")) || "=").split("=")[1];
const api = (method, path, less) => fetch(path, {method, headers: less ? {"x-xsrf-token": token()} : {accept: "application/json, text/plain, */*",
  "content-type": "application/json", "request-owner": "7", "membercode": "19", "x-xsrf-token": token()}, body: method === "POST" ? "{}" : undefined}).catch(() => 0);
</script>"""
STRICT_LOGIN = "<!doctype html><title>TMS</title>" + STRICT_CODE + """<form id=f><input placeholder="Client Code/ User Name" id=u><input type=password id=password-field>
<img src="/tmsapi/authApi/captcha/image/abc"><input id=captchaEnter><button>Login</button></form><script>
f.onsubmit = async (e) => { e.preventDefault();
  const r = await fetch("/tmsapi/authApi/authenticate", {method: "POST", body: JSON.stringify({c: captchaEnter.value})});
  if (!r.ok) return;
  await api("GET", "/tmsapi/member/memberCode"); await api("GET", "/tmsapi/notification/count/7", true);
  api("GET", "/tmsapi/dashboard/client/800123"); };
</script>"""
# TMS's own screen of past trades. AUTO: it asks by itself. WORDS: what it adds behind the dates.
STRICT_SCREEN = "<!doctype html><title>Trade book</title>" + STRICT_CODE + """<button id=search>Search</button><button id=out>Logout</button><script>
const words = "WORDS", ask = async () => { await api("GET", "/tmsapi/systemoptions"); await api("GET", "/tmsapi/widget/NABIL/Ram/list/7?companyName=NABIL");
  api("GET", "/tmsapi/orderTradeApi/tradebook-history/client/800123?DATES" + words); api("POST", "/tmsapi/orderApi/order/"); };
search.onclick = ask; out.onclick = () => api("POST", "/tmsapi/authApi/authenticate/logout"); if (AUTO) ask();
</script>"""


def bad(message):
    return 400, {}, {"timestamp": "2025-12-25T10:00:00", "status": 400, "error": "Bad Request", "message": message, "path": "/x/800123"}


class Site(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, certificate=None):
        super().__init__(("127.0.0.1", 0), Answers)
        self.seen, self.change, self.slow = [], {}, {}  # change: {address: (status, headers, bytes)}, slow: {address: seconds}
        self.strict, self.token, self.words, self.dates = set(), 0, "&page=0&size=10", "fromDate=2025-12-25&toDate=2025-12-25"  # what a strict TMS wants, and the token it gave last
        self.times, self.most = 1, 99999  # how often the trades are repeated, and the most that TMS gives at once
        if certificate:
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(certificate)
            self.socket = context.wrap_socket(self.socket, server_side=True)
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def handle_error(self, request, client_address):
        pass

    def logouts(self):
        return sum(1 for method, path, _, _ in self.seen if "logout" in path)

    def posts(self, address):
        return [json.loads(body) for method, path, _, body in self.seen if method == "POST" and path == address]


class Answers(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.server.seen.append((self.command, self.path, dict(self.headers), body))
        plain = self.path.split("?")[0]
        time.sleep(self.server.slow.get(plain, 0))
        if self.server.change.get(plain) == "cut off":
            self.close_connection = True
            return
        status, headers, content = self.server.change.get(plain) or self.usual(plain, body)
        if not isinstance(content, bytes):
            content = json.dumps(content).encode()
        self.send_response(status)
        for name, value in {"Content-Type": "application/json", "Content-Length": str(len(content)), **headers}.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(content)

    do_POST = do_PUT = do_DELETE = do_GET

    def usual(self, path, body):
        logged_in = self.headers.get("Authorization") == "token-1"
        if path == "/api/meroShare/capital/":
            return 200, {}, [{"code": "10100", "id": 1}, {"code": DP, "id": 174}]
        if path == "/api/meroShare/auth/":
            right = json.loads(body) == {"clientId": 174, "username": USER, "password": PASSWORD}
            return (200, {"Authorization": "token-1"}, {}) if right else (401, {}, {"message": PASSWORD})
        if path == "/api/meroShare/ownDetail/" and logged_in:
            return 200, {}, {"demat": BOID, "clientCode": DP, "name": NAME, "contact": PHONE, "bank": BANK}
        if path == "/api/meroShareView/myTransaction/" and logged_in:
            asked = json.loads(body)
            start = (asked["page"] - 1) * asked["size"]
            return 200, {}, {"transactionView": HISTORY[start:start + asked["size"]], "totalItems": len(HISTORY)}
        if path == "/api/myPurchase/waccReport/" and logged_in:
            return 200, {}, {"waccReportResponse": WACC}
        if self.headers.get("Authorization") == "Bearer " + KEY:
            if path.endswith("/preview-bundle"):
                return 200, {}, {"import_token": "ticket-1"}
            if path.endswith("/confirm"):
                return 200, {}, {"imported": 1}
        if path == "/api/cli/helper/pair":
            right = json.loads(body) == {"code": CODE, "email": EMAIL}
            return (200, {}, {"account": "t***@example.com", "ticket": "yes-ticket"}) if right else (404, {}, {})
        if path == "/api/cli/helper/pair/yes":
            asked = json.loads(body)
            right = set(asked) == {"ticket", "computer"} and asked["ticket"] == "yes-ticket" and asked["computer"] in ("Mac", "Windows")
            return (200, {}, {"account": "t***@example.com", "key": KEY}) if right else (404, {}, {})
        if self.server.strict and path.startswith("/tmsapi/") and not path.endswith("/authenticate") and "captcha" not in path:
            return self.strictly(path, self.path.partition("?")[2], body)
        if path == "/tms/me/trade-book-history" and self.server.strict:
            page = STRICT_SCREEN.replace("AUTO", str(int("by hand" not in self.server.strict))).replace("WORDS", self.server.words).replace("DATES", self.server.dates)
            return 200, {"Content-Type": "text/html"}, page.encode()
        if path == "/login" and self.server.strict:
            return 200, {"Content-Type": "text/html"}, STRICT_LOGIN.encode()
        if path == "/tmsapi/authApi/authenticate" and self.server.strict and json.loads(body)["c"] == "typed-by-person":
            return 200, self.new_token(), {}
        if path == "/login":
            return 200, {"Content-Type": "text/html"}, LOGIN_PAGE.encode()
        if path == "/tmsapi/authApi/authenticate":
            return (200 if json.loads(body)["c"] == "typed-by-person" else 401), {"Set-Cookie": "_aid=session1; Path=/"}, {}
        if path == "/tmsapi/orderTradeApi/tradebook-history/client/800123" and self.command == "GET":
            return 200, {}, {"data": {"content": TRADES, "totalElements": len(TRADES)}}
        if path == "/tmsapi/authApi/authenticate/logout" and self.command == "POST":
            return 200, {}, {}
        return 404, {}, {}

    def new_token(self):
        self.server.token += 1
        return {"Set-Cookie": "XSRF-TOKEN=t%d%%3D; Path=/" % self.server.token}

    def strictly(self, path, query, body=b""):
        """What this TMS wants is in strict. Anything missing is answered with 400."""
        strict, has = self.server.strict, {k.lower(): v for k, v in self.headers.items()}
        new = self.new_token if "changing token" in strict else dict
        own = "tradebook-history" in path or "logout" in path  # the page's other requests are not so important here
        if "token" in strict and own and has.get("x-xsrf-token") != "t%d=" % self.server.token:
            return bad("Invalid token for Ram Bahadur 9800000000")
        if "headers" in strict and own and not (has.get("request-owner") == "7" and has.get("membercode") == "19"):
            return bad("Missing header")
        if "accept" in strict and own and (has.get("accept"), has.get("content-type")) != ("application/json, text/plain, */*", "application/json"):
            return bad("Wrong type")
        if "place" in strict and own and not has.get("referer", "").endswith("/tms/me/trade-book-history"):
            return bad("Wrong place")
        if "logout" in path:
            if "empty logout" in strict and (body or has.get("content-type")):
                return bad("Invalid Request")
            return bad("No") if "logout by hand" in strict and self.server.logouts() < 3 else (200, new(), {})
        if "tradebook-history" in path:
            asked = dict(urllib.parse.parse_qsl(query, keep_blank_values=True))
            if "as on 29 December" in strict:  # the names and the answer of the real TMS on that day, 2026. It says no total
                if not {"pageSize", "pageNo"} <= set(asked) or not all(re.fullmatch("[0-9]{4}-[0-9]{2}-[0-9]{2}", asked[d]) for d in ("fromDate", "toDate")):
                    return 400, new(), {"status": "400", "level": "ERROR", "message": "Invalid Request", "data": None}
                most = min(int(asked["pageSize"]), self.server.most)
                return 200, new(), {"status": "200", "level": "INFO", "message": "", "data": (TRADES * self.server.times)[:most]}
            if "nothing" in strict or "paging" in strict and not {"page", "size"} <= set(asked) or "since 2019" in strict and asked["fromDate"] < "2019":
                return bad("Required request parameter 'page' for method parameter type int is not present")
            size = int(asked.get("size") or 1000)
            return 200, new(), {"content": TRADES[:size], "totalElements": len(TRADES), "size": size, "number": 0}
        return 200, new(), {}

    def log_message(self, *args):
        pass


def connect_to(site):
    """What the tests put in place of gate._connect."""
    return lambda host: http.client.HTTPConnection("127.0.0.1", site.server_port, timeout=5)


def certificate(folder):
    path = str(folder) + "/pretend.pem"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2", "-subj", "/CN=pretend",
                    "-keyout", path, "-out", path + ".crt"], check=True, capture_output=True)
    with open(path, "a") as key, open(path + ".crt") as crt:
        key.write(crt.read())
    return path
