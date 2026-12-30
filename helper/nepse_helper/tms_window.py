"""Past trades from TMS, with the person logging in.

What happens, in order:
1. An ordinary, visible browser window (Chrome or Edge) opens on the TMS login
   page. It is a fresh window that knows nothing of the person's own browser.
2. The helper fills in the user name and password, like a password manager, but
   only if the address is exactly the login page of the chosen broker.
3. The person types the captcha and presses Login. This file has no code that
   looks at the captcha picture, and none that presses Login.
4. When TMS lets the person in, the TMS page is replaced by a plain notice, the
   past trades are read, TMS is asked to log out, and the window closes. Its
   folder, with its cookies, is deleted. If anything goes wrong on the way, it
   also logs out if it can, closes and deletes.
5. If TMS does not understand the helper's question for the trades (an answer
   like 400), TMS's own screen of past trades is opened once. The helper stops
   the question of that screen, looks at its form, and asks in the same form.
   This file presses nothing there: if a press is needed, it asks the person.

Every web request of the window waits for gate.tms_allows() before it is sent.
The browser has no way to the internet but gate.Tunnel, which ends with the
helper. Live lines (web sockets) and every address but the broker's own are cut
off from the start, by WAY_OUT below.
The window is started without any setting that hides that a program opened it.
If TMS refuses it, the helper stops and says so.
"""

import json
import re
import shutil
import threading
import time
from base64 import b64encode
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import parse_qsl, quote, urlsplit

from . import Stop, browser, clean, files, gate

SETTINGS = [*browser.SETTINGS,
            "--keep-alive-for-test"]  # the browser stays when the person closes its window, so that TMS can be logged out

# https goes to gate.Tunnel, which leads to the broker only. Everything else, live lines (wss:) too, goes to a dead
# end on this computer. "<-loopback>" means: no exception for this computer. The last line: no name but the tunnel's
# can be looked up.
WAY_OUT = ["--proxy-server=https=nepse-helper.invalid:%d;http=nepse-helper.invalid:1;socks=nepse-helper.invalid:1",
           "--proxy-bypass-list=<-loopback>",
           "--host-resolver-rules=MAP nepse-helper.invalid 127.0.0.1 , MAP * ~NOTFOUND"]
FIRST_DAY = "2010-01-01"
TIME_TO_LOG_IN, TIME_TO_FILL = 300, 45
# A login is held until the news of a press comes, at most so long. It was 1 second, and on a busy computer the news
# came later, so the person's own login was lost. Still one press lets one login through: only one login is held at a
# time, any other is stopped, and letting it go uses the press up. A longer time does not let a login go without a press.
TIME_FOR_PRESS = 5
TIME_OF_PRESS = 2  # so long a press is good for a login that comes after it
TIME_FOR_SIGNAL = 60  # after TMS accepts a login, for the page to show that the person is in
TIME_TO_LOG_OUT = 25
TIME_FOR_SCREEN, TIME_FOR_PERSON = 10, 90  # for TMS's own screen to ask for the trades, by itself and after a press
SIZES = ("size", "limit", "pagesize")  # the words for how many trades TMS gives at once
NO_DAY = ("null", "undefined")  # what TMS's own screen writes for a day as long as the person has chosen none
SINCE = "2019-01-01"  # TMS answers when it is asked from this day on
USE_FILE = " You can download the trade file from TMS yourself and use 'Use downloaded files'."

close_now = threading.Event()  # set when the person closes the helper
show_now = threading.Event()  # the person wants to see this window: it comes to the front

# What the TMS page adds to its own requests after login. Kept in memory, used for the requests
# below. One request can carry fewer of them than another, so the newest of each counts.
PASS_ON = {"authorization", "x-xsrf-token", "request-owner", "membercode", "host-session-id"}
AS_THE_PAGE = {"accept": "application/json, text/plain, */*", "content-type": "application/json"}

FILL = """function (address, name, password) {
  if (window !== window.top || location.href !== address) return "wrong address";
  const find = (list) => document.querySelector(list);
  const nameBox = find("input[placeholder*='Client Code' i], input[placeholder*='User Name' i], " +
    "input[placeholder*='Username' i], input[name*='user' i], input[id*='user' i]");
  const passwordBox = find("input[type='password']");
  if (!nameBox || !passwordBox) return "not ready";
  const put = (box, text) => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set.call(box, text);
    box.dispatchEvent(new Event("input", {bubbles: true}));
    box.dispatchEvent(new Event("change", {bubbles: true}));
  };
  put(nameBox, name);
  put(passwordBox, password);
  const next = find("#captchaEnter, input[formcontrolname='captcha'], input[name='captcha']");
  if (next) next.focus();
  return "filled";
}"""
# Tells the helper that the person pressed something: a real click outside a text box, or a real Enter.
# It runs apart from the page's own code, which can neither see nor imitate it.
# It says "login" if it was the login form's own button or Enter in one of its boxes, else "other". The login form is the
# one whose password box was filled in first. It stays that one, also when the page later shows the password as text.
# Its button is what submits it, or anything that is called Login, also a link. It may lie in the form or in no form.
PRESSED = """
let held = null;
const passwordBox = () => {
  if (!held || !held.isConnected) held = document.querySelector("input[type=password]") ||
    document.querySelector("input[name*=password i], input[id*=password i], input[placeholder*=password i]");
  return held; };
addEventListener("change", (e) => { if (e.target.matches("input[type=password]")) passwordBox(); }, true);
const isLogin = (text) => /^\\W*(log|sign)\\s*-?in\\W*$/i.test(text || "");
const kind = (e) => {
  const inside = passwordBox(), button = e.target.closest("button, input[type=submit], input[type=button], input[type=image]"), box = e.target.closest("input");
  if (!inside) return "other";
  const form = button ? button.form : e.target.closest("form");
  if (form && form !== inside.form) return "other";
  if (button) return (form && button.type !== "button" && button.type !== "reset") || isLogin(button.value) || isLogin(button.textContent) ? "login" : "other";
  if (e.type === "keydown" && box) return "login";
  for (let part = e.target; part && part !== form && part !== document.body; part = part.parentElement)
    if (isLogin(part.textContent) || isLogin(part.getAttribute("aria-label")) || isLogin(part.title)) return "login";
  return "other"; };
addEventListener("click", (e) => { if (e.isTrusted && !e.target.closest("input:not([type=submit]):not([type=button]):not([type=image])")) helperPressed(kind(e)); }, true);
addEventListener("keydown", (e) => { if (e.isTrusted && e.key === "Enter" && !e.repeat) helperPressed(kind(e)); }, true);
"""
NO_PRESS = ("A login was not sent, because the helper did not see you press Login. If you did press it, type the captcha in the TMS window "
            "again and press the Enter key in its box. If that does not work, close the TMS window and use the trade file that TMS lets you download.")
WENT = "Your login went to TMS. If TMS asks again, type the new captcha there and press Login."
# TMS can change its token with every answer. The page takes it from a cookie each time, and so does this.
ASK = """async function (method, address, headers, body) {
  const cookie = document.cookie.split("; ").find((c) => /^xsrf[-_]token=/i.test(c)), before = headers["x-xsrf-token"];
  if (cookie) {
    const token = cookie.slice(cookie.indexOf("=") + 1);
    try { headers["x-xsrf-token"] = decodeURIComponent(token); } catch (e) { headers["x-xsrf-token"] = token; }
  }
  const answer = await fetch(address, {method: method, headers: headers, redirect: "manual", body: body || undefined});
  return {status: answer.status, text: await answer.text(), cookie: !!cookie, same: before === headers["x-xsrf-token"], kind: answer.headers.get("content-type") || ""};
}"""
NOTICE = ("<!doctype html><meta charset=utf-8><title>NEPSE Quant helper</title>"
          "<body style='font:20px sans-serif;margin:3em'>You are logged in. The helper is reading your past trades. "
          "It then logs out and closes this window.")
PRESS_SEARCH = ("Press the Search button in the TMS window. It is on the page with your past trades. You do not have to change the dates. "
                "The helper then sees how TMS asks for your trades and goes on by itself.")
PRESS_LOGOUT = ("Press Logout in the TMS window. The helper asked TMS to log you out, but TMS did not confirm it. "
                "If you cannot find Logout, close the TMS window.")
ODD_DATES = ("TMS's own screen asks for past trades with dates in a way the helper does not know, so nothing was read." + USE_FILE)


def pattern(url, host, private=()):
    """An address without anything personal: no question mark part, no numbers, no user name, no long codes."""
    parts = urlsplit(url)
    path = parts.path
    for word in private:
        for form in {word, quote(word), quote(word, safe="")} - {""}:
            path = re.sub(re.escape(form), "X", path, flags=re.IGNORECASE)
    path = "/".join("X" if len(p) > 40 or re.fullmatch("[A-Z][A-Z0-9]+|[A-Z]+[a-z0-9]+", p) or "@" in p or "%" in p or (len(p) >= 16 and re.search("[0-9]", p)
                                                                    and not re.search("[.-]", p)) else p
                    for p in path.split("/"))
    path = re.sub(r"(?<![a-zA-Z0-9])v[0-9](?![a-zA-Z0-9])|[0-9]+", lambda m: m[0] if m[0][0] == "v" else "N", path)[:160]
    return path if parts.hostname == host else "%s://%s%s" % (parts.scheme, parts.hostname or "", path)


def shape(value):
    """The form of a value without the value: 2024-01-31 is 9999-99-99."""
    return re.sub(r"[^\W\d_]", "a", re.sub(r"[0-9]", "9", value))[:30]


# The only words of TMS's own messages and field names that are written down. Any other word becomes X: it could be a name.
COMMON = set("""a after already an and any argument array at authentication authorization authorized bad be before body boolean but by cannot
    client code content converter convert converting correct count cookie csrf data date day denied description detail details double element elements
    empty error errors exceeded exception expected expired failed failure false field file first for forbidden format found from gateway get given
    has have header headers history html http id in incorrect input int integer internal invalid is it json last least length limit list local logged
    login logout long longer malformed match maximum media member message method minimum mismatch missing month most msg must no not null number object
    of offset on or order out page pageable pages paged parameter params parse parsed parsing password path plain please post present protocol query
    range read reason records request requested require required requires resource response result results retry server service servlet session size
    sort sorted specified start status string success successful support supported text than the this time timeout timestamp title to token too total
    trade trades type unable unauthorized unavailable unexpected unknown unpaged unparseable unsupported url user username valid validation value was
    web with without wrong xml xsrf year you your application""".split())


def masked(text, private=()):
    """TMS's own message, without anything that could be personal: a number becomes N, and a word that is not in COMMON X."""
    for word in private:
        if word:
            text = re.sub(re.escape(word), "X", text, flags=re.IGNORECASE)

    def word(found):
        parts = re.findall("[A-Z]+(?![a-z])|[A-Z]?[a-z]+", found[0])  # fromDate is from and Date
        return "N" if re.search("[0-9]", found[0]) else found[0] if all(p.lower() in COMMON for p in parts) else "X"

    text = re.sub(r"[^\x00-\x7f]+", "X", text[:600])
    return re.sub(r"\s+", " ", re.sub("[A-Za-z0-9]+", word, text))[:300]


def described(answer, private=()):
    """What TMS answered, for the record: fields and message, nothing of the content."""
    if not answer:
        return "No answer came."
    said = "Answer %s." % (answer["status"] or "was a redirect")
    try:
        content = json.loads(answer["text"])
    except ValueError:
        return said + " It was not JSON (%s, %d characters)." % (masked(answer.get("kind", "").split(";")[0]) or "no type", len(answer["text"]))
    if isinstance(content, dict):
        said += " Its fields: %s." % ", ".join(masked(k) for k in list(content)[:20])
        for name, inner in content.items():
            if isinstance(inner, dict):
                said += " Inside %s: %s." % (masked(name), ", ".join(masked(k) for k in list(inner)[:20]) or "nothing")
        if answer["status"] != 200 or _how(answer) == "other":
            for name in ("error", "code", "message", "errorMessage", "msg", "detail", "title", "reason", "description", "errors"):
                if content.get(name):
                    said += ' Its %s: "%s".' % (name, masked(content[name] if isinstance(content[name], str) else json.dumps(content[name]), private))
    return said


class Window(browser.Line):
    GONE = "The TMS window was closed before the reading was done." + USE_FILE
    SLOW = "TMS took too long to answer." + USE_FILE
    NEXT_STEP = USE_FILE

    def __init__(self, host, folder, blocked, passed, username="", password="", facts=None):
        super().__init__(folder)
        self.host, self.rules, self.blocked, self.leaving = host, gate.TMS_BEFORE_LOGIN, blocked, False
        self.client, self.pass_on, self.refused = None, {}, 0
        self.facts = [] if facts is None else facts  # what a failure has to tell us, without anything personal
        self.tries, self.form, self.goodbye = 0, None, None  # form: how TMS's own screen asks for the trades
        self.pressed, self.held_login, self.accepted = None, None, None  # pressed: when the person last pressed something
        self.answered = False  # TMS has answered a login
        self.unanswered = None  # the login that went to TMS and has no answer yet. No other one goes meanwhile
        self.no_press = False  # the last login was stopped because no press came for it
        self.passed, self.private, self.odd_login, self.tunnel = passed, (username, password), None, None

    def start(self):
        if not browser.installed():
            raise Stop("The TMS window needs Google Chrome or Microsoft Edge." + USE_FILE)
        browser.leftovers(self.folder)
        self.tunnel = gate.Tunnel(self.host)
        self.open([WAY_OUT[0] % self.tunnel.port, *WAY_OUT[1:], *SETTINGS], "about:blank")
        self.tell("Fetch.enable", handleAuthRequests=True, patterns=[
            {"urlPattern": "*"},
            {"urlPattern": "*", "resourceType": "Document", "requestStage": "Response"},
            {"urlPattern": "https://%s%s" % (self.host, gate.TMS_LOGIN), "requestStage": "Response"},
            {"urlPattern": "https://%s%s" % (self.host, gate.TMS_LOGOUT), "requestStage": "Response"}])
        self._attach(self.first_page())

    def _attach(self, page_id):
        self.page_id = page_id
        self.page = self.tell("Target.attachToTarget", targetId=page_id, flatten=True)["sessionId"]
        for part in ("Page.enable", "Runtime.enable", "Network.enable"):
            self.tell(part, self.page)
        self.tell("Network.setBypassServiceWorker", self.page, bypass=True)
        self.tell("Runtime.addBinding", self.page, name="helperPressed", executionContextName="helper")
        self.tell("Page.addScriptToEvaluateOnNewDocument", self.page, source=PRESSED, worldName="helper")

    # ---- talking with the browser ----

    def _meanwhile(self):
        if close_now.is_set() and not self.leaving:
            raise Stop("The helper was closed while the TMS window was open.")
        if show_now.is_set():
            show_now.clear()
            if self.page:
                self._write("Page.bringToFront", {}, self.page)
        self._settle_login()

    def _hear(self, message):
        """What the browser says by itself."""
        what, details = message.get("method"), message.get("params", {})
        if what == "Fetch.requestPaused":
            self._decide(details)
        elif what == "Fetch.authRequired":  # the browser would open its own password box and wait. It gets no password: the 401 goes on as it is
            self._write("Fetch.continueWithAuth", {"requestId": details["requestId"], "authChallengeResponse": {"response": "CancelAuth"}})
        elif what == "Runtime.bindingCalled" and details["name"] == "helperPressed":
            if self.unanswered:
                return  # for example the second click of a double click
            if details["payload"] == "login" or not self.answered:  # after a rejected login only the login form's own button or Enter
                self.pressed = time.time()
        elif what == "Network.loadingFailed" and details["requestId"] == self.unanswered:  # no answer will come
            self._login_is_over()
        elif what == "Page.frameNavigated" and details["frame"]["id"] == self.page_id and self.unanswered:
            self._login_is_over()  # the page was loaded again and no longer waits. The browser does not report that login
        elif what == "Page.javascriptDialogOpening" and details["type"] == "beforeunload":
            self._write("Page.handleJavaScriptDialog", {"accept": True}, self.page)  # "leave this page?"
        elif what == "Target.detachedFromTarget" and details.get("sessionId") == self.page:
            self.page = None
            if not self.leaving:
                raise Stop("The TMS window was closed before the reading was done." + USE_FILE)

    # ---- deciding about each request ----

    def _decide(self, held):
        """One held request of the window: let it go, or stop it."""
        number, request = held["requestId"], held["request"]
        method, url = request["method"], request["url"]
        login = method == "POST" and url == "https://%s%s" % (self.host, gate.TMS_LOGIN)
        if "responseStatusCode" in held or "responseErrorReason" in held:  # an answer came back
            status = held.get("responseStatusCode", 0)
            if login:
                self._login_is_over()
                self.facts.append("The login: %s." % ("answer %d" % status if status else "no answer came"))
            if login and 200 <= status < 300:
                self.accepted = time.time()
            if method == "POST" and url == "https://%s%s" % (self.host, gate.TMS_LOGOUT):
                self.goodbye = status
            if held["resourceType"] == "Document" and held.get("frameId") == self.page_id and status >= 400:
                self.refused = status
            self._write("Fetch.continueRequest", {"requestId": number})
            return
        if self.accepted and url.startswith("https://%s/tmsapi/" % self.host):
            self.pass_on.update({k.lower(): v for k, v in request["headers"].items() if k.lower() in PASS_ON})
        inside = re.fullmatch(r"https://%s/tmsapi/dashboard/client/([0-9]+)" % re.escape(self.host), url)
        if self.rules is gate.TMS_BEFORE_LOGIN and self.accepted and method == "GET" and inside:
            # TMS asks for this only when the person is logged in. From here on only reading is allowed.
            self.rules, self.client = gate.TMS_READING, inside[1]
        if self.rules in (gate.TMS_READING, gate.TMS_LEAVING) and method == "GET" and url == "https://%s%s" % (self.host, gate.TMS_HISTORY):
            # Answered from here. It never reaches TMS. The notice has the address of TMS's own screen, because what is
            # asked from there then says that it comes from there, as TMS expects. None of TMS's own code runs in it.
            self._write("Fetch.fulfillRequest", {"requestId": number, "responseCode": 200,
                                                 "body": b64encode(NOTICE.encode()).decode()})
        elif gate.tms_answer_here(self.rules, method, url) is not None:
            self._answer_here(number, url, "text/css", gate.tms_answer_here(self.rules, method, url))
        elif not gate.tms_allows(self.rules, self.host, method, url):
            self._stop(number, method, url)
            if self.rules is gate.TMS_SCREEN and "trade" in urlsplit(url).path.lower():
                self._look_at_form(method, url, request["headers"])
            elif self.rules in (gate.TMS_SCREEN, gate.TMS_LEAVING_BY_HAND) and url.startswith("https://%s/" % self.host):
                fact = "TMS's own screen also wanted this, and it was stopped: " + self._form_of(method, url, {}).split(" Headers: ")[0]
                if fact not in self.facts:
                    self.facts.append(fact)
            if self._is_other_login(method, url, request.get("postData", "")):
                self.odd_login = (pattern(url, self.host, self.private), time.time())
                self._settle_login()
        elif login and self.rules is gate.TMS_BEFORE_LOGIN:
            if self.held_login or self.unanswered:
                self._stop(number, method, url)
            else:
                self.held_login = (number, url, time.time(), held.get("networkId", number))
                self._settle_login()
        elif self.rules is gate.TMS_READING and self.tries >= gate.TMS_MOST_TRIES:
            self._stop(number, method, url)
        else:
            if self.rules is gate.TMS_READING or method == "POST" and url.endswith(gate.TMS_LOGOUT):
                self.tries += self.rules is gate.TMS_READING
                self.facts.append("Sent: " + self._form_of(method, url, request["headers"]) + (" With a body." if request.get("hasPostData") else ""))
            self._let_go(number, method, url)

    def _form_of(self, method, url, headers):
        """The form of a request in words: names, never values."""
        words = parse_qsl(urlsplit(url).query, keep_blank_values=True)
        name = lambda n: n if re.fullmatch("[A-Za-z_.-]{1,30}", n) else "X"  # noqa: E731
        return "%s %s. Behind the question mark: %s. Headers: %s." % (
            method, pattern(url, self.host, self.private), ", ".join("%s (%s)" % (name(n), shape(v) or "empty") for n, v in words) or "nothing",
            ", ".join(sorted(name(h.lower()) for h in headers)))

    def _look_at_form(self, method, url, headers):
        """TMS's own screen wanted to ask for something about trades. It was stopped. This keeps how it asked."""
        self.facts.append("TMS's own screen asks: " + self._form_of(method, url, headers))
        if not self.form and method == "GET" and re.fullmatch(gate.TMS_PAST, urlsplit(url).path):
            self.form = (urlsplit(url).path, parse_qsl(urlsplit(url).query, keep_blank_values=True),
                         {k.lower(): v for k, v in headers.items() if k.lower() in PASS_ON or k.lower() in AS_THE_PAGE})

    def _answer_here(self, number, url, kind, content):
        self.blocked.append("GET %s (answered by the helper itself)" % pattern(url, self.host, self.private))
        self._write("Fetch.fulfillRequest", {
            "requestId": number, "responseCode": 200, "body": b64encode(content).decode(), "responseHeaders": [
                {"name": "Content-Type", "value": kind}, {"name": "Access-Control-Allow-Origin", "value": "*"}]})

    def _is_other_login(self, method, url, body):
        """Is this blocked request a login, at another address than the one the helper knows?"""
        if method == "GET" or self.accepted or self.rules is not gate.TMS_BEFORE_LOGIN or url.endswith(gate.TMS_LOGIN):
            return False
        password = self.private[1]
        forms = {password, json.dumps(password)[1:-1], quote(password, safe=""), b64encode(password.encode()).decode()} - {""}
        own = urlsplit(url).hostname == self.host
        return any(form in body for form in forms) or bool(
            own and re.search(r"/(log-?in|sign-?in|authenticate)[^/]*/?$", urlsplit(url).path, re.IGNORECASE))

    def _settle_login(self):
        """A login goes to TMS only after a press of the person, and one press is good for one login."""
        if self.pressed and time.time() - self.pressed > TIME_OF_PRESS:
            self.pressed = None
        if self.odd_login:
            address, since = self.odd_login
            if self.pressed:
                self.odd_login = None
                raise Stop("TMS uses a different login address than expected; nothing was sent. The address is: %s "
                           "Please pass it on to NEPSE Quant." % address + USE_FILE)
            if time.time() - since > TIME_FOR_PRESS:
                self.odd_login = None
        if not self.held_login:
            return
        number, url, since, network = self.held_login
        if self.pressed and self.rules is gate.TMS_BEFORE_LOGIN:
            self.held_login, self.pressed, self.accepted, self.unanswered = None, None, None, network
            self.no_press = False
            self._let_go(number, "POST", url)
        elif time.time() - since > TIME_FOR_PRESS:
            self.held_login, self.no_press = None, True
            self.facts.append("A login was stopped, because no press of the person was seen.")
            self._stop(number, "POST", url)

    def _login_is_over(self):
        """TMS answered the login, or no answer will come. A press from before is used up."""
        self.answered, self.pressed, self.unanswered = True, None, None

    def _let_go(self, number, method, url):
        self.passed.append("%s %s" % (method, pattern(url, self.host, self.private)))
        self._write("Fetch.continueRequest", {"requestId": number})

    def _stop(self, number, method, url):
        self.blocked.append("%s %s" % (method, pattern(url, self.host, self.private)))
        self._write("Fetch.failRequest", {"requestId": number, "errorReason": "BlockedByClient"})

    # ---- using the page ----

    def run(self, function, *values):
        """Run one of the small functions above in the page."""
        window = self.tell("Runtime.evaluate", self.page, expression="window").get("result", {}).get("objectId")
        answer = self.tell("Runtime.callFunctionOn", self.page, functionDeclaration=function, objectId=window,
                           arguments=[{"value": v} for v in values], returnByValue=True, awaitPromise=True)
        return None if "exceptionDetails" in answer else answer.get("result", {}).get("value")

    def go(self, address):
        problem = self.tell("Page.navigate", self.page, url="https://%s%s" % (self.host, address)).get("errorText", "")
        if "ERR_CERT" in problem or "ERR_SSL" in problem:
            raise Stop(gate.not_proven("TMS") + USE_FILE)
        if problem and "ABORTED" not in problem:
            raise Stop("The TMS page could not be opened. Check the broker number and your internet.")

    def go_to_notice(self):
        self.go(gate.TMS_HISTORY)
        until = time.time() + 10
        while self.run("function () { return document.title }") != "NEPSE Quant helper":
            if time.time() > until:
                raise Stop("The TMS window did not answer." + USE_FILE)
            self.listen(0.05)

    def ask(self, method, address, headers=None, body=""):
        """One question of the helper's own, from the notice. Only gate.py decides whether it goes.
        With headers, a content-type is sent only if it is one of them."""
        sent = {**AS_THE_PAGE, **self.pass_on, **(headers or {})}
        if headers is not None and "content-type" not in headers:
            del sent["content-type"]
        answer = self.run(ASK, method, address, sent, body)
        if answer:  # how many trades were asked for at most, to notice an answer that is full
            answer["size"] = next((int(v) for n, v in parse_qsl(urlsplit(address).query) if n.lower() in SIZES and v.isdigit()), None)
        self.facts.append(described(answer, self.private) + ("" if not answer else " Token: %s." % (
            "no cookie with it, so the page's last one was sent" if not answer["cookie"] else
            "fresh from its cookie, the same as the page's last one" if answer["same"] else "fresh from its cookie, the page's last one was older")))
        return answer

    def trades(self, say, step):
        """TMS's answer with the past trades, and the first day it is about. Asked at most three times, never the same way twice."""
        last = (date.today() + timedelta(days=1)).isoformat()
        first = self.ask("GET", gate.TMS_TRADES % (self.client, FIRST_DAY, last))
        if _how(first) not in ("part", "not understood"):
            return first, FIRST_DAY
        if not self._learn(say, step):
            return first, FIRST_DAY
        path, _, headers = self.form
        self.facts.append("The client number there is %s as on the dashboard." % ("the same" if path.endswith("/" + self.client) else "not the same"))
        address = self._in_that_form(FIRST_DAY, last)
        if not address:
            return first, FIRST_DAY
        second = self.ask("GET", address, headers)
        how, best = _how(second), first if _how(first) == "part" else second
        if how == "part":
            best = second
            address = self._in_that_form(FIRST_DAY, last, _total(second) or 5000)  # all on one page
        elif how == "not understood":
            address = self._in_that_form(SINCE, None)
        else:
            return second if how == "all" else best, FIRST_DAY
        if not address:
            return best, FIRST_DAY
        third = self.ask("GET", address, headers)
        return (third, SINCE if how == "not understood" else FIRST_DAY) if _how(third) in ("all", "part") else (best, FIRST_DAY)

    def _learn(self, say, step):
        """Open TMS's own screen of past trades and see how it asks. True if that is known now."""
        self.rules = gate.TMS_SCREEN
        try:
            self.go(gate.TMS_HISTORY)
            self.listen(TIME_FOR_SCREEN, lambda: self.form or self.refused)
            if not self.form and not self.refused:
                say(PRESS_SEARCH)
                self.listen(TIME_FOR_PERSON, lambda: self.form or self.refused)
                step("Reading your past trades")
            if not self.form:
                where = self.run("function () { return location.pathname }") or ""
                self.facts.append("TMS's own screen did not ask for past trades. The window was at %s%s." % (
                    pattern("https://%s%s" % (self.host, where), self.host, self.private), ", answer %d" % self.refused if self.refused else ""))
        finally:
            self.rules = gate.TMS_READING
        self.go_to_notice()
        return bool(self.form)

    def _in_that_form(self, first, last, size=None):
        """The address in the form of TMS's own screen, with other dates. None if there is no word for the size.
        last=None keeps the last day of the screen. A filter that gate.py does not know by name is left out, but never
        a date: if one cannot be read for sure, or both days are not there, the helper stops."""
        path, words, _ = self.form
        out, days, sized = [], [], False
        for name, value in words:
            low = name.lower()
            if value in NO_DAY and low in ("fromdate", "startdate", "todate", "enddate"):
                value = ""  # after a press on Search that screen writes 2019-01-31, and that is what _day gives here
            if low in ("fromdate", "startdate"):
                value = _day(value, first)
                days.append("first")
            elif low in ("todate", "enddate"):
                read = _day(value, last or (date.today() + timedelta(days=1)).isoformat())
                value = value if value and read and not last else read
                days.append("last")
            elif size and low in SIZES:
                value, sized = str(min(size + 1, 99999)), True
            elif value and not re.fullmatch(gate.TMS_WORDS, "%s=%s" % (name, value), re.IGNORECASE) and (
                    re.search("date|day|from|time|since|until", low) or re.search("[0-9]{4}[-/.][0-9]|[0-9][-/.][0-9]{4}|[0-9]{10}", value)):
                value = None  # a date by another name
            if value is None:
                raise Stop(ODD_DATES)
            word = "%s=%s" % (name, quote(value, safe=":/,"))
            if re.fullmatch(gate.TMS_WORDS, word, re.IGNORECASE):
                out.append(word)
        if sorted(days) != ["first", "last"]:
            raise Stop(ODD_DATES)
        return path + "?" + "&".join(out) if sized or not size else None

    def log_out(self, say=None):
        """None if nobody logged in, else whether TMS confirmed the logout. With say, the person is asked to press
        Logout there if TMS does not confirm the helper's own."""
        if not self.accepted and not self.client:
            return None
        self.leaving, self.rules, self.TIME = True, gate.TMS_LEAVING, TIME_TO_LOG_OUT
        try:
            if not self.page:  # the person closed the page. A new one still has the login
                say = None
                self._attach(self.tell("Target.createTarget", url="about:blank")["targetId"])
            self.go_to_notice()
            goodbye = self._ask_to_log_out({})  # as TMS's own button does it
            if goodbye in (400, 404, 405, 406, 415, 422):  # not understood: once more, in the way of the page's other requests
                goodbye = self._ask_to_log_out(None, "{}")
            if goodbye in (200, 204):
                return True
            if not say or close_now.is_set():
                return False
            self.goodbye, self.rules = None, gate.TMS_LEAVING_BY_HAND
            self.go(gate.TMS_HISTORY)
            say(PRESS_LOGOUT)
            until = time.time() + TIME_FOR_PERSON
            while self.goodbye is None and self.page and not close_now.is_set() and time.time() < until:
                self.listen(0.2, lambda: self.goodbye is not None or not self.page)
            self.facts.append("Logout by hand: %s." % ("answer %d" % self.goodbye if self.goodbye is not None else "TMS was not asked"))
            return self.goodbye in (200, 204)
        except (Stop, KeyError):
            return False

    def _ask_to_log_out(self, headers, body=""):
        """What TMS answered, as a number, or None. The number is enough: the rest of the answer may never come."""
        self.goodbye, began = None, time.time()
        try:
            answer = self.ask("POST", gate.TMS_LOGOUT, headers, body)
            return answer["status"] if answer and answer["status"] else self.goodbye
        except Stop:
            if not self.page:
                raise
            self.facts.append("The answer to the logout did not end in %d seconds. Its beginning: %s." % (
                time.time() - began, "answer %d" % self.goodbye if self.goodbye else "nothing came"))
            return self.goodbye

    def close(self):
        """End the window. True if nothing is left of it."""
        if self.tunnel:
            self.tunnel.close()  # first the way out, so that nothing slips through while the browser ends
        if not self.browser:
            if self.tunnel:  # else the folder is not this window's
                shutil.rmtree(self.folder, ignore_errors=True)
            return True
        self.leaving = True
        return self.end()


# ---- understanding the list of trades ----

def _records(answer):
    """The list of trades inside TMS's answer."""
    if isinstance(answer, list):
        return answer
    if isinstance(answer, dict):
        for name in ("data", "content", "records", "result", "items"):
            if isinstance(answer.get(name), (list, dict)):
                return _records(answer[name])
    raise Stop("TMS answered with something the helper does not know." + USE_FILE)


def _sign_of_more(answer, rows):
    """The name of a field that says, or could say, that there are more trades than these. None if all are here."""
    if not isinstance(answer, dict):
        return None
    for name, value in answer.items():
        word = name.lower()
        if isinstance(value, (dict, list)):
            found = _sign_of_more(value, rows)
            if found:
                return found
        elif word in ("totalelements", "totalitems", "totalrecords", "totalcount", "total", "recordstotal", "count"):
            fine = type(value) is int and value <= rows
        elif word in ("totalpages", "page", "pagenumber", "currentpage", "number", "pageindex", "offset"):
            fine = type(value) is int and value <= (0 if word == "offset" else 1)
        elif word in ("size", "pagesize", "limit"):
            fine = type(value) is int and rows < value
        elif word == "numberofelements":
            fine = value == rows
        elif word in ("last", "first"):
            fine = value is True
        elif word in ("hasnext", "hasmore", "hasnextpage", "next"):
            fine = not value
        else:
            fine = word in ("paged", "unpaged") or not re.search(
                r"page|total(?!.*(amount|value|turnover|quantity|qty|price|commission))|next|more|remain|cursor|offset|limit|count$", word)
        if not isinstance(value, (dict, list)) and not fine:
            return name
    return None


def _more(answer, content):
    """Like _sign_of_more, and it also looks at how many trades were asked for. If TMS does not say how many there are,
    a full page could be only a part, and so could a round number: TMS may have a limit of its own."""
    rows = len(_records(content))
    found, size = _sign_of_more(content, rows), answer.get("size")
    if found or not size or _total(answer) is not None:
        return found
    return "pageSize" if rows and (rows >= size or rows % 50 == 0) else None


def _how(answer):
    """"all", "part", "not understood" (TMS says that the question was wrong), or "other"."""
    if not answer:
        return "other"
    if answer["status"] in (400, 404, 405, 406, 415, 422):  # not 401, 403 or 429: those are a no, and a no is accepted
        return "not understood"
    try:
        content = json.loads(answer["text"])
        return "other" if answer["status"] != 200 else "part" if _more(answer, content) else "all"
    except (ValueError, Stop):
        return "other"


def _total(answer):
    """How many trades there are, if TMS says so."""
    def look(content):
        for name, value in content.items() if isinstance(content, dict) else ():
            if type(value) is int and name.lower() in ("totalelements", "totalitems", "totalrecords", "totalcount", "total", "recordstotal"):
                return value
            found = look(value)
            if found:
                return found
        return None
    return look(json.loads(answer["text"]))


def _day(value, day):
    """The day in exactly the form in which TMS's own screen writes one. None if that form is not known for sure."""
    day, years = date.fromisoformat(day), range(1990, date.today().year + 3)  # a Nepali year is 57 ahead
    if not value:
        return day.isoformat()
    try:
        found = re.fullmatch(r"([0-9]{4})([-/])([0-9]{2})\2([0-9]{2})([T ]([0-9]{2}):[0-9]{2}(?::[0-9]{2}(?:\.[0-9]{1,9})?)?(Z|[+-][0-9]{2}:?[0-9]{2})?)?", value)
        if found:
            if date(int(found[1]), int(found[3]), int(found[4])).year not in years:
                return None
            if found[7] == "Z" and int(found[6]) >= 12:  # a day in Nepal begins at 18:15 of the day before in this way of writing
                day -= timedelta(days=1)
            return day.strftime("%Y{0}%m{0}%d".format(found[2])) + (found[5] or "")
        if re.fullmatch("[0-9]{13}", value):  # thousandths of a second since 1970
            whole, rest = divmod(int(value), 86400000)
            if (date(1970, 1, 1) + timedelta(days=whole)).year not in years:
                return None
            return str(((day - date(1970, 1, 1)).days - (rest >= 43200000)) * 86400000 + rest)
        found = re.fullmatch(r"([0-9]{2})([-/])([0-9]{2})\2([0-9]{4})", value)
        if found and int(found[4]) in years:  # which of the two is the month? Only sure if the other one is above 12
            one, two = int(found[1]), int(found[3])
            if one <= 12 < two <= 31 or two <= 12 < one <= 31:
                return day.strftime(("%d{0}%m{0}%Y" if one > 12 else "%m{0}%d{0}%Y").format(found[2]))
    except (ValueError, OverflowError):
        pass
    return None


def understand(answer):
    """({table: rows}, problems) from what TMS answered."""
    if not answer or answer["status"] != 200:
        raise Stop("TMS did not show the past trades (%s)." % (answer["status"] if answer else "no answer") + USE_FILE)
    try:
        content = json.loads(answer["text"])
    except ValueError:
        raise Stop("TMS answered with something the helper does not know." + USE_FILE) from None
    trades = _records(content)
    more = _more(answer, content)
    if more:
        raise Stop("This is only part of your trades, or the helper cannot be sure that it is all (TMS's field '%s'), "
                   "so nothing was kept." % more[:40] + USE_FILE)
    if not all(isinstance(t, dict) for t in trades):
        raise Stop("TMS's list of trades looks different from what the helper knows." + USE_FILE)
    if not trades:
        return {"tms_trades.csv": []}, []
    titles = sorted({name for t in trades for name in t})
    cells = [titles] + [["" if t.get(name) is None else t[name] for name in titles] for t in trades]
    found = files.read_table(cells, "TMS trades")
    if not found or found[0] != "tms_trades.csv":
        raise Stop("TMS's list of trades looks different from what the helper knows." + USE_FILE)
    return {"tms_trades.csv": clean.newest_first([row for _, row in found[1]])}, found[3]


# ---- the whole way ----

def _until_logged_in(window, username, password, say, step):
    window.go("/login")
    start, filled, told, warned = time.time(), False, False, False
    while not window.client:
        if window.refused:
            raise Stop("TMS refused this window (%d). The helper does not try to get round that."
                       % window.refused + USE_FILE, window.refused)
        if window.accepted and time.time() - window.accepted > TIME_FOR_SIGNAL:
            raise Stop("TMS accepted the login, but its page did not go on in the way the helper knows, "
                       "so nothing was read." + USE_FILE)
        if not window.accepted and time.time() - start > TIME_TO_LOG_IN:
            raise Stop("Nobody logged in within five minutes, so the TMS window was closed.")
        if not filled and time.time() - start < TIME_TO_FILL:
            # once. If TMS rejects the login, nothing is filled or pressed again
            filled = window.run(FILL, "https://%s/login" % window.host, username, password) == "filled"
            if filled:
                step("Waiting for you to log in")
                say("Now type the captcha in the TMS window and press Login there.")
        elif not filled and not told:
            told = True
            step("Waiting for you to log in")
            say("The helper did not fill in your login, because this is not the login page it knows. "
                "You can type it there yourself, or close the TMS window.")
        if window.no_press != warned:
            warned = window.no_press
            say(NO_PRESS if warned else WENT)
        window.listen(0.2 if filled else 0.05, lambda: window.client or window.refused)


def read(broker, username, password, folder, say, blocked, passed=None, step=lambda text: None, facts=None):
    """({table: rows}, problems, whether TMS confirmed the logout). blocked and passed are
    filled with the addresses that were stopped and let through, facts with the form of what was asked and
    answered, without anything personal, also when the reading stops.
    say is for the person to act on, step only names what is happening."""
    close_now.clear()
    show_now.clear()
    window = Window(gate.tms_host(broker), folder, blocked, [] if passed is None else passed, username, password, facts)
    answer, since, problem, logged_out, deleted = None, FIRST_DAY, None, None, True
    try:
        step("Opening the TMS window")
        window.start()
        step("Loading the login page")
        _until_logged_in(window, username, password, say, step)
        step("Reading your past trades")
        say("You are logged in. Reading past trades.")
        window.go_to_notice()
        answer, since = window.trades(say, step)
    except Stop as stop:
        problem = stop
    finally:
        try:
            step("Logging out and closing the TMS window")
            logged_out = window.log_out(say)
        finally:
            deleted = window.close()
    if not problem:
        try:
            tables, problems = understand(answer)
            if since != FIRST_DAY:
                problems = [*problems, "TMS did not answer for all years, so only trades since 1 January 2019 were read"]
        except Stop as stop:
            problem = stop
    if not deleted:
        problem = Stop("The TMS window's folder could not be deleted: %s. Delete it by hand." % window.folder)
    if problem:
        raise Stop(str(problem) + {None: "", True: " TMS was logged out.", False: " TMS did not confirm the logout. "
                                   "The window and its cookies are deleted."}[logged_out], problem.status)
    return tables, problems, logged_out
