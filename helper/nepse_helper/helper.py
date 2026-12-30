"""What the buttons do: read, show, send, forget. No window code here.

Everything the helper writes is in one folder, FOLDER:
  settings.json    the folder of downloaded files, nothing else
  records/         one text file for each time the helper was opened
  test results/    what was read, saved in test mode
  my shares.csv    for a paper account in the NEPSE Quant Terminal, only after a press on its button
  every day.json   only if the daily reading was turned on: for which account, and how it went last (daily.py)
  program/         only then: the copy of this program that the computer starts for it
  app window/      the helper's own window, deleted when it closes
  tms window/      the TMS browser window's own files, deleted when it closes
"""

import json
import os
import shutil
from collections import defaultdict
from datetime import datetime
from decimal import Decimal
from pathlib import Path

from . import Stop, browser, clean, files, gate, meroshare, password_store, tms_window
from .system import here

FOLDER = Path.home() / "NEPSE Quant Helper"
LEFT_BEFORE = ("Last time the TMS window ended without a proper close. What it left on this computer is now deleted. "
               "TMS may not have been logged out then.")
TMS_ADVICE = ("TMS itself advises against saving this password. Whoever has a TMS login can trade with it.\n"
              "Without this tick you type it each time.")
CONNECT = ("On nepsequant.com open Portfolio, press the import sign (an arrow into a tray) and then Connect. The code there works once, for two minutes.\n\n"
           "Use only a code that you see yourself on the website, signed in to your own account. NEPSE Quant never asks "
           "anybody to type a code given by someone else. Stop if somebody sent you a code, or asks you to type an email address that is not yours: your shares would go to them.\n\n"
           "Only the code, the address and the kind of computer are sent now, nothing about your shares.")
LAST = "last sending.txt"
SHARES = FOLDER / "my shares.csv"
LARGEST_TABLE = 1_000_000  # NEPSE Quant takes files up to this size
PREVIEW = "/api/cli/holdings/import/preview-bundle"
CONFIRM = "/api/cli/holdings/import/confirm"
PAIR, PAIR_YES = gate.CONNECTING


def write_private(path, text):
    """A new file that only this computer user can open."""
    here.private_folder(FOLDER)
    here.private_folder(path.parent)
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as file:
        file.write(text)


def write_new(folder, text, ending=".txt"):
    """The same, named after this moment. Two in one moment, as the clock of Windows sees it, get two names."""
    name = datetime.now().strftime("%Y-%m-%d %H-%M-%S-%f")
    for more in ["", *(" (%d)" % n for n in range(2, 100))]:
        path = FOLDER / folder / (name + more + ending)
        try:
            write_private(path, text)
            return path
        except FileExistsError:
            pass
    raise Stop("The helper could not save a file in %s." % (FOLDER / folder))


def _number(value, places=None):
    """1234567.5 as 12,34,567.50, the way it is written in Nepal. Empty stays empty."""
    if value == "":
        return ""
    value = Decimal(value)
    text = format(abs(round(value, places) if places is not None else value), "f")
    whole, _, part = text.partition(".")
    part = part if places is not None else part.rstrip("0")
    head, tail = whole[:-3], whole[-3:]
    while head:
        head, tail = head[:-2], head[-2:] + "," + tail
    return ("-" if value < 0 else "") + tail + ("." + part if part else "")


def short(answer):
    """What TMS answered, short enough for the card."""
    before, _, rest = answer.partition(" Its fields: ")
    return (before + rest.partition(".")[2] if rest else before)[:230]


class Helper:
    def __init__(self):
        gate.sending_is_on = gate.connecting = False  # every start is test mode
        self.direct, self.from_files, self.problems, self.names = {}, {}, {}, {}
        self.started = datetime.now().strftime("%Y-%m-%d %H-%M-%S-%f")
        self.record = FOLDER / "records" / (self.started + ".txt")
        write_private(self.record, "NEPSE Quant helper, opened %s\n" % self.started)
        self.note("Test on this computer: sending is off.")
        try:
            self.left_before = browser.leftovers(FOLDER / "tms window")
        except Stop:  # another helper has its TMS window open
            self.left_before = False
        if self.left_before:
            self.note(LEFT_BEFORE)

    def note(self, text):
        with open(self.record, "a", encoding="utf-8") as file:
            file.write(datetime.now().strftime("%H:%M:%S  ") + text + "\n")

    # ---- reading ----

    def read_meroshare(self, dp, username, password, keep, step=lambda text: None):
        self._forget_read("MeroShare", "meroshare_")
        try:
            tables, self.problems["MeroShare"] = meroshare.read(dp, username, password, step, self.names)
        except Stop as stop:
            self.note("MeroShare: " + str(stop))
            if stop.wrong_login or stop.status == 401:  # so that a wrong password is not used again by mistake
                password_store.delete(password_store.MEROSHARE)
            raise
        self.direct.update(tables)
        self._keep(password_store.MEROSHARE, [dp, username, password], keep)
        self.note("Read MeroShare: " + self._counts(tables))

    def read_tms(self, broker, username, password, keep, say=lambda text: None, step=lambda text: None):
        self._forget_read("TMS", "tms_")
        blocked, passed, facts = [], [], []
        try:
            tables, self.problems["TMS"], logged_out = tms_window.read(
                broker, username, password, FOLDER / "tms window", say, blocked, passed, step, facts)
        except Stop as stop:
            self.note("TMS: " + str(stop))
            addresses = self._save_addresses(blocked, passed, facts)
            if addresses:  # the last answers for the trades and the logout are shown, the file has everything
                raise Stop("%s The addresses that the TMS page used are listed, without your numbers, in: %s"
                           % (stop, "\n".join([str(addresses), *[short(f) for f in facts if f.startswith("Answer")][-2:]])), stop.status) from None
            raise
        self._save_addresses(blocked, passed, facts)
        self.direct.update(tables)
        self._keep(password_store.TMS, [broker, username, password], keep)
        self.note("Read TMS: " + self._counts(tables))
        if not logged_out:
            self.note("TMS did not confirm the logout. The window and its cookies were deleted.")
        return logged_out

    def _save_addresses(self, blocked, passed, facts):
        """A list to learn from when TMS works differently than expected. The person can read it before sharing it."""
        if not blocked and not passed:
            return None
        lines = ["Addresses that the TMS page wanted to use. This list stays on your computer. It holds no login, no",
                 "message and nothing behind a question mark. N stands for a number, X for your user name or a long code.",
                 "", "LET THROUGH"] + sorted(set(passed)) + ["", "BLOCKED, NOT SENT"] + sorted(set(blocked))
        if facts:
            lines += ["", "HOW THE HELPER ASKED AND WHAT CAME BACK, WITHOUT ANY VALUE", *facts]
        return write_new("records", "\n".join(lines) + "\n", " TMS addresses.txt")

    def read_chosen(self, paths):
        """Read these files, which the person picked one by one."""
        self.from_files, used, self.problems["files"] = files.read_folder(None, paths)
        self.note("Read %d downloaded files: %s" % (len(used), self._counts(self.from_files)))
        return used

    def read_files(self, folder):
        self.from_files, used, self.problems["files"] = files.read_folder(folder)
        settings = FOLDER / "settings.json"
        settings.unlink(missing_ok=True)
        write_private(settings, json.dumps({"folder": str(folder)}))
        self.note("Read %d downloaded files: %s" % (len(used), self._counts(self.from_files)))
        return used

    def _forget_read(self, site, start):
        self.problems.pop(site, None)
        self.direct = {t: rows for t, rows in self.direct.items() if not t.startswith(start)}

    @staticmethod
    def _keep(name, login, keep):
        if keep:
            password_store.save(name, login)
        else:
            password_store.delete(name)

    @staticmethod
    def _counts(tables):
        return ", ".join("%s %d rows" % (t, len(rows)) for t, rows in tables.items()) or "nothing"

    @staticmethod
    def last_folder():
        try:
            return json.loads((FOLDER / "settings.json").read_text(encoding="utf-8"))["folder"]
        except (OSError, ValueError, KeyError):
            return str(Path.home() / "Downloads")

    # ---- showing ----

    def tables(self):
        """What was read. A site read directly replaces the downloaded files of that site."""
        sites = {t.split("_")[0] for t in self.direct}
        kept = {t: rows for t, rows in self.from_files.items() if t.split("_")[0] not in sites}
        both = {**kept, **self.direct}
        return {t: both[t] for t in clean.SENT if both.get(t)}

    def message(self):
        """Exactly what goes to NEPSE Quant."""
        out = [{"name": t, "text": clean.as_csv(t, rows)} for t, rows in self.tables().items()]
        if any(len(f["text"]) > LARGEST_TABLE for f in out):
            raise Stop("This is more than NEPSE Quant can take in one go.")
        return {"files": out}

    def show(self):
        """The text the person sees before anything is sent."""
        message = self.message()
        lines = ["THIS IS WHAT %s SENT TO NEPSE QUANT, ALL OF IT" % ("WILL BE" if gate.sending_is_on else "WOULD BE"), ""]
        for file in message["files"]:
            lines += ["[%s]" % file["name"], file["text"]]
        if not message["files"]:
            lines += ["Nothing. Nothing has been read yet.", ""]
        lines += ["Your NEPSE Quant key goes along, so that the site knows whose account it is.",
                  "A second short message then says: save it, and add it to what is there.", ""]
        return "\n".join(lines) + "\n" + self._for_you()

    def _for_you(self):
        """Help for comparing with MeroShare. Not sent."""
        tables, lines = self.tables(), ["FOR YOU ONLY, NOT SENT", ""]
        history = tables.get("meroshare_history.csv", [])
        now, moved = {}, defaultdict(Decimal)
        for symbol, _, credit, debit, balance, _ in history:  # newest first
            now.setdefault(symbol, balance)
            moved[symbol] += Decimal(credit) - Decimal(debit)
        if now:
            lines.append("Shares now, by your MeroShare history:")
            for symbol in sorted(now):
                if Decimal(now[symbol]) or moved[symbol]:
                    odd = "" if moved[symbol] == Decimal(now[symbol]) else "   look at this one, shares in minus shares out is %s" % format(moved[symbol], "f")
                    lines.append("  %-12s %12s%s" % (symbol, now[symbol], odd))
            lines.append("")
        trades = tables.get("tms_trades.csv", [])
        if trades:
            lines.append("TMS trades: %d, from %s to %s." % (len(trades), trades[-1][1], trades[0][1]))
        unread = [p for problems in self.problems.values() for p in problems]
        if unread:
            lines += ["", "Look at these (%d):" % len(unread)] + ["  " + p for p in unread]
        return "\n".join(lines) + "\n"

    @staticmethod
    def _held(tables):
        """How many of each company you hold, as text. A downloaded My Shares is the whole list of today,
        and a downloaded history can be old or only a part. So My Shares decides, as on the website.
        Also: what the history says where the two differ."""
        history = {}
        for symbol, _, _, _, balance, _ in tables.get("meroshare_history.csv", []):  # newest first
            history.setdefault(symbol, balance)
        listed = dict(tables.get("meroshare_shares.csv", []))
        if not listed or not history:
            return history or listed, {}
        now = {symbol: listed.get(symbol, "0") for symbol in {**history, **listed}}
        return now, {s: history.get(s, "0") for s in now if Decimal(history.get(s, "0")) != Decimal(now[s])}

    def view(self):
        """The same as tables(), for the window: ready texts, with totals. Nothing here is sent."""
        tables, odd = self.tables(), {}
        last, moved = {}, defaultdict(Decimal)
        for symbol, _, credit, debit, balance, _ in tables.get("meroshare_history.csv", []):  # newest first
            last.setdefault(symbol, Decimal(balance))
            moved[symbol] += Decimal(credit) - Decimal(debit)
        held, differs = self._held(tables)
        now = {symbol: Decimal(balance) for symbol, balance in held.items()}
        for symbol in now:
            if symbol in differs:
                odd[symbol] = "The history says %s" % _number(Decimal(differs[symbol]))
            elif symbol in last and moved[symbol] != last[symbol]:
                odd[symbol] = "In minus out is %s" % _number(moved[symbol])
        costs = {row[0]: row for row in tables.get("meroshare_average_cost.csv", [])}
        paid = {s: Decimal(costs[s][3]) for s in now if s in costs and Decimal(costs[s][3])}
        shares = []
        for symbol in sorted((s for s in now if now[s] or s in odd), key=lambda s: (-paid.get(s, 0), s)):
            if symbol in costs and Decimal(costs[symbol][1]) != now[symbol]:
                odd[symbol] = (odd[symbol] + ". " if symbol in odd else "") + "Cost is for %s shares" % _number(costs[symbol][1])
            cost = paid.get(symbol)
            shares.append([symbol, self.names.get(symbol, ""), odd.get(symbol, ""), _number(now[symbol]), _number(cost, 0) if cost else "",
                           max(1, int(100 * cost / max(paid.values()))) if cost else None])
        trades, sums, counts, traded = [], {"BUY": Decimal(0), "SELL": Decimal(0)}, {"BUY": 0, "SELL": 0}, defaultdict(Decimal)
        for symbol, day, side, number, price in tables.get("tms_trades.csv", []):
            amount = Decimal(number) * Decimal(price)
            sums[side] += amount
            counts[side] += 1
            traded[symbol, side] += Decimal(number)
            trades.append([day, symbol, "Buy" if side == "BUY" else "Sell", _number(number), _number(price, 2), _number(amount, 2)])
        history = [[day, symbol, _number(credit) if Decimal(credit) else "", _number(debit) if Decimal(debit) else "", _number(balance), kind]
                   for symbol, day, credit, debit, balance, kind in tables.get("meroshare_history.csv", [])]
        arrived = defaultdict(Decimal)  # what MeroShare says was bought and sold in the market
        for symbol, _, credit, debit, _, kind in tables.get("meroshare_history.csv", []):
            if kind in ("ON-CR", "ON-DR"):
                arrived[symbol, "BUY" if kind == "ON-CR" else "SELL"] += Decimal(credit if kind == "ON-CR" else debit)
        differ = sorted({key[0] for key in {*traded, *arrived} if traded[key] != arrived[key]}) if trades and history else None
        days = [t[0] for t in trades]
        sums_of_trades = {"count": len(trades), "companies": len({t[1] for t in trades}), "buys": counts["BUY"], "sells": counts["SELL"],
                          "first": min(days), "last": max(days), "differ": differ} if trades else None
        return {"any": bool(tables), "sums": sums_of_trades, "shares": shares, "companies": len(shares), "all_shares": _number(sum(now.values())),
                "cost": _number(sum(paid[s[0]] for s in shares if s[4]), 0), "without_cost": sum(1 for s in shares if not s[4]),
                "trades": trades, "bought": _number(sums["BUY"], 0), "sold": _number(sums["SELL"], 0), "history": history,
                "look": [p for problems in self.problems.values() for p in problems]}

    def outgoing(self):
        """What message() holds, as tables for the window: the same names, titles and cells."""
        return [{"name": name, "columns": clean.SENT[name], "rows": rows} for name, rows in self.tables().items()]

    def save_test_result(self, shown):
        path = write_new("test results", shown)
        self.note("Saved a test result on this computer. Nothing was sent.")
        return path

    # ---- for the NEPSE Quant Terminal, on this computer ----

    def save_for_terminal(self):
        """The person pressed the button: a file that the terminal can start a paper account from.
        Returns the symbols in it, and those left out because their cost is not known."""
        tables, came = self.tables(), {}
        now, _ = self._held(tables)
        for symbol, day, credit, _, _, _ in tables.get("meroshare_history.csv", []):  # newest first
            if Decimal(credit):
                came.setdefault(symbol, day)
        rates = {row[0]: row[2] for row in tables.get("meroshare_average_cost.csv", [])}
        held = sorted(symbol for symbol in now if Decimal(now[symbol]) > 0)
        known = [symbol for symbol in held if Decimal(rates.get(symbol) or 0) > 0]
        if not known:
            raise Stop("There is no share with a known cost to save. Read MeroShare first.")
        SHARES.unlink(missing_ok=True)
        write_private(SHARES, "Symbol,Quantity,Buy_Price,Entry_Date\n" + "".join(
            "%s,%s,%s,%s\n" % (symbol, now[symbol], rates[symbol], came.get(symbol, self.started[:10])) for symbol in known))
        self.note("Saved %d companies for the terminal on this computer. Nothing was sent." % len(known))
        return known, [symbol for symbol in held if symbol not in known]

    # ---- sending ----

    def switch_sending(self, on, why="by hand"):
        gate.sending_is_on = bool(on)
        self.note("Sending was switched %s %s." % ("on" if on else "off", why))

    @staticmethod
    def account():
        """The account the helper is connected to, for example s***@gmail.com, or None."""
        kept = password_store.load(password_store.KEY)
        return kept["account"] if isinstance(kept, dict) else None

    @staticmethod
    def _key():
        kept = password_store.load(password_store.KEY)
        if not isinstance(kept, dict):
            raise Stop("The helper is not connected to NEPSE Quant yet.")
        return "Bearer " + kept["key"]

    def _ask(self, address, body, *wanted):
        """One of the two connecting requests. Each word in wanted must be in the answer, as text."""
        gate.connecting = True
        try:
            _, answer = gate.request("NEPSE Quant", "POST", address, body)
        except Stop as stop:
            stop = {404: Stop("This code and address do not go together, or the code has run out. Get a new code on the website.", 404),
                    409: Stop("Too many helpers are connected to this account. Disconnect one on the website first.", 409),
                    422: Stop("That is not a code or not an email address. Look again.", 422),
                    429: Stop("Too many tries. Wait a few minutes.", 429)}.get(stop.status, stop)
            self.note("Not connected: " + str(stop))
            raise stop from None
        finally:
            gate.connecting = False
        if not isinstance(answer, dict) or not all(isinstance(answer.get(w), str) and answer[w].isascii() and answer[w].isprintable()
                                                   for w in wanted):
            raise Stop("NEPSE Quant answered with something the helper does not know.")
        return [answer[w] for w in wanted]

    def pair(self, code, email):
        """Ask whose code this is: (account, ticket). There is no key before the person says yes."""
        return self._ask(PAIR, {"code": code, "email": email}, "account", "ticket")

    def pair_yes(self, ticket):
        """The person said the account is theirs: get the key and keep it."""
        key, account = self._ask(PAIR_YES, {"ticket": ticket, "computer": here.COMPUTER}, "key", "account")
        password_store.save(password_store.KEY, {"key": key, "account": account})
        self.note("Connected to the NEPSE Quant account %s." % account)

    def send(self, shown):
        """Send, after the person saw this exact text and said yes."""
        message = self.message()
        if not message["files"]:
            raise Stop("There is nothing to send.")
        if shown != self.show():
            raise Stop("What was read has changed since you looked. Look again before you send.")
        try:
            self.note("Sending this to NEPSE Quant:\n" + "\n".join("[%s]\n%s" % (f["name"], f["text"]) for f in message["files"]))
            _, answer = gate.request("NEPSE Quant", "POST", PREVIEW, message, self._key())
            ticket = answer.get("import_token") if isinstance(answer, dict) else None
            if not isinstance(ticket, str):
                raise Stop("NEPSE Quant did not say that it received this.")
            gate.request("NEPSE Quant", "POST", CONFIRM, {"import_token": ticket, "mode": "append"}, self._key())
        except Stop as stop:
            if stop.status == 404:
                stop = Stop("NEPSE Quant cannot take this yet.", 404)
            elif stop.status == 401:  # disconnected on the website
                password_store.delete(password_store.KEY)
                gate.sending_is_on = False
                stop = Stop("This helper is no longer connected to NEPSE Quant, so nothing was saved. Connect it again.", 401)
            elif stop.status == 429:
                stop = Stop("NEPSE Quant takes only a few imports in an hour. Try again later.", 429)
            elif stop.status == 409:
                stop = Stop("NEPSE Quant could not save this. Send it again. If that does not help, disconnect this helper on the website and connect it again.", 409)
            elif stop.status == 422:
                stop = Stop("NEPSE Quant did not take this. Read MeroShare too, then send again: it needs the history to know what you hold.", 422)
            elif not stop.status:
                stop = Stop(str(stop) + " Look on NEPSE Quant to see whether it arrived before you send again.")
            self.note("Sending did not finish: " + str(stop))
            raise stop from None
        self.note("NEPSE Quant received it.")

    def remember_sending(self, text):
        """For the line at the foot of the window, also after the next start."""
        path = FOLDER / "records" / LAST
        path.unlink(missing_ok=True)
        write_private(path, text)

    @staticmethod
    def last_sending():
        try:
            return (FOLDER / "records" / LAST).read_text(encoding="utf-8")
        except (OSError, ValueError):
            return ""

    # ---- forgetting ----

    def forget_everything(self, window_open=False):
        """Delete the saved logins, the key and FOLDER. Returns what could not be deleted."""
        left = []
        for name in password_store.NAMES:
            try:
                password_store.delete(name)
            except Stop as stop:
                left.append("%s: %s" % (name, stop))
        self.direct, self.from_files, self.problems = {}, {}, {}
        try:
            here.stop_every_hour()
        except Stop as stop:
            left.append("the daily reading: %s" % stop)
        (FOLDER / "every day.json").unlink(missing_ok=True)
        for part in ("records", "test results", "tms window", "program"):
            shutil.rmtree(FOLDER / part, ignore_errors=True)
        SHARES.unlink(missing_ok=True)
        if window_open:  # its folder goes when it closes, and FOLDER with it
            (FOLDER / "settings.json").unlink(missing_ok=True)
            return left
        try:
            (FOLDER / "settings.json").unlink(missing_ok=True)
            (FOLDER / ".DS_Store").unlink(missing_ok=True)  # Finder's own note about the folder
            FOLDER.rmdir()
        except OSError:
            left.append("the folder %s, because something is still in it" % FOLDER)
        return left
