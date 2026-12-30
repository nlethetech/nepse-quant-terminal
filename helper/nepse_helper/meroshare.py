"""Reads the transaction history and the average costs from MeroShare."""

from datetime import date, timedelta

from . import Stop, clean, gate

FIRST_DAY = "2010-01-01"
PAGE, MOST_PAGES = 500, 40


def _ask(method, address, body=None, token=None):
    return gate.request("MeroShare", method, address, body, token)


def _changed():
    return Stop("MeroShare's answer looks different from what the helper knows. The site may have changed.")


def _no_login(advice, status=0):
    stop = Stop("MeroShare did not log you in. " + advice, status)
    stop.wrong_login = True
    return stop


def _need(answer, *names):
    """These fields of an answer. A field that is not there stops the reading: it is never taken as 0."""
    if not isinstance(answer, dict):
        raise _changed()
    for name in names:
        if name not in answer:
            raise Stop("MeroShare's answer has no field '%s', which the helper needs. The site may have changed, "
                       "so nothing was kept." % name)
    return [answer[name] for name in names]


def _rows(items, build, problems, what):
    """Cleaned rows. What cannot be read is named in problems, never dropped silently."""
    rows = []
    for number, item in enumerate(items, 1):
        try:
            rows.append(build(item))
        except clean.Unreadable as why:
            problems.append("%s, line %d: left out, %s" % (what, number, why))
    return rows


def _history(item):
    return clean.history_row(*_need(item, "script", "transactionDate", "creditQty", "debitQty", "balAfterTrans",
                                    "historyDesc"))


def _cost(item):
    return clean.cost_row(*_need(item, "scrip", "totalQuantity", "averageBuyRate", "totalCost", "lastModifiedDate"))


def read(dp, username, password, step=lambda text: None, names=None):
    """Log in once and read. Returns ({table name: rows}, problems).

    MeroShare can lock an account after several wrong logins, so a login that
    was refused is never tried again here."""
    step("Finding your DP")
    _, dps = _ask("GET", "/api/meroShare/capital/")
    try:
        client = next((int(d["id"]) for d in dps if str(d["code"]).strip() == dp), None)
    except (TypeError, KeyError, ValueError):
        raise _changed() from None
    if client is None:
        raise Stop("MeroShare has no DP with the number you typed. The password was not sent.")
    step("Logging in to MeroShare")
    try:
        headers, _ = _ask("POST", "/api/meroShare/auth/", {"clientId": client, "username": username, "password": password})
        token = headers.get("Authorization")
        if not token:
            raise _no_login("Log in on its website first: it may want a new password.")
    except Stop as stop:
        # 408 and 429 mean "too slow" and "too often". 403 can also be a locked account, so it counts as a no
        if 400 <= stop.status < 500 and stop.status not in (408, 429):
            raise _no_login("Check it on its website before you try again: several wrong logins can lock your "
                            "account (%d)." % stop.status, stop.status) from None
        raise

    # This answer also holds a name and other details. Only two numbers are used,
    # and they go back to MeroShare and nowhere else.
    _, own = _ask("GET", "/api/meroShare/ownDetail/", token=token)
    step("Reading your share history")
    try:
        demat, client_code = _need(own, "demat", "clientCode")
        items = []
        for page in range(1, MOST_PAGES + 1):
            _, answer = _ask("POST", "/api/meroShareView/myTransaction/", {
                "boid": demat, "clientCode": client_code, "script": None, "requestTypeScript": False,
                "fromDate": FIRST_DAY + "T00:00:00.000Z",
                "toDate": (date.today() + timedelta(days=1)).isoformat() + "T00:00:00.000Z",
                "page": page, "size": PAGE}, token)
            some, total = _need(answer, "transactionView", "totalItems")
            items += some
            if len(items) >= int(total):
                break
            if len(some) < PAGE or page == MOST_PAGES:
                raise Stop("MeroShare gave only %d of your %d history lines, so nothing was kept." % (len(items), int(total)))
        step("Reading your average costs")
        _, answer = _ask("POST", "/api/myPurchase/waccReport/", {"demat": demat}, token)
        costs = _need(answer, "waccReportResponse")[0] or []
        for item in costs if names is not None else ():  # for the window only. A name is never sent
            symbol, name = str(item.get("scrip") or "").strip().upper(), item.get("scripName")
            if symbol and isinstance(name, str) and name.strip() and name.strip().upper() != symbol:
                names[symbol] = " ".join(name.split())[:80]
        problems = []
        return {
            "meroshare_history.csv": clean.newest_first(_rows(items, _history, problems, "MeroShare history")),
            "meroshare_average_cost.csv": _rows(costs, _cost, problems, "MeroShare average cost"),
        }, problems
    except (TypeError, KeyError, ValueError, AttributeError):
        raise _changed() from None
