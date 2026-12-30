# What the helper and nepsequant.com say to each other

This is everything the helper can ask of nepsequant.com: four addresses. They are listed in `nepse_helper/gate.py` under ALLOWED, and a test fails if one is added. The website itself is not part of this repository.

## Connecting, with a code

1. The signed-in person presses Connect on the website and gets a code. It works once, for two minutes, for that account and the portfolio then open.
2. `POST /api/cli/helper/pair` with `{"code": "...", "email": "..."}`. The answer is `{"account": "s***@example.com", "ticket": "..."}`. 404 for a wrong code, a wrong address or a code out of time, always in the same words.
3. The helper shows the account and asks. After a yes: `POST /api/cli/helper/pair/yes` with `{"ticket": "...", "computer": "Mac" or "Windows"}`. The answer is `{"key": "nqh_...", "account": "..."}`. There is no key before this. 409 when too many helpers are connected already.

The code does nothing without the email address of its own account, and the person is asked for their own. So a stranger's code does not work with it. A person who is also talked into typing the stranger's address is still tricked, and the helper warns of exactly that in the box.

No custom address (`nepsequant-helper://`) is used, so no link can start this.

## Sending, with the key

1. `POST /api/cli/holdings/import/preview-bundle` with `Authorization: Bearer nqh_...` and `{"files": [{"name": "...", "text": "..."}]}`: the four files and titles in `nepse_helper/clean.py` under SENT, and nothing else. The server checks every cell again and refuses the whole import (422) if one is not a symbol, a date, a number or a fixed word. The answer is `{"import_token": "...", "lines": 12}`.
2. `POST /api/cli/holdings/import/confirm` with `{"import_token": "...", "mode": "append"}`. The answer is `{"received": true}`, also when the import has to wait for the person's answer on the website, so a key learns nothing about what is saved.

401: disconnected, the helper forgets its key. 403: not a helper's key, or the website is not open for this account yet. 413 and 422: too large, or not what the helper sends. 429: too many imports.

The key can hand in lines and do nothing else. Every other address of the website refuses it.
