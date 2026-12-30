# How the helper works

The helper is a small program that runs on your own computer. It reads your shares and trades, shows them to you, and can send them to your NEPSE Quant account. This page says what it does and where in the code you can check it.

## The most important thing first

A TMS login can trade. TMS does not offer a login that can only read. So "read only" is a promise that this code keeps. It is not a limit set by TMS. That is why the code is short and open: you, or someone you trust, can check it.

## What it reads

**From MeroShare:** your transaction history and your average cost report. You type your DP number, username and password, and the helper logs in for you. To open those two pages, MeroShare needs two of your account numbers. The helper asks MeroShare for them and gives them back to MeroShare only. That same answer also holds your name and other details. The helper does not use, show or save them.

**From TMS:** your past trades. A browser window opens on your broker's login page. The helper fills in your user name and password. **You type the captcha and you press Login yourself.** The helper has no code that reads the captcha picture. When you are in, the helper replaces the page with a short notice, reads your past trades, asks TMS to log out, and closes the window.

**From files, if you prefer:** you can download the files from TMS or MeroShare yourself and pick them in the helper. It opens only the files you picked, and ignores those that are not from TMS or MeroShare. (The plain window, described further below, asks for a folder instead and opens the spreadsheet files directly in it.)

**Only NEPSE's own TMS.** That is the one with an address like `tms19.nepsetms.com.np`. The helper has not been tried with ATrad or with any other trading system that a broker runs itself, and it opens no other address. MeroShare works whichever broker you have.

## What it can hand to the NEPSE Quant Terminal

The open-source terminal on your computer can start a paper account, with virtual money, from your shares. Only when you press "Use in my terminal", or Save next to "NEPSE Quant Terminal" under Settings, the helper writes the file `my shares.csv` in its own folder. It holds the symbol, the number of shares, the average cost and the last day shares came in. Shares without a known cost are left out and named. The file stays on your computer. The terminal reads this one file and nothing else of the helper: no login, no key and no records.

## What it sends to nepsequant.com

When you open the helper, sending is switched off. While it is off, nothing about your shares goes to NEPSE Quant. (The daily reading, which you can turn on yourself, is described in the next part.) "Send to NEPSE Quant" opens a sheet with everything that would go. Only when you press Send there is sending switched on, for this one time. Then it is off again. If you close the sheet, nothing was sent. The line at the foot of the window says whether something was sent, and when. (The plain window has a switch for sending and a Send button instead.)

Before the first sending the helper has to be connected to your account. On the website you press Connect and see a code. It works once, for two minutes. You type it into the helper together with your own email address. The helper then shows which account the code belongs to and asks whether it is yours. Only after your yes does it get a key and keep it. Only the code, the address and the word Mac or Windows are sent for this.

**Never type a code that somebody sent you.** NEPSE Quant never asks anybody to type a code given by someone else. With a stranger's code your shares would go to the stranger. That is why the helper asks for your own address: a stranger's code does not work with it. If somebody asks you to type an address that is not yours, stop.

The website shows the connected helper and when it was last used. Press Disconnect there and its key stops working at once.

Before each sending it shows you all the lines that would go, tells you which account it goes to, and asks. It sends only these things:

1. The company's symbol, for example NABIL.
2. Numbers of shares.
3. Dates.
4. Prices, average costs and total costs. MeroShare's average cost already has the fees in it. The helper sends no separate fees.
5. Whether a trade was BUY or SELL, and one fixed word for how shares came or went, for example IPO, BONUS or TRANSFER. "ON-CR" means bought in the market and "ON-DR" means sold in the market.

Your NEPSE Quant key goes along, so that the site knows whose account it is.

It does not send your name, BOID, demat number, client number, phone number, bank or any password. If a line cannot be read, the helper leaves it out and tells you so.

A new sale is saved when TMS has the trade for it, and stays named on your Portfolio page until you mark it as seen. If a holding would become smaller for any other reason, if very much is sold or added at once, or a line looks like a corrected copy of one that is already there, NEPSE Quant does not save it. It asks you first, on the website. Very much means: more than half of your shares in more than two companies, more than a third of your shares' value, or new shares worth more than all you had. This counts from the last time you marked the imports as seen, so many small sends do not get round it. The first import into an empty portfolio is not asked about for its size.

You can undo an import there at least until you mark it as seen, and always if it lowered a holding. When 30 imports are not marked as seen, the next one waits until you have looked.

The key can only hand in shares and trades. It cannot read, change or delete anything on NEPSE Quant.

The website opens this step by step. If you do not see Connect in the import window of your Portfolio, it is not open for your account yet. Reading, looking and the terminal work without it.

## Every day by itself, if you want

This is off until you turn it on: Settings, "Every day", Turn on. The helper then says what it will do and for which account, and asks. It needs a MeroShare login that you saved and a connection to your NEPSE Quant account.

While it is on, your computer starts the helper once an hour, without a window, and the helper ends at once if today is done already. Once a day it logs in to MeroShare, reads your share history and your average costs, and compares them with what it sent the last time. If something changed, it sends the same two tables as by hand, **without showing them to you first**. If nothing changed, it sends nothing. NEPSE Quant adds only the lines it does not have yet, asks you on the website in the same cases as above, and you can undo each import there.

**It never opens TMS.** A captcha is for a person, so TMS is read only when you do it. MeroShare does not say for what price you sold. The website therefore takes that day's closing price for a sale, as an estimate, until you bring in your trades from TMS. It works out what you paid for new shares from the change of your average cost. That works once MeroShare has brought the average up to date, which can be days after the shares came. If you bought the same company more than once in between, those buys share one average.

It stops by itself, and tells you under Settings, if MeroShare refuses the saved login (the login is then deleted and not tried again), if you disconnect the helper on the website, or if the helper is connected to another account. If a site does not answer, it tries at most three times in one day. It does nothing while the helper's window is open.

For this the helper makes a copy of itself in its own folder, called `program`, and asks your computer to start it: on a Mac with the file `com.nepsequant.helper.every-day.plist` in your `Library/LaunchAgents`, on Windows with the task "NEPSE Quant Helper, every day" in the Task Scheduler. Your Mac may tell you that Python was added to what runs in the background. "Turn off" and "Forget everything" remove both. The code is `nepse_helper/daily.py`.

## What it never does

It has no code to place, change or cancel an order, to apply for an IPO, or to change anything in MeroShare.

It never reads or solves a captcha, and it never presses Login on TMS. We are not going to add that.

It does not hide what it is. If a site refuses it, it stops and tells you. It does not try to get round the refusal.

It does not repeat a login that was refused. If MeroShare says no to a saved login, the helper deletes it from the password store.

## Where your passwords are

You choose. There is a tick box for each login. Without the tick, the password is used once and not saved, and you type it again next time.

With the tick, the login is saved in your computer's own password store: Keychain on a Mac, Credential Manager on Windows. It is saved only after a reading that worked. The helper never writes it to a file or to its records.

TMS itself advises against saving your TMS password. Whoever has it can trade in your account. Think about that before you tick the box.

Your MeroShare password goes to MeroShare only. Your TMS password goes into your broker's TMS login page only. Neither is ever sent to NEPSE Quant.

Your NEPSE Quant key is always saved in the password store.

The password store protects against other people. It does not protect fully against other programs that you run on the same computer under your own name.

## What stays on your computer

The helper makes one folder in your home folder, called "NEPSE Quant Helper". A button under Settings shows it in Finder or Explorer. It holds a record of each time you used the helper, with the full text of anything that was sent, and your test results. These files show your shares and trades. They hold no passwords. After each use of the TMS window there is also a list of the addresses its page used and of those that were stopped. Your user name, numbers and everything behind a question mark are left out of it. It stays on your computer. If the helper does not get on with TMS, you can read this list and then decide whether to share it. The folder is set so that only your own user on the computer can open it. Someone who manages the computer can still get in.

## How to check this in the code

1. Which addresses it may use: `nepse_helper/gate.py`. The list for MeroShare and NEPSE Quant is called ALLOWED. The rules for the TMS window begin with TMS_. After you log in to TMS, reading the past trades is allowed, then logging out. The one exception is TMS_SCREEN, explained further below: TMS's own screen of past trades may load, and it can only read.
2. What may be sent: `nepse_helper/clean.py`. The list is called SENT.
3. The TMS window: `nepse_helper/tms_window.py`. The part called FILL is everything the helper does on the login page.
4. MeroShare: `nepse_helper/meroshare.py`.
5. The daily reading: `nepse_helper/daily.py`, and its tests in `tests/test_daily.py`.
6. Passwords: `nepse_helper/password_store.py`. What differs between a Mac and Windows, such as the password store, private folders and starting the browser: `nepse_helper/system_mac.py` and `nepse_helper/system_windows.py`.
7. Showing, asking and sending, and the file for the terminal: `nepse_helper/helper.py`. The helper's own window: `nepse_helper/app_window.py` and its page `nepse_helper/window.html`. The plain window: `nepse_helper/window.py`.
8. Starting a browser window and the private line to it: `nepse_helper/browser.py`.
9. The tests that fail if an order address is added to these lists, or if another file opens a connection by itself: `tests/test_rules.py`. The tests that the helper's own window has no way out: `tests/test_app_window.py`.

## What you should also know

The helper's own window is also a Chrome or Edge window, separate from your own browser and from the TMS window. It shows one page that is part of the helper. That page has no way to the internet and no way to other programs on your computer: every request it could make is stopped, and no web server runs for it. If MeroShare's answer names a company, the window shows that name. It is not sent. What you type there goes to the helper over a private line between the two programs, and the page empties its boxes at once. The page saves nothing. The window's folder is deleted when it closes. If your computer has no Chrome or Edge, or the browser does not listen to the helper, a plain window with the same buttons opens instead.

The TMS window is a real Chrome or Edge window, separate from your own browser. If a browser window says nothing to the helper within ten seconds of its start, the helper ends it and starts it once more. Nothing has been opened in it by then. It has no way to the internet of its own. The helper carries its encrypted requests to your broker's own TMS address and to nowhere else. For this the helper opens a small passage that only programs on your computer can use, and only while the TMS window is open. It cannot read what goes through it. The TMS login page takes its layout from other websites. The helper does not let it: it has its own copy of the one layout file that matters, called Bootstrap 4.0.0, and gives the page that. The other files are left empty, so a few small icons can be missing. The live lines that TMS uses for moving prices are cut off too, so prices may not move there. The browser does not offer to save your password in that window.

A login goes to TMS only after you press something in the window or press Enter, and one press is good for one login. A press is good for two seconds. While a login waits for TMS's answer, no other one goes, so a double click is one login. Loading the page again ends this wait. After TMS has answered a login, for example with "wrong captcha", only the login form's own button, or a link called Login, or Enter in its boxes counts. If the page tries to log in and the helper saw no such press, the login is not sent and the helper tells you what to do. If TMS accepts the login but its page then does something the helper does not know, the helper reads nothing, tries to log out, closes the window and tells you.

The helper asks TMS for your past trades itself, at most three times in one login. If TMS does not understand the question, the helper opens TMS's own screen of past trades in the same window. While that screen is open, it can load only the files of the page and a few settings that are named one by one in `nepse_helper/gate.py` under TMS_SCREEN. The helper stops the screen's question for the trades, looks at its form, and then asks in the same form, always with a first and a last day. If it cannot read for sure how the screen writes dates, it stops and says so. If the screen asks only after a press on Search, the helper asks you to press it. If TMS says no, for example because it refuses you, the helper stops.

If this still fails, the helper writes into the list of addresses how it asked and what kind of answer came: the names of the fields and TMS's own message. Of these it keeps only ordinary words from a short list in the code, such as "invalid", "date" or "token". Every other word becomes X and every number N. It writes no trades and no login. The list stays on your computer. Read it before you share it.

If TMS does not confirm the helper's logout, the helper opens the screen again and asks you to press Logout there. If TMS does not confirm that either, the helper tells you. The window's folder, with its cookies, is deleted either way. If it cannot be deleted, the helper tells you where it is.

If you close the helper while the TMS window is open, it first tries to log out, and then closes the window and deletes its folder. If you close the TMS window yourself after logging in, the helper tries to log out at once.

If the helper is ended by force, the TMS window loses its way to the internet in the same moment, so its page can send nothing more. There is no logout, but both windows close and their folders are deleted. On Windows a second small Python program waits beside each window for this and ends after deleting. After a power cut the folder can stay until you open the helper again. It then deletes the folder and tells you.

The helper would rather stop than show you a part as if it were all. If TMS or MeroShare gives only some of the lines, or a field it needs is missing, it says so and keeps nothing. If TMS uses another login address than the helper expects, your login is not sent, and the helper stops and shows you that address. Trades that are not marked as completed, in a list that has such a mark, are left out and named.

This helper is made for NEPSE Quant. It is not a product of TMS, NEPSE or CDSC, and none of them has checked or approved it.

## How to remove it

Open Settings, press "Forget" next to "Forget everything" and then "Forget everything" once more. This turns the daily reading off and deletes the saved logins, the key, the records and the test results. If something could not be deleted, it tells you what. Then delete the helper's own folder. Files you downloaded yourself stay where they are, and what was already sent to NEPSE Quant stays there until you delete it there.
