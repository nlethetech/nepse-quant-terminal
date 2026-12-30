# NEPSE Quant Helper

A small program for your own computer. It reads your shares from **MeroShare** and your past trades from **TMS** and shows them to you. If you want, it hands them to the [NEPSE Quant Terminal](../README.md) on your computer, or to your account on [nepsequant.com](https://nepsequant.com).

**It only reads.** It has no code to place, change or cancel an order, to apply for an IPO, or to change anything in MeroShare. You type the captcha and press Login yourself. Your passwords never go to NEPSE Quant.

Version 0.1, a first version. Free and open source ([AGPL-3.0](../LICENSE)).

## What it works with

| | |
|---|---|
| MeroShare | Yes, whichever broker you have |
| NEPSE's TMS (`tmsNN.nepsetms.com.np`) | Yes. Tried with a real account at one broker so far |
| **ATrad, or a broker's own trading system** | **Not tried, and it does not read it yet.** [You can help](#your-broker-uses-atrad-or-another-system) |
| macOS | Yes, tried |
| Windows 10 and 11 | Made for it, but not yet tried by a person on a real Windows computer |
| Linux | No |

## Start it

1. **Download** [NEPSE-Quant-Helper.zip](https://github.com/nlethetech/nepse-quant-terminal/releases/download/helper-v0.1/NEPSE-Quant-Helper.zip) and open it so that you get a normal folder. On Windows, right-click it and choose **Extract All**. If you have the terminal already, the helper is in its folder `helper`.
2. **Double-click** `Start the helper.command` on a Mac, or `Start the helper.bat` on Windows. Nothing is installed.
3. Press **Connect** next to MeroShare, then next to TMS, and look at what was read.

You need Python 3.9 or newer from [python.org](https://www.python.org/downloads/), and Google Chrome or Microsoft Edge. The Python that Apple adds to a Mac is not enough. If Python is missing, the start file says what to do.

**If your Mac says that it cannot check the file:** press Done, open System Settings, then Privacy & Security, scroll down to the line about this file and press Open Anyway. This switches off Apple's check for this one file, so do it only if you downloaded the helper from this page.

## Use your shares in the terminal

In the terminal, open **Account** (`9`) and press **OPEN HELPER**, or run `./nqt-connect helper`. In the helper, connect MeroShare and press **Use in my terminal**. The file then stands in the terminal's SEED field: type a name and a NAV and press **N NEW**. You get a *paper* account, with virtual money, that starts with your real shares and what you paid for them. No website account is needed.

## Send them to nepsequant.com

Sending is off when you open the helper. "Send to NEPSE Quant" shows every line that would go, and nothing goes before you press Send there. The website opens this step by step: if you do not see **Connect** in the import window of your Portfolio, it is not open for your account yet.

**Every day by itself:** under Settings you can let the helper read MeroShare once a day and send what changed. It is off until you turn it on, and one press turns it off. It never opens TMS: for the exact price of what you sold, read TMS now and then yourself.

## Before you use it

- A TMS login can trade. TMS has no login that can only read, so "only reads" is a promise that this code keeps, not a limit set by TMS. That is why the code is here for everyone to check.
- NEPSE, CDSC and the makers of TMS have not checked or approved this helper. Look at the rules of your broker, and use only your own accounts.
- Compare what it shows with MeroShare and TMS. If something differs, trust them, and [tell us](https://github.com/nlethetech/nepse-quant-terminal/issues/new?template=helper-problem.yml).
- It comes without any warranty, and it is not financial advice.

## Your broker uses ATrad or another system

Some brokers do not use NEPSE's TMS but ATrad or a system of their own. We have no such account, so we could not try it. If you have one, you can help everybody who has the same:

- **Open an issue:** [Another trading system](https://github.com/nlethetech/nepse-quant-terminal/issues/new?template=helper-other-tms.yml). Say which broker and what the address of the login page is.
- **Or send a pull request.** Make a branch, and begin with `nepse_helper/tms_window.py` (the window and how the trades are asked for) and `nepse_helper/gate.py` (the list of addresses it may use). The rules stay the same for every system: it only reads, the person types the captcha and presses Login, no address that could place an order is on the list, and the tests use a made-up site.

**Never put a password, client code, BOID, cookie or a screenshot of your account in an issue or a pull request.** They are public.

## Check it yourself

- In plain words, all it does: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)
- The list of every address it may use: [`nepse_helper/gate.py`](nepse_helper/gate.py). Begin here.
- The list of everything it can send: [`nepse_helper/clean.py`](nepse_helper/clean.py)
- What it says to nepsequant.com: [docs/SERVER_CONTRACT.md](docs/SERVER_CONTRACT.md)

It uses only what comes with Python. To run the tests, in this folder: `python3 -m unittest` (Windows: `py -3 -m unittest`). They use made-up sites on your own computer and no real login. GitHub runs them on macOS and Windows for every change.
