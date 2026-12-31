# NEPSE-Q

NEPSE-Q answers questions about NEPSE in the Agents tab. It reads your question by fixed rules and takes every figure from the records on your computer. There is no AI model in it, no key, and nothing to install.

This is the original NEPSE-Q. nepsequant.com runs a newer version. The code here is yours to read, change and improve under the AGPL-3.0, and improvements are welcome.

- [Use it](#use-it)
- [Improve it](#improve-it)

## Use it

### Switch it on

If you have never chosen an analyst, NEPSE-Q is already the one that answers. If you have, or if you opened the terminal before NEPSE-Q was added, switch in one of two ways:

- In the terminal, open the Agents tab (key `5`) and type `/agent nepse_q`.
- Or in the terminal's folder, run `./nqt-connect ai setup` and choose 1.

The header of the Agents tab then says NEPSE-Q. To go back to an AI model, type `/agent ollama`, `/agent openai` or `/agent anthropic`.

You can also ask from a shell, without opening the terminal:

```bash
python -m backend.nepse_q "How is NABIL doing?"
```

### Twenty questions to try

| Ask | You get |
|---|---|
| What is the price of NTC? | The last close, its day, and the change |
| NABIL ko bhau kati cha? | The same, asked in Nepali |
| नबिलको भाउ कति छ? | The same, in Nepali script |
| Price of NABIL on 3 March | The close of that day |
| How much did UPPER move last month? | From which close to which, in percent |
| How did hydropower do over 3 months? | The average move of the sector, its best and its worst |
| How did NEPSE do today? | The index, and how many companies rose and fell |
| 52 week high of NICA | The highest price and its day |
| Compare NABIL and NTC over 1 year | Which did better, and their figures side by side |
| Which is cheaper, NABIL or EBL? | Their P/E |
| Which banks have the lowest P/E? | A list in that order |
| Which companies have a P/E under 15? | All that fit, up to twenty |
| Which hydropower companies fell most this month? | A list with percents |
| Which sectors did best this month? | All sectors in order |
| What is the ROE of NABIL? | The figure, its day, and the middle of its sector |
| What dividend did NTC pay? | The last one, its book close, and the ones before |
| How much profit did CHCL make? | The last report, and the same months a year before |
| Any unusual volume today? | Companies that traded at least three times their usual volume |
| How are my shares doing? | Your paper shares, their worth and their gain |
| What is P/E? | What the word means |

It remembers the talk of the last half hour, so you can go on: after "How is NABIL doing?" ask "and NTC?", "last month?" or "what about the dividend?".

Small misspellings are understood ("dividnd"). A misspelt company is not guessed: you are asked which one you mean.

### What it does not do

- It gives no advice. "Best stock to buy?" gets you lists in the order of a figure, and you judge.
- It makes no forecasts.
- It has no news, no reasons behind a move, no broker data, no share issues, no gold or currency prices and no chart signals. An AI model may help with those.
- It does not review the strategy's picks and writes no briefs. With NEPSE-Q as the analyst, pressing `A` leaves the picks to the terminal's fixed rules, as when an AI model cannot be reached. The trade veto works as before.
- It answers in English, also when you ask in Nepali.
- When it does not understand a word that matters, it says so and does not guess.

### What to know about the figures

- They are as new as the records on your computer. When the prices are more than a week old, the answer says so. To refresh them, run `python scripts/ingestion/deterministic_daily_ingestion.py`.
- When the terminal is [connected to nepsequant.com](../README.md#connect-to-nepsequantcom), the newest price of a company comes from there.
- Older prices are adjusted for bonus shares. Cash dividends are not counted in a move.
- The move of a sector is the plain average of its companies, not the official index of the sector.
- Only some companies have dividends on record. "Not on record" does not mean that nothing was paid.

## Improve it

You need Python and the terminal's folder. You do not need a key, and most of the work is adding words.

### How a question travels

```text
"Which banks have the lowest P/E?"
      |
      v
words.py, days.py    the words that are known, and the days that are named
      |
      v
read.py              a small typed reading of the question
      |
      v
answers.py           one function for each kind of question
      |
      v
records.py           the only file that opens the database
```

Take that question. `pieces` in `read.py` goes over the text and lets each table of `words.py` take out the words it knows:

| Words | Table | Piece |
|---|---|---|
| P/E | `FIGURES` | `figures=("pe",)` |
| banks | `SECTORS` | `sector="Commercial Banks"` |
| lowest | `LOW` | `low=True` |
| Which, have, the | `FILLER` | they change nothing |

Nothing is left over, so the question was understood. `_whole` makes a reading of the pieces:

```bash
$ python -m backend.nepse_q --read "Which banks have the lowest P/E?"
rank sector=Commercial Banks figure=pe way=low
```

`rank` is the kind. `ANSWERS["rank"]` in `answers.py` is the function that is called. It asks `records.py` for the P/E of every bank, leaves out those at zero or below, puts the rest in order, and writes the answer with the day of the figures.

Had a word been left over, say "Which banks have the lowest P/E without NABIL?", the kind would be `unsure`, and the answer would name the word. That is the one rule not to break: never answer another question than the one that was asked.

### Add a word

Say people write "ukliyo" (उक्लियो) for "rose", and it is not understood. Nepali words are in `GLOSS` in `words.py`: the Roman spelling, the Nepali script, and the English that takes its place. Add a line:

```python
(r"ukliyo|ukleko", "उक्लियो|उक्लेको", "rose"),
```

Then look at how it is read:

```bash
python -m backend.nepse_q --read "kun bank dherai ukliyo aaja"
```

English words go into the table they belong to: `SECTORS`, `FIGURES`, `TOPICS`, `NOT_HELD` or `COMPANIES`. A word goes into `FILLER` only when it can be left out of every question without changing it. "Not", "without", "first" and "other" must never be there.

### Add a figure

The table `fundamentals` holds the number of shares of a company, and nothing answers it yet. It takes two lines. In `words.py`, in `FIGURES`:

```python
(r"shares outstanding|outstanding shares|listed shares", "shares"),
```

In `records.py`, in `FIGURES`: its name, how it is written, its column, its name in the website's data (none here), and whether only a figure above zero makes sense:

```python
"shares": Figure("number of listed shares", grouped, "shares_outstanding", "", True),
```

Now these work, with no other change:

```bash
python -m backend.nepse_q "Listed shares of NABIL"
python -m backend.nepse_q "Which banks have the most listed shares?"
```

### Add a kind of answer

Say you want "NABIL streak": on how many days in a row it has risen or fallen. It takes three steps.

1. The word, in `TOPICS` in `words.py`. Put it at the top, since the first pattern that fits takes the words:

   ```python
   ("streak", r"streak|days in a row"),
   ```

2. The reading, at the top of `_of_companies` in `read.py`:

   ```python
   if "streak" in p.topics:
       return Reading("streak", those)
   ```

3. The answer, in `answers.py`. The name in `@kind` puts it into the table:

   ```python
   @kind("streak")
   def streak(r: Reading, rec: Records) -> Answer:
       s = r.companies[0]
       line = _line(rec, s)
       signs = [(b.close > a.close) - (b.close < a.close) for a, b in zip(line, line[1:])][::-1]
       if not signs or signs[0] == 0:
           return Answer(f"{s} did not move on {day(line[-1].day)}, so it has no streak.")
       n = next((i for i, x in enumerate(signs) if x != signs[0]), len(signs))
       return Answer(f"{s} {'rose' if signs[0] > 0 else 'fell'} on {n} trading {'day' if n == 1 else 'days'} in a row up to {day(line[-1].day)}.")
   ```

An answer names its day or its quarter. When there is nothing on record, raise `NoRecord("...")` with a sentence that says what is missing. If you need data that `records.py` does not give yet, add a method there, not in `answers.py`.

### Run the check

`backend/nepse_q/questions.txt` is the practice file: 211 questions, each with the reading that is right.

```text
Which banks have the lowest P/E? | rank sector=Commercial Banks figure=pe way=low
How is NABIL doing? > and NTC? | how companies=NTC
NABIL price without dividends | unsure
```

` > ` stands between the questions of one talk. The file is always read as on 15 April 2026, so "last month" is March.

```bash
python -m backend.nepse_q --check
python -m backend.nepse_q --check tests/unit/nepse_q_unseen.txt
python -m pytest tests/unit/test_nepse_q.py tests/unit/test_nepse_q_wiring.py
```

The first prints each question that is read wrong, and a score. The rules were written with this file at hand, so all 211 are read right, and that says little about new questions. The second is the honest one: 40 questions that were written before they were ever tried and that nothing was changed for. 29 of them were read right, and the other 11 were refused. None was answered as another question. Please do not change the rules for a line of that file. Add a question of your own like it to the practice file and make that one work.

The check covers how questions are read. The tests cover the answers, on a small made-up market.

### What a good pull request holds

- One change: some words, one figure, or one kind.
- The questions that it makes work, added to `questions.txt` with the reading that is right.
- For a new word, also a question where that word must not be taken for it, if there is one.
- For a new figure or kind, a test in `tests/unit/test_nepse_q.py`.
- The check at full score, the unseen file not lower than before, and the tests passing.
- Answers in short, plain sentences, with a day or a quarter, and without advice.

A question that was read wrong is worth reporting even without a fix. Open an issue with the question as you typed it and what you expected.
