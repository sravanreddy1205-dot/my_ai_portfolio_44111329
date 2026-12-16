# AI Coding - code + bug found & fixed

**Task:** write a function that hides phone numbers in customer reviews before the text is sent to the Groq API (Responsible AI / privacy rule of the Review Sentiment Analyzer).

**Code:** [`phone_redaction_demo.py`](phone_redaction_demo.py) (run `python phone_redaction_demo.py`)

## Prompt given to the AI
> Write a Python function that replaces phone numbers in a review with [PHONE]. Numbers can look like `98765 43210` or `+91 98765 43210`. Use a regex. Return the cleaned text.

## AI's first draft (v1)
A single regex: an optional `+`, a digit, 8-16 digits/spaces/dashes/dots/brackets, then a digit. It replaced every match with `[PHONE]`.

## Bug found
I wrote 5 test cases (2 phone numbers, a date, a price, a normal sentence). v1 passed 4/5 and **failed the date test**:

```
FAIL  'Ordered on 2026-12-05, arrived late' -> 'Ordered on [PHONE], arrived late'
```

**Why:** `2026-12-05` is 10 characters of digits and dashes, so the pattern "looks like" a phone number. Real dates (and long order numbers) were being erased, which damages the review text the AI must read.

## Fix (v2)
Keep the regex, but only redact a match when it contains **at least 10 digits** (a date has 8). One small function:

```python
def repl(m):
    digits = sum(ch.isdigit() for ch in m.group(0))
    return "[PHONE]" if digits >= 10 else m.group(0)
```

## Result after the fix
v1: 4/5 passed -> v2: **5/5 passed**. The same digit-count check is used in `redact_pii()` in `mini_project/app.py`, and `mini_project/tests_offline.py` ("redaction leaves dates / normal text alone") covers it: 18/18 offline checks pass.

## Lesson
AI code often works on the examples in the prompt. The bug only showed up because I tested with inputs the prompt did not mention. Always test edge cases yourself.
