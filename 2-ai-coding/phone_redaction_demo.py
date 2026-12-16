"""AI coding sample: phone-number redaction (used in the Review Sentiment Analyzer).

Run:  python phone_redaction_demo.py
It shows the BUGGY v1, the FIXED v2, and checks both against the same test cases.
"""
import re

PHONE_RE = re.compile(r"(?<![\w])\+?\d[\d\s().-]{8,16}\d(?![\w])")


def redact_phones_v1(text):
    """v1 (AI first draft): replace anything that LOOKS like a phone number."""
    return PHONE_RE.sub("[PHONE]", text)


def redact_phones_v2(text):
    """v2 (fixed): only redact a match that really has 10 or more digits."""
    def repl(m):
        digits = sum(ch.isdigit() for ch in m.group(0))
        return "[PHONE]" if digits >= 10 else m.group(0)
    return PHONE_RE.sub(repl, text)


# (input, expected output)
CASES = [
    ("Call me on 98765 43210", "Call me on [PHONE]"),
    ("Call +91 98765 43210 now", "Call [PHONE] now"),
    ("Ordered on 2026-12-05, arrived late", "Ordered on 2026-12-05, arrived late"),   # date must stay
    ("Paid 1,299.00 and 1,199.00 later", "Paid 1,299.00 and 1,199.00 later"),         # prices must stay
    ("Great product, five stars", "Great product, five stars"),
]


def run(fn):
    passed = 0
    for text, expected in CASES:
        got = fn(text)
        ok = got == expected
        passed += ok
        print(f"  {'PASS' if ok else 'FAIL'}  {text!r} -> {got!r}")
    print(f"  => {passed}/{len(CASES)} passed\n")
    return passed == len(CASES)


if __name__ == "__main__":
    print("v1 (buggy):"); run(redact_phones_v1)
    print("v2 (fixed):"); assert run(redact_phones_v2)
