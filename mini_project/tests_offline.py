"""Offline checks (no API key, no internet): python tests_offline.py

Uses a fake Groq client to prove the AI rule: an invalid label or unparseable JSON
is REJECTED and RE-REQUESTED, never repaired by hand.
"""
import json

import pandas as pd

import app

app.RATE_LIMIT_WAIT = 0  # no sleeping in tests


class FakeClient:
    """Returns the queued replies one by one; records how many calls were made."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        self.calls += 1
        content = self.replies.pop(0)
        if isinstance(content, Exception):
            raise content
        msg = type("M", (), {"content": content})
        return type("R", (), {"choices": [type("C", (), {"message": msg})]})


GOOD = json.dumps({"sentiment": "Positive", "reason": "Customer loves it.", "aspects": ["quality"]})
results = []


def check(name, condition):
    results.append((name, bool(condition)))
    print(("PASS  " if condition else "FAIL  ") + name)


# 1. valid reply accepted first time
c = FakeClient([GOOD])
out = app.analyze_review(c, "Great product")
check("valid JSON accepted on attempt 1", out["sentiment"] == "Positive" and out["attempts"] == 1 and c.calls == 1)

# 2. label outside the 3 values -> rejected and re-requested
bad_label = json.dumps({"sentiment": "Good", "reason": "x", "aspects": []})
c = FakeClient([bad_label, GOOD])
out = app.analyze_review(c, "Great product")
check("label 'Good' rejected, re-requested, then accepted", out["attempts"] == 2 and c.calls == 2)

# 3. wrong capitalisation is NOT fixed by hand
c = FakeClient([json.dumps({"sentiment": "positive", "reason": "x", "aspects": []}), GOOD])
out = app.analyze_review(c, "Great product")
check("'positive' (lower case) rejected, not auto-fixed", out["attempts"] == 2)

# 4. unparseable JSON -> re-requested
c = FakeClient(["Sure! Here is the JSON: {sentiment: Positive}", GOOD])
out = app.analyze_review(c, "Great product")
check("unparseable JSON rejected and re-requested", out["attempts"] == 2)

# 5. invalid aspect -> rejected
c = FakeClient([json.dumps({"sentiment": "Neutral", "reason": "ok", "aspects": ["colour"]}), GOOD])
check("aspect outside allowed list rejected", app.analyze_review(c, "meh")["attempts"] == 2)

# 6. always invalid -> raises after MAX_RETRIES
c = FakeClient(["nope"] * app.MAX_RETRIES)
try:
    app.analyze_review(c, "x")
    raised = False
except app.InvalidAIOutput:
    raised = True
check(f"always-invalid output gives up after {app.MAX_RETRIES} attempts", raised and c.calls == app.MAX_RETRIES)

# 7. API error classes
class AuthenticationError(Exception):
    pass


try:
    app.analyze_review(FakeClient([AuthenticationError("401")]), "x")
    ok = False
except app.AIServiceError as exc:
    ok = "API key" in str(exc)
check("authentication error becomes a clear AIServiceError", ok)


class RateLimitError(Exception):
    pass


c = FakeClient([RateLimitError("429"), GOOD])
check("rate limit retried then succeeds", app.analyze_review(c, "x")["sentiment"] == "Positive")

# 8. PII redaction
txt, n = app.redact_pii(
    "My name is Rahul Verma, email rahul.verma@example.com, phone 98765 43210. Great. - Rahul Verma"
)
check("redaction removes email, phone and names", n >= 4 and "@" not in txt and "98765" not in txt and "Rahul" not in txt)
txt, n = app.redact_pii("Delivered on 2026-12-07 and works well - very good")
check("redaction leaves dates / normal text alone", n == 0)

# 9. complaints: invented review_id rejected
cands = [{"review_id": "R1", "text": "late"}, {"review_id": "R2", "text": "torn box"}]
invented = json.dumps({"complaints": [{"title": "Late", "detail": "Late delivery", "review_ids": ["R9"]}]})
valid = json.dumps({"complaints": [{"title": "Late", "detail": "Late delivery", "review_ids": ["R1"]}]})
c = FakeClient([invented, valid])
out = app.summarise_complaints(c, cands)
check("complaint with invented review_id rejected, then valid one accepted", c.calls == 2 and out[0]["review_ids"] == ["R1"])

# 10. dataframe validation
good_df, err, warns = app.validate_dataframe(pd.read_csv("data/product_reviews.csv"))
check("sample CSV has >=100 valid rows", err is None and len(good_df) >= 100)
check("wrong file shows clear error", app.validate_dataframe(pd.DataFrame({"a": [1]}))[1].startswith("Wrong file"))
check("empty file shows clear error", "empty" in app.validate_dataframe(pd.DataFrame())[1])
messy = pd.DataFrame(
    {
        "review_id": ["A", "A", "B", "C"],
        "product": ["p"] * 4,
        "rating": [5, 5, 9, 3],
        "review_text": ["ok", "ok", "bad rating", ""],
        "review_date": ["2026-01-01"] * 4,
    }
)
clean, err, warns = app.validate_dataframe(messy)
check("invalid rating / blank text / duplicate id rows are dropped with warnings", err is None and len(clean) == 1 and len(warns) == 3)

# 11. pandas aggregations
fake = {r: {"sentiment": s, "reason": "r", "aspects": a, "status": "ok", "attempts": 1}
        for r, s, a in [("R001", "Positive", ["price", "quality"]), ("R002", "Negative", ["delivery"]), ("R003", "Neutral", [])]}
sub = good_df[good_df["review_id"].isin(fake)]
res = app.build_results_df(sub, fake)
table = app.aspect_sentiment_table(res)
check("aspect table counts come from pandas", table.loc["price", "Positive"] == 1 and table.loc["delivery", "Negative"] == 1)
pct, conf = app.agreement_stats(res)
check("agreement % and confusion matrix computed", pct is not None and conf.values.sum() == 3)
check("rating distribution covers 1-5", list(app.rating_distribution(good_df).index) == [1, 2, 3, 4, 5])

failed = [n for n, ok in results if not ok]
print(f"\n{len(results) - len(failed)}/{len(results)} offline checks passed")
raise SystemExit(1 if failed else 0)
