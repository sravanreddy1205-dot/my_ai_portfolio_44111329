# Customer Review Sentiment Analyzer (AI-03)

T.I.M.E. Generative AI Placement Training - Mini-Project 03. Built with **Streamlit + Groq API + Pandas**.

Business teams upload product reviews and see which aspects (price, quality, delivery, packaging, service) drive positive and negative feedback.

## Live App Link

**TODO: paste your `https://<your-app>.streamlit.app` link here after deploying.**

## Problem & Dataset Source

Reading hundreds of reviews by hand is slow. The app classifies every review as **Positive / Neutral / Negative** with a one-line reason, extracts the **aspects** mentioned, summarises the **top 3 complaints** for a product, and compares the AI sentiment with the star rating.

- File: `data/product_reviews.csv` - **120 synthetic reviews**, created by `generate_data.py` (seeded, so reproducible). No real customer data.
- Columns: `review_id, product, rating (1-5), review_text, review_date (YYYY-MM-DD)`
- It deliberately includes edge cases: sarcastic reviews, mixed reviews, Hinglish reviews, reviews containing (fake) names / emails / phone numbers, and star-vs-text mismatches.

## AI Workflow

```
CSV upload -> validate columns (pandas) -> overview stats (pandas)
          -> redact names / emails / phones (Python) -> ONE review text -> Groq
          -> strict JSON validation -> invalid? REJECT + RE-REQUEST (max 3) -> results table (pandas)
          -> aspect chart, rating-vs-AI agreement, mismatch explanation, top-3 complaints, CSV download
```

| Step | Who does it |
|---|---|
| Counts, totals, averages, filters, charts' numbers, agreement % | **pandas** (never the LLM) |
| Sentiment label, one-line reason, aspects (JSON list) | Groq LLM, one review per call |
| Top 3 complaints for a product | Groq LLM, given up to 40 redacted negative reviews; supporting-review counts are recomputed by pandas |
| Mismatch explanation (optional button) | Groq LLM, given only the mismatched reviews (max 15) |

**AI rule enforced in code (`validate_sentiment` + `ask_validated`):** the label must be exactly `Positive`, `Neutral` or `Negative` in valid JSON. Anything else (wrong label, wrong capitalisation, extra text, invalid aspect, unparseable JSON) is **rejected and re-requested up to 3 times, never fixed by hand**. If it still fails, the review is shown as `rejected: ...` in the table. For complaints and explanations, any review ID that was not in the input is rejected the same way (no invented IDs).

All prompts are in `prompts/prompts.md` (copied word-for-word from `app.py`).

## Model Used

`openai/gpt-oss-20b` via the **Groq API** (temperature 0, JSON mode).

## Test Results (pass / fail)

See [`test-log.md`](test-log.md). It holds the 10 test inputs, including a sarcastic review, a mixed review and Hinglish reviews, with Pass / Fail recorded by `run_tests.py`.

**Summary: TODO - after running `python run_tests.py`, write e.g. "7/10 passed (v1)".**

Offline checks that need no API key (`python tests_offline.py`): invalid label / bad JSON / invented IDs are rejected and re-requested, PII redaction, CSV validation and pandas calculations.

## Improvement & Re-test

ONE prompt change: added a single instruction line (rule 5) telling the model to judge the real meaning of sarcastic reviews and to use Neutral when a review has both strong praise and strong complaints (`prompts/prompts.md`, v1 -> v2). The sidebar lets you switch prompt versions.

**Result: TODO - paste the honest conclusion that `run_tests.py` writes at the bottom of `test-log.md`** (it reports whether the change helped, did nothing, or made things worse).

## Responsible AI Checks

- **Mismatch reporting:** the "Rating vs AI" tab compares AI sentiment with the star rating (4-5 Positive, 3 Neutral, 1-2 Negative), shows the agreement % and a confusion matrix, lists every mismatch with the AI's reason, and can ask the AI to classify the likely cause (sarcasm, mixed review, rating/text inconsistent, language or slang, AI error).
- **Privacy:** emails, phone numbers, links and names (intro phrases like "my name is ...", signatures, plus any names typed in the sidebar) are replaced with `[EMAIL]`, `[PHONE]`, `[NAME]` before text is sent. Star ratings are never sent with the text. Only one review (or at most 40 for complaints) is sent at a time, never the whole CSV.
- **Limitations:** redaction is regex-based best effort, so unusual name formats can slip through; do not upload real personal data. The aspect chart counts a review's overall sentiment for each aspect it mentions, so a mixed review adds to the aspects it names. AI labels can be wrong on sarcasm, mixed or Hinglish text; use them to guide reading, not as final decisions.
- **Secrets:** the API key is read from `st.secrets` or `.env`; it is never in the code or the repo.

## Run locally

```bash
pip install -r requirements.txt
# put your key in .streamlit/secrets.toml  (GROQ_API_KEY = "gsk_...")  or in .env
python generate_data.py        # optional: re-create data/product_reviews.csv
streamlit run app.py           # http://localhost:8501
python tests_offline.py        # no key needed
python run_tests.py            # needs the key; writes test-log.md
```

## Deploy on Streamlit Community Cloud

1. Push the repo to GitHub (never `.streamlit/secrets.toml` or `.env`; both are in `.gitignore`).
2. share.streamlit.io -> Create app -> pick the repo, branch `main`, file `app.py`.
3. Advanced settings -> Secrets: `GROQ_API_KEY = "gsk_your_real_key_here"` -> Deploy.
4. Open the app, tick the sample CSV, run the analysis end-to-end, then paste the link above.

## Project structure

```
app.py                  Streamlit UI + pandas + Groq logic (single file)
generate_data.py        creates data/product_reviews.csv (120 synthetic reviews)
data/product_reviews.csv
prompts/prompts.md      every prompt used
requirements.txt        streamlit, pandas, groq
.env.example            placeholder key only
.gitignore              blocks .env and .streamlit/secrets.toml
test-log.md             10 tests + prompt improvement
run_tests.py            runs the 10 tests on the real API, writes test-log.md
tests_offline.py        API-free checks of the validation rules
README.md
```
