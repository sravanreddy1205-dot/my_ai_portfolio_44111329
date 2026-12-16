# 3. Slide outline

**Prompt used:** "Create a 6-slide outline to present my Customer Review Sentiment Analyzer to my trainer in 5 minutes. For each slide give a title and 3 short bullets."

## Slide 1 - Customer Review Sentiment Analyzer
- AI-03 mini-project, T.I.M.E. Generative AI Placement Training
- Streamlit + Groq API + Pandas
- Gaddam Sai Sravan Kumar Reddy, 44111329

## Slide 2 - The Problem
- Reading hundreds of reviews by hand is slow
- Teams need to know what drives praise and complaints
- Star ratings alone can hide sarcasm and mixed opinions

## Slide 3 - How It Works
- Upload CSV, validate columns with pandas
- Remove names / emails / phones, then send ONE review to Groq
- Pandas does all counting; the AI only labels and explains

## Slide 4 - AI Safety Rules
- Label must be exactly Positive / Neutral / Negative in JSON
- Invalid output is rejected and re-requested (max 3 times)
- Invented review IDs are rejected

## Slide 5 - Testing and Improvement
- 10 tests: normal, sarcasm, mixed, Hinglish, privacy
- One prompt change (v1 to v2) and a re-test
- 18 offline checks pass without an API key

## Slide 6 - Limitations and Next Steps
- Regex redaction can miss unusual names
- AI can be wrong on sarcasm and Hinglish
- Next: more languages, larger datasets

**My edits:** merged two AI slides into "How It Works" and added the testing slide so the outline matches what I actually built.
