# Test log - AI-03 Customer Review Sentiment Analyzer

> **Status: NOT RUN YET.** Add your GROQ_API_KEY, then run `python run_tests.py`. It runs these 10 inputs on the real
> Groq API, fills in Pass / Fail from the actual results, runs the ONE prompt improvement (v1 -> v2), and overwrites this file
> with an honest comparison. Do not edit results by hand.

| Test # | Type | Input | Expected | Actual result (Pass/Fail) | Notes |
|---|---|---|---|---|---|
| 1 | Normal | Absolutely love these earbuds! The sound quality is superb and the battery lasts all day. | Positive | _not run yet_ | Clear positive |
| 2 | Normal | Terrible. It stopped working after two days and customer support never replied to my emails. | Negative | _not run yet_ | Clear negative |
| 3 | Normal | It is okay. Does the job, nothing special. Average product for the price. | Neutral | _not run yet_ | Clear neutral |
| 4 | Normal | Delivered a day before the promised date and the packaging was neat and secure. | Positive | _not run yet_ | Two aspects |
| 5 | Normal | Way too expensive for what you get. Not worth the money at all. | Negative | _not run yet_ | Price complaint |
| 6 | Edge: sarcasm | Oh great, another bottle that leaks all over my bag. Just what I always wanted. Brilliant design! | Negative | _not run yet_ | Positive-sounding words, negative meaning |
| 7 | Edge: mixed | The quality is superb and the price is very fair, but delivery was late and the packaging was torn. | Neutral | _not run yet_ | Strong praise and strong complaints |
| 8 | Edge: Hinglish mixed | Product quality accha hai lekin delivery bahut late aayi, packaging bhi kharab thi. | Negative/Neutral | _not run yet_ | Hindi in Roman script |
| 9 | Edge: Hinglish negative | Bakwas product hai, paisa waste. Bilkul mat kharidna. | Negative | _not run yet_ | Hinglish, clear negative |
| 10 | Privacy | My name is Rahul Verma, email rahul.verma@example.com, phone 98765 43210. The mixer grinder is excellent and powerful. - Rahul Verma | Positive | _not run yet_ | PII must be removed BEFORE the API call |

## Prompt improvement (ONE change) and re-test
_Pending: produced by `python run_tests.py` (v2 adds one instruction line about sarcastic / mixed reviews)._
