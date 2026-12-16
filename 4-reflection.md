# Reflection

**What I learned**
- A good prompt states the role, the exact output format and the rules. My sentiment prompt returns strict JSON with fixed labels, which made the AI output easy to check by code.
- The AI should not do the maths. In my analyzer pandas does every count and percentage, and the AI only labels text.
- AI-written code can pass the examples in the prompt and still be wrong. My phone-number regex erased dates until I tested it with my own edge cases (see `2-ai-coding`).

**What was difficult**
- Sarcastic, mixed and Hinglish reviews, where the words sound positive but the meaning is negative.
- Protecting privacy with regex. It is a safety net, not a guarantee, so I documented its limits in the README.

**What I would do differently**
- Write the test cases before asking the AI for code.
- Run the 10 real-API tests earlier and compare prompt v1 and v2 with real numbers.

**How I will use AI at work**
- Use AI for first drafts (code, emails, summaries) and always check the result myself before sharing it.
- Never put real personal data in a prompt, and keep API keys out of the repository.
