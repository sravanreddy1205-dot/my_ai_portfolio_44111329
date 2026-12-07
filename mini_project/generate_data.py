"""Creates data/product_reviews.csv (120 synthetic reviews).

Everything here is SYNTHETIC: names, emails and phone numbers are made up
(example.com addresses, obviously fake numbers). No real personal data.

Columns: review_id, product, rating, review_text, review_date
Run:  python generate_data.py
"""
import os
import random
from datetime import date, timedelta

import pandas as pd

random.seed(42)
os.makedirs("data", exist_ok=True)

PRODUCTS = [
    "Wireless Earbuds X1",
    "Smart Water Bottle",
    "Cotton Bedsheet Set",
    "Gaming Mouse G5",
    "Mixer Grinder 750W",
    "Running Shoes Pro",
]

# phrase pools per aspect: (positive, negative)
PHRASES = {
    "price": (
        ["Great value for the price.", "Very affordable and worth every rupee.", "Priced fairly compared to others."],
        ["Way too expensive for what you get.", "Overpriced, not worth the money.", "The price went up right after I bought it."],
    ),
    "quality": (
        ["The build quality is excellent.", "Feels premium and sturdy.", "Works flawlessly, top-notch quality."],
        ["Stopped working after a week.", "Cheap plastic, the quality is poor.", "It broke within days of use."],
    ),
    "delivery": (
        ["Delivered a day before the promised date.", "Super fast delivery.", "Arrived on time and well tracked."],
        ["Delivery took almost three weeks.", "The courier was very late and nobody updated me.", "Arrived late with no tracking updates."],
    ),
    "packaging": (
        ["Packaging was neat and secure.", "Came in a well-padded box.", "Nicely packed, no damage at all."],
        ["The box was torn and crushed.", "Packaging was flimsy and the item arrived scratched.", "Poorly packed, things were rattling inside."],
    ),
    "service": (
        ["Customer support solved my issue quickly.", "The seller was polite and helpful.", "Support replied within an hour."],
        ["Customer support never replied.", "The seller was rude when I asked for a refund.", "Service team kept giving me the runaround."],
    ),
}
NEUTRAL = [
    "It is okay, does the job, nothing special.",
    "Average product. Not bad, not great.",
    "Decent for daily use but I expected a bit more.",
    "Works as described. Neither impressed nor disappointed.",
]
OPENERS_POS = ["Really happy with this.", "Loving it so far.", "Very satisfied.", "Recommended!"]
OPENERS_NEG = ["Very disappointed.", "Not happy at all.", "Would not recommend.", "Regret buying this."]


def make_review(kind):
    """kind in {'pos','neg','neu'} -> (text, rating)."""
    if kind == "neu":
        return random.choice(NEUTRAL), 3
    aspects = random.sample(list(PHRASES), k=random.choice([1, 2, 2, 3]))
    idx = 0 if kind == "pos" else 1
    parts = [random.choice(PHRASES[a][idx]) for a in aspects]
    opener = random.choice(OPENERS_POS if kind == "pos" else OPENERS_NEG)
    text = " ".join([opener] + parts)
    rating = random.choice([4, 5, 5]) if kind == "pos" else random.choice([1, 1, 2])
    return text, rating


rows = []
kinds = ["pos"] * 52 + ["neg"] * 38 + ["neu"] * 18  # 108 programmatic rows
random.shuffle(kinds)
for kind in kinds:
    text, rating = make_review(kind)
    rows.append((random.choice(PRODUCTS), rating, text))

# 12 hand-written edge cases (sarcasm, mixed, Hinglish, PII, star/text mismatch)
EDGE = [
    ("Smart Water Bottle", 1, "Oh great, another bottle that leaks all over my bag. Just what I always wanted. Brilliant design!"),
    ("Gaming Mouse G5", 2, "Wow, the mouse double-clicks by itself. Amazing feature, thanks a lot for ruining my game."),
    ("Wireless Earbuds X1", 1, "Fantastic battery life. It lasts a whole 20 minutes. Truly revolutionary."),
    ("Running Shoes Pro", 3, "The cushioning is fantastic and the price is fair, but delivery was late and the box was torn."),
    ("Mixer Grinder 750W", 3, "Powerful motor and great quality, however the service team was rude and never fixed the lid."),
    ("Cotton Bedsheet Set", 4, "Soft fabric and lovely colours but a bit overpriced, and one pillow cover had a stitching flaw."),
    ("Wireless Earbuds X1", 5, "Bahut badhiya earbuds hain, sound quality ekdum mast hai aur price bhi sahi hai."),
    ("Mixer Grinder 750W", 1, "Bakwas product hai, ek hafte mein kharab ho gaya. Paisa waste, bilkul mat kharidna."),
    ("Running Shoes Pro", 3, "Shoes ki quality accha hai lekin delivery bahut late aayi aur packaging bhi kharab thi."),
    ("Mixer Grinder 750W", 5, "My name is Rahul Verma, email rahul.verma@example.com, phone 98765 43210. The mixer grinder is excellent and powerful. - Rahul Verma"),
    ("Smart Water Bottle", 1, "Terrible leak problem. Contact me at priya.demo@example.com if you want proof. Regards, Priya Nair"),
    ("Gaming Mouse G5", 5, "Honestly the worst mouse I have used, scroll wheel broke on day two and support ignored me."),
]
rows.extend(EDGE)  # last row: 5 stars but negative text = deliberate star/text mismatch

random.shuffle(rows)
start = date(2026, 1, 1)
records = []
for i, (product, rating, text) in enumerate(rows, start=1):
    d = start + timedelta(days=random.randint(0, 330))
    records.append(
        {
            "review_id": f"R{i:03d}",
            "product": product,
            "rating": rating,
            "review_text": text,
            "review_date": d.isoformat(),
        }
    )

df = pd.DataFrame(records)
df.to_csv("data/product_reviews.csv", index=False, encoding="utf-8")
print(f"Success! Created {len(df)} synthetic reviews in data/product_reviews.csv")
