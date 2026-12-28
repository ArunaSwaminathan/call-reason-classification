"""Generate synthetic customer-care call and voicemail transcripts.

Each call is built from phrases for one underlying reason (order status, a billing
question, a refill request and so on), mixed with greetings, filler and the odd
off-topic sentence, so clustering has to find the reasons without being told them.
Some calls include made-up phone numbers and emails to exercise PII redaction.
No real data is used.

Usage: python scripts/generate_synthetic_transcripts.py [--days 120] [--per-day 60] [--seed 3]
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "transcripts.csv"

REASONS = {
    "Where is my order": [
        "I placed an order last week and it still has not arrived",
        "my tracking number has not updated in four days",
        "the package says delivered but I never got it",
        "can you tell me when my shipment will arrive",
        "the order status still says processing",
    ],
    "Billing and charges": [
        "I was charged twice for the same order",
        "there is a charge on my card I do not recognize",
        "why did the price go up on my last invoice",
        "I need a copy of my receipt for my records",
        "my card was charged before the order shipped",
    ],
    "Refill request": [
        "I would like to refill my prescription",
        "can you send my next refill early I am running low",
        "I need to request a refill for the same medication",
        "please process the refill my provider approved",
        "how many refills do I have left",
    ],
    "Provider approval pending": [
        "you are waiting on my provider to approve the prescription",
        "has my doctor sent the authorization yet",
        "the clinic said they faxed the approval yesterday",
        "my order is on hold waiting for provider approval",
        "can you call my provider to get the approval moving",
    ],
    "Cancel or change subscription": [
        "I want to cancel my subscription",
        "please pause my autoship for two months",
        "can I change the delivery frequency on my subscription",
        "I need to skip the next scheduled shipment",
        "move my subscription to a different address",
    ],
    "Damaged or wrong item": [
        "the bottle arrived broken and leaking",
        "I received the wrong strength",
        "the box was crushed and the product is damaged",
        "this is not the item I ordered",
        "the medication arrived warm and the ice pack had melted",
    ],
    "Account and login": [
        "I cannot log in to my account",
        "the password reset email never arrives",
        "I need to update the email on my account",
        "my account is locked after too many attempts",
        "how do I add a second person to my account",
    ],
    "Pricing and coupons": [
        "do you have a coupon for first time orders",
        "the promo code is not working at checkout",
        "is there a cheaper generic option",
        "can you price match another pharmacy",
        "why is it more expensive than last month",
    ],
    "Shipping address change": [
        "I moved and need to update my shipping address",
        "can you ship this order to my work address instead",
        "please change the address before it ships",
        "the order is going to my old address",
        "I need to redirect a package that already shipped",
    ],
    "Medication question": [
        "should this medication be given with food",
        "what are the side effects I should watch for",
        "is it safe to split the tablet",
        "I missed a dose what should I do",
        "how should this be stored once opened",
    ],
}
GREETINGS = ["hi there", "hello", "good morning", "hey thanks for picking up", "hi yes"]
FILLER = [
    "um", "so", "okay", "you know", "I guess", "basically", "sorry", "let me see",
]
CLOSERS = ["thanks so much", "appreciate your help", "okay that works", "great thank you", "bye"]
OFF_TOPIC = [
    "the weather has been terrible this week",
    "my dog has been doing much better lately",
    "I have been a customer for a few years",
    "I tried the website first",
]
FIRST = ["Sam", "Alex", "Jordan", "Taylor", "Morgan", "Casey", "Riley", "Jamie"]


def make_transcript(rng: np.random.Generator, reason: str) -> str:
    phrases = list(rng.choice(REASONS[reason], size=rng.integers(1, 3), replace=False))
    parts = [rng.choice(GREETINGS), f"this is {rng.choice(FIRST)}"]
    for p in phrases:
        if rng.random() < 0.4:
            parts.append(rng.choice(FILLER))
        parts.append(p)
    if rng.random() < 0.25:
        parts.append(rng.choice(OFF_TOPIC))
    if rng.random() < 0.15:
        parts.append(f"you can reach me at 555-{rng.integers(100, 999)}-{rng.integers(1000, 9999)}")
    if rng.random() < 0.1:
        parts.append(f"my email is {rng.choice(FIRST).lower()}{rng.integers(10, 99)}@example.com")
    parts.append(rng.choice(CLOSERS))
    return ". ".join(parts) + "."


def generate(days: int, per_day: int, seed: int, end: date) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    reasons = list(REASONS)
    base_p = rng.dirichlet(np.ones(len(reasons)) * 4)
    rows = []
    start = end - timedelta(days=days - 1)
    for d in range(days):
        day = start + timedelta(days=d)
        p = base_p.copy()
        # A shipping problem builds over the last three weeks, so a trend shows up
        if d > days - 21:
            p[reasons.index("Where is my order")] *= 1 + (d - (days - 21)) / 7
        p /= p.sum()
        n = int(rng.poisson(per_day * (0.35 if day.weekday() >= 5 else 1.0)))
        for i in range(n):
            reason = reasons[rng.choice(len(reasons), p=p)]
            rows.append(
                {
                    "call_id": f"{day:%Y%m%d}-{i:04d}",
                    "call_date": day,
                    "source": "voicemail" if rng.random() < 0.2 else "call",
                    "transcript": make_transcript(rng, reason),
                    "true_reason": reason,  # kept only to evaluate the clusters
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=120)
    parser.add_argument("--per-day", type=int, default=60)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--end", default="2026-11-30")
    args = parser.parse_args()
    df = generate(args.days, args.per_day, args.seed, date.fromisoformat(args.end))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Wrote {len(df):,} transcripts over {args.days} days to {OUT}")


if __name__ == "__main__":
    main()
