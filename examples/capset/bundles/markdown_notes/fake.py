"""Stand-in model for a dry run: answers with a random handful of the cards it was offered."""

import random
import re


def reply(messages, max_tokens, temperature):
    text = messages[-1]["content"]
    m = re.search(r"choose from these \d+ cards: ([0-9 ]+)", text)
    cards = m.group(1).split() if m else []
    random.shuffle(cards)
    return "PILE: " + " ".join(cards[: max(1, len(cards) // 2)])
