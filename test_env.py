"""Quick sanity checks for env.py. Run: python test_env.py"""

import random
from env import (DECK_COUNTS, DECK_SIZE, POINTS, Shoe, BlackjackEnv,
                 hand_value, dealer_should_hit, baseline_policy)

# Deck has 48 cards, eight 8s, sixteen tens, no 5s or 6s
assert DECK_SIZE == 48
assert DECK_COUNTS[8] == 8 and DECK_COUNTS[10] == 16
assert 5 not in DECK_COUNTS and 6 not in DECK_COUNTS

# The point count is balanced: a whole deck sums to 0
assert sum(POINTS[v] * n for v, n in DECK_COUNTS.items()) == 0

# Hand values
assert hand_value([1, 10]) == (21, True)        # A + K = soft 21
assert hand_value([1, 7]) == (18, True)         # soft 18
assert hand_value([1, 7, 10]) == (18, False)    # ace has to count as 1
assert hand_value([1, 1]) == (12, True)         # two aces = soft 12
assert hand_value([10, 9, 4]) == (23, False)    # bust

# Dealer stands on soft 17, hits soft 16
assert dealer_should_hit([1, 2, 3]) is True      # soft 16 -> hit
assert dealer_should_hit([1, 2, 4]) is False      # soft 17 -> stand
assert dealer_should_hit([10, 4, 2]) is True      # hard 16 -> hit

# Shoe: after dealing a whole deck, running count is back to 0 and a new deck starts
shoe = Shoe(random.Random(1))
for _ in range(48):
    shoe.draw()
assert shoe.cards_left() == 0 and shoe.running_count == 0
shoe.draw()
assert shoe.cards_left() == 47 and shoe.decks_used == 2

# Baseline policy over many hands should lose a bit (it copies the dealer)
env = BlackjackEnv(seed=0)
n = 200_000
avg = sum(env.play_hand(baseline_policy) for _ in range(n)) / n
print(f"Baseline 'hit below 17' average reward over {n:,} hands: {avg:+.4f}")
print("All tests passed.")
