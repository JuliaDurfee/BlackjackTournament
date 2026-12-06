"""
dp.py - Part A: Dynamic Programming solution (backward induction).

Three steps:
  1. Card probabilities per bucket: simulate many hands and average what the
     remaining deck looked like at the start of hands in each bucket.
  2. Dealer model: for each dealer upcard, the probability that the dealer
     finishes on 17, 18, 19, 20, 21 or busts (recursion over dealer draws).
  3. Backward induction over the player's hand: for every state, compare
     the value of STANDING with the value of HITTING and keep the better one.

Model assumption: within one hand, the card probabilities stay fixed at the
bucket's average (as if drawing with replacement). This is the approximation
that makes the problem small enough to solve and print.

Run: python dp.py   -> prints the tables and saves dp_policy.json
"""

import json
from env import (BlackjackEnv, baseline_policy, CARD_VALUES, DECK_COUNTS,
                 DECK_SIZE, BUCKET_NAMES, HIT, STAND)

N_BUCKETS = 3
DEALER_UPCARDS = CARD_VALUES          # [1, 2, 3, 4, 7, 8, 9, 10]


# ---------------------------------------------------------------------------
# Step 1: card probabilities for each bucket (estimated from simulation)
# ---------------------------------------------------------------------------

def estimate_bucket_probs(n_hands=300_000, seed=7):
    """Return probs[bucket][card] = average chance the next card is `card`
    at the start of a hand in that bucket."""
    env = BlackjackEnv(seed=seed)
    sums = [{c: 0.0 for c in CARD_VALUES} for _ in range(N_BUCKETS)]
    hands = [0] * N_BUCKETS

    fresh = {c: DECK_COUNTS[c] / DECK_SIZE for c in CARD_VALUES}

    for _ in range(n_hands):
        # Look at the deck BEFORE the hand is dealt
        cards = env.shoe.cards.copy()
        b = env.start_hand()[3]                    # bucket of this hand
        if cards:
            n = len(cards)
            comp = {c: cards.count(c) / n for c in CARD_VALUES}
        else:
            comp = fresh                           # deck empty -> new deck
        for c in CARD_VALUES:
            sums[b][c] += comp[c]
        hands[b] += 1
        # finish the hand so the deck keeps being used up realistically
        done, state = False, env.state()
        while not done:
            state, _, done = env.step(baseline_policy(state))

    return [{c: sums[b][c] / hands[b] for c in CARD_VALUES} for b in range(N_BUCKETS)]


# ---------------------------------------------------------------------------
# Step 2: the dealer's final-total distribution
# ---------------------------------------------------------------------------
# A hand is described by (hard_sum, has_ace):
#   hard_sum = total counting every ace as 1
#   has_ace  = whether there is at least one ace
# The best total is hard_sum + 10 if has_ace and that doesn't go over 21.

def best_total(hard_sum, has_ace):
    if has_ace and hard_sum + 10 <= 21:
        return hard_sum + 10
    return hard_sum


def dealer_final_dist(hard_sum, has_ace, p, memo):
    """Probability distribution of the dealer's final result.
    Returns a dict like {17: .., 18: .., 19: .., 20: .., 21: .., 'bust': ..}."""
    key = (hard_sum, has_ace)
    if key in memo:
        return memo[key]

    total = best_total(hard_sum, has_ace)
    if total > 21:
        result = {"bust": 1.0}
    elif total >= 17:                         # dealer stands (incl. soft 17)
        result = {total: 1.0}
    else:                                     # dealer must hit
        result = {}
        for card, prob in p.items():
            sub = dealer_final_dist(hard_sum + card, has_ace or card == 1, p, memo)
            for outcome, q in sub.items():
                result[outcome] = result.get(outcome, 0.0) + prob * q
    memo[key] = result
    return result


def dealer_distributions(p):
    """For each upcard: the distribution of the dealer's final total.
    Starting from just the upcard, the first draw IS the hidden card
    (no peeking, so the hidden card is just another random card)."""
    memo = {}
    return {u: dealer_final_dist(u, u == 1, p, memo) for u in DEALER_UPCARDS}


# ---------------------------------------------------------------------------
# Step 3: backward induction over the player's hand
# ---------------------------------------------------------------------------

def stand_value(player_total, dealer_dist):
    """Expected reward of standing = P(win) - P(lose)."""
    value = 0.0
    for outcome, q in dealer_dist.items():
        if outcome == "bust" or player_total > outcome:
            value += q           # win
        elif player_total < outcome:
            value -= q           # lose
        # equal -> tie -> adds 0
    return value


def solve_bucket(p):
    """Backward induction for one bucket.
    Returns Q[(hard_sum, has_ace, upcard)] = {STAND: value, HIT: value}."""
    dealer = dealer_distributions(p)
    V, Q = {}, {}

    for upcard in DEALER_UPCARDS:
        # Go from the LARGEST hard sum down to the smallest. Hitting always
        # increases hard_sum, so every state we land in after a hit has
        # already been solved -> one pass gives the exact answer.
        for hard_sum in range(21, 1, -1):
            for has_ace in (False, True):
                total = best_total(hard_sum, has_ace)

                q_stand = stand_value(total, dealer[upcard])

                # Bellman equation for HIT: average over the next card
                q_hit = 0.0
                for card, prob in p.items():
                    new_hard = hard_sum + card
                    new_ace = has_ace or card == 1
                    if best_total(new_hard, new_ace) > 21:
                        q_hit += prob * (-1.0)                 # bust
                    else:
                        q_hit += prob * V[(new_hard, new_ace, upcard)]

                Q[(hard_sum, has_ace, upcard)] = {STAND: q_stand, HIT: q_hit}
                V[(hard_sum, has_ace, upcard)] = max(q_stand, q_hit)
    return Q


# ---------------------------------------------------------------------------
# Turn the solution into a policy on the table's state:
#   (player_total, usable_ace, dealer_upcard, bucket) -> HIT / STAND
# ---------------------------------------------------------------------------

def build_policy(all_Q):
    policy, values = {}, {}
    for b, Q in enumerate(all_Q):
        for (hard_sum, has_ace, upcard), q in Q.items():
            total = best_total(hard_sum, has_ace)
            usable = has_ace and hard_sum + 10 <= 21
            state = (total, usable, upcard, b)
            # Ties go to STAND (no reason to take a card)
            action = HIT if q[HIT] > q[STAND] else STAND
            policy[state] = action
            values[state] = q
    return policy, values


def print_table(policy, bucket):
    header = "       " + " ".join(f"{('A' if u == 1 else u):>3}" for u in DEALER_UPCARDS)
    print(f"\n=== {BUCKET_NAMES[bucket]} ===   (rows: your total, columns: dealer shows)")
    print("HARD" + header[4:])
    for total in range(4, 22):
        row = " ".join(f"{'H' if policy[(total, False, u, bucket)] == HIT else 'S':>3}"
                       for u in DEALER_UPCARDS)
        print(f"{total:>5}  {row}")
    print("SOFT" + header[4:])
    for total in range(12, 22):
        row = " ".join(f"{'H' if policy[(total, True, u, bucket)] == HIT else 'S':>3}"
                       for u in DEALER_UPCARDS)
        print(f"{total:>5}  {row}")


def save_policy(policy, path="dp_policy.json"):
    rows = [{"total": t, "usable_ace": u, "upcard": d, "bucket": b,
             "action": "H" if a == HIT else "S"}
            for (t, u, d, b), a in sorted(policy.items())]
    with open(path, "w") as f:
        json.dump(rows, f, indent=1)


def evaluate(policy, n_hands=500_000, seed=2024):
    env = BlackjackEnv(seed=seed)
    total = sum(env.play_hand(lambda s: policy[s]) for _ in range(n_hands))
    return total / n_hands


if __name__ == "__main__":
    print("Step 1: estimating card probabilities for each bucket...")
    bucket_probs = estimate_bucket_probs()
    for b, p in enumerate(bucket_probs):
        print(f"  {BUCKET_NAMES[b]:<15} P(ten) = {p[10]:.3f}   "
              + "  ".join(f"{('A' if c == 1 else c)}:{p[c]:.3f}" for c in CARD_VALUES if c != 10))

    print("Steps 2-3: dealer distributions + backward induction...")
    all_Q = [solve_bucket(p) for p in bucket_probs]
    policy, values = build_policy(all_Q)

    for b in range(N_BUCKETS):
        print_table(policy, b)

    save_policy(policy)
    with open("bucket_probs.json", "w") as f:
        json.dump(bucket_probs, f, indent=1)
    print("\nSaved dp_policy.json and bucket_probs.json")

    print("\nEvaluating in the real finite-deck simulator (500,000 hands)...")
    print(f"  DP policy average reward:       {evaluate(policy):+.4f}")
    print(f"  Baseline (hit below 17):        {evaluate({s: baseline_policy(s) for s in policy}):+.4f}")
