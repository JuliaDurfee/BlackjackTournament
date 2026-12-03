"""
find_cutoffs.py - Choose the two bucket boundaries so that each bucket
(few tens / normal / many tens) comes up about 1/3 of the time.

How: play many hands with the baseline policy, record the count per card
at the start of every hand, and take the 33rd and 67th percentiles.

Run: python find_cutoffs.py
"""

import numpy as np
from env import BlackjackEnv, baseline_policy

N_HANDS = 500_000

env = BlackjackEnv(seed=123)
counts = []
for _ in range(N_HANDS):
    env.play_hand(baseline_policy)
    counts.append(env.count_at_start)
counts = np.array(counts)

low, high = np.percentile(counts, [100 / 3, 200 / 3])
print(f"Count per card at hand start: mean {counts.mean():+.4f}, "
      f"min {counts.min():+.3f}, max {counts.max():+.3f}")
print(f"Suggested CUTOFFS = ({low:.3f}, {high:.3f})")

# Check the actual share in each bucket with those cutoffs
# (many hands start with a count of exactly 0, so shares won't be perfect thirds)
share = [(counts < low).mean(),
         ((counts >= low) & (counts <= high)).mean(),
         (counts > high).mean()]
print("Share of hands -> few tens: {:.1%}, normal: {:.1%}, many tens: {:.1%}".format(*share))
