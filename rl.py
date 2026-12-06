"""
rl.py - Part B: Reinforcement Learning (Monte Carlo control, epsilon-greedy).

The agent never sees card probabilities. It only plays hands in the
simulator (the real 48-card deck with no reshuffle) and learns from results.

Algorithm (every-visit Monte Carlo control):
  For each training hand:
    1. Play the hand. In each state pick the action with the higher Q value,
       except with probability epsilon(s) pick a random action (exploration).
       epsilon(s) = C / (C + number of times state s has been visited), so
       every state explores a lot at first and less as it gains experience.
       Rare hands (like 2+2) keep exploring long after common hands settle.
    2. When the hand ends, the return G is the final reward (+1, 0, -1).
       All rewards before the end are 0 and we don't discount (gamma = 1),
       so every decision in the hand gets the same G.
    3. For every (state, action) in that hand:
           N[s,a] += 1
           Q[s,a] += alpha * (G - Q[s,a])
       with alpha = max(1/N[s,a], ALPHA_MIN): a plain average at first, then a
       small fixed step so returns from the early, very random phase fade out.

  A state cannot repeat within one hand because the hard sum
(counting all aces as 1) strictly increases with each draw.
The displayed total may decrease when an ace changes from
11 to 1, but the combination of total and usable_ace still
uniquely determines the hard sum.

Therefore, every-visit and first-visit Monte Carlo are
equivalent within a hand for this state representation.

Run: python rl.py   -> saves rl_policy.json, learning_curve.csv, learning_curve.png
"""

import json
import random
import time
from collections import defaultdict

from env import BlackjackEnv, HIT, STAND, ACTIONS, baseline_policy

# ---------------------------------------------------------------------------
# Settings (all in one place so they're easy to explain and change)
# ---------------------------------------------------------------------------
N_TRAIN_HANDS = 10_000_000
EPS_C = 100                        # exploration constant: eps(s) = C / (C + visits(s))
ALPHA_MIN = 0.01                   # smallest learning rate
# When to measure progress: often early (that's when learning is fast), then less often
CHECKPOINTS = {100, 1_000, 5_000, 10_000, 25_000, 50_000, 100_000, 250_000, 500_000,
               1_000_000, 2_000_000, 4_000_000, 6_000_000, 8_000_000, 10_000_000}
EVAL_HANDS = 100_000               # hands per progress measurement
TRAIN_SEED, EVAL_SEED = 1, 999


def epsilon(N, state):
    """Per-state exploration rate. 1.0 for a new state, shrinking with visits.
    (It goes to 0 slowly enough that every action keeps being tried:
    the 'GLIE' condition for Monte Carlo control to find the best policy.)"""
    visits = N[state][STAND] + N[state][HIT]
    return EPS_C / (EPS_C + visits)


def greedy(Q, state):
    """Best action according to Q (ties -> STAND)."""
    q = Q[state]
    return HIT if q[HIT] > q[STAND] else STAND


def evaluate(policy_fn, n_hands=EVAL_HANDS, seed=EVAL_SEED):
    """Average reward of a fixed policy (no exploration, no learning).
    The same seed every time -> the same cards -> fair comparisons."""
    env = BlackjackEnv(seed=seed)
    return sum(env.play_hand(policy_fn) for _ in range(n_hands)) / n_hands


def train():
    env = BlackjackEnv(seed=TRAIN_SEED)
    rng = random.Random(TRAIN_SEED + 1)        # separate RNG for exploration
    Q = defaultdict(lambda: [0.0, 0.0])        # Q[state][action], index 0=STAND 1=HIT
    N = defaultdict(lambda: [0, 0])            # visit counts
    curve = []                                 # (hands trained, avg reward)

    curve.append((0, evaluate(lambda s: greedy(Q, s))))
    print(f"          0 hands | greedy policy avg reward {curve[0][1]:+.4f} (untrained)")
    start = time.time()

    for i in range(1, N_TRAIN_HANDS + 1):
        # 1. Play one hand, remembering every (state, action)
        episode = []
        state = env.start_hand()
        done = False
        while not done:
            if rng.random() < epsilon(N, state):
                action = rng.choice(ACTIONS)    # explore
            else:
                action = greedy(Q, state)       # exploit
            episode.append((state, action))
            state, reward, done = env.step(action)

        # 2. Return G = final reward (gamma = 1, all earlier rewards are 0)
        G = reward

        # 3. Monte Carlo update for every decision in the hand
        for s, a in episode:
            N[s][a] += 1
            alpha = max(1.0 / N[s][a], ALPHA_MIN)
            Q[s][a] += alpha * (G - Q[s][a])

        if i in CHECKPOINTS:
            score = evaluate(lambda s: greedy(Q, s))
            curve.append((i, score))
            print(f"  {i:>9,} hands | greedy policy avg reward {score:+.4f} "
                  f"| {time.time() - start:.0f}s")

    return Q, N, curve


def all_states():
    """Every state that appears in the printed tables."""
    upcards = [1, 2, 3, 4, 7, 8, 9, 10]
    states = []
    for b in range(3):
        for u in upcards:
            states += [(t, False, u, b) for t in range(4, 22)]
            states += [(t, True, u, b) for t in range(12, 22)]
    return states


def save_curve_plot(curve, dp_score, baseline_score, path="learning_curve.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    untrained = curve[0][1]             # Q all zero -> always stands
    xs = [x for x, _ in curve[1:]]
    ys = [y for _, y in curve[1:]]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(xs, ys, marker="o", markersize=3, label="RL greedy policy (Monte Carlo)")
    ax.axhline(dp_score, color="tab:green", linestyle="--", label=f"DP policy ({dp_score:+.3f})")
    ax.axhline(baseline_score, color="tab:gray", linestyle=":", label=f"Hit below 17 ({baseline_score:+.3f})")
    ax.axhline(untrained, color="tab:red", linestyle=":", label=f"Untrained, always stands ({untrained:+.3f})")
    ax.set_xscale("log")
    ax.set_xlabel("Training hands (log scale)")
    ax.set_ylabel(f"Average reward per hand\n({EVAL_HANDS:,} evaluation hands)")
    ax.set_title("RL learning curve")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    print(f"Training Monte Carlo control for {N_TRAIN_HANDS:,} hands...")
    Q, N, curve = train()

    states = all_states()
    policy = {s: greedy(Q, s) for s in states}

    # Save the learned table
    rows = [{"total": t, "usable_ace": u, "upcard": d, "bucket": b,
             "action": "H" if policy[(t, u, d, b)] == HIT else "S",
             "visits": sum(N[(t, u, d, b)])}
            for (t, u, d, b) in sorted(states)]
    with open("rl_policy.json", "w") as f:
        json.dump(rows, f, indent=1)
    with open("learning_curve.csv", "w") as f:
        f.write("training_hands,avg_reward\n")
        f.writelines(f"{x},{y}\n" for x, y in curve)

    # Compare with DP (if dp.py has been run) and the baseline
    try:
        dp_rows = json.load(open("dp_policy.json"))
        dp_policy = {(r["total"], r["usable_ace"], r["upcard"], r["bucket"]):
                     (HIT if r["action"] == "H" else STAND) for r in dp_rows}
        agree = sum(policy[s] == dp_policy[s] for s in states) / len(states)
        dp_score = evaluate(lambda s: dp_policy[s])
        print(f"\nRL table agrees with DP table in {agree:.1%} of cells")
    except FileNotFoundError:
        dp_policy, dp_score = None, float("nan")
        print("\n(run dp.py first to compare with the DP table)")

    rl_score = evaluate(lambda s: policy[s])
    base_score = evaluate(baseline_policy)
    print(f"Final evaluation on {EVAL_HANDS:,} hands (same cards for all):")
    print(f"  RL policy:        {rl_score:+.4f}")
    print(f"  DP policy:        {dp_score:+.4f}")
    print(f"  Hit below 17:     {base_score:+.4f}")

    save_curve_plot(curve, dp_score, base_score)
    print("\nSaved rl_policy.json, learning_curve.csv, learning_curve.png")
