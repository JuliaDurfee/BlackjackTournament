# Blackjack Tournament: Dynamic Programming vs. Reinforcement Learning

Strategy tables for a modified Blackjack game (48-card deck: no 5s or 6s, eight 8s,
no reshuffle between hands), computed two ways:

- **DP:** backward induction on a model of the game (`dp.py`)
- **RL:** Monte Carlo control learning from simulated hands (`rl.py`)

## Requirements

Python 3.9+ with `numpy` and `matplotlib`:

```bash
pip install numpy matplotlib
```

## How to run (in this order)

```bash
python test_env.py      # check the game rules (~10 s)
python find_cutoffs.py  # compute the bucket cutoffs (~15 s); already copied into env.py
python dp.py            # DP solution -> dp_policy.json, bucket_probs.json (~5 s)
python rl.py            # RL training -> rl_policy.json, learning_curve.png/.csv (~40 s)
python tables.py        # printable tables -> strategy_tables.pdf
```

All randomness uses fixed seeds, so every run gives the same results.

## Files

| File | What it does |
|---|---|
| `env.py` | The game: deck, shoe, point count, buckets, dealer rules, rewards |
| `test_env.py` | Sanity checks for the rules |
| `find_cutoffs.py` | Picks bucket cutoffs so each bucket covers ~1/3 of hands |
| `dp.py` | Part A: bucket card probabilities, dealer distributions, backward induction |
| `rl.py` | Part B: Monte Carlo control with per-state epsilon-greedy exploration |
| `tables.py` | Builds the printable PDF (reference card + DP tables + RL tables) |

## State representation

`(player_total, usable_ace, dealer_upcard, bucket)`

- `bucket` comes from a balanced point count over cards already seen
  (+1 for 2, 3, 4, 7; -1 for tens; 0 for 8, 9, A), divided by cards left.
  It is set once at the start of each hand. 0 = few tens left, 1 = normal, 2 = many tens left.

## Rule assumptions

Set at the top of `env.py`: the dealer does not peek for blackjack, a player bust
always loses, and a natural 21 against a 3-card 21 is a tie.

## Results (from our runs)

| Strategy | Avg reward per hand |
|---|---|
| Hit below 17 (baseline) | -0.0666 |
| DP | -0.0110 |
| RL (10M training hands) | -0.0112 |

The RL and DP tables agree on about 95% of cells.
