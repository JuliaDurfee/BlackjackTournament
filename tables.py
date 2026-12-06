"""
tables.py - Turn dp_policy.json and rl_policy.json into a printable PDF.

Pages:
  1. Reference card: point values + a lookup table that turns
     (running count, cards left) into a bucket with no division needed.
  2. DP strategy: three tables (few / normal / many tens left).
  3. RL strategy: same layout. Cells the agent rarely saw are marked with a dot.

In the few/many tables, cells whose action differs from the normal-deck
table get a thick border, so you can see where the count matters.

Run: python tables.py   (after dp.py and rl.py) -> strategy_tables.pdf
"""

import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle

from env import CUTOFFS, POINTS, DECK_SIZE, BUCKET_NAMES

UPCARDS = [2, 3, 4, 7, 8, 9, 10, 1]          # ace last, like at the table
HARD_ROWS = list(range(4, 22))
SOFT_ROWS = list(range(12, 22))
LOW_VISITS = 2000                            # RL cells seen fewer times get a dot

HIT_COLOR, STAND_COLOR = "#9ecae1", "#fdae6b"   # blue / orange: readable for colour-blind
                                                # readers, letters keep it usable in B&W
A4_LANDSCAPE = (11.69, 8.27)


def load(path):
    rows = json.load(open(path))
    return {(r["total"], r["usable_ace"], r["upcard"], r["bucket"]): r for r in rows}


def card_label(c):
    return "A" if c == 1 else ("10" if c == 10 else str(c))


# ---------------------------------------------------------------------------
# One strategy table
# ---------------------------------------------------------------------------

def draw_table(ax, policy, bucket, title, mark_low_visits=False):
    ax.set_xlim(0, 9)
    n_rows = 1 + 1 + len(HARD_ROWS) + 1 + len(SOFT_ROWS)
    ax.set_ylim(n_rows, 0)
    ax.axis("off")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=6)

    y = 0
    ax.text(0.5, y + 0.5, "You", ha="center", va="center", fontsize=8, fontweight="bold")
    for j, u in enumerate(UPCARDS):
        ax.text(j + 1.5, y + 0.5, card_label(u), ha="center", va="center",
                fontsize=10, fontweight="bold")
    y += 1

    for label, rows, soft in (("HARD totals", HARD_ROWS, False),
                              ("SOFT totals (ace counted as 11)", SOFT_ROWS, True)):
        ax.add_patch(Rectangle((0, y), 9, 1, facecolor="#eeeeee", edgecolor="none"))
        ax.text(4.5, y + 0.5, label, ha="center", va="center", fontsize=8, style="italic")
        y += 1
        for total in rows:
            if soft:
                examples = {
                    12: "A+A",
                    13: "A+2",
                    14: "A+3",
                    15: "A+4",
                    16: "A+2+3",
                    17: "A+2+4",
                    18: "A+7",
                    19: "A+8",
                    20: "A+9",
                    21: "A+10"
                }
                ax.text(0.5, y + 0.38, str(total),
                        ha="center", va="center",
                        fontsize=9, fontweight="bold")

                ax.text(0.5, y + 0.8, examples[total],
                        ha="center", va="center", fontsize=5.5)
            else:
                ax.text(0.5, y + 0.5, str(total), ha="center", va="center",
                        fontsize=9, fontweight="bold")
            for j, u in enumerate(UPCARDS):
                r = policy[(total, soft, u, bucket)]
                hit = r["action"] == "H"
                ax.add_patch(Rectangle((j + 1, y), 1, 1, linewidth=0.5, edgecolor="white",
                                       facecolor=HIT_COLOR if hit else STAND_COLOR))
                ax.text(j + 1.5, y + 0.5, "H" if hit else "S", ha="center", va="center",
                        fontsize=9, fontweight="bold")
                # Thick border where this bucket differs from the normal deck
                if bucket != 1 and policy[(total, soft, u, 1)]["action"] != r["action"]:
                    ax.add_patch(Rectangle((j + 1.06, y + 0.06), 0.88, 0.88, fill=False,
                                           edgecolor="black", linewidth=1.8))
                if mark_low_visits and r.get("visits", LOW_VISITS) < LOW_VISITS:
                    ax.plot(j + 1.82, y + 0.22, "o", color="black", markersize=2.2)
            y += 1


def strategy_page(pdf, policy, method, subtitle, mark_low_visits=False):
    fig, axes = plt.subplots(1, 3, figsize=A4_LANDSCAPE)
    fig.subplots_adjust(left=0.03, right=0.97, top=0.87, bottom=0.08, wspace=0.08)
    fig.suptitle(f"{method} strategy", fontsize=17, fontweight="bold", y=0.975)
    fig.text(0.5, 0.925, subtitle, ha="center", fontsize=9)
    for b, ax in enumerate(axes):
        draw_table(ax, policy, b, BUCKET_NAMES[b], mark_low_visits)

    legend = ("Columns: dealer's visible card.   H = Hit   S = Stand.   "
              "Thick border = differs from the Normal-deck table.")
    if mark_low_visits:
        legend += f"   Dot = agent saw this situation fewer than {LOW_VISITS:,} times."
    fig.text(0.5, 0.035, legend, ha="center", fontsize=8.5)
    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Reference card: which table to use
# ---------------------------------------------------------------------------

def bucket_lookup_rows():
    """For each number of cards left, the running counts that mean few/many tens.
    Few  : running_count / cards_left <  low  -> running_count <= few_max
    Many : running_count / cards_left >  high -> running_count >= many_min
    Consecutive 'cards left' values with the same thresholds are merged."""
    low, high = CUTOFFS
    rows = []
    for n in range(DECK_SIZE, 0, -1):
        few_max = math.ceil(low * n) - 1          # largest integer r with r/n < low
        many_min = math.floor(high * n) + 1       # smallest integer r with r/n > high
        if rows and rows[-1][2:] == [few_max, many_min]:
            rows[-1][1] = n
        else:
            rows.append([n, n, few_max, many_min])
    return rows


def reference_page(pdf):
    fig = plt.figure(figsize=A4_LANDSCAPE)
    fig.suptitle("Reference card: which table to use", fontsize=17, fontweight="bold", y=0.96)

    plus = ", ".join(card_label(c) for c in sorted(POINTS) if POINTS[c] > 0)
    minus = "10, J, Q, K"
    zero = ", ".join(card_label(c) for c in [8, 9, 1])
    steps = [
        "DURING THE GAME keep two numbers on paper:",
        f"  CARDS LEFT     start at {DECK_SIZE}, subtract 1 for every card",
        "                 dealt face up (anyone's cards).",
        "  RUNNING COUNT  start at 0, then for every card seen:",
        f"                   +1 for {plus}",
        f"                   -1 for {minus}",
        f"                    0 for {zero}",
        "  Count the dealer's hidden card when it is revealed.",
        f"  New deck: reset to {DECK_SIZE} cards left and count 0.",
        "",
        "BEFORE EACH HAND find CARDS LEFT in the table on the right:",
        "  count <= 'Few tens' number   -> FEW TENS LEFT table",
        "  count >= 'Many tens' number  -> MANY TENS LEFT table",
        "  otherwise                    -> NORMAL DECK table",
        "  Keep that table for the whole hand.",
        "",
        "IN THE HAND find your total (row) and the dealer's",
        "visible card (column).",
        "  Soft hand = you hold an ace that can count as 11",
        "  without going over 21 (A+6 = soft 17).",
        "",
        f"(Behind the table: count / cards left,",
        f" cutoffs {CUTOFFS[0]:+.3f} and {CUTOFFS[1]:+.3f}.)",
    ]
    fig.text(0.04, 0.87, "\n".join(steps), fontsize=10.5, va="top", family="monospace",
             linespacing=1.5)

    rows = bucket_lookup_rows()
    ax = fig.add_axes([0.62, 0.05, 0.34, 0.83])
    ax.axis("off")
    cell_text = [[(f"{a}" if a == b else f"{a}-{b}"), f"{f:+d} or less", f"{m:+d} or more"]
                 for a, b, f, m in rows]
    table = ax.table(cellText=cell_text,
                     colLabels=["Cards left", "Few tens if\ncount is", "Many tens if\ncount is"],
                     loc="upper center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2.0)
    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_facecolor("#dddddd")
            cell.set_text_props(fontweight="bold")
            cell.set_height(cell.get_height() * 1.8)
    pdf.savefig(fig)
    plt.close(fig)


if __name__ == "__main__":
    dp = load("dp_policy.json")
    rl = load("rl_policy.json")
    with PdfPages("strategy_tables.pdf") as pdf:
        reference_page(pdf)
        strategy_page(pdf, dp, "DP",
                      "Dynamic programming: backward induction with each bucket's average card probabilities")
        strategy_page(pdf, rl, "RL",
                      "Reinforcement learning: Monte Carlo control, 10 million simulated hands",
                      mark_low_visits=True)
    print("Saved strategy_tables.pdf")
