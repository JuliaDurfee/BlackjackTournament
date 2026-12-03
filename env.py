"""
env.py - The modified Blackjack game, shared by the DP and RL parts.

Deck: standard 52 cards, minus all 5s and 6s, plus four extra 8s -> 48 cards.
Cards are NOT reshuffled between hands; a fresh shuffled deck is started only
when the current one runs out.

Card encoding: an ace is stored as 1; J, Q, K are stored as 10.

State used by both DP and RL:
    (player_total, usable_ace, dealer_upcard, bucket)
    - player_total : 4..21 (best total, counting an ace as 11 when it doesn't bust)
    - usable_ace   : True if an ace is currently counted as 11 ("soft" hand)
    - dealer_upcard: 1 (ace), 2, 3, 4, 7, 8, 9, 10
    - bucket       : 0 = few tens left, 1 = normal, 2 = many tens left

Rule assumptions (change here if the instructor says otherwise):
    - Dealer does NOT peek for blackjack; the player always plays the hand out.
    - If the player busts, the player loses (even if the dealer would bust too).
    - Totals are compared at the end; a natural 21 vs a 3-card 21 is a tie.
"""

import random

# ---------------------------------------------------------------------------
# Deck definition
# ---------------------------------------------------------------------------

# card value -> how many of that card are in one 48-card deck
DECK_COUNTS = {1: 4, 2: 4, 3: 4, 4: 4, 7: 4, 8: 8, 9: 4, 10: 16}
DECK_SIZE = sum(DECK_COUNTS.values())          # 48
CARD_VALUES = sorted(DECK_COUNTS)               # [1, 2, 3, 4, 7, 8, 9, 10]

# Balanced point count. Points are for cards that have ALREADY been seen.
#   Seeing a low card (2,3,4,7) means the remaining deck is richer in tens -> +1
#   Seeing a ten means the remaining deck is poorer in tens               -> -1
# 16 cards are +1 and 16 cards are -1, so a full deck adds up to exactly 0.
POINTS = {1: 0, 2: +1, 3: +1, 4: +1, 7: +1, 8: 0, 9: 0, 10: -1}

# Bucket boundaries on the "count per card left".
# These were computed by find_cutoffs.py so each bucket happens ~1/3 of the time.
CUTOFFS = (-0.043, 0.029)   # from find_cutoffs.py: 33.0% / 33.7% / 33.2% of hands
BUCKET_NAMES = ["Few tens left", "Normal deck", "Many tens left"]

STAND, HIT = 0, 1
ACTIONS = (STAND, HIT)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def hand_value(cards):
    """Return (best_total, usable_ace) for a list of cards.

    Aces are stored as 1. If the hand has an ace and counting one ace as 11
    (i.e. adding 10) doesn't go over 21, we do that and call the ace 'usable'.
    """
    total = sum(cards)
    if 1 in cards and total + 10 <= 21:
        return total + 10, True
    return total, False


def dealer_should_hit(cards):
    """Dealer hits below 17 and stands on 17 or more, including soft 17."""
    total, _ = hand_value(cards)
    return total < 17


def get_bucket(count_per_card, cutoffs=CUTOFFS):
    """Map the count per card left to bucket 0, 1 or 2."""
    low, high = cutoffs
    if count_per_card < low:
        return 0        # negative count: many tens already seen -> few tens left
    if count_per_card > high:
        return 2        # positive count: many low cards seen -> many tens left
    return 1


# ---------------------------------------------------------------------------
# The shoe (a deck that is used up over many hands)
# ---------------------------------------------------------------------------

class Shoe:
    """One 48-card deck that is dealt from until empty, then replaced."""

    def __init__(self, rng):
        self.rng = rng
        self.new_deck()

    def new_deck(self):
        self.cards = [v for v, n in DECK_COUNTS.items() for _ in range(n)]
        self.rng.shuffle(self.cards)
        self.running_count = 0      # resets with every new deck
        self.decks_used = getattr(self, "decks_used", 0) + 1

    def draw(self):
        if not self.cards:          # deck exhausted -> new shuffled deck
            self.new_deck()
        card = self.cards.pop()
        # We count every card as it is dealt. The bucket is only read
        # BETWEEN hands, when every card dealt so far (including the dealer's
        # hidden card) has been revealed, so this matches counting at the table.
        self.running_count += POINTS[card]
        return card

    def cards_left(self):
        return len(self.cards)

    def count_per_card(self):
        """Running count divided by cards left (the 'true count')."""
        n = len(self.cards)
        return self.running_count / n if n > 0 else 0.0
    # divide b/c it makes the number mean the same thing anywhere in the deck 
    # ex. count of +3 with 40 cards left barely matters, but +3 with 6 cards left 
    #     means the deck is loaded with tens


# ---------------------------------------------------------------------------
# The game environment
# ---------------------------------------------------------------------------

class BlackjackEnv:
    """Plays one hand at a time from a persistent shoe.

    Usage:
        env = BlackjackEnv(seed=0)
        state = env.start_hand()
        done = False
        while not done:
            state, reward, done = env.step(action)   # action: HIT or STAND
    """

    def __init__(self, seed=None, cutoffs=CUTOFFS):
        self.rng = random.Random(seed)
        self.shoe = Shoe(self.rng)
        self.cutoffs = cutoffs

    def start_hand(self):
        # The bucket is decided ONCE, before the cards are dealt, and kept for
        # the whole hand (that's what we'll do at the table, too).
        self.count_at_start = self.shoe.count_per_card()
        self.bucket = get_bucket(self.count_at_start, self.cutoffs)
        self.player = [self.shoe.draw(), self.shoe.draw()]
        self.dealer = [self.shoe.draw(), self.shoe.draw()]   # dealer[1] is hidden
        return self.state()

    def state(self):
        total, usable = hand_value(self.player)
        return (total, usable, self.dealer[0], self.bucket)

    def step(self, action):
        """Apply HIT or STAND. Returns (next_state, reward, done)."""
        if action == HIT:
            self.player.append(self.shoe.draw())
            total, _ = hand_value(self.player)
            if total > 21:
                return self.state(), -1, True        # player busts -> loses
            return self.state(), 0, False            # hand continues

        # STAND: dealer reveals hidden card and plays by the fixed rule
        while dealer_should_hit(self.dealer):
            self.dealer.append(self.shoe.draw())
        return self.state(), self.outcome(), True

    def outcome(self):
        player_total, _ = hand_value(self.player)
        dealer_total, _ = hand_value(self.dealer)
        if dealer_total > 21 or player_total > dealer_total:
            return +1
        if player_total < dealer_total:
            return -1
        return 0

    def play_hand(self, policy):
        """Play one full hand. `policy(state) -> HIT/STAND`. Returns the reward."""
        state = self.start_hand()
        while True:
            state, reward, done = self.step(policy(state))
            if done:
                return reward


# ---------------------------------------------------------------------------
# A simple baseline policy, useful for testing and comparison
# ---------------------------------------------------------------------------

def baseline_policy(state):
    """'Hit below 17, otherwise stand' - copies the dealer."""
    total = state[0]
    return HIT if total < 17 else STAND
