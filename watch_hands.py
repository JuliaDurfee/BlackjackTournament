from env import BlackjackEnv, baseline_policy, hand_value, BUCKET_NAMES, HIT

env = BlackjackEnv(seed=1)
for i in range(5):
    state = env.start_hand()
    print(f"\nHand {i+1} | count/card {env.count_at_start:+.3f} -> {BUCKET_NAMES[env.bucket]}")
    print(f"  You: {env.player}  Dealer shows: {env.dealer[0]}")
    done = False
    while not done:
        action = baseline_policy(state)
        print(f"  State {state} -> {'HIT' if action == HIT else 'STAND'}")
        state, reward, done = env.step(action)
    print(f"  Final -> you {env.player} = {hand_value(env.player)[0]}, "
          f"dealer {env.dealer} = {hand_value(env.dealer)[0]}, reward {reward:+d}")
    print(f"  Cards left in deck: {env.shoe.cards_left()}")