"""
Evaluate the Nim Q-learning agent against a random baseline.

Trains a NimAI via self-play, then plays it against an opponent that
picks moves uniformly at random. Reports the trained agent's win rate.
A competent Q-learning agent should win the large majority of games.

Usage:
    python evaluate.py [num_train_games] [num_eval_games]
"""

import random
import sys

from nim import Nim, NimAI, train


def random_action(state):
    """Return a uniformly random available action for `state`."""
    return random.choice(list(Nim.available_actions(state)))


def play_match(ai, ai_player):
    """
    Play a single game between the trained `ai` and a random opponent.

    `ai_player` is 0 or 1 indicating which seat the AI occupies.
    Returns the index (0 or 1) of the winning player.
    """
    game = Nim()
    while True:
        if game.player == ai_player:
            action = ai.choose_action(game.piles, epsilon=False)
        else:
            action = random_action(game.piles)
        game.move(action)
        if game.winner is not None:
            return game.winner


def main():
    num_train = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
    num_eval = int(sys.argv[2]) if len(sys.argv) > 2 else 1000

    random.seed(0)
    print(f"Training Q-learning agent with {num_train} self-play games...")
    ai = train(num_train)
    print(f"Learned Q-values for {len(ai.q)} (state, action) pairs.\n")

    # Alternate which seat the AI takes so first-move advantage is balanced.
    ai_wins = 0
    for i in range(num_eval):
        ai_player = i % 2
        winner = play_match(ai, ai_player)
        if winner == ai_player:
            ai_wins += 1

    # Baseline: two random players; measure how often "player 0" (arbitrary)
    # wins to confirm the game is roughly fair for a non-learning strategy.
    baseline_wins = 0
    for i in range(num_eval):
        game = Nim()
        target = i % 2
        while True:
            game.move(random_action(game.piles))
            if game.winner is not None:
                if game.winner == target:
                    baseline_wins += 1
                break

    ai_rate = 100 * ai_wins / num_eval
    baseline_rate = 100 * baseline_wins / num_eval
    print(f"Evaluation over {num_eval} games vs. a random opponent:")
    print(f"  Trained Q-learning agent win rate: {ai_rate:.1f}%")
    print(f"  Random-vs-random baseline win rate: {baseline_rate:.1f}%")
    print(
        f"  Improvement over baseline: "
        f"{ai_rate - baseline_rate:+.1f} percentage points"
    )


if __name__ == "__main__":
    main()
