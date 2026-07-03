"""
Headless verification of the Minesweeper AI (the pygame runner needs a display).

Plays many full games on the standard 8x8 / 8-mine board. On each turn the AI
prefers a known-safe move; if none is known it falls back to a random non-mine
guess (exactly as the interactive runner does). We report the win rate and
confirm the AI never steps on a cell it has logically proven to be a mine.
"""
import random

from minesweeper import Minesweeper, MinesweeperAI

HEIGHT, WIDTH, MINES = 8, 8, 8


def play_one_game():
    game = Minesweeper(height=HEIGHT, width=WIDTH, mines=MINES)
    ai = MinesweeperAI(height=HEIGHT, width=WIDTH)

    while True:
        move = ai.make_safe_move()
        guessed = False
        if move is None:
            move = ai.make_random_move()
            guessed = True
            if move is None:
                # No moves left and not lost -> board fully cleared.
                return "win", None

        # Sanity check: a *known-safe* move must never be a real mine.
        if not guessed and game.is_mine(move):
            return "logic-error", move

        if game.is_mine(move):
            return "loss", move  # unlucky random guess hit a mine

        # Reveal the cell and feed the neighbour count back to the AI.
        ai.add_knowledge(move, game.nearby_mines(move))

        # All safe cells flagged/known -> win.
        if len(ai.moves_made) == HEIGHT * WIDTH - MINES:
            return "win", None


def main():
    random.seed(42)
    n = 1000
    wins = losses = logic_errors = 0
    for _ in range(n):
        outcome, _ = play_one_game()
        if outcome == "win":
            wins += 1
        elif outcome == "loss":
            losses += 1
        else:
            logic_errors += 1

    print(f"Games played:        {n}")
    print(f"Wins:                {wins}  ({100 * wins / n:.1f}%)")
    print(f"Losses (bad guess):  {losses}  ({100 * losses / n:.1f}%)")
    print(f"Logic errors:        {logic_errors}")
    print()
    assert logic_errors == 0, "AI stepped on a cell it had proven safe!"
    print("PASS: the AI never detonated a cell it had proven safe; "
          "remaining losses are unavoidable random-guess situations.")


if __name__ == "__main__":
    main()
