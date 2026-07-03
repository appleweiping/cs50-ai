"""
Headless verification of the Tic-Tac-Toe minimax AI.

Two properties are checked exhaustively:

1. Optimal vs optimal always draws (a solved game).
2. The minimax AI never loses: against *every* possible sequence of opponent
   moves, from either side, the AI at worst draws. This is verified by a full
   game-tree search where the AI plays one side optimally and the opponent
   tries all legal replies.
"""
import tictactoe as ttt


def play_optimal_vs_optimal():
    board = ttt.initial_state()
    moves = []
    while not ttt.terminal(board):
        action = ttt.minimax(board)
        moves.append(action)
        board = ttt.result(board, action)
    return ttt.winner(board), moves


def ai_never_loses(ai_player):
    """
    Exhaustively confirm the AI (playing `ai_player`) never loses against any
    opponent strategy. Returns the set of possible outcomes.
    """
    outcomes = set()

    def recurse(board):
        if ttt.terminal(board):
            outcomes.add(ttt.winner(board))
            return
        if ttt.player(board) == ai_player:
            # AI plays its single optimal move.
            board = ttt.result(board, ttt.minimax(board))
            recurse(board)
        else:
            # Opponent tries every legal move.
            for action in ttt.actions(board):
                recurse(ttt.result(board, action))

    recurse(ttt.initial_state())
    return outcomes


def main():
    print("== Optimal vs optimal ==")
    winner, moves = play_optimal_vs_optimal()
    print(f"Winner: {winner!r} (None == draw)")
    print(f"Move sequence: {moves}")
    assert winner is None, "Optimal play should always draw!"

    print("\n== AI never loses (AI plays X) ==")
    outcomes_x = ai_never_loses(ttt.X)
    print(f"Possible outcomes vs all opponent strategies: {outcomes_x}")
    assert ttt.O not in outcomes_x, "AI as X must never lose!"

    print("\n== AI never loses (AI plays O) ==")
    outcomes_o = ai_never_loses(ttt.O)
    print(f"Possible outcomes vs all opponent strategies: {outcomes_o}")
    assert ttt.X not in outcomes_o, "AI as O must never lose!"

    print("\nALL CHECKS PASSED: minimax never loses, optimal play draws.")


if __name__ == "__main__":
    main()
