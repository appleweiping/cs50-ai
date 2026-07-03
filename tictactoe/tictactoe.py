"""
Tic Tac Toe Player
"""

import math

X = "X"
O = "O"
EMPTY = None


def initial_state():
    """
    Returns starting state of the board.
    """
    return [[EMPTY, EMPTY, EMPTY],
            [EMPTY, EMPTY, EMPTY],
            [EMPTY, EMPTY, EMPTY]]


def player(board):
    """
    Returns player who has the next turn on a board.
    """
    # X always moves first; the player to move is whoever has made fewer moves.
    x_count = sum(row.count(X) for row in board)
    o_count = sum(row.count(O) for row in board)
    return O if x_count > o_count else X


def actions(board):
    """
    Returns set of all possible actions (i, j) available on the board.
    """
    return {
        (i, j)
        for i in range(3)
        for j in range(3)
        if board[i][j] == EMPTY
    }


def result(board, action):
    """
    Returns the board that results from making move (i, j) on the board.
    """
    i, j = action
    if i not in range(3) or j not in range(3):
        raise ValueError(f"action {action} is off the board")
    if board[i][j] != EMPTY:
        raise ValueError(f"cell {action} is already taken")

    # Deep-copy so the original board is never mutated (minimax relies on this).
    new_board = [row[:] for row in board]
    new_board[i][j] = player(board)
    return new_board


def winner(board):
    """
    Returns the winner of the game, if there is one.
    """
    lines = []
    # Rows and columns.
    for i in range(3):
        lines.append([board[i][0], board[i][1], board[i][2]])
        lines.append([board[0][i], board[1][i], board[2][i]])
    # Diagonals.
    lines.append([board[0][0], board[1][1], board[2][2]])
    lines.append([board[0][2], board[1][1], board[2][0]])

    for line in lines:
        if line[0] is not EMPTY and line[0] == line[1] == line[2]:
            return line[0]
    return None


def terminal(board):
    """
    Returns True if game is over, False otherwise.
    """
    if winner(board) is not None:
        return True
    # A full board with no winner is a tie.
    return all(cell is not EMPTY for row in board for cell in row)


def utility(board):
    """
    Returns 1 if X has won the game, -1 if O has won, 0 otherwise.
    """
    win = winner(board)
    if win == X:
        return 1
    if win == O:
        return -1
    return 0


def minimax(board):
    """
    Returns the optimal action for the current player on the board.
    """
    if terminal(board):
        return None

    current = player(board)

    # X maximises utility, O minimises it. Alpha-beta pruning keeps the
    # search fast enough to be instant on a 3x3 board.
    if current == X:
        best_value = -math.inf
        best_action = None
        for action in actions(board):
            value = _min_value(result(board, action), -math.inf, math.inf)
            if value > best_value:
                best_value = value
                best_action = action
        return best_action
    else:
        best_value = math.inf
        best_action = None
        for action in actions(board):
            value = _max_value(result(board, action), -math.inf, math.inf)
            if value < best_value:
                best_value = value
                best_action = action
        return best_action


def _max_value(board, alpha, beta):
    """Return the highest utility X can force from this board."""
    if terminal(board):
        return utility(board)
    value = -math.inf
    for action in actions(board):
        value = max(value, _min_value(result(board, action), alpha, beta))
        alpha = max(alpha, value)
        if alpha >= beta:
            break
    return value


def _min_value(board, alpha, beta):
    """Return the lowest utility O can force from this board."""
    if terminal(board):
        return utility(board)
    value = math.inf
    for action in actions(board):
        value = min(value, _max_value(result(board, action), alpha, beta))
        beta = min(beta, value)
        if alpha >= beta:
            break
    return value
