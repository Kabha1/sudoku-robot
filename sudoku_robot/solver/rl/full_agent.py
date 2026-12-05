"""
The pieces of the "RL solves the whole puzzle" solver: the board the agent
plays on, and the linear Q-learning agent that plays it.

This is a different use of RL from agent.py. There, RL only picks WHICH
cell a backtracking search should branch on, and the search guarantees the
answer. Here there is no search at all: every move is an action
(row, column, digit), chosen by the agent, and the puzzle is solved when
the agent has filled every cell without breaking a rule.

    state   the board
    action  put digit d into empty cell (r, c), only digits that are legal there
    reward  -1 for every move (so the agent aims for as few moves as possible),
            -5 for a wrong digit (the move is refused and the agent has to try another one;
               a move that leads to a dead end also costs -5 and ends the episode),
            +10 when the puzzle is complete

The agent is Q-learning with a linear approximation, Q(s, a) = w . f(s, a),
trained with the usual bootstrapped target r + gamma * max_a' Q(s', a')
(unlike agent.py's one-step update). No neural network: five hand-picked
features are enough for this action space.

    f0  1                              bias
    f1  the cell has exactly one candidate (a "naked single")
    f2  the digit fits in only one cell of its row, column or box (a "hidden single")
    f3  (candidates in the cell - 1) / 8
    f4  how many other cells in its row, column and box could still hold this digit / 20
"""
from typing import List, Optional, Tuple

import numpy as np

from ...utils import FULL_MASK, Grid, box_index, copy_grid

FEATURE_NAMES = ["bias", "naked_single", "hidden_single", "cell_candidates", "digit_competition"]
FEATURE_DIM = len(FEATURE_NAMES)

STEP_REWARD = -1.0
WRONG_REWARD = -5.0
SOLVED_REWARD = 10.0

_DIGITS = [[d for d in range(1, 10) if mask >> d & 1] for mask in range(1 << 10)]

Move = Tuple[int, int, int]


class Board:
    """A partly filled grid plus the used-digit bitmasks, so legal moves are cheap to list."""

    def __init__(self, grid: Grid):
        self.cells = copy_grid(grid)
        self.row = [0] * 9
        self.col = [0] * 9
        self.box = [0] * 9
        self.empty = 0
        for r in range(9):
            for c in range(9):
                v = self.cells[r][c]
                if v:
                    self._mark(r, c, v)
                else:
                    self.empty += 1

    def _mark(self, r: int, c: int, v: int) -> None:
        bit = 1 << v
        self.row[r] |= bit
        self.col[c] |= bit
        self.box[box_index(r, c)] |= bit

    def place(self, r: int, c: int, v: int) -> None:
        self.cells[r][c] = v
        self._mark(r, c, v)
        self.empty -= 1

    def moves(self) -> Optional[Tuple[List[Move], np.ndarray]]:
        """
        Every legal (row, col, digit) with its feature vector, or None if some empty
        cell has no legal digit left (a dead end). An empty board yields ([], empty array).
        """
        masks = {}
        in_row = [[0] * 10 for _ in range(9)]
        in_col = [[0] * 10 for _ in range(9)]
        in_box = [[0] * 10 for _ in range(9)]
        for r in range(9):
            for c in range(9):
                if self.cells[r][c]:
                    continue
                mask = FULL_MASK & ~(self.row[r] | self.col[c] | self.box[box_index(r, c)])
                if mask == 0:
                    return None
                masks[(r, c)] = mask
                b = box_index(r, c)
                for d in _DIGITS[mask]:
                    in_row[r][d] += 1
                    in_col[c][d] += 1
                    in_box[b][d] += 1
        moves: List[Move] = []
        feats = []
        for (r, c), mask in masks.items():
            b = box_index(r, c)
            digits = _DIGITS[mask]
            n = len(digits)
            for d in digits:
                hidden = 1.0 if (in_row[r][d] == 1 or in_col[c][d] == 1 or in_box[b][d] == 1) else 0.0
                rivals = (in_row[r][d] + in_col[c][d] + in_box[b][d] - 3) / 20.0
                moves.append((r, c, d))
                feats.append((1.0, 1.0 if n == 1 else 0.0, hidden, (n - 1) / 8.0, rivals))
        return moves, np.array(feats).reshape(-1, FEATURE_DIM)


class LinearQFullAgent:
    def __init__(self, weights: Optional[np.ndarray] = None, alpha: float = 0.05, gamma: float = 0.9):
        self.weights = np.array(weights, dtype=float) if weights is not None else np.zeros(FEATURE_DIM)
        self.alpha = alpha
        self.gamma = gamma

    def q_values(self, feats: np.ndarray) -> np.ndarray:
        return feats @ self.weights

    def choose(self, feats: np.ndarray, rng: np.random.RandomState, epsilon: float = 0.0) -> int:
        """Index of the move to play: the highest Q, or a random one with probability epsilon."""
        if epsilon and rng.rand() < epsilon:
            return int(rng.randint(len(feats)))
        q = self.q_values(feats)
        return int(np.argmax(q + 1e-9 * rng.rand(len(q))))      # tiny noise breaks exact ties

    def update(self, feat: np.ndarray, reward: float, next_feats: Optional[np.ndarray]) -> None:
        """Q-learning: w += alpha * (r + gamma * max Q(s', .) - Q(s, a)) * f(s, a); terminal if next_feats is None."""
        target = reward
        if next_feats is not None and len(next_feats):
            target += self.gamma * float(np.max(self.q_values(next_feats)))
        self.weights += self.alpha * (target - float(feat @ self.weights)) * feat
        np.clip(self.weights, -50.0, 50.0, out=self.weights)

    def save(self, path: str) -> None:
        np.save(path, self.weights)

    def load(self, path: str) -> None:
        self.weights = np.load(path)
