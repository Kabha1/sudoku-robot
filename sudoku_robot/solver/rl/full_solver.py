"""
Solver where reinforcement learning does the solving itself.

`rl` (rl_solver.py) lets RL pick the cell and then relies on backtracking to
guarantee the answer. This solver, `rl_full`, has no search: the trained agent
(full_agent.py) places every digit by itself, always taking the legal move with
the highest Q value. It never undoes a move.

That has a price, and it is reported rather than hidden. With no way to go back, a
wrong guess on a hard puzzle ends in a dead end. So `solve()` first lets the agent
try on its own and records whether that worked (`stats["rl_alone"]`). If it got
stuck:

  * fallback=True (default): the puzzle is handed to the RL-guided backtracking
    solver, so the interface contract still holds (a solution is returned whenever
    one exists) and `stats["rl_alone"]` is False so nobody mistakes it for a pure RL result;
  * fallback=False: returns None, which is the honest "RL alone could not do it".

Further attempts (`attempts` > 1) replay the puzzle with some random exploration,
which is a retry, not a search: nothing is undone inside an attempt.
"""
import os
from typing import Optional

import numpy as np

from ...utils import Grid, is_consistent_partial_grid
from ..base import SudokuSolver
from .full_agent import Board, LinearQFullAgent
from .rl_solver import RLSolver

DEFAULT_WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "weights_full.npy")


class RLFullSolver(SudokuSolver):
    name = "rl_full"

    def __init__(self, weights_path: Optional[str] = None, attempts: int = 1, retry_epsilon: float = 0.15,
                 fallback: bool = True, seed: int = 0):
        super().__init__()
        self.agent = LinearQFullAgent()
        path = weights_path or DEFAULT_WEIGHTS_PATH
        if os.path.exists(path):
            self.agent.load(path)
        self.attempts = attempts
        self.retry_epsilon = retry_epsilon
        self.fallback = fallback
        self.seed = seed

    def _attempt(self, grid: Grid, epsilon: float, rng: np.random.RandomState):
        """One uninterrupted run. Returns (board or None, number of digits placed)."""
        board = Board(grid)
        placed = 0
        while board.empty:
            result = board.moves()
            if result is None:                      # a cell with no legal digit: dead end
                return None, placed
            moves, feats = result
            r, c, d = moves[self.agent.choose(feats, rng, epsilon)]
            board.place(r, c, d)
            placed += 1
        return board.cells, placed

    def solve(self, grid: Grid) -> Optional[Grid]:
        self.stats = {"nodes_expanded": 0, "backtracks": 0, "attempts": 0, "rl_alone": False}
        if not is_consistent_partial_grid(grid):
            return None
        rng = np.random.RandomState(self.seed)
        for k in range(self.attempts):
            solved, placed = self._attempt(grid, 0.0 if k == 0 else self.retry_epsilon, rng)
            self.stats["attempts"] = k + 1
            self.stats["nodes_expanded"] += placed         # digits the agent placed (its "steps")
            if solved is not None:
                self.stats["rl_alone"] = True
                return solved
            self.stats["backtracks"] += 1                  # here: attempts that ended in a dead end
        if not self.fallback:
            return None
        helper = RLSolver()
        result = helper.solve(grid)
        self.stats["nodes_expanded"] += helper.stats.get("nodes_expanded", 0)
        return result
