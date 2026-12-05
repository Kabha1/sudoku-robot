import random

import numpy as np
import pytest

from sudoku_robot.puzzles.generator import make_puzzle
from sudoku_robot.puzzles.samples import get_puzzle
from sudoku_robot.solver import AVAILABLE_STRATEGIES, get_solver
from sudoku_robot.solver.backtracking import BacktrackingSolver
from sudoku_robot.solver.rl.full_agent import FEATURE_DIM, FEATURE_NAMES, Board, LinearQFullAgent
from sudoku_robot.solver.rl.full_solver import DEFAULT_WEIGHTS_PATH, RLFullSolver
from sudoku_robot.solver.rl.train_full import play_episode
from sudoku_robot.utils import copy_grid, is_valid_solution


def test_registered_and_selectable():
    assert AVAILABLE_STRATEGIES["rl_full"] is RLFullSolver
    assert isinstance(get_solver("rl_full"), RLFullSolver)


def test_shipped_weights_match_the_feature_list():
    weights = np.load(DEFAULT_WEIGHTS_PATH)
    assert weights.shape == (FEATURE_DIM,) and len(FEATURE_NAMES) == FEATURE_DIM
    assert np.any(weights != 0)


@pytest.mark.parametrize("name", ["easy_1", "easy_2", "physical_demo", "medium_1", "hard_1", "near_empty_17"])
def test_rl_alone_solves_these_samples_without_any_search(name):
    puzzle = get_puzzle(name)
    original = copy_grid(puzzle.grid)
    solver = RLFullSolver(fallback=False)                   # no search behind it: RL or nothing
    solution = solver.solve(puzzle.grid)
    assert solution is not None and is_valid_solution(solution, given=puzzle.grid)
    assert puzzle.grid == original                          # the input is never mutated
    assert solver.stats["rl_alone"] is True and solver.stats["backtracks"] == 0
    assert solver.stats["nodes_expanded"] == sum(v == 0 for row in puzzle.grid for v in row)   # one move per empty cell


def test_rl_alone_is_stuck_on_the_hardest_puzzle_and_says_so():
    solver = RLFullSolver(fallback=False)
    assert solver.solve(get_puzzle("inkala_hardest").grid) is None
    assert solver.stats["rl_alone"] is False and solver.stats["backtracks"] == 1


def test_fallback_still_returns_a_solution_and_marks_it_as_not_pure_rl():
    puzzle = get_puzzle("inkala_hardest")
    solver = RLFullSolver()                                 # default: hand over to RL-guided backtracking when stuck
    solution = solver.solve(puzzle.grid)
    assert solution is not None and is_valid_solution(solution, given=puzzle.grid)
    assert solver.stats["rl_alone"] is False


def test_inconsistent_puzzle_is_rejected():
    grid = [[0] * 9 for _ in range(9)]
    grid[0][0] = grid[0][1] = 5                             # two 5s in one row
    assert RLFullSolver().solve(grid) is None


def test_only_legal_moves_are_offered_and_dead_ends_are_detected():
    grid = copy_grid(get_puzzle("physical_demo").grid)
    board = Board(grid)
    moves, feats = board.moves()
    assert feats.shape == (len(moves), FEATURE_DIM)
    for r, c, d in moves:
        assert grid[r][c] == 0
        assert d not in grid[r] and d not in [grid[i][c] for i in range(9)]
        br, bc = r // 3 * 3, c // 3 * 3
        assert d not in [grid[i][j] for i in range(br, br + 3) for j in range(bc, bc + 3)]

    stuck = [[0] * 9 for _ in range(9)]                     # cell (0,0) sees all of 1-9 in its row, column and box
    stuck[0][1:9] = [1, 2, 3, 4, 5, 6, 7, 8]
    stuck[1][0] = 9
    assert Board(stuck).moves() is None


def test_q_update_moves_the_weights_toward_the_target():
    agent = LinearQFullAgent()
    feat = np.array([1.0, 1.0, 0.0, 0.0, 0.0])
    agent.update(feat, 10.0, None)                          # terminal reward 10, current Q 0
    assert agent.weights[0] == pytest.approx(agent.alpha * 10.0)
    assert agent.q_values(feat.reshape(1, -1))[0] > 0


def test_a_training_episode_runs_and_learns():
    rng = random.Random(1)
    puzzle = make_puzzle(rng, 40, unique=True)
    solution = BacktrackingSolver().solve(puzzle)
    agent = LinearQFullAgent()
    play_episode(agent, puzzle, solution, np.random.RandomState(1), epsilon=0.2)
    assert np.any(agent.weights != 0)
