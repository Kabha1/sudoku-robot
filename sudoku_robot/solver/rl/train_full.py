"""
Trains the agent behind the `rl_full` solver by playing practice puzzles.

For every practice puzzle (generated with exactly one solution, so "the right digit"
is well defined) the agent plays epsilon-greedy. It pays 1 for every move, 5 for a
wrong digit, and is rewarded for finishing. The
solution is only used to hand out rewards: the solver itself never sees it.

    python -m sudoku_robot.solver.rl.train_full

This overwrites weights_full.npy. Training is random (epsilon-greedy), so results
change between seeds: with 400 puzzles, seeds 1 to 5 each solve 6 of the 7 sample
puzzles without any search (only the hardest one fails) and seed 0 solves 5. The shipped weights are seed 1.
"""
import os
import random

import numpy as np

from ...puzzles.generator import make_puzzle
from ..backtracking import BacktrackingSolver
from .full_agent import SOLVED_REWARD, STEP_REWARD, WRONG_REWARD, Board, LinearQFullAgent

WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "weights_full.npy")
CLUE_COUNTS = [45, 38, 32, 28, 25]       # from easy to fairly hard, cycled


def play_episode(agent: LinearQFullAgent, puzzle, solution, rng: np.random.RandomState, epsilon: float) -> bool:
    """
    Play one puzzle, learning after every move. True if the agent finished it.

    Every move costs STEP_REWARD (-1), so the agent is pushed to use as few moves as possible. A
    wrong digit costs WRONG_REWARD (-5): the board is left as it was and the agent has to try another
    move, so the wasted attempt counts as a step. Finishing pays SOLVED_REWARD (+10). Nothing is ever
    undone at solving time: the solution is only used here, to hand out the rewards.
    """
    board = Board(puzzle)
    current = board.moves()
    tried = set()                                     # wrong moves already tried in the current position
    while current is not None and board.empty:
        moves, feats = current
        keep = [k for k, m in enumerate(moves) if m not in tried]
        if not keep:
            return False
        i = keep[agent.choose(feats[keep], rng, epsilon)]
        r, c, d = moves[i]
        if d != solution[r][c]:
            tried.add(moves[i])
            still = [k for k, m in enumerate(moves) if m not in tried]
            agent.update(feats[i], WRONG_REWARD, feats[still] if still else None)   # the episode goes on
            continue
        board.place(r, c, d)
        tried = set()
        if board.empty == 0:
            agent.update(feats[i], SOLVED_REWARD, None)
            return True
        current_next = board.moves()
        if current_next is None:
            agent.update(feats[i], WRONG_REWARD, None)          # the move led to a dead end
            return False
        agent.update(feats[i], STEP_REWARD, current_next[1])
        current = current_next
    return False


def train(num_puzzles: int = 400, seed: int = 1, epsilon: float = 0.2) -> LinearQFullAgent:
    rng = random.Random(seed)
    np_rng = np.random.RandomState(seed)
    agent = LinearQFullAgent()
    solver = BacktrackingSolver()
    finished = 0
    for i in range(num_puzzles):
        puzzle = make_puzzle(rng, CLUE_COUNTS[i % len(CLUE_COUNTS)], unique=True)
        finished += play_episode(agent, puzzle, solver.solve(puzzle), np_rng, epsilon)
        if (i + 1) % 100 == 0:
            print(f"puzzle {i + 1}/{num_puzzles}  finished so far: {finished}  weights={np.round(agent.weights, 2)}")
    agent.save(WEIGHTS_PATH)
    print(f"Saved trained weights to {WEIGHTS_PATH}")
    return agent


if __name__ == "__main__":
    train()
