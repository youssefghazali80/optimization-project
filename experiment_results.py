"""Common experiment result storage (one solution = three design variables)."""
import argparse
from pathlib import Path
import numpy as np

PREFIXES = {"GA": "Ga", "SA": "sa", "PSO": "PSO", "TLBO": "TLBO"}


def positive_int(value):
    count = int(value)
    if count <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return count


def experiment_args(runs, iterations=None):
    parser = argparse.ArgumentParser(description="Run the optimization experiment.")
    parser.add_argument("--runs", type=positive_int, default=runs)
    if iterations is not None:
        parser.add_argument("--iterations", type=positive_int, default=iterations)
    return parser.parse_args()


def result_paths(prefix, directory="."):
    return [Path(directory) / f"{prefix}_{name}" for name in
            ("best_solutions", "best_fitness", "fitness_track")]


def load_vector(path):
    if not path.exists() or path.stat().st_size == 0:
        return np.empty(0)
    return np.asarray(np.loadtxt(path), dtype=float).reshape(-1)


def load_results(prefix, directory="."):
    solutions, fitness, track = map(load_vector, result_paths(prefix, directory))
    if solutions.size != 3 * fitness.size or bool(fitness.size) != bool(track.size):
        raise ValueError(f"{prefix}: inconsistent result history; archive legacy logs before retrying.")
    if not all(np.isfinite(v).all() for v in (solutions, fitness, track)):
        raise ValueError(f"{prefix}: non-finite result history.")
    return solutions.reshape(-1, 3), fitness, track


def record_run(prefix, solution, fitness, track, directory="."):
    solution, fitness, track = [np.asarray(v, dtype=float).reshape(-1)
                                for v in (solution, fitness, track)]
    if solution.size != 3 or fitness.size != 1 or track.size == 0:
        raise ValueError("A run requires three design variables, one fitness and non-empty tracking data.")
    if not all(np.isfinite(v).all() for v in (solution, fitness, track)):
        raise ValueError("Cannot record non-finite results.")
    Path(directory).mkdir(parents=True, exist_ok=True)
    old = load_results(prefix, directory)
    for path, previous, values in zip(result_paths(prefix, directory), old,
                                      (solution, fitness, track)):
        np.savetxt(path, np.concatenate((previous.reshape(-1), values)))


def best_result(solutions, fitness):
    solutions = np.asarray(solutions)
    fitness = np.asarray(fitness).reshape(-1)
    if solutions.shape != (fitness.size, 3) or fitness.size == 0:
        raise ValueError("Expected one design per fitness value.")
    index = int(np.argmin(fitness))
    return solutions[index], float(fitness[index])
