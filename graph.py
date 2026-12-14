"""Compare results from the available optimization experiments."""
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from experiment_results import PREFIXES, best_result, load_results, positive_int


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("."))
    parser.add_argument("--iterations", type=positive_int, default=100)
    parser.add_argument("--runs", type=positive_int, default=20)
    parser.add_argument("--save-dir", type=Path)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    results = {}
    for label, prefix in PREFIXES.items():
        try:
            designs, fitness, track = load_results(prefix, args.results_dir)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        if fitness.size:
            results[label] = (designs, fitness, track)
    if not results:
        parser.error("No completed result logs found. Run an optimizer first.")

    convergence_fig, convergence_ax = plt.subplots()
    runs_fig, runs_ax = plt.subplots()
    for label, (designs, fitness, track) in results.items():
        samples = track[:args.iterations]
        convergence_ax.plot(range(1, len(samples) + 1), samples, label=label)
        displayed = fitness[:args.runs]
        runs_ax.scatter(range(1, len(displayed) + 1), displayed, label=label)
        best, value = best_result(designs, fitness)
        print(f"{label}: {fitness.size} run(s), mean={np.mean(fitness):.8g}, std={np.std(fitness):.8g}")
        print(f"  Best design: wind turbines={best[0]:g}, PV panels={best[1]:g}, "
              f"batteries={best[2]:g}; objective={value:.8g}")
    convergence_ax.set(title="Recorded objective values", xlabel="Recorded sample", ylabel="Objective")
    runs_ax.set(title="Optimization repeatability", xlabel="Run number", ylabel="Objective")
    for ax in (convergence_ax, runs_ax):
        ax.legend()
        ax.grid(True)
    for fig in (convergence_fig, runs_fig):
        fig.tight_layout()
    if args.save_dir:
        args.save_dir.mkdir(parents=True, exist_ok=True)
        convergence_fig.savefig(args.save_dir / "convergence.png", dpi=150)
        runs_fig.savefig(args.save_dir / "repeatability.png", dpi=150)
    if not args.no_show:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
