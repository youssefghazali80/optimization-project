# Hybrid Renewable Energy System Optimization

A Python study comparing four metaheuristic optimization methods for sizing a hybrid wind, photovoltaic and battery energy system. The design variables are the number of wind turbines, PV panels and batteries. The model evaluates hourly energy balance across a simulated year (8,760 hours), battery charging/discharging, annualized system costs and a loss-of-power-supply penalty.

## Methods

| Algorithm | Script |
| --- | --- |
| Genetic Algorithm (GA) | [Ga.py](Ga.py) |
| Simulated Annealing (SA) | [sa.py](sa.py) |
| Particle Swarm Optimization (PSO) | [pso.py](pso.py) |
| Teaching–Learning-Based Optimization (TLBO) | [TLBO.py](TLBO.py) |

All four minimize a cost-oriented objective with a large penalty for a positive calculated loss-of-power-supply probability (LPSP) and a small dumped-power penalty.

## Historical results

![Convergence comparison](convergence%20of%20the%20four%20algorithmpng.png)

![Repeatability comparison](repetability%20of%20the%20four%20algorithms.png)

See [milestone notes](milestone%206%20notes.txt) for recorded observations. These figures and notes predate the result-reporting fixes. Raw historical numeric logs are not included, and the reported best TLBO design should be rechecked against regenerated results.

## Setup and execution

~~~bash
git clone https://github.com/youssefghazali80/optimization-project.git
cd optimization-project
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell (instead of source):
# .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python array_gen.py
~~~

Run all commands from the repository root. The input generator creates synthetic (not measured) hourly wind speed, solar radiation, temperature and power demand files, overwriting any previous copies; preserve them when repeating a comparison.

Short exploratory experiments:

~~~bash
python Ga.py --runs 1 --iterations 5
python pso.py --runs 1 --iterations 5
python TLBO.py --runs 1 --iterations 5
python sa.py --runs 1
~~~

The annual objective can still take time, particularly TLBO. Omitting flags retains original run counts (GA/TLBO: 1, SA/PSO: 20) and iteration budgets (GA/PSO/TLBO: 100). SA uses its original cooling schedule.

Each optimizer appends completed run results to three local text files. Older array-initialization scripts are retained for historical reference but no longer required: they overwrite logs. If incompatible legacy logs exist, archive the three result files for that algorithm before starting a fresh run.

~~~bash
python graph.py --save-dir results --no-show
# Or display comparison plots interactively:
python graph.py
~~~

The comparison uses each method's own fitness values, supports any number of completed runs, and plots the first recorded convergence samples (100 by default). Keep identical input datasets and iteration budgets for meaningful comparisons.

## Repository layout

| Path | Purpose |
| --- | --- |
| `array_gen.py` | Synthetic annual input generation. |
| `Ga.py`, `sa.py`, `pso.py`, `TLBO.py` | Optimization experiments. |
| `experiment_results.py` | Shared result recording, validation and best-design selection. |
| `graph.py` | Comparison plots and summary statistics. |
| `tests/` | Regression tests for result recording and selection. |
| Existing PNGs and milestone notes | Original project results. |

Run checks with `python -m unittest discover -s tests -v`.

## Limitations

This is an educational design study, not a validated engineering sizing tool. The input generator uses synthetic distributions and does not set a global seed for all randomness. The physical and economic model is duplicated across the four scripts; consolidate it only after comparing the existing equations and validating reproducibility. The objective, search dynamics and historical performance values require independent verification before practical use.
