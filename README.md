# Strategic Drafting for Fantasy Premier League Under Positional Scarcity

Code and data for a CS 723 final project by Karam Gursahani (University of Wisconsin-Madison).

It simulates FPL snake drafts and compares four strategies: greedy, supply-demand heuristic, limited-lookahead DP and exact DP. Squads have 15 players: 2 GKP, 5 DEF, 5 MID, 3 FWD.

## Files

| File | Contents |
|---|---|
| `draft_solver.py` | Python solver for all four strategies and the comparison modes |
| `draft_solver.hpp` | C++ solver header |
| `draft_experiment_b.cpp` | Four-team experiment with four different strategies (24 slot assignments) |
| `full.cpp` | C++ port of the solver (all four strategies); used for four-team exact DP, which Python cannot handle |
| `draft_data.csv` | Player projections (solver default) |
| `draft_data_greedy.csv` | Player projections (default for `greedy` mode) |
| `draft_data_filtered.csv` | Player projections (default for the four-way experiment) |
| `lookahead_compare.csv` | One lookahead team against 11 greedy teams, by draft slot |
| `mixed_*.csv` | Four-way results: matchups, team results, summary and pick logs |

Player CSVs need the columns `player`, `position` and `expected_points`. The projections come from [fpl-draft-prep](https://github.com/bedhody/fpl-draft-prep).

## Requirements

- Python 3 (standard library only)
- A C++17 compiler such as `g++`

## Homogeneous drafts (every team uses one strategy)

```bash
python draft_solver.py --mode greedy        --num_teams 12 --csv_path draft_data.csv
python draft_solver.py --mode supply-demand --num_teams 12 --csv_path draft_data.csv
python draft_solver.py --mode lookahead     --num_teams 12 --csv_path draft_data.csv
```

Use `--num_teams 4` for the four-team results.

### Exact DP with four teams

Use `full.cpp` for this run. Four teams give about 1.8e8 reachable states, which is more than the Python solver can handle.

```bash
g++ -std=c++17 -O3 full.cpp -o full
./full --mode exact_dp --num_teams 4 --csv_path draft_data.csv --quiet
```

**Memory:** based on the size of its hash table, expect this to need roughly 32 GB of RAM at its peak.

To run all four strategies with four teams and print one comparison table:

```bash
./full --mode full --num_teams 4 --csv_path draft_data.csv
```

| Option | Meaning | Default |
|---|---|---|
| `--mode` | `greedy`, `lookahead`, `supply-demand`, `supply-compare`, `exact_dp` or `full` (required) | none |
| `--num_teams` | Number of teams; `exact_dp` allows up to 7 in code, `full` up to 5 | 4 |
| `--csv_path` | Player file, used by every strategy | `draft_data.csv` |
| `--greedy_csv_path` | Separate player file for greedy | `draft_data_greedy.csv` |
| `--quiet` | Hide the pick-by-pick log | off |

Larger leagues need far more memory, and 12 teams is infeasible.

## Strategic deviation (one lookahead team, 11 greedy)

```bash
python draft_solver.py --mode lookahead-compare --num_teams 12 \
    --csv_path draft_data.csv --output_csv lookahead_compare.csv
```

## Four-way experiment

```bash
g++ -std=c++17 -O3 draft_experiment_b.cpp -o draft_experiment_b
./draft_experiment_b --csv draft_data_filtered.csv
```

This writes `mixed_matchups.csv`, `mixed_team_results.csv`, `mixed_strategy_summary.csv` and `mixed_draft_logs.csv`, overwriting any existing copies.

## Notes

Scores are sums of projected season points, not actual match results.