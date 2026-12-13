#!/usr/bin/env python3
"""Run one of the fantasy draft solvers against a player CSV."""

import argparse
import csv
import math
from functools import lru_cache
from statistics import median, pstdev
from time import perf_counter


DEFAULT_CSV = "draft_data.csv"
DEFAULT_GREEDY_CSV = "draft_data_greedy.csv"
POSITIONS = ("GKP", "DEF", "MID", "FWD")
QUOTAS = {"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3}
NUM_TEAMS = 12
ROUNDS = sum(QUOTAS.values())

# Supply-demand opponent model:
#   score = points + SCARCITY_WEIGHT * scarcity[pos] * max(0, points - replacement[pos])
# A value-based scarcity bonus (replaces the old flat "+10 * scarcity").
SCARCITY_WEIGHT = 1.0


def load_players(csv_path):
    """Load and validate players using the shared CSV schema."""
    players = []

    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required_columns = {"player", "position", "expected_points"}
        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError(f"CSV must contain columns: {required_columns}")

        for player_id, row in enumerate(reader):
            name = row["player"].strip()
            position = row["position"].strip().upper()
            points = float(row["expected_points"])
            if position == "GK":
                position = "GKP"
            if position not in POSITIONS:
                raise ValueError(
                    f"Invalid position '{position}' for player {name}"
                )
            players.append({
                "id": player_id,
                "name": name,
                "position": position,
                "points": points,
            })

    return players


def snake_order(n_teams, rounds):
    return [
        team
        for round_idx in range(rounds)
        for team in (
            range(n_teams)
            if round_idx % 2 == 0
            else range(n_teams - 1, -1, -1)
        )
    ]


class ExactSnakeDraft:
    """Exact iterative backward DP for the positional snake draft."""

    def __init__(self, pool, quota, n_teams):
        self.n = n_teams
        self.n_pos = len(quota)
        self.quota = tuple(quota)
        self.pool = tuple(
            tuple(sorted(pool[position], reverse=True))
            for position in range(self.n_pos)
        )
        self.total_rounds = sum(self.quota)
        self.total_turns = self.n * self.total_rounds
        self.order = tuple(snake_order(self.n, self.total_rounds))

        for position in range(self.n_pos):
            required = self.n * self.quota[position]
            if len(self.pool[position]) < required:
                raise ValueError(
                    f"Position {position} requires {required} players, "
                    f"got {len(self.pool[position])}"
                )

    def solve_iterative(self):
        layers = [set() for _ in range(self.total_turns + 1)]
        initial_state = tuple([0] * (self.n * self.n_pos))
        layers[0].add(initial_state)

        for turn in range(self.total_turns):
            team = self.order[turn]
            team_offset = team * self.n_pos
            for state in layers[turn]:
                pos_picks = [0] * self.n_pos
                for current_team in range(self.n):
                    offset = current_team * self.n_pos
                    for position in range(self.n_pos):
                        pos_picks[position] += state[offset + position]
                for position in range(self.n_pos):
                    if (
                        state[team_offset + position] < self.quota[position]
                        and pos_picks[position] < len(self.pool[position])
                    ):
                        next_state = list(state)
                        next_state[team_offset + position] += 1
                        layers[turn + 1].add(tuple(next_state))

        dp = {}
        for state in layers[self.total_turns]:
            dp[state] = (0.0,) * self.n

        for turn in range(self.total_turns - 1, -1, -1):
            team = self.order[turn]
            team_offset = team * self.n_pos
            for state in layers[turn]:
                pos_picks = [0] * self.n_pos
                for current_team in range(self.n):
                    offset = current_team * self.n_pos
                    for position in range(self.n_pos):
                        pos_picks[position] += state[offset + position]

                best_value = None
                for position in range(self.n_pos):
                    if state[team_offset + position] >= self.quota[position]:
                        continue
                    player_index = pos_picks[position]
                    if player_index >= len(self.pool[position]):
                        continue

                    next_state = list(state)
                    next_state[team_offset + position] += 1
                    next_state = tuple(next_state)
                    value = list(dp[next_state])
                    value[team] += self.pool[position][player_index]

                    if (
                        best_value is None
                        or value[team] > best_value[team] + 1e-12
                    ):
                        best_value = tuple(value)
                dp[state] = best_value

        return dp, initial_state

    def simulate(self):
        dp, state = self.solve_iterative()
        picks = []
        for turn in range(self.total_turns):
            team = self.order[turn]
            team_offset = team * self.n_pos
            pos_picks = [0] * self.n_pos
            for current_team in range(self.n):
                offset = current_team * self.n_pos
                for position in range(self.n_pos):
                    pos_picks[position] += state[offset + position]

            best_position = None
            best_value = None
            best_next_state = None
            for position in range(self.n_pos):
                if state[team_offset + position] >= self.quota[position]:
                    continue
                player_index = pos_picks[position]
                if player_index >= len(self.pool[position]):
                    continue
                next_state = list(state)
                next_state[team_offset + position] += 1
                next_state = tuple(next_state)
                value = list(dp[next_state])
                value[team] += self.pool[position][player_index]
                if (
                    best_value is None
                    or value[team] > best_value[team] + 1e-12
                ):
                    best_value = tuple(value)
                    best_position = position
                    best_next_state = next_state

            player_index = pos_picks[best_position]
            picks.append((
                team,
                best_position,
                self.pool[best_position][player_index],
                player_index,
            ))
            state = best_next_state
        return picks


class GreedyDraft:
    """Greedy snake draft using the highest-points legal player."""

    def __init__(self, players, n_teams=NUM_TEAMS):
        self.n = n_teams
        self.pool = {position: [] for position in POSITIONS}
        for player in players:
            self.pool[player["position"]].append(player)
        for position in POSITIONS:
            self.pool[position].sort(
                key=lambda player: player["points"],
                reverse=True,
            )
            required = self.n * QUOTAS[position]
            if len(self.pool[position]) < required:
                raise ValueError(
                    f"{position} requires {required} players, "
                    f"but only {len(self.pool[position])} are available"
                )
        self.order = snake_order(self.n, ROUNDS)

    def simulate(self):
        next_player = {position: 0 for position in POSITIONS}
        roster_counts = {
            team: {position: 0 for position in POSITIONS}
            for team in range(self.n)
        }
        rosters = {
            team: {position: [] for position in POSITIONS}
            for team in range(self.n)
        }
        picks = []

        for turn, team in enumerate(self.order):
            best_position = None
            best_player = None
            for position in POSITIONS:
                if roster_counts[team][position] >= QUOTAS[position]:
                    continue
                index = next_player[position]
                if index >= len(self.pool[position]):
                    continue
                player = self.pool[position][index]
                if (
                    best_player is None
                    or player["points"] > best_player["points"]
                ):
                    best_player = player
                    best_position = position

            if best_player is None:
                raise RuntimeError(f"No valid pick available for team {team}")

            index = next_player[best_position]
            next_player[best_position] += 1
            roster_counts[team][best_position] += 1
            rosters[team][best_position].append(best_player)
            picks.append({
                "turn": turn + 1,
                "team": team,
                "player": best_player["name"],
                "position": best_position,
                "expected_points": best_player["points"],
                "position_stack_index": index,
            })

        return picks, rosters

    def print_results(self):
        picks, rosters = self.simulate()
        print("\nDRAFT RESULTS")
        print("=" * 70)
        for pick in picks:
            print(
                f"Pick {pick['turn']:3d} | "
                f"Team {pick['team']:2d} | "
                f"{pick['position']:3s} | "
                f"{pick['player']:30s} | "
                f"{pick['expected_points']:8.2f}"
            )

        print("\nFINAL ROSTERS")
        print("=" * 70)
        for team in range(self.n):
            total = 0
            print(f"\nTeam {team}")
            for position in POSITIONS:
                players = rosters[team][position]
                subtotal = sum(player["points"] for player in players)
                total += subtotal
                print(f"  {position}:")
                for player in players:
                    print(
                        f"    {player['name']:30s} "
                        f"{player['points']:8.2f}"
                    )
                print(f"    Subtotal: {subtotal:.2f}")
            print(f"  TOTAL: {total:.2f}")
        return rosters


LOOKAHEAD_POSITIONS = ("GKP", "DEF", "MID", "FWD")
LOOKAHEAD_POS_IDX = {
    position: index for index, position in enumerate(LOOKAHEAD_POSITIONS)
}
LOOKAHEAD_CAPS = (2, 5, 5, 3)


class StrategicDraft:
    def __init__(
        self, players, n_teams=NUM_TEAMS, lookahead_picks=6, top_k=5
    ):
        self.n_teams = n_teams
        self.lookahead_picks = lookahead_picks
        self.top_k = top_k
        self.roster_size = sum(LOOKAHEAD_CAPS)
        self.total_picks = n_teams * self.roster_size
        self.order = snake_order(n_teams, self.roster_size)
        self.players = []

        for player in players:
            position = player["position"].upper()
            if position == "GKP":
                position = "GKP"
            if position not in LOOKAHEAD_POS_IDX:
                raise ValueError(f"Unknown position: {position}")
            self.players.append({
                "name": player["name"],
                "position": position,
                "expected_points": float(player["expected_points"]),
            })

        self.by_position = {
            position: sorted(
                [
                    index for index, player in enumerate(self.players)
                    if player["position"] == position
                ],
                key=lambda index: self.players[index]["expected_points"],
                reverse=True,
            )
            for position in LOOKAHEAD_POSITIONS
        }
        for position, required in zip(LOOKAHEAD_POSITIONS, LOOKAHEAD_CAPS):
            needed = required * n_teams
            available = len(self.by_position[position])
            if available < needed:
                raise ValueError(
                    f"Need at least {needed} {position} players; "
                    f"only have {available}"
                )

        self.initial_mask = (1 << len(self.players)) - 1
        self.initial_counts = (0,) * (n_teams * 4)

    def get_candidates(self, mask, counts, team):
        candidates = []
        for position_idx, position in enumerate(LOOKAHEAD_POSITIONS):
            count_idx = team * 4 + position_idx
            if counts[count_idx] >= LOOKAHEAD_CAPS[position_idx]:
                continue
            found = 0
            for player_idx in self.by_position[position]:
                if mask & (1 << player_idx):
                    candidates.append(player_idx)
                    found += 1
                    if self.top_k is not None and found >= self.top_k:
                        break
        return candidates

    def apply_pick(self, mask, counts, team, player_idx):
        player = self.players[player_idx]
        position_idx = LOOKAHEAD_POS_IDX[player["position"]]
        new_mask = mask & ~(1 << player_idx)
        new_counts = list(counts)
        new_counts[team * 4 + position_idx] += 1
        return new_mask, tuple(new_counts)

    def greedy_completion(self, idx, mask, counts):
        added_points = [0.0] * self.n_teams
        for pick_idx in range(idx, self.total_picks):
            team = self.order[pick_idx]
            candidates = self.get_candidates(mask, counts, team)
            if not candidates:
                raise RuntimeError(f"No legal candidates at pick {pick_idx}")
            best_player = max(
                candidates,
                key=lambda i: self.players[i]["expected_points"],
            )
            mask, counts = self.apply_pick(mask, counts, team, best_player)
            added_points[team] += self.players[best_player]["expected_points"]
        return tuple(added_points)

    def choose_player(self, idx, mask, counts):
        @lru_cache(maxsize=None)
        def dp(idx, mask, counts, depth):
            if idx == self.total_picks:
                return (0.0,) * self.n_teams
            if depth == 0:
                return self.greedy_completion(idx, mask, counts)

            team = self.order[idx]
            candidates = self.get_candidates(mask, counts, team)
            if not candidates:
                raise RuntimeError(f"No legal candidates at pick {idx}")
            best_outcome = None
            best_value = float("-inf")
            for player_idx in candidates:
                new_mask, new_counts = self.apply_pick(
                    mask, counts, team, player_idx
                )
                future = dp(idx + 1, new_mask, new_counts, depth - 1)
                outcome = list(future)
                outcome[team] += self.players[player_idx]["expected_points"]
                outcome = tuple(outcome)
                if outcome[team] > best_value:
                    best_value = outcome[team]
                    best_outcome = outcome
            return best_outcome

        depth = min(self.lookahead_picks, self.total_picks - idx)
        team = self.order[idx]
        candidates = self.get_candidates(mask, counts, team)
        best_player = None
        best_value = float("-inf")
        for player_idx in candidates:
            new_mask, new_counts = self.apply_pick(
                mask, counts, team, player_idx
            )
            future = dp(idx + 1, new_mask, new_counts, depth - 1)
            value = (
                self.players[player_idx]["expected_points"] + future[team]
            )
            if value > best_value:
                best_value = value
                best_player = player_idx
        return best_player, dp.cache_info()

    def greedy_pick(self, mask, counts, team):
        best_idx = None
        for position_idx, position in enumerate(LOOKAHEAD_POSITIONS):
            if counts[team * 4 + position_idx] >= LOOKAHEAD_CAPS[position_idx]:
                continue
            for player_idx in self.by_position[position]:
                if mask & (1 << player_idx):
                    if (
                        best_idx is None
                        or self.players[player_idx]["expected_points"]
                        > self.players[best_idx]["expected_points"]
                    ):
                        best_idx = player_idx
                    break
        return best_idx

    def run(self, verbose=True, lookahead_teams=None):
        """lookahead_teams: set of 0-indexed teams using limited lookahead;
        all other teams draft greedily. None = every team uses lookahead."""
        mask = self.initial_mask
        counts = self.initial_counts
        rosters = [[] for _ in range(self.n_teams)]
        draft_log = []
        total_start = perf_counter()

        for idx in range(self.total_picks):
            team = self.order[idx]
            use_lookahead = lookahead_teams is None or team in lookahead_teams
            start = perf_counter()
            if use_lookahead:
                player_idx, _ = self.choose_player(idx, mask, counts)
            else:
                player_idx = self.greedy_pick(mask, counts, team)
            if player_idx is None:
                raise RuntimeError(f"No valid pick for team {team + 1}")
            elapsed = perf_counter() - start
            player = self.players[player_idx]
            mask, counts = self.apply_pick(mask, counts, team, player_idx)
            rosters[team].append(player)
            draft_log.append({
                "pick": idx + 1,
                "round": idx // self.n_teams + 1,
                "team": team + 1,
                "player": player["name"],
                "position": player["position"],
                "expected_points": player["expected_points"],
            })
            if verbose:
                print(
                    f"Pick {idx + 1:3d} | "
                    f"Team {team + 1:2d} | "
                    f"{player['position']:3s} | "
                    f"{player['name']:25s} | "
                    f"{player['expected_points']:7.2f} | "
                    f"{'lookahead' if use_lookahead else 'greedy':9s} | "
                    f"{elapsed:8.2f}s"
                )

        total_elapsed = perf_counter() - total_start
        if verbose:
            print(f"\nTotal draft time: {total_elapsed:.2f}s")
        return rosters, draft_log


def save_results(draft_log, filename):
    if not draft_log:
        return
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=draft_log[0].keys())
        writer.writeheader()
        writer.writerows(draft_log)


def run_lookahead(
    csv_path, n_teams=NUM_TEAMS, verbose=True, report=True
):
    players = [
        {
            "name": player["name"],
            "position": player["position"],
            "expected_points": player["points"],
        }
        for player in load_players(csv_path)
    ]
    draft = StrategicDraft(
        players=players,
        n_teams=n_teams,
        lookahead_picks=6,
        top_k=1,
    )
    rosters, draft_log = draft.run(verbose=verbose)
    save_results(draft_log, "draft_results_limited_lookahead.csv")

    if verbose:
        print("\nFINAL ROSTERS")
        for team_idx, roster in enumerate(rosters):
            total_points = sum(player["expected_points"] for player in roster)
            print(f"\nTeam {team_idx + 1}: {total_points:.2f} points")
            for player in roster:
                print(
                    f"  {player['position']:3s} "
                    f"{player['name']:25s} "
                    f"{player['expected_points']:7.2f}"
                )
    return analyze_results(rosters, "Limited lookahead", report=report)


def solve_exact_dp(players, n_teams=NUM_TEAMS, verbose=True):
    position_pools = {
        position: sorted(
            [
                player for player in players
                if player["position"] == position
            ],
            key=lambda player: player["points"],
            reverse=True,
        )
        for position in POSITIONS
    }
    pool = {
        position_index: [
            player["points"]
            for player in position_pools[position]
        ]
        for position_index, position in enumerate(POSITIONS)
    }
    quota = tuple(QUOTAS[position] for position in POSITIONS)
    draft = ExactSnakeDraft(pool, quota, n_teams)
    picks = draft.simulate()
    rosters = [[] for _ in range(n_teams)]

    if verbose:
        print("EXACT DP DRAFT RESULTS")
        print("=" * 70)
    for overall_pick, (team, position_index, points, stack_index) in enumerate(
        picks, start=1
    ):
        position = POSITIONS[position_index]
        player = position_pools[position][stack_index]
        rosters[team].append({
            "name": player["name"],
            "position": position,
            "points": points,
        })
        if verbose:
            print(
                f"Pick {overall_pick:3d} | "
                f"Team {team + 1:2d} | "
                f"{position:3s} | "
                f"{player['name']:30s} | "
                f"{points:8.2f}"
            )
    return rosters


def run_exact_dp(
    csv_path, n_teams=NUM_TEAMS, verbose=True, report=True
):
    rosters = solve_exact_dp(
        load_players(csv_path),
        n_teams=n_teams,
        verbose=verbose,
    )
    return analyze_results(rosters, "Exact DP", report=report)


# ============================================================
# SUPPLY-DEMAND SOLVER (revised)
# ============================================================

def supply_team_at_pick(pick_number, n_teams=NUM_TEAMS):
    round_number = (pick_number - 1) // n_teams
    position_in_round = (pick_number - 1) % n_teams
    if round_number % 2 == 0:
        return position_in_round
    return n_teams - 1 - position_in_round


def supply_next_pick_for_team(current_pick, team_id, n_teams=NUM_TEAMS):
    total_picks = n_teams * ROUNDS
    for pick in range(current_pick + 1, total_picks + 1):
        if supply_team_at_pick(pick, n_teams) == team_id:
            return pick
    return None


def empty_rosters(n_teams=NUM_TEAMS):
    return [
        {"players": [], "counts": {pos: 0 for pos in POSITIONS}}
        for _ in range(n_teams)
    ]


def remaining_slots(roster):
    return {
        pos: QUOTAS[pos] - roster["counts"][pos]
        for pos in POSITIONS
    }


def roster_complete(roster):
    return all(roster["counts"][pos] >= QUOTAS[pos] for pos in POSITIONS)


def can_draft(roster, player):
    return roster["counts"][player["position"]] < QUOTAS[player["position"]]


def add_player(roster, player):
    roster["players"].append(player)
    roster["counts"][player["position"]] += 1


def clone_rosters(rosters):
    return [
        {"players": roster["players"].copy(), "counts": roster["counts"].copy()}
        for roster in rosters
    ]


def calculate_positional_scarcity(rosters, available_players):
    """scarcity(pos) = remaining demand / remaining supply, normalized
    so the most scarce position is 1.0."""
    demand = {pos: 0 for pos in POSITIONS}
    supply = {pos: 0 for pos in POSITIONS}
    for roster in rosters:
        for pos in POSITIONS:
            demand[pos] += max(0, QUOTAS[pos] - roster["counts"][pos])
    for player in available_players:
        supply[player["position"]] += 1
    raw_scarcity = {
        pos: demand[pos] / supply[pos] if supply[pos] else 0.0
        for pos in POSITIONS
    }
    max_scarcity = max(raw_scarcity.values(), default=0.0)
    if max_scarcity <= 0:
        return {pos: 0.0 for pos in POSITIONS}
    return {
        pos: raw_scarcity[pos] / max_scarcity
        for pos in POSITIONS
    }


def calculate_replacement_levels(rosters, available_players):
    """Replacement level per position: points of the (D_k + 1)-th best
    available player, D_k = total remaining demand at k. 0.0 if the pool
    runs out before that rank."""
    demand = {pos: 0 for pos in POSITIONS}
    for roster in rosters:
        for pos in POSITIONS:
            demand[pos] += max(0, QUOTAS[pos] - roster["counts"][pos])

    pools = {pos: [] for pos in POSITIONS}
    for player in available_players:
        pools[player["position"]].append(player["points"])

    replacement = {}
    for pos in POSITIONS:
        pts = sorted(pools[pos], reverse=True)
        replacement[pos] = pts[demand[pos]] if demand[pos] < len(pts) else 0.0
    return replacement


def supply_demand_score(
    player, rosters, available_players, scarcity=None, replacement=None,
):
    """Value-based opponent score. scarcity / replacement may be passed in
    precomputed so they are not recomputed for every player."""
    if scarcity is None:
        scarcity = calculate_positional_scarcity(rosters, available_players)
    if replacement is None:
        replacement = calculate_replacement_levels(rosters, available_players)

    pos = player["position"]
    above_replacement = max(0.0, player["points"] - replacement[pos])
    return player["points"] + SCARCITY_WEIGHT * scarcity[pos] * above_replacement


def opponent_pick(roster, rosters, available_players):
    """Opponent's next pick; scarcity and replacement computed once."""
    scarcity = calculate_positional_scarcity(rosters, available_players)
    replacement = calculate_replacement_levels(rosters, available_players)

    best_player = None
    best_score = -math.inf
    for player in available_players:
        if not can_draft(roster, player):
            continue
        score = supply_demand_score(
            player, rosters, available_players,
            scarcity=scarcity, replacement=replacement,
        )
        if score > best_score:
            best_score = score
            best_player = player
    return best_player


def greedy_pick(roster, available_players):
    """Baseline: best legal player by raw points. Assumes
    available_players is sorted by points descending."""
    for player in available_players:
        if can_draft(roster, player):
            return player
    return None


def forecast_until_next_turn(
    current_pick, our_team, candidate, available_players, rosters,
    n_teams=NUM_TEAMS,
):
    forecast_pool = available_players.copy()
    forecast_rosters = clone_rosters(rosters)
    forecast_pool.remove(candidate)
    add_player(forecast_rosters[our_team], candidate)
    next_our_pick = supply_next_pick_for_team(
        current_pick, our_team, n_teams
    )
    if next_our_pick is None:
        return forecast_pool, forecast_rosters

    for future_pick in range(current_pick + 1, next_our_pick):
        team_id = supply_team_at_pick(future_pick, n_teams)
        if team_id == our_team:
            continue
        roster = forecast_rosters[team_id]
        if roster_complete(roster):
            continue
        player = opponent_pick(roster, forecast_rosters, forecast_pool)
        if player is None:
            continue
        forecast_pool.remove(player)
        add_player(roster, player)
    return forecast_pool, forecast_rosters


def completion_dp(roster, available_players, rosters=None, our_team=None):
    """Projected points from completing the remaining roster.

    With independent positional quotas and no flex slots, the optimum for a
    frozen pool is the top-`need` players per position, so no DP table is
    needed.

    Drain adjustment: opponents keep drafting after our next turn. Our j-th
    remaining pick at a position comes roughly j/need of the way through the
    rest of the draft, by which time opponents have taken about
    (j/need) * opp_demand of the top players there, so we take index
    j + round(j/need * opp_demand). Without `rosters` and `our_team` this
    falls back to the frozen pool (no drain).
    """
    need = remaining_slots(roster)

    pools = {pos: [] for pos in POSITIONS}
    for player in available_players:
        pools[player["position"]].append(player["points"])

    for pos in POSITIONS:
        pools[pos].sort(reverse=True)
        if len(pools[pos]) < need[pos]:
            return -math.inf

    total = 0.0
    for pos in POSITIONS:
        n = need[pos]
        if n <= 0:
            continue

        opp_demand = 0
        if rosters is not None and our_team is not None:
            for team, other in enumerate(rosters):
                if team != our_team:
                    opp_demand += max(0, QUOTAS[pos] - other["counts"][pos])

        pool = pools[pos]
        for j in range(n):
            drained = int(round((j / n) * opp_demand))
            idx = min(j + drained, len(pool) - (n - j))
            total += pool[idx]

    return total


def evaluate_candidate(
    current_pick, our_team, candidate, available_players, rosters,
    n_teams=NUM_TEAMS,
):
    forecast_pool, forecast_rosters = forecast_until_next_turn(
        current_pick=current_pick,
        our_team=our_team,
        candidate=candidate,
        available_players=available_players,
        rosters=rosters,
        n_teams=n_teams,
    )
    completion_value = completion_dp(
        forecast_rosters[our_team],
        forecast_pool,
        rosters=forecast_rosters,
        our_team=our_team,
    )
    if completion_value == -math.inf:
        return -math.inf
    return candidate["points"] + completion_value


def run_supply_demand(
    players, verbose=True, n_teams=NUM_TEAMS, smart_teams=None,
):
    """smart_teams: set of 0-indexed teams using the supply-demand policy;
    all other teams draft greedily. Default (None) = every team is smart."""
    if smart_teams is None:
        smart_teams = set(range(n_teams))

    available_players = sorted(
        players, key=lambda player: player["points"], reverse=True
    )
    rosters = empty_rosters(n_teams)
    total_picks = n_teams * ROUNDS
    draft_log = []

    for pick_number in range(1, total_picks + 1):
        team_id = supply_team_at_pick(pick_number, n_teams)
        roster = rosters[team_id]
        if roster_complete(roster):
            continue

        best_player = None
        best_value = float("nan")

        if team_id in smart_teams:
            best_value = -math.inf
            # Only the best available player at each legal position.
            candidates = {}
            for player in available_players:
                if can_draft(roster, player) and player["position"] not in candidates:
                    candidates[player["position"]] = player

            for candidate in candidates.values():
                value = evaluate_candidate(
                    current_pick=pick_number,
                    our_team=team_id,
                    candidate=candidate,
                    available_players=available_players,
                    rosters=rosters,
                    n_teams=n_teams,
                )
                if value > best_value:
                    best_value = value
                    best_player = candidate
        else:
            best_player = greedy_pick(roster, available_players)

        if best_player is None:
            raise RuntimeError(f"No valid player found for Team {team_id + 1}")
        available_players.remove(best_player)
        add_player(roster, best_player)
        draft_log.append({
            "pick": pick_number,
            "team": team_id + 1,
            "player": best_player,
            "value": best_value,
        })
        if verbose:
            print(
                f"Pick {pick_number:3d} | "
                f"Team {team_id + 1:2d} | "
                f"{best_player['position']:3s} | "
                f"{best_player['name']:25s} | "
                f"{best_player['points']:7.2f} | "
                f"{'smart' if team_id in smart_teams else 'greedy'}"
            )
    return draft_log, rosters


def print_supply_results(rosters):
    print("\n" + "=" * 65)
    print("FINAL ROSTERS")
    print("=" * 65)
    totals = []
    for team_id, roster in enumerate(rosters):
        total = sum(player["points"] for player in roster["players"])
        totals.append(total)
        print(f"\nTeam {team_id + 1:2d}: {total:.2f} points")
        for pos in POSITIONS:
            positional_players = [
                player for player in roster["players"]
                if player["position"] == pos
            ]
            for player in sorted(
                positional_players,
                key=lambda item: item["points"],
                reverse=True,
            ):
                print(
                    f"  {pos:3s} "
                    f"{player['name']:25s} "
                    f"{player['points']:8.2f}"
                )
    print("\n" + "=" * 65)
    print("SUMMARY")
    print("=" * 65)
    print(f"Mean team score: {sum(totals) / len(totals):.2f}")
    print(f"Highest team:    {max(totals):.2f}")
    print(f"Lowest team:     {min(totals):.2f}")
    print(f"Range:           {max(totals) - min(totals):.2f}")


def _extract_roster_players(roster):
    if isinstance(roster, dict) and "players" in roster:
        entries = [(None, player) for player in roster["players"]]
    elif isinstance(roster, dict):
        entries = [
            (position, player)
            for position, players in roster.items()
            for player in players
        ]
    else:
        entries = [(None, player) for player in roster]

    normalized = []
    for roster_position, player in entries:
        position = player.get("position", roster_position)
        if position is None:
            raise ValueError("A roster player is missing a position")
        position = position.upper()
        if position == "GK":
            position = "GKP"
        if position not in QUOTAS:
            raise ValueError(f"Unknown roster position: {position}")

        if "expected_points" in player:
            points = float(player["expected_points"])
        elif "points" in player:
            points = float(player["points"])
        else:
            raise ValueError("A roster player is missing its points value")

        normalized.append((position, points))
    return normalized


def _rank_teams(team_values):
    return {
        team: 1 + sum(value > team_values[team] for value in team_values.values())
        for team in team_values
    }


def analyze_results(rosters, mode_name="Draft", report=True):
    """Report team metrics using population SD and CV = SD / abs(mean)."""
    if not rosters:
        raise ValueError("Cannot analyze an empty set of rosters")

    roster_list = (
        [rosters[team] for team in sorted(rosters)]
        if isinstance(rosters, dict)
        else rosters
    )
    team_position_points = {}
    roster_deficits = {}
    team_scores = {}

    for index, roster in enumerate(roster_list):
        team = index + 1
        position_points = {position: 0.0 for position in POSITIONS}
        position_counts = {position: 0 for position in POSITIONS}
        for position, points in _extract_roster_players(roster):
            position_points[position] += points
            position_counts[position] += 1

        team_position_points[team] = position_points
        team_scores[team] = sum(position_points.values())
        missing_by_position = {
            position: max(0, QUOTAS[position] - position_counts[position])
            for position in POSITIONS
        }
        total_missing = sum(missing_by_position.values())
        roster_deficits[team] = {
            "by_position": missing_by_position,
            "total": total_missing,
            "complete": total_missing == 0,
        }

    scores = list(team_scores.values())
    mean_score = sum(scores) / len(scores)
    standard_deviation = pstdev(scores)
    coefficient_of_variation = (
        standard_deviation / abs(mean_score) if mean_score != 0 else None
    )
    positional_standard_deviation = {
        position: pstdev(
            team_position_points[team][position] for team in team_scores
        )
        for position in POSITIONS
    }
    positional_ranks = {
        position: _rank_teams({
            team: team_position_points[team][position]
            for team in team_scores
        })
        for position in POSITIONS
    }
    overall_ranks = _rank_teams(team_scores)
    total_deficit = sum(item["total"] for item in roster_deficits.values())

    metrics = {
        "mean": mean_score,
        "median": median(scores),
        "standard_deviation": standard_deviation,
        "coefficient_of_variation": coefficient_of_variation,
        "minimum": min(scores),
        "maximum": max(scores),
        "range": max(scores) - min(scores),
        "positional_standard_deviation": positional_standard_deviation,
        "roster_deficits": roster_deficits,
        "total_roster_deficit": total_deficit,
        "team_scores": team_scores,
        "team_position_points": team_position_points,
        "overall_ranks": overall_ranks,
        "positional_ranks": positional_ranks,
    }

    if report:
        print(f"\n{mode_name} DRAFT ANALYSIS")
        print("=" * 65)
        print(f"Mean team score:      {mean_score:.2f}")
        print(f"Median team score:    {metrics['median']:.2f}")
        print(f"Std. deviation:       {standard_deviation:.2f}")
        cv_text = (
            f"{coefficient_of_variation:.2%}"
            if coefficient_of_variation is not None
            else "n/a (mean is zero)"
        )
        print(f"Coefficient of var.: {cv_text}")
        print(f"Minimum team score:   {metrics['minimum']:.2f}")
        print(f"Score range:          {metrics['range']:.2f}")
        print("Positional std. deviation:")
        for position in POSITIONS:
            print(
                f"  {position}: "
                f"{positional_standard_deviation[position]:.2f}"
            )
        print(f"Roster deficit:       {total_deficit} missing slots")
        print("\nTeam ranks and positional breakdown:")
        for team in sorted(team_scores):
            ranks = ", ".join(
                f"{position} #{positional_ranks[position][team]}"
                for position in POSITIONS
            )
            deficit = roster_deficits[team]
            if deficit["total"]:
                missing = ", ".join(
                    f"{position} {count}"
                    for position, count in deficit["by_position"].items()
                    if count
                )
                roster_status = f"missing {missing}"
            else:
                roster_status = "complete"
            print(
                f"  Team {team:2d}: overall #{overall_ranks[team]}, "
                f"{team_scores[team]:.2f} points | {ranks} | {roster_status}"
            )

    return metrics


def run_greedy(
    csv_path=DEFAULT_GREEDY_CSV,
    n_teams=NUM_TEAMS,
    verbose=True,
    report=True,
):
    draft = GreedyDraft(load_players(csv_path), n_teams=n_teams)
    if verbose:
        rosters = draft.print_results()
    else:
        _, rosters = draft.simulate()
    return analyze_results(rosters, "Greedy", report=report)


def run_supply_mode(
    csv_path, n_teams=NUM_TEAMS, verbose=True, report=True
):
    players = load_players(csv_path)
    expected_players = n_teams * ROUNDS
    if len(players) < expected_players:
        print(
            f"Warning: CSV has {len(players)} players, "
            f"but draft requires {expected_players}."
        )
    if verbose:
        print(f"Loaded {len(players)} players.")
        print("Running Supply-Demand draft (all teams smart)...\n")
    _, rosters = run_supply_demand(
        players,
        verbose=verbose,
        n_teams=n_teams,
    )
    if verbose:
        print_supply_results(rosters)
    return analyze_results(rosters, "Supply-demand", report=report)


def run_supply_compare(csv_path, n_teams=NUM_TEAMS, verbose=True, report=True):
    """Baseline test: for each draft slot, one smart team vs. the rest
    greedy, compared with that slot's result in the all-greedy draft."""
    players = load_players(csv_path)

    _, greedy_rosters = run_supply_demand(
        players, verbose=False, n_teams=n_teams, smart_teams=set()
    )
    greedy_totals = [
        sum(p["points"] for p in r["players"]) for r in greedy_rosters
    ]

    rows = []
    gains = []
    for slot in range(n_teams):
        _, rosters = run_supply_demand(
            players, verbose=False, n_teams=n_teams, smart_teams={slot}
        )
        smart_total = sum(p["points"] for p in rosters[slot]["players"])
        gain = smart_total - greedy_totals[slot]
        gains.append(gain)
        rows.append([
            slot + 1,
            f"{greedy_totals[slot]:.2f}",
            f"{smart_total:.2f}",
            f"{gain:+.2f}",
        ])

    mean_gain = sum(gains) / len(gains)
    if report:
        _print_table(
            "SUPPLY-DEMAND VS GREEDY (one smart team, rest greedy)",
            ["Slot", "All-greedy", "One-smart", "Gain"],
            rows,
        )
        print(f"\nMean gain over greedy: {mean_gain:+.2f}")
    return {"gains": gains, "mean_gain": mean_gain}


def _print_table(title, headers, rows):
    text_rows = [[str(value) for value in row] for row in rows]
    widths = [
        max(len(str(headers[index])), *(len(row[index]) for row in text_rows))
        for index in range(len(headers))
    ]
    border = "+-" + "-+-".join("-" * width for width in widths) + "-+"

    print(f"\n{title}")
    print(border)
    print(
        "| "
        + " | ".join(
            str(header).ljust(widths[index])
            for index, header in enumerate(headers)
        )
        + " |"
    )
    print(border)
    for row in text_rows:
        print(
            "| "
            + " | ".join(
                row[index].ljust(widths[index])
                for index in range(len(headers))
            )
            + " |"
        )
    print(border)


def print_full_tables(results):
    summary_headers = [
        "Algorithm", "Mean", "Median", "Std Dev", "CV", "Minimum", "Range",
        "GKP SD", "DEF SD", "MID SD", "FWD SD", "Roster deficit",
    ]
    summary_rows = []
    team_rows = []

    for algorithm, metrics in results.items():
        cv = metrics["coefficient_of_variation"]
        summary_rows.append([
            algorithm,
            f"{metrics['mean']:.2f}",
            f"{metrics['median']:.2f}",
            f"{metrics['standard_deviation']:.2f}",
            f"{cv:.2%}" if cv is not None else "n/a",
            f"{metrics['minimum']:.2f}",
            f"{metrics['range']:.2f}",
            *(
                f"{metrics['positional_standard_deviation'][position]:.2f}"
                for position in POSITIONS
            ),
            metrics["total_roster_deficit"],
        ])

        for team in sorted(metrics["team_scores"]):
            deficit = metrics["roster_deficits"][team]
            missing = ", ".join(
                f"{position}:{count}"
                for position, count in deficit["by_position"].items()
                if count
            ) or "complete"
            team_rows.append([
                algorithm,
                team,
                f"{metrics['team_scores'][team]:.2f}",
                metrics["overall_ranks"][team],
                *(
                    metrics["positional_ranks"][position][team]
                    for position in POSITIONS
                ),
                missing,
            ])

    _print_table("FULL MODE - ALGORITHM SUMMARY", summary_headers, summary_rows)
    _print_table(
        "FULL MODE - TEAM AND POSITION RANKS",
        ["Algorithm", "Team", "Points", "Overall", "GKP", "DEF", "MID", "FWD", "Roster"],
        team_rows,
    )


def run_full_mode(
    csv_path=DEFAULT_CSV,
    n_teams=NUM_TEAMS,
    greedy_csv_path=DEFAULT_GREEDY_CSV,
):
    if n_teams < 1 or n_teams > 5:
        raise ValueError("Full mode requires between 1 and 5 teams")

    results = {}
    solvers = [
        ("Greedy", run_greedy, greedy_csv_path),
        ("Limited lookahead", run_lookahead, csv_path),
        ("Supply-demand", run_supply_mode, csv_path),
        ("Exact DP", run_exact_dp, csv_path),
    ]
    for index, (name, solver, solver_csv_path) in enumerate(solvers, start=1):
        print(f"Running {name} ({index}/4)...", flush=True)
        results[name] = solver(
            solver_csv_path,
            n_teams=n_teams,
            verbose=False,
            report=False,
        )

    print_full_tables(results)
    return results

def run_lookahead_compare(
    csv_path, n_teams=NUM_TEAMS, verbose=True, report=True, output_csv=None,
):
    """One limited-lookahead team vs. (n_teams - 1) greedy teams, rotated
    through every draft slot, compared with that slot in the all-greedy
    draft. All runs use the same player pool (csv_path)."""
    players = [
        {
            "name": p["name"],
            "position": p["position"],
            "expected_points": p["points"],
        }
        for p in load_players(csv_path)
    ]

    def play(lookahead_teams):
        draft = StrategicDraft(
            players=players, n_teams=n_teams, lookahead_picks=6, top_k=1,
        )
        rosters, _ = draft.run(verbose=False, lookahead_teams=lookahead_teams)
        return [sum(p["expected_points"] for p in r) for r in rosters]

    def rank_of(totals, team):
        return 1 + sum(t > totals[team] for t in totals)

    if verbose:
        print("Running all-greedy baseline...", flush=True)
    baseline = play(set())

    rows, records, gains = [], [], []
    for slot in range(n_teams):
        if verbose:
            print(f"Running slot {slot + 1}/{n_teams}...", flush=True)
        totals = play({slot})
        gain = totals[slot] - baseline[slot]
        gains.append(gain)
        base_rank = rank_of(baseline, slot)
        new_rank = rank_of(totals, slot)
        field = [t for i, t in enumerate(totals) if i != slot]
        field_mean = sum(field) / len(field) if field else 0.0
        rows.append([
            slot + 1,
            f"{baseline[slot]:.2f}",
            f"{totals[slot]:.2f}",
            f"{gain:+.2f}",
            base_rank,
            new_rank,
            f"{field_mean:.2f}",
        ])
        records.append({
            "slot": slot + 1,
            "all_greedy_points": round(baseline[slot], 2),
            "lookahead_points": round(totals[slot], 2),
            "gain": round(gain, 2),
            "all_greedy_rank": base_rank,
            "lookahead_rank": new_rank,
            "greedy_field_mean": round(field_mean, 2),
        })

    mean_gain = sum(gains) / len(gains)
    improved = sum(g > 0 for g in gains)
    firsts = sum(r["lookahead_rank"] == 1 for r in records)
    if report:
        _print_table(
            "LIMITED LOOKAHEAD VS GREEDY (one lookahead team, rest greedy)",
            ["Slot", "All-greedy", "One-lookahead", "Gain",
             "Rank (greedy)", "Rank (deviating)", "Greedy field mean"],
            rows,
        )
        print(f"\nMean gain over greedy:   {mean_gain:+.2f}")
        print(f"Slots improved:          {improved}/{n_teams}")
        print(f"Slots finishing 1st:     {firsts}/{n_teams}")
        print(f"Best / worst gain:       {max(gains):+.2f} / {min(gains):+.2f}")
    if output_csv:
        save_results(records, output_csv)
    return {"gains": gains, "mean_gain": mean_gain, "records": records}


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Fantasy draft solver: greedy, lookahead, supply-demand, "
            "supply-compare, exact DP, or full"
        ),
        epilog=(
            "full runs all four solvers and is limited to 5 teams. "
            "The exact_dp state space grows rapidly with --num_teams. "
            "supply-compare pits one supply-demand team against greedy teams "
            "for every draft slot."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=(
            "greedy", "lookahead", "supply-demand", "supply-compare",
            "exact_dp", "full", "lookahead-compare",
        ),
        required=True,
        help="Solver mode to run",
    )
    parser.add_argument(
        "--csv_path",
        "--csv-path",
        dest="csv_path",
        default=None,
        help=(
            "Override the CSV for all modes; defaults are "
            f"{DEFAULT_CSV} (greedy: {DEFAULT_GREEDY_CSV})"
        ),
    )
    parser.add_argument(
        "--num_teams",
        "--num-teams",
        type=int,
        default=NUM_TEAMS,
        help=f"Number of drafting teams (default: {NUM_TEAMS})",
    )
    parser.add_argument(
            "--output_csv",
            default=None,
            help="Save per-slot results (lookahead-compare only)",
        )
    args = parser.parse_args()
    if args.num_teams < 1:
        parser.error("--num_teams must be a positive integer")
    if args.mode == "full" and args.num_teams > 5:
        parser.error("full mode supports at most 5 teams")

    csv_path = args.csv_path or DEFAULT_CSV
    greedy_csv_path = args.csv_path or DEFAULT_GREEDY_CSV

    if args.mode == "greedy":
        run_greedy(greedy_csv_path, args.num_teams)
    elif args.mode == "lookahead":
        run_lookahead(csv_path, args.num_teams)
    elif args.mode == "supply-demand":
        run_supply_mode(csv_path, args.num_teams)
    elif args.mode == "supply-compare":
        run_supply_compare(csv_path, args.num_teams)
    elif args.mode == "exact_dp":
        run_exact_dp(csv_path, args.num_teams)
    # in the dispatch chain:
    elif args.mode == "lookahead-compare":
        run_lookahead_compare(csv_path, args.num_teams, output_csv=args.output_csv)
    else:
        run_full_mode(csv_path, args.num_teams, greedy_csv_path)


if __name__ == "__main__":
    main()
