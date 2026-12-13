#include "draft_solver.hpp"

#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <sstream>

namespace {

using draft_solver::ExactSnakeDraft;
using draft_solver::Player;
using draft_solver::Roster;
using draft_solver::StrategicDraft;
using draft_solver::NEG_INF;
using draft_solver::NPOS;
using draft_solver::POSITIONS;
using draft_solver::QUOTAS;
using draft_solver::ROSTER_SIZE;

const std::array<std::string, 4> STRATEGIES = {
    "Greedy", "Lookahead", "Supply-demand", "Exact DP"
};
constexpr int NTEAMS = 4;

struct TeamResult {
    int team{};
    std::string strategy;
    int draft_position{};
    double points{};
    int rank{};
    double win_credit{};
    int matchup{};
};

struct DraftLog {
    int pick{};
    int round{};
    int team{};
    std::string strategy;
    std::string player;
    std::string position;
    double points{};
    int matchup{};
};

struct MatchupResult {
    int matchup{};
    std::array<std::string, NTEAMS> strategies;
    std::array<double, NTEAMS> points{};
    std::string winner;
};

struct Summary {
    std::string strategy;
    std::string draft_position;
    int games{};
    double win_rate{};
    double average_rank{};
    double average_points{};
};

std::string csv_escape(const std::string& value) {
    if (value.find_first_of(",\"\r\n") == std::string::npos) return value;
    std::string escaped = "\"";
    for (char ch : value) {
        if (ch == '"') escaped += "\"\"";
        else escaped += ch;
    }
    escaped += '"';
    return escaped;
}

template <typename T>
std::string number(T value) {
    std::ostringstream out;
    out << std::setprecision(15) << value;
    return out.str();
}

void write_csv(const std::string& path,
               const std::vector<std::vector<std::string>>& rows) {
    std::ofstream output(path, std::ios::binary);
    if (!output) throw std::runtime_error("Cannot write CSV: " + path);
    for (const auto& row : rows) {
        for (std::size_t i = 0; i < row.size(); ++i) {
            if (i) output << ',';
            output << csv_escape(row[i]);
        }
        output << '\n';
    }
    if (!output) throw std::runtime_error("Failed writing CSV: " + path);
}

class MixedStrategyExperiment {
public:
    explicit MixedStrategyExperiment(std::vector<Player> players)
        : players_(std::move(players)),
          order_(draft_solver::snake_order(NTEAMS, ROSTER_SIZE)),
          lookahead_(players_, NTEAMS, 6, 1),
          exact_(make_exact_pool(), NTEAMS) {
        for (int pos = 0; pos < NPOS; ++pos) {
            for (const auto& player : players_) {
                if (player.position == pos) position_pools_[pos].push_back(player.id);
            }
            std::stable_sort(position_pools_[pos].begin(), position_pools_[pos].end(),
                [&](int a, int b) { return players_[a].points > players_[b].points; });
            const int required = NTEAMS * QUOTAS[pos];
            if (static_cast<int>(position_pools_[pos].size()) < required) {
                throw std::invalid_argument(
                    std::string("Need ") + std::to_string(required) +
                    " players at " + POSITIONS[pos] + ", found " +
                    std::to_string(position_pools_[pos].size())
                );
            }
        }
    }

    std::pair<std::vector<TeamResult>, std::vector<DraftLog>>
    run_matchup(const std::array<std::string, NTEAMS>& assignment, int matchup) {
        std::vector<bool> available(players_.size(), true);
        std::vector<Roster> rosters = draft_solver::empty_rosters(NTEAMS);
        std::vector<DraftLog> log;
        log.reserve(order_.size());

        for (std::size_t pick_idx = 0; pick_idx < order_.size(); ++pick_idx) {
            const int team = order_[pick_idx];
            const auto candidates = top_available_by_position(available);
            const int player_id = choose_player(
                assignment[team], static_cast<int>(pick_idx), team,
                rosters, candidates, available
            );
            if (player_id < 0) {
                throw std::runtime_error(
                    assignment[team] + " failed to choose a player at pick " +
                    std::to_string(pick_idx + 1)
                );
            }
            if (!available[player_id]) {
                throw std::runtime_error(assignment[team] +
                                         " selected an unavailable player");
            }

            available[player_id] = false;
            draft_solver::add_player(rosters[team], players_[player_id]);
            log.push_back({
                static_cast<int>(pick_idx + 1),
                static_cast<int>(pick_idx / NTEAMS + 1),
                team + 1,
                assignment[team],
                players_[player_id].name,
                POSITIONS[players_[player_id].position],
                players_[player_id].points,
                matchup
            });
        }

        std::array<double, NTEAMS> scores{};
        for (int team = 0; team < NTEAMS; ++team) {
            for (int id : rosters[team].players) scores[team] += players_[id].points;
        }

        std::array<int, NTEAMS> ranks{};
        for (int team = 0; team < NTEAMS; ++team) {
            ranks[team] = 1;
            for (int other = 0; other < NTEAMS; ++other) {
                if (scores[other] > scores[team]) ++ranks[team];
            }
        }
        const double highest = *std::max_element(scores.begin(), scores.end());
        int winner_count = 0;
        for (double score : scores) if (score == highest) ++winner_count;

        std::vector<TeamResult> results;
        results.reserve(NTEAMS);
        for (int team = 0; team < NTEAMS; ++team) {
            results.push_back({
                team + 1, assignment[team], team + 1, scores[team],
                ranks[team], scores[team] == highest ? 1.0 / winner_count : 0.0,
                matchup
            });
        }
        return {std::move(results), std::move(log)};
    }

private:
    std::array<std::vector<double>, NPOS> make_exact_pool() const {
        std::array<std::vector<double>, NPOS> pool;
        for (int pos = 0; pos < NPOS; ++pos) {
            for (const auto& player : players_) {
                if (player.position == pos) pool[pos].push_back(player.points);
            }
        }
        return pool;
    }

    std::array<int, NPOS> top_available_by_position(
        const std::vector<bool>& available) const {
        std::array<int, NPOS> candidates;
        candidates.fill(-1);
        for (int pos = 0; pos < NPOS; ++pos) {
            for (int id : position_pools_[pos]) {
                if (available[id]) {
                    candidates[pos] = id;
                    break;
                }
            }
        }
        return candidates;
    }

    std::vector<int> available_ids(const std::vector<bool>& available) const {
        std::vector<int> ids;
        for (std::size_t i = 0; i < available.size(); ++i) {
            if (available[i]) ids.push_back(static_cast<int>(i));
        }
        return ids;
    }

    int choose_player(const std::string& strategy, int pick_idx, int team,
                      const std::vector<Roster>& rosters,
                      const std::array<int, NPOS>& candidates,
                      const std::vector<bool>& available) {
        if (strategy == "Greedy") {
            int best_id = -1;
            double best_points = NEG_INF;
            for (int pos = 0; pos < NPOS; ++pos) {
                const int id = candidates[pos];
                if (id < 0 || rosters[team].counts[pos] >= QUOTAS[pos]) continue;
                if (players_[id].points > best_points) {
                    best_points = players_[id].points;
                    best_id = id;
                }
            }
            return best_id;
        }

        std::vector<int> state(NTEAMS * NPOS);
        for (int t = 0; t < NTEAMS; ++t) {
            for (int pos = 0; pos < NPOS; ++pos) {
                state[t * NPOS + pos] = rosters[t].counts[pos];
            }
        }

        if (strategy == "Lookahead") {
            const int id = lookahead_.choose_player(pick_idx, state);
            if (id < 0 || !available[id]) {
                throw std::runtime_error("Lookahead selected an unavailable player");
            }
            return id;
        }

        if (strategy == "Supply-demand") {
            const auto ids = available_ids(available);
            int best_id = -1;
            double best_value = NEG_INF;
            for (int pos = 0; pos < NPOS; ++pos) {
                const int id = candidates[pos];
                if (id < 0 || rosters[team].counts[pos] >= QUOTAS[pos]) continue;
                const double value = draft_solver::evaluate_candidate(
                    pick_idx + 1, team, id, players_, ids, rosters, NTEAMS
                );
                if (value > best_value) {
                    best_value = value;
                    best_id = id;
                }
            }
            return best_id;
        }

        if (strategy == "Exact DP") {
            const int id = exact_.choose_player(
                team, state, position_pools_, available
            );
            return id;
        }
        throw std::invalid_argument("Unknown strategy: " + strategy);
    }

    std::vector<Player> players_;
    std::vector<int> order_;
    std::array<std::vector<int>, NPOS> position_pools_;
    StrategicDraft lookahead_;
    ExactSnakeDraft exact_;
};

std::vector<Summary> build_summary(const std::vector<TeamResult>& results) {
    std::vector<Summary> summary;
    for (const auto& strategy : STRATEGIES) {
        std::vector<const TeamResult*> selected;
        for (const auto& result : results) {
            if (result.strategy == strategy) selected.push_back(&result);
        }
        if (!selected.empty()) {
            Summary row{strategy, "All", static_cast<int>(selected.size())};
            for (const auto* result : selected) {
                row.win_rate += result->win_credit;
                row.average_rank += result->rank;
                row.average_points += result->points;
            }
            row.win_rate /= row.games;
            row.average_rank /= row.games;
            row.average_points /= row.games;
            summary.push_back(row);
        }
    }
    for (const auto& strategy : STRATEGIES) {
        for (int position = 1; position <= NTEAMS; ++position) {
            std::vector<const TeamResult*> selected;
            for (const auto& result : results) {
                if (result.strategy == strategy &&
                    result.draft_position == position) {
                    selected.push_back(&result);
                }
            }
            if (selected.empty()) continue;
            Summary row{strategy, std::to_string(position),
                        static_cast<int>(selected.size())};
            for (const auto* result : selected) {
                row.win_rate += result->win_credit;
                row.average_rank += result->rank;
                row.average_points += result->points;
            }
            row.win_rate /= row.games;
            row.average_rank /= row.games;
            row.average_points /= row.games;
            summary.push_back(row);
        }
    }
    return summary;
}

std::string percentage(double value) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(2) << value * 100.0 << '%';
    return out.str();
}

void print_summary(const std::vector<Summary>& summary) {
    std::cout << "\nMIXED STRATEGY EXPERIMENT\n" << std::string(90, '=') << '\n';
    std::cout << std::left << std::setw(18) << "Strategy"
              << std::setw(10) << "Position" << std::right
              << std::setw(6) << "Games" << std::setw(11) << "Win rate"
              << std::setw(10) << "Avg rank" << std::setw(13) << "Avg points"
              << '\n' << std::string(90, '-') << '\n';
    for (const auto& row : summary) {
        std::cout << std::left << std::setw(18) << row.strategy
                  << std::setw(10) << row.draft_position << std::right
                  << std::setw(6) << row.games << std::setw(11)
                  << percentage(row.win_rate) << std::setw(10)
                  << std::fixed << std::setprecision(3) << row.average_rank
                  << std::setw(13) << std::setprecision(2)
                  << row.average_points << '\n';
    }
    std::cout << std::string(90, '-') << '\n';
}

std::string get_csv_path(int argc, char** argv) {
    std::string csv_path = "draft_data_filtered.csv";
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--csv" && i + 1 < argc) {
            csv_path = argv[++i];
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: draft_experiment_b [--csv PLAYER_CSV]\n";
            std::exit(0);
        } else {
            throw std::invalid_argument("Unknown or incomplete argument: " + arg);
        }
    }
    return csv_path;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const auto csv_path = get_csv_path(argc, argv);
        auto players = draft_solver::load_players(csv_path);
        MixedStrategyExperiment experiment(std::move(players));

        std::array<int, NTEAMS> permutation = {0, 1, 2, 3};
        std::vector<MatchupResult> matchups;
        std::vector<TeamResult> all_results;
        std::vector<DraftLog> all_logs;
        int matchup_number = 0;

        do {
            std::array<std::string, NTEAMS> assignment;
            for (int team = 0; team < NTEAMS; ++team) {
                assignment[team] = STRATEGIES[permutation[team]];
            }
            ++matchup_number;
            std::cout << "Matchup " << std::setw(2) << matchup_number << "/24: "
                      << "Team 1=" << std::left << std::setw(15) << assignment[0]
                      << " Team 2=" << std::setw(15) << assignment[1]
                      << " Team 3=" << std::setw(15) << assignment[2]
                      << " Team 4=" << assignment[3] << std::right << '\n';
            auto outcome = experiment.run_matchup(assignment, matchup_number);
            MatchupResult matchup;
            matchup.matchup = matchup_number;
            matchup.strategies = assignment;
            int distinct_scores = 0;
            std::set<double> unique_scores;
            for (int team = 0; team < NTEAMS; ++team) {
                matchup.points[team] = outcome.first[team].points;
                unique_scores.insert(matchup.points[team]);
            }
            distinct_scores = static_cast<int>(unique_scores.size());
            if (distinct_scores == 1) {
                matchup.winner = "Tie";
            } else {
                const auto winner = static_cast<int>(
                    std::max_element(matchup.points.begin(), matchup.points.end()) -
                    matchup.points.begin()
                );
                matchup.winner = assignment[winner];
            }
            matchups.push_back(matchup);
            all_results.insert(all_results.end(), outcome.first.begin(),
                               outcome.first.end());
            all_logs.insert(all_logs.end(), outcome.second.begin(),
                            outcome.second.end());
        } while (std::next_permutation(permutation.begin(), permutation.end()));

        const auto summary = build_summary(all_results);
        std::vector<std::vector<std::string>> matchup_rows = {{
            "matchup", "team_1_strategy", "team_2_strategy", "team_3_strategy",
            "team_4_strategy", "team_1_points", "team_2_points", "team_3_points",
            "team_4_points", "winner"
        }};
        for (const auto& row : matchups) {
            std::vector<std::string> csv_row = {number(row.matchup)};
            csv_row.insert(csv_row.end(), row.strategies.begin(), row.strategies.end());
            for (double points : row.points) csv_row.push_back(number(points));
            csv_row.push_back(row.winner);
            matchup_rows.push_back(std::move(csv_row));
        }
        write_csv("mixed_matchups.csv", matchup_rows);

        std::vector<std::vector<std::string>> result_rows = {{
            "team", "strategy", "draft_position", "points", "rank",
            "win_credit", "matchup"
        }};
        for (const auto& row : all_results) {
            result_rows.push_back({
                number(row.team), row.strategy, number(row.draft_position),
                number(row.points), number(row.rank), number(row.win_credit),
                number(row.matchup)
            });
        }
        write_csv("mixed_team_results.csv", result_rows);

        std::vector<std::vector<std::string>> summary_rows = {{
            "strategy", "draft_position", "games", "win_rate", "average_rank",
            "average_points"
        }};
        for (const auto& row : summary) {
            summary_rows.push_back({
                row.strategy, row.draft_position, number(row.games),
                number(row.win_rate), number(row.average_rank),
                number(row.average_points)
            });
        }
        write_csv("mixed_strategy_summary.csv", summary_rows);

        std::vector<std::vector<std::string>> log_rows = {{
            "pick", "round", "team", "strategy", "player", "position",
            "points", "matchup"
        }};
        for (const auto& row : all_logs) {
            log_rows.push_back({
                number(row.pick), number(row.round), number(row.team),
                row.strategy, row.player, row.position, number(row.points),
                number(row.matchup)
            });
        }
        write_csv("mixed_draft_logs.csv", log_rows);

        print_summary(summary);
        std::cout << "\nFiles created:\n"
                  << "  mixed_matchups.csv\n"
                  << "  mixed_team_results.csv\n"
                  << "  mixed_strategy_summary.csv\n"
                  << "  mixed_draft_logs.csv\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
