#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace draft_solver {

inline constexpr int NPOS = 4;
inline constexpr std::array<const char*, NPOS> POSITIONS = {
    "GKP", "DEF", "MID", "FWD"
};
inline constexpr std::array<int, NPOS> QUOTAS = {2, 5, 5, 3};
inline constexpr int ROSTER_SIZE = 15;
inline constexpr double NEG_INF = -std::numeric_limits<double>::infinity();

struct Player {
    int id{};
    std::string name;
    int position{};
    double points{};
};

struct Roster {
    std::vector<int> players;
    std::array<int, NPOS> counts{};
};

inline std::string trim(std::string value) {
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    const auto last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1);
}

inline std::vector<std::string> parse_csv_line(const std::string& line) {
    std::vector<std::string> fields;
    std::string field;
    bool quoted = false;
    for (std::size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (c == '"') {
            if (quoted && i + 1 < line.size() && line[i + 1] == '"') {
                field += '"';
                ++i;
            } else {
                quoted = !quoted;
            }
        } else if (c == ',' && !quoted) {
            fields.push_back(field);
            field.clear();
        } else {
            field += c;
        }
    }
    fields.push_back(field);
    if (quoted) throw std::runtime_error("Malformed CSV: unterminated quote");
    return fields;
}

inline int position_index(std::string position) {
    for (char& ch : position) {
        if (ch >= 'a' && ch <= 'z') ch = static_cast<char>(ch - 'a' + 'A');
    }
    if (position == "GK") position = "GKP";
    for (int i = 0; i < NPOS; ++i) {
        if (position == POSITIONS[i]) return i;
    }
    return -1;
}

inline std::vector<Player> load_players(const std::string& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot open player CSV: " + path);
    std::string line;
    if (!std::getline(input, line)) {
        throw std::runtime_error("CSV is empty: " + path);
    }
    auto headers = parse_csv_line(line);
    if (!headers.empty() && headers[0].size() >= 3 &&
        static_cast<unsigned char>(headers[0][0]) == 0xEF &&
        static_cast<unsigned char>(headers[0][1]) == 0xBB &&
        static_cast<unsigned char>(headers[0][2]) == 0xBF) {
        headers[0].erase(0, 3);
    }
    std::unordered_map<std::string, std::size_t> columns;
    for (std::size_t i = 0; i < headers.size(); ++i) {
        columns[trim(headers[i])] = i;
    }
    for (const std::string key : {"player", "position", "expected_points"}) {
        if (!columns.count(key)) {
            throw std::runtime_error("CSV missing required column: " + key);
        }
    }

    std::vector<Player> players;
    while (std::getline(input, line)) {
        if (trim(line).empty()) continue;
        const auto fields = parse_csv_line(line);
        const auto get = [&](const std::string& key) -> const std::string& {
            const auto index = columns.at(key);
            if (index >= fields.size()) {
                throw std::runtime_error("CSV row is missing column: " + key);
            }
            return fields[index];
        };
        Player player;
        player.id = static_cast<int>(players.size());
        player.name = trim(get("player"));
        player.position = position_index(trim(get("position")));
        if (player.position < 0) {
            throw std::runtime_error(
                "Invalid position '" + trim(get("position")) +
                "' for player " + player.name
            );
        }
        try {
            std::size_t parsed = 0;
            player.points = std::stod(trim(get("expected_points")), &parsed);
            if (parsed != trim(get("expected_points")).size()) {
                throw std::runtime_error("invalid numeric value");
            }
        } catch (const std::exception&) {
            throw std::runtime_error(
                "Invalid expected_points for player " + player.name
            );
        }
        players.push_back(std::move(player));
    }
    return players;
}

inline std::vector<int> snake_order(int n_teams, int rounds) {
    std::vector<int> order;
    order.reserve(static_cast<std::size_t>(n_teams * rounds));
    for (int round = 0; round < rounds; ++round) {
        if (round % 2 == 0) {
            for (int team = 0; team < n_teams; ++team) order.push_back(team);
        } else {
            for (int team = n_teams - 1; team >= 0; --team) order.push_back(team);
        }
    }
    return order;
}

inline std::array<int, NPOS> position_counts(const std::vector<int>& state,
                                             int n_teams) {
    std::array<int, NPOS> totals{};
    for (int team = 0; team < n_teams; ++team) {
        for (int pos = 0; pos < NPOS; ++pos) {
            totals[pos] += state[team * NPOS + pos];
        }
    }
    return totals;
}

inline std::uint64_t state_key(const std::vector<int>& state) {
    std::uint64_t key = 0;
    for (std::size_t i = 0; i < state.size(); ++i) {
        key |= static_cast<std::uint64_t>(state[i]) << (3 * i);
    }
    return key;
}

class ExactSnakeDraft {
public:
    ExactSnakeDraft(const std::array<std::vector<double>, NPOS>& pool,
                    int n_teams)
        : n_teams_(n_teams), order_(snake_order(n_teams, ROSTER_SIZE)),
          pools_(pool) {
        if (n_teams_ != 4) {
            throw std::invalid_argument("Exact mixed-draft policy expects 4 teams");
        }
        for (int pos = 0; pos < NPOS; ++pos) {
            std::stable_sort(pools_[pos].begin(), pools_[pos].end(),
                             std::greater<double>());
            const int needed = n_teams_ * QUOTAS[pos];
            if (static_cast<int>(pools_[pos].size()) < needed) {
                throw std::invalid_argument(
                    std::string("Need at least ") + std::to_string(needed) +
                    " players at " + POSITIONS[pos]
                );
            }
        }
    }

    int choose_player(int team, const std::vector<int>& state,
                      const std::array<std::vector<int>, NPOS>& player_pools,
                      const std::vector<bool>& available) {
        const auto totals = position_counts(state, n_teams_);
        const int offset = team * NPOS;
        int best_player = -1;
        double best_value = NEG_INF;
        for (int pos = 0; pos < NPOS; ++pos) {
            if (state[offset + pos] >= QUOTAS[pos]) continue;
            const int stack = totals[pos];
            if (stack >= static_cast<int>(player_pools[pos].size())) continue;
            const int player_id = player_pools[pos][stack];
            if (!available[player_id]) {
                throw std::runtime_error(
                    "Exact DP positional stack is inconsistent with available players"
                );
            }
            auto next = state;
            ++next[offset + pos];
            auto future = solve(next);
            const double value = future[team] +
                                 pools_[pos][static_cast<std::size_t>(stack)];
            if (value > best_value + 1e-12) {
                best_value = value;
                best_player = player_id;
            }
        }
        return best_player;
    }

private:
    using Outcome = std::array<double, 4>;

    Outcome solve(const std::vector<int>& state) {
        const std::uint64_t key = state_key(state);
        const auto cached = memo_.find(key);
        if (cached != memo_.end()) return cached->second;

        int turns_taken = 0;
        for (int count : state) turns_taken += count;
        if (turns_taken == static_cast<int>(order_.size())) return Outcome{};

        const int team = order_[turns_taken];
        const auto totals = position_counts(state, n_teams_);
        Outcome best{};
        bool have_best = false;
        double best_team_score = NEG_INF;
        for (int pos = 0; pos < NPOS; ++pos) {
            if (state[team * NPOS + pos] >= QUOTAS[pos]) continue;
            const int stack = totals[pos];
            if (stack >= static_cast<int>(pools_[pos].size())) continue;
            auto next = state;
            ++next[team * NPOS + pos];
            Outcome value = solve(next);
            value[team] += pools_[pos][static_cast<std::size_t>(stack)];
            if (!have_best || value[team] > best_team_score + 1e-12) {
                best = value;
                best_team_score = value[team];
                have_best = true;
            }
        }
        if (!have_best) throw std::runtime_error("Exact DP found no legal pick");
        memo_.emplace(key, best);
        return best;
    }

    int n_teams_;
    std::vector<int> order_;
    std::array<std::vector<double>, NPOS> pools_;
    std::unordered_map<std::uint64_t, Outcome> memo_;
};

class StrategicDraft {
public:
    StrategicDraft(const std::vector<Player>& players, int n_teams,
                   int lookahead_picks = 6, int top_k = 1)
        : players_(players), n_teams_(n_teams), depth_(lookahead_picks),
          order_(snake_order(n_teams, ROSTER_SIZE)) {
        if (top_k != 1) {
            throw std::invalid_argument("This experiment uses top_k = 1");
        }
        for (const auto& player : players_) {
            by_position_[player.position].push_back(player.id);
        }
        for (int pos = 0; pos < NPOS; ++pos) {
            std::stable_sort(by_position_[pos].begin(), by_position_[pos].end(),
                [&](int a, int b) { return players_[a].points > players_[b].points; });
            if (static_cast<int>(by_position_[pos].size()) <
                n_teams_ * QUOTAS[pos]) {
                throw std::invalid_argument(
                    std::string("Need at least ") +
                    std::to_string(n_teams_ * QUOTAS[pos]) + " " +
                    POSITIONS[pos] + " players"
                );
            }
        }
    }

    int choose_player(int pick_idx, const std::vector<int>& state) {
        lookahead_memo_.clear();
        const int team = order_[pick_idx];
        const auto candidates = get_candidates(state, team);
        int best_player = -1;
        double best_value = NEG_INF;
        const int depth = std::min(depth_,
                                   static_cast<int>(order_.size()) - pick_idx);
        for (int player_id : candidates) {
            auto next = state;
            ++next[team * NPOS + players_[player_id].position];
            const auto future = dp(pick_idx + 1, next, depth - 1);
            const double value = players_[player_id].points + future[team];
            if (value > best_value) {
                best_value = value;
                best_player = player_id;
            }
        }
        return best_player;
    }

private:
    using Outcome = std::array<double, 4>;

    std::vector<int> get_candidates(const std::vector<int>& state,
                                    int team) const {
        const auto totals = position_counts(state, n_teams_);
        std::vector<int> candidates;
        for (int pos = 0; pos < NPOS; ++pos) {
            if (state[team * NPOS + pos] >= QUOTAS[pos]) continue;
            const int stack = totals[pos];
            if (stack < static_cast<int>(by_position_[pos].size())) {
                candidates.push_back(by_position_[pos][stack]);
            }
        }
        return candidates;
    }

    Outcome greedy_completion(int idx, const std::vector<int>& state) const {
        auto counts = state;
        Outcome added{};
        for (int pick = idx; pick < static_cast<int>(order_.size()); ++pick) {
            const int team = order_[pick];
            const auto candidates = get_candidates(counts, team);
            if (candidates.empty()) {
                throw std::runtime_error("No legal candidates in lookahead completion");
            }
            int best = candidates.front();
            for (int id : candidates) {
                if (players_[id].points > players_[best].points) best = id;
            }
            ++counts[team * NPOS + players_[best].position];
            added[team] += players_[best].points;
        }
        return added;
    }

    Outcome dp(int idx, const std::vector<int>& state, int depth) {
        if (idx == static_cast<int>(order_.size())) return Outcome{};
        if (depth == 0) return greedy_completion(idx, state);

        std::string key;
        key.reserve(sizeof(std::uint64_t) + 2);
        key.push_back(static_cast<char>(idx));
        key.push_back(static_cast<char>(depth));
        const auto packed_state = state_key(state);
        key.append(reinterpret_cast<const char*>(&packed_state),
                    sizeof(packed_state));
        const auto cached = lookahead_memo_.find(key);
        if (cached != lookahead_memo_.end()) return cached->second;

        const int team = order_[idx];
        const auto candidates = get_candidates(state, team);
        if (candidates.empty()) {
            throw std::runtime_error("No legal candidates in lookahead search");
        }
        Outcome best{};
        bool have_best = false;
        double best_value = NEG_INF;
        for (int id : candidates) {
            auto next = state;
            ++next[team * NPOS + players_[id].position];
            Outcome outcome = dp(idx + 1, next, depth - 1);
            outcome[team] += players_[id].points;
            if (!have_best || outcome[team] > best_value) {
                best = outcome;
                best_value = outcome[team];
                have_best = true;
            }
        }
        lookahead_memo_.emplace(std::move(key), best);
        return best;
    }

    const std::vector<Player>& players_;
    int n_teams_;
    int depth_;
    std::vector<int> order_;
    std::array<std::vector<int>, NPOS> by_position_;
    std::unordered_map<std::string, Outcome> lookahead_memo_;
};

inline std::vector<Roster> empty_rosters(int n_teams) {
    return std::vector<Roster>(static_cast<std::size_t>(n_teams));
}

inline bool can_draft(const Roster& roster, const Player& player) {
    return roster.counts[player.position] < QUOTAS[player.position];
}

inline void add_player(Roster& roster, const Player& player) {
    roster.players.push_back(player.id);
    ++roster.counts[player.position];
}

inline int team_at_pick(int pick, int n_teams) {
    const int round = (pick - 1) / n_teams;
    const int slot = (pick - 1) % n_teams;
    return round % 2 == 0 ? slot : n_teams - 1 - slot;
}

inline double supply_demand_score(
    int player_id, const std::vector<Roster>& rosters,
    const std::vector<Player>& players, const std::vector<int>& available) {
    std::array<int, NPOS> demand{};
    std::array<int, NPOS> supply{};
    for (const auto& roster : rosters) {
        for (int pos = 0; pos < NPOS; ++pos) {
            demand[pos] += std::max(0, QUOTAS[pos] - roster.counts[pos]);
        }
    }
    for (int id : available) ++supply[players[id].position];

    std::array<double, NPOS> scarcity{};
    double max_scarcity = 0.0;
    for (int pos = 0; pos < NPOS; ++pos) {
        const double raw = supply[pos] ? static_cast<double>(demand[pos]) /
                                         supply[pos] : 0.0;
        scarcity[pos] = raw;
        max_scarcity = std::max(max_scarcity, raw);
    }
    if (max_scarcity > 0) {
        for (double& value : scarcity) value /= max_scarcity;
    } else {
        scarcity.fill(0.0);
    }
    const auto& player = players[player_id];
    return player.points + 10.0 * scarcity[player.position];
}

inline int opponent_pick(const Roster& roster,
                         const std::vector<Roster>& rosters,
                         const std::vector<Player>& players,
                         const std::vector<int>& available) {
    int best_id = -1;
    double best_score = NEG_INF;
    for (int id : available) {
        if (!can_draft(roster, players[id])) continue;
        const double score = supply_demand_score(id, rosters, players, available);
        if (score > best_score) {
            best_score = score;
            best_id = id;
        }
    }
    return best_id;
}

inline double completion_value(const Roster& roster,
                               const std::vector<Player>& players,
                               const std::vector<int>& available) {
    double result = 0.0;
    for (int pos = 0; pos < NPOS; ++pos) {
        std::vector<double> points;
        for (int id : available) {
            if (players[id].position == pos) points.push_back(players[id].points);
        }
        std::stable_sort(points.begin(), points.end(), std::greater<double>());
        const int needed = QUOTAS[pos] - roster.counts[pos];
        if (static_cast<int>(points.size()) < needed) return NEG_INF;
        for (int i = 0; i < needed; ++i) result += points[i];
    }
    return result;
}

inline double evaluate_candidate(int current_pick, int our_team,
                                 int candidate_id,
                                 const std::vector<Player>& players,
                                 const std::vector<int>& available,
                                 const std::vector<Roster>& rosters,
                                 int n_teams) {
    auto forecast_pool = available;
    forecast_pool.erase(std::find(forecast_pool.begin(), forecast_pool.end(),
                                  candidate_id));
    auto forecast_rosters = rosters;
    add_player(forecast_rosters[our_team], players[candidate_id]);

    const int total_picks = n_teams * ROSTER_SIZE;
    int next_our_pick = -1;
    for (int pick = current_pick + 1; pick <= total_picks; ++pick) {
        if (team_at_pick(pick, n_teams) == our_team) {
            next_our_pick = pick;
            break;
        }
    }
    if (next_our_pick >= 0) {
        for (int pick = current_pick + 1; pick < next_our_pick; ++pick) {
            const int team = team_at_pick(pick, n_teams);
            if (team == our_team) continue;
            const auto& roster = forecast_rosters[team];
            bool complete = true;
            for (int pos = 0; pos < NPOS; ++pos) {
                if (roster.counts[pos] < QUOTAS[pos]) complete = false;
            }
            if (complete) continue;
            const int opponent = opponent_pick(roster, forecast_rosters,
                                                players, forecast_pool);
            if (opponent < 0) continue;
            forecast_pool.erase(std::find(forecast_pool.begin(), forecast_pool.end(),
                                          opponent));
            add_player(forecast_rosters[team], players[opponent]);
        }
    }

    const double completion = completion_value(
        forecast_rosters[our_team], players, forecast_pool
    );
    return completion == NEG_INF ? NEG_INF : players[candidate_id].points + completion;
}

}  // namespace draft_solver
