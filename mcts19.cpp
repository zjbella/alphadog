// C++ MCTS engine for 19x19 Go:
// - Cold/hot data separation (no Board stored inside tree nodes)
// - Flat linear node & sparse edge pools with subtree compaction
// - Tree reuse (root shifting across moves)
// - Safe early stopping & dynamic simulation budget
// - Refined tactical soft prior (capture, genuine escape, enemy atari, self-atari penalty)

#include "board19.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

using namespace go19;

namespace {

constexpr float C_PUCT = 1.5f;
constexpr float FPU_RED_ROOT = 0.10f;
constexpr float FPU_RED_NODE = 0.25f;
constexpr int OPENING_PLIES = 32;
constexpr int ANTI_ATTACH_PLIES = 20;
constexpr int32_t DEFAULT_MAX_NODES = 200000;
constexpr int32_t COMPACT_NODE_THRESHOLD = 1024;
constexpr size_t COMPACT_EDGE_THRESHOLD = 65536;

inline float opening_bias_at(int a, bool is_open) {
    const int S = active_board_size();
    const int r = a / 19;
    const int c = a % 19;
    if (r >= S || c >= S) return 0.0f;
    const int er = std::min(r, S - 1 - r);
    const int ec = std::min(c, S - 1 - c);
    const int near = std::min(er, ec);
    const int far = std::max(er, ec);
    if (S == 9) {
        // On 9x9, only lightly discourage 1st line; encourage immediate tactical fighting.
        return (near == 0) ? -3.0f : 0.0f;
    }
    if (near == 0) return -6.0f;
    if (near == 1) return -3.0f;
    if (!is_open) return 0.0f;
    if ((near == 3 && far == 3) || (near == 2 && far == 3)) return 3.5f;
    if ((near == 2 && far == 2) || (near <= 3 && far == 4)) return 2.5f;
    if (near <= 3) return 1.2f;
    return 0.0f;
}

// Soft layout guidance: opening/anti-attach scaffolding is active only during guided cold-start
// training (guide > 0). At inference (guide == 0), only the mathematically exact ladder solver
// penalty is applied so strong neural networks are never forced to tenuki from early fights.
struct Layout {
    float opening, attachment;

    Layout(int ply, float guide) : opening(0.f), attachment(0.f) {
        if (guide > 0.f) {
            const int S = active_board_size();
            const int open_plies = (S == 9) ? 6 : ((S == 13) ? 16 : OPENING_PLIES);
            const int anti_plies = (S == 9) ? 0 : ((S == 13) ? 10 : ANTI_ATTACH_PLIES);
            const float scale = std::min(1.f, guide);
            if (ply < open_plies)
                opening = scale * (1.f - float(ply) / float(open_plies));
            if (anti_plies > 0 && ply < anti_plies)
                attachment = scale * (1.f - float(ply) / float(anti_plies));
        }
    }

    float bias(int a, uint8_t flags, bool urgent) const {
        float delta = 0.f;
        if (opening > 0.f) {
            delta += opening * opening_bias_at(a, (flags & TACT_OPEN_AREA) != 0);
        }
        if (attachment > 0.f && !urgent && (flags & TACT_ADJ_ENEMY)) {
            delta -= 2.5f * attachment;
        }
        if (flags & TACT_LADDER_DEAD) delta -= 3.5f;
        return delta;
    }
};

struct MCTSEdge {
    int16_t action;
    int32_t child;      // -1 if uncreated, else index in nodes
    float prior;        // active prior (may include root Dirichlet noise)
    float raw_prior;    // clean prior before Dirichlet noise
    float w;            // cumulative backed-up value (parent perspective)
    float q;            // cached w / n
    int32_t n;
};

struct MCTSNode {
    int32_t first_edge = 0;
    int16_t num_edges = 0;
    uint8_t expanded = 0;
    uint8_t noise_applied = 0;
    int32_t total = 0;
    float sum_value = 0.0f;
    float fpu = 0.0f;
    float explored_prior = 0.0f;
};

struct PendingLeaf {
    int32_t tree_slot = -1;
    int32_t node_idx = -1;
    int ply = 0;
    int last = P;
    int passes = 0;
    int turn = 1;
    uint8_t pass_to_win = 0;
    uint8_t is_root = 0;
    uint8_t tact[P]{};
};

struct MCTSTree {
    FastBoard root_board;
    int32_t root_idx = 0;
    int32_t max_nodes = DEFAULT_MAX_NODES;
    std::vector<MCTSNode> nodes;
    std::vector<MCTSEdge> edges;

    // Reusable per-tree scratch path & board (hot workspace, never stored per node).
    FastBoard cur_board;
    std::vector<std::pair<int32_t, int32_t>> path; // (node_idx, edge_idx)

    // Scratch buffers for subtree compaction.
    std::vector<MCTSNode> tmp_nodes;
    std::vector<MCTSEdge> tmp_edges;
    std::vector<int32_t> remap;

    MCTSTree() {
        nodes.reserve(2048);
        edges.reserve(32768);
        path.reserve(64);
        root_board.reset();
        reset_nodes();
    }

    inline void reset_nodes() {
        nodes.clear();
        edges.clear();
        nodes.emplace_back();
        root_idx = 0;
    }

    void sync_board(const Board& b) {
        if (root_board.matches(b)) return;
        root_board.from_board(b);
        reset_nodes();
    }

    void compact_from_root() {
        tmp_nodes.clear();
        tmp_edges.clear();
        remap.assign(nodes.size(), -1);

        std::vector<int32_t> queue;
        queue.reserve(1024);
        remap[root_idx] = 0;
        tmp_nodes.push_back(nodes[root_idx]);
        queue.push_back(root_idx);

        for (size_t qi = 0; qi < queue.size(); ++qi) {
            int32_t old_u = queue[qi];
            int32_t new_u = remap[old_u];
            const MCTSNode& src = nodes[old_u];
            if (!src.expanded || src.num_edges == 0) {
                tmp_nodes[new_u].first_edge = 0;
                continue;
            }
            int32_t new_first = static_cast<int32_t>(tmp_edges.size());
            tmp_nodes[new_u].first_edge = new_first;
            for (int k = 0; k < src.num_edges; ++k) {
                MCTSEdge e = edges[src.first_edge + k];
                if (e.child >= 0) {
                    int32_t& dst = remap[e.child];
                    if (dst < 0) {
                        dst = static_cast<int32_t>(tmp_nodes.size());
                        tmp_nodes.push_back(nodes[e.child]);
                        queue.push_back(e.child);
                    }
                    e.child = dst;
                }
                tmp_edges.push_back(e);
            }
        }

        nodes.swap(tmp_nodes);
        edges.swap(tmp_edges);
        root_idx = 0;
    }

    // Shift root down along move `a`, reusing subtree if expanded.
    int advance_root(int a) {
        if (root_board.over()) return 0;
        root_board.play(a);

        if (root_idx >= 0 && root_idx < static_cast<int32_t>(nodes.size()) &&
            nodes[root_idx].expanded) {
            const MCTSNode& u = nodes[root_idx];
            for (int k = 0; k < u.num_edges; ++k) {
                const MCTSEdge& e = edges[u.first_edge + k];
                if (e.action == a) {
                    if (e.child >= 0) {
                        root_idx = e.child;
                        // Compact pool if dead nodes/edges accumulate.
                        int32_t live_est = std::max<int32_t>(1, nodes[root_idx].total + 1);
                        if ((static_cast<int32_t>(nodes.size()) > COMPACT_NODE_THRESHOLD ||
                             edges.size() > COMPACT_EDGE_THRESHOLD) &&
                            static_cast<int32_t>(nodes.size()) > 4 * live_est) {
                            compact_from_root();
                        }
                        return 1;
                    }
                    break;
                }
            }
        }
        reset_nodes();
        return 0;
    }

    inline void restore_root_clean_priors() {
        MCTSNode& r = nodes[root_idx];
        if (!r.expanded || !r.noise_applied) return;
        for (int k = 0; k < r.num_edges; ++k) {
            MCTSEdge& e = edges[r.first_edge + k];
            e.prior = e.raw_prior;
        }
        r.noise_applied = 0;
    }

    void apply_root_dirichlet(std::mt19937_64& rng, float temperature) {
        MCTSNode& r = nodes[root_idx];
        if (!r.expanded || r.num_edges <= 0) return;
        float base_p[ACTIONS];
        if (temperature > 0.0f && std::fabs(temperature - 1.0f) > 1e-4f) {
            const float inv_t = 1.0f / temperature;
            float sum_p = 0.0f;
            for (int k = 0; k < r.num_edges; ++k) {
                float p = edges[r.first_edge + k].raw_prior;
                float tp = (p > 0.0f) ? std::pow(p, inv_t) : 0.0f;
                base_p[k] = tp;
                sum_p += tp;
            }
            const float inv_s = (sum_p > 0.0f) ? (1.0f / sum_p) : (1.0f / r.num_edges);
            for (int k = 0; k < r.num_edges; ++k) base_p[k] *= inv_s;
        } else {
            for (int k = 0; k < r.num_edges; ++k) {
                base_p[k] = edges[r.first_edge + k].raw_prior;
            }
        }
        const float alpha = std::min(0.3f, 10.83f / static_cast<float>(std::max<int>(1, r.num_edges)));
        std::gamma_distribution<float> gamma_dist(alpha, 1.0f);
        float noise_buf[ACTIONS];
        float sum = 0.0f;
        for (int k = 0; k < r.num_edges; ++k) {
            float g = gamma_dist(rng);
            noise_buf[k] = g;
            sum += g;
        }
        const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : (1.0f / r.num_edges);
        for (int k = 0; k < r.num_edges; ++k) {
            MCTSEdge& e = edges[r.first_edge + k];
            e.prior = 0.75f * base_p[k] + 0.25f * (noise_buf[k] * inv_sum);
        }
        r.noise_applied = 1;
    }

    inline void backup(float value) {
        for (int i = static_cast<int>(path.size()) - 1; i >= 0; --i) {
            value = -value;
            int32_t u_idx = path[i].first;
            int32_t e_idx = path[i].second;
            MCTSNode& u = nodes[u_idx];
            MCTSEdge& e = edges[e_idx];
            if (e.n == 0) {
                u.explored_prior += e.raw_prior;
            }
            e.w += value;
            e.n += 1;
            e.q = e.w / static_cast<float>(e.n);
            u.total += 1;
            u.sum_value += value;
        }
    }

    // Descend from root_idx to an unexpanded leaf or terminal board.
    // Returns 1 if neural evaluation is needed (fills pending & out_feat),
    // or 0 if terminal/pool-capped backup was already completed in C++.
    int select_leaf(int tree_slot, int8_t* out_feat, PendingLeaf& out_pending) {
        path.clear();
        cur_board.copy_from(root_board);
        int32_t u_idx = root_idx;

        while (nodes[u_idx].expanded) {
            MCTSNode& u = nodes[u_idx];
            if (u.num_edges == 0) break;
            const float base_v = (u.total > 0)
                ? (u.sum_value / static_cast<float>(u.total))
                : u.fpu;
            const float fpu_red = (u_idx == root_idx) ? FPU_RED_ROOT : FPU_RED_NODE;
            const float explored = std::min(1.0f, std::max(0.0f, u.explored_prior));
            const float untried = base_v - fpu_red * std::sqrt(explored);
            const float explore = C_PUCT * std::sqrt(1.0f + static_cast<float>(u.total));

            int32_t best_e = u.first_edge;
            float best_score = -1e30f;
            const int32_t end_e = u.first_edge + u.num_edges;
            for (int32_t ei = u.first_edge; ei < end_e; ++ei) {
                const MCTSEdge& e = edges[ei];
                const float q = (e.n > 0) ? e.q : untried;
                const float s = q + explore * e.prior / (1.0f + static_cast<float>(e.n));
                if (s > best_score) {
                    best_score = s;
                    best_e = ei;
                }
            }

            MCTSEdge& chosen = edges[best_e];
            cur_board.play(chosen.action);
            path.emplace_back(u_idx, best_e);

            if (chosen.child < 0) {
                if (cur_board.over()) {
                    double sc = cur_board.area_score(nullptr);
                    float tv = (sc > 0.0 ? 1.0f : (sc < 0.0 ? -1.0f : 0.0f)) *
                               static_cast<float>(cur_board.turn());
                    backup(tv);
                    return 0;
                }
                if (static_cast<int32_t>(nodes.size()) >= max_nodes) {
                    // Memory pool cap hit: treat as leaf backed up with parent FPU estimate.
                    backup(-u.fpu);
                    return 0;
                }
                int32_t child_idx = static_cast<int32_t>(nodes.size());
                nodes.emplace_back();
                edges[best_e].child = child_idx;
                u_idx = child_idx;
                break;
            }
            u_idx = chosen.child;
        }

        if (cur_board.over()) {
            double sc = cur_board.area_score(nullptr);
            float tv = (sc > 0.0 ? 1.0f : (sc < 0.0 ? -1.0f : 0.0f)) *
                       static_cast<float>(cur_board.turn());
            backup(tv);
            return 0;
        }

        out_pending.tree_slot = tree_slot;
        out_pending.node_idx = u_idx;
        out_pending.ply = cur_board.ply;
        out_pending.last = cur_board.last;
        out_pending.passes = cur_board.passes;
        out_pending.turn = cur_board.turn();
        out_pending.is_root = (u_idx == root_idx) ? 1 : 0;
        out_pending.pass_to_win = 0;
        if (cur_board.passes > 0) {
            double sc = cur_board.area_score(nullptr);
            if (sc * cur_board.turn() > 0.0) {
                out_pending.pass_to_win = 1;
            }
        }
        cur_board.extract_features(out_feat, out_pending.tact);
        return 1;
    }

    void expand_and_backup(
        const PendingLeaf& leaf,
        const int8_t* feat,
        const float* logits,
        float value,
        float guide,
        bool noise,
        float temperature,
        std::mt19937_64& rng
    ) {
        MCTSNode& u = nodes[leaf.node_idx];
        u.fpu = value;

        const int8_t* f_legal   = feat + 6 * P;
        const int8_t* f_capture = feat + 7 * P;
        const int8_t* f_escape  = feat + 8 * P;
        const int8_t* f_eye     = feat + 9 * P;
        const int8_t* f_twolib  = feat + 10 * P;

        int16_t allowed_actions[ACTIONS];
        float allowed_logits[ACTIONS];
        int n_allowed = 0;

        bool any_board_move = false;
        const int S = active_board_size();
        const Layout layout(leaf.ply, guide);
        const float mid_guide_scale = (S == 9) ? 1.0f
            : ((leaf.ply < 16) ? 0.0f : (leaf.ply < 32 ? static_cast<float>(leaf.ply - 16) / 16.0f : 1.0f));
        if (!leaf.pass_to_win) {
            for (int a = 0; a < P; ++a) {
                if (f_legal[a] && !f_eye[a]) {
                    any_board_move = true;
                    float l = logits[a];
                    const uint8_t tf = leaf.tact[a];
                    l += layout.bias(a, tf, f_capture[a] || f_escape[a]);
                    if (guide > 0.0f) {
                        float bonus = 3.5f * static_cast<float>(f_capture[a])
                                    + 1.8f * static_cast<float>(f_escape[a])
                                    + 0.65f * mid_guide_scale * static_cast<float>(f_twolib[a]);
                        if (tf & TACT_ATARI_ENEMY) bonus += 1.0f * mid_guide_scale;
                        if (tf & TACT_SELF_ATARI)  bonus -= 1.2f;
                        l += guide * bonus;
                    }
                    allowed_actions[n_allowed] = static_cast<int16_t>(a);
                    allowed_logits[n_allowed] = l;
                    n_allowed++;
                }
            }
        }

        const int pass_ply = std::min(400, (active_ply_limit() * 5) / 9);
        const bool can_pass = (leaf.passes > 0) || !any_board_move || (leaf.ply >= pass_ply);
        if (can_pass) {
            allowed_actions[n_allowed] = static_cast<int16_t>(P);
            allowed_logits[n_allowed] = logits[P];
            n_allowed++;
        }

        const bool apply_root_noise = noise && (leaf.is_root != 0);

        // Always compute raw_prior at temperature=1.0 so reused roots remain clean.
        float max_l = -1e30f;
        for (int k = 0; k < n_allowed; ++k) {
            if (allowed_logits[k] > max_l) max_l = allowed_logits[k];
        }

        float sum_exp = 0.0f;
        for (int k = 0; k < n_allowed; ++k) {
            float e = std::exp(allowed_logits[k] - max_l);
            allowed_logits[k] = e;
            sum_exp += e;
        }
        const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : (1.0f / std::max(1, n_allowed));

        u.first_edge = static_cast<int32_t>(edges.size());
        u.num_edges = static_cast<int16_t>(n_allowed);
        u.expanded = 1;
        u.noise_applied = 0;

        for (int k = 0; k < n_allowed; ++k) {
            float p = allowed_logits[k] * inv_sum;
            MCTSEdge e;
            e.action = allowed_actions[k];
            e.child = -1;
            e.prior = p;
            e.raw_prior = p;
            e.w = 0.0f;
            e.q = 0.0f;
            e.n = 0;
            edges.push_back(e);
        }

        if (apply_root_noise) {
            apply_root_dirichlet(rng, temperature);
        }

        backup(value);
    }

    // Check safe early stopping or dynamic simulation budget early stop.
    bool should_stop(int done_sims, int target_sims, bool early_stop, bool dynamic_budget) const {
        if (done_sims >= target_sims) return true;
        const MCTSNode& r = nodes[root_idx];
        if (!r.expanded) return false;

        // Forced single legal action (e.g., pass-to-win): 1 visit is completely exact.
        if ((early_stop || dynamic_budget) && r.num_edges <= 1 && (done_sims >= 1 || r.total >= 1)) {
            return true;
        }

        const int rem = target_sims - done_sims;

        // Safe exact early stop for argmax play (eval / web):
        // if top-2 cannot mathematically overtake top-1 even if all remaining sims go to #2.
        if (early_stop && (done_sims >= 1 || r.total >= 1) && r.num_edges >= 2) {
            int32_t n1 = -1, n2 = -1;
            float p1 = -1.0f, p2 = -1.0f;
            for (int k = 0; k < r.num_edges; ++k) {
                const MCTSEdge& e = edges[r.first_edge + k];
                if (e.n > n1 || (e.n == n1 && e.prior > p1)) {
                    n2 = n1; p2 = p1;
                    n1 = e.n; p1 = e.prior;
                } else if (e.n > n2 || (e.n == n2 && e.prior > p2)) {
                    n2 = e.n; p2 = e.prior;
                }
            }
            if (n1 > n2 + rem || (n1 == n2 + rem && p1 > p2)) {
                return true;
            }
        }

        // Dynamic simulation budget for training: save compute on lopsided/decided positions.
        if (dynamic_budget && done_sims >= std::max(4, target_sims / 2) && r.total > 0) {
            float abs_v = std::fabs(r.sum_value / static_cast<float>(r.total));
            if (abs_v > 0.90f) {
                int32_t max_n = 0;
                for (int k = 0; k < r.num_edges; ++k) {
                    max_n = std::max(max_n, edges[r.first_edge + k].n);
                }
                if (static_cast<float>(max_n) >= 0.75f * static_cast<float>(r.total)) {
                    return true;
                }
            }
        }

        return false;
    }

    void read_root_stats(float* out_w, float* out_n, float* out_p) const {
        std::memset(out_w, 0, sizeof(float) * ACTIONS);
        std::memset(out_n, 0, sizeof(float) * ACTIONS);
        std::memset(out_p, 0, sizeof(float) * ACTIONS);
        const MCTSNode& r = nodes[root_idx];
        if (!r.expanded) return;
        for (int k = 0; k < r.num_edges; ++k) {
            const MCTSEdge& e = edges[r.first_edge + k];
            int a = e.action;
            out_w[a] = e.w;
            out_n[a] = static_cast<float>(e.n);
            out_p[a] = e.prior;
        }
    }
};

struct BatchContext {
    std::vector<PendingLeaf> pending;
    std::mt19937_64 rng;

    BatchContext() : rng(42) {
        pending.reserve(64);
    }
};

thread_local BatchContext tls_batch;

}  // namespace

extern "C" {

// The paired-continuation policy uses exactly the same layout and ladder terms.
void layout_bias(const Board& board, float* out) {
    FastBoard fb;
    fb.from_board(board);
    int8_t x[PLANES * P];
    uint8_t flags[P];
    fb.extract_features(x, flags);
    const Layout layout(board.ply, 0.0f);
    for (int a = 0; a < P; ++a)
        out[a] = layout.bias(a, flags[a], x[7 * P + a] || x[8 * P + a]);
}


void* mcts_tree_create(int max_nodes) {
    auto* t = new MCTSTree();
    if (max_nodes > 0) t->max_nodes = max_nodes;
    return static_cast<void*>(t);
}

void mcts_tree_destroy(void* handle) {
    delete static_cast<MCTSTree*>(handle);
}

void mcts_tree_sync(void* handle, const Board& b) {
    static_cast<MCTSTree*>(handle)->sync_board(b);
}

int mcts_tree_advance(void* handle, int action) {
    return static_cast<MCTSTree*>(handle)->advance_root(action);
}

int mcts_tree_root_visits(void* handle) {
    auto* t = static_cast<MCTSTree*>(handle);
    return t->nodes[t->root_idx].total;
}

int mcts_tree_pool_size(void* handle) {
    auto* t = static_cast<MCTSTree*>(handle);
    return static_cast<int>(t->nodes.size());
}

// Prepare trees at the start of a batched search:
// - sync boards (preserving reused subtrees if matching!)
// - refresh or clear Dirichlet noise on already-expanded reused roots.
void mcts_prepare_batch(
    void** handles,
    const Board* boards,
    int count,
    const int* noise_flags,
    float temperature,
    uint64_t seed
) {
    tls_batch.rng.seed(seed);
    for (int i = 0; i < count; ++i) {
        auto* t = static_cast<MCTSTree*>(handles[i]);
        t->sync_board(boards[i]);
        MCTSNode& r = t->nodes[t->root_idx];
        if (r.expanded) {
            if (noise_flags[i]) {
                t->apply_root_dirichlet(tls_batch.rng, temperature);
            } else {
                t->restore_root_clean_priors();
            }
        }
    }
}

// Execute one batched selection step across all active trees.
// Writes features of pending leaves contiguously to `out_features` (shape [num_pending, 11, 19, 19]).
// Updates `done_sims[i]` and `finished[i]`. Returns `num_pending`.
int mcts_select_batch(
    void** handles,
    int count,
    const int* target_sims,
    int early_stop,
    int dynamic_budget,
    int* done_sims,
    uint8_t* finished,
    int8_t* out_features
) {
    tls_batch.pending.clear();
    int num_pending = 0;

    for (int i = 0; i < count; ++i) {
        if (finished[i]) continue;
        auto* t = static_cast<MCTSTree*>(handles[i]);
        const bool root_was_expanded = (t->nodes[t->root_idx].expanded != 0);

        if (root_was_expanded &&
            t->should_stop(done_sims[i], target_sims[i], early_stop != 0, dynamic_budget != 0)) {
            finished[i] = 1;
            continue;
        }

        PendingLeaf leaf;
        int8_t* feat_dst = out_features + static_cast<size_t>(num_pending) * PLANES * P;
        int need_eval = t->select_leaf(i, feat_dst, leaf);
        if (root_was_expanded) {
            done_sims[i] += 1;
        }
        if (need_eval) {
            tls_batch.pending.push_back(leaf);
            num_pending++;
        } else if (t->nodes[t->root_idx].expanded &&
                   t->should_stop(done_sims[i], target_sims[i], early_stop != 0, dynamic_budget != 0)) {
            finished[i] = 1;
        }
    }
    return num_pending;
}

// Expand all pending leaves from the latest mcts_select_batch call and back up values.
void mcts_expand_batch(
    void** handles,
    const int8_t* features,
    const float* logits,
    const float* values,
    int num_pending,
    float guide,
    const int* noise_flags,
    float temperature,
    const int* target_sims,
    int early_stop,
    int dynamic_budget,
    const int* done_sims,
    uint8_t* finished
) {
    for (int k = 0; k < num_pending; ++k) {
        const PendingLeaf& leaf = tls_batch.pending[k];
        auto* t = static_cast<MCTSTree*>(handles[leaf.tree_slot]);
        t->expand_and_backup(
            leaf,
            features + static_cast<size_t>(k) * PLANES * P,
            logits + static_cast<size_t>(k) * ACTIONS,
            values[k],
            guide,
            noise_flags[leaf.tree_slot] != 0,
            temperature,
            tls_batch.rng
        );
        if (t->should_stop(done_sims[leaf.tree_slot], target_sims[leaf.tree_slot], early_stop != 0, dynamic_budget != 0)) {
            finished[leaf.tree_slot] = 1;
        }
    }
}

void mcts_read_roots(
    void** handles,
    int count,
    float* out_w,
    float* out_n,
    float* out_p
) {
    for (int i = 0; i < count; ++i) {
        auto* t = static_cast<MCTSTree*>(handles[i]);
        t->read_root_stats(
            out_w + static_cast<size_t>(i) * ACTIONS,
            out_n + static_cast<size_t>(i) * ACTIONS,
            out_p + static_cast<size_t>(i) * ACTIONS
        );
    }
}

}  // extern "C"
