#pragma once
// Bitboard-accelerated incremental 19x19 Go rules and tactical feature extraction.
// Black is +1, white is -1.

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace go19 {

constexpr int N = 19;
constexpr int P = N * N;          // 361
constexpr int ACTIONS = P + 1;    // 362 (index 361 is pass)
constexpr int LIMIT = 722;
constexpr int PLANES = 11;
constexpr int SPREAD_END = 112;

constexpr uint8_t TACT_ATARI_ENEMY = 1 << 0;
constexpr uint8_t TACT_SELF_ATARI  = 1 << 1;
constexpr uint8_t TACT_OPEN_AREA   = 1 << 2;
constexpr uint8_t TACT_ADJ_ENEMY   = 1 << 3;
constexpr uint8_t TACT_LADDER_DEAD = 1 << 4;

inline int& active_board_size() {
    static int s = 19;
    return s;
}

inline double active_komi() {
    const int s = active_board_size();
    return (s == 9) ? 5.5 : ((s == 13) ? 6.5 : 7.5);
}

inline int active_ply_limit() {
    const int s = active_board_size();
    return 2 * s * s;
}

// C ABI compatible board snapshot shared with Python ctypes.
struct Board {
    int ply;
    int ko;
    int last;
    int passes;
    int8_t cells[P];

    inline int turn() const { return (ply & 1) ? -1 : 1; }
    inline bool over() const { return passes >= 2 || ply >= active_ply_limit(); }
};

// 384-bit bitboard (6 x 64-bit words) covering all 361 intersections.
struct Bitboard {
    uint64_t w[6]{};

    static constexpr uint64_t LAST_MASK = (1ULL << (P - 320)) - 1ULL; // 41 bits

    inline void clear_all() {
        w[0] = w[1] = w[2] = w[3] = w[4] = w[5] = 0ULL;
    }

    inline void set(int a) {
        w[a >> 6] |= (1ULL << (a & 63));
    }

    inline void clear(int a) {
        w[a >> 6] &= ~(1ULL << (a & 63));
    }

    inline bool test(int a) const {
        return ((w[a >> 6] >> (a & 63)) & 1ULL) != 0ULL;
    }

    inline bool empty() const {
        return (w[0] | w[1] | w[2] | w[3] | w[4] | w[5]) == 0ULL;
    }

    inline int first_bit() const {
        for (int i = 0; i < 6; ++i) {
            if (w[i]) return (i << 6) + __builtin_ctzll(w[i]);
        }
        return -1;
    }

    inline int count() const {
        return __builtin_popcountll(w[0]) + __builtin_popcountll(w[1]) +
               __builtin_popcountll(w[2]) + __builtin_popcountll(w[3]) +
               __builtin_popcountll(w[4]) + __builtin_popcountll(w[5]);
    }

    inline bool has_at_least_two() const {
        int c = 0;
        for (int i = 0; i < 6; ++i) {
            uint64_t x = w[i];
            if (!x) continue;
            if (x & (x - 1ULL)) return true;
            if (++c >= 2) return true;
        }
        return false;
    }

    inline bool operator==(const Bitboard& o) const {
        return w[0] == o.w[0] && w[1] == o.w[1] && w[2] == o.w[2] &&
               w[3] == o.w[3] && w[4] == o.w[4] && w[5] == o.w[5];
    }

    inline bool operator!=(const Bitboard& o) const { return !(*this == o); }

    inline Bitboard& operator|=(const Bitboard& o) {
        for (int i = 0; i < 6; ++i) w[i] |= o.w[i];
        return *this;
    }

    inline Bitboard& operator&=(const Bitboard& o) {
        for (int i = 0; i < 6; ++i) w[i] &= o.w[i];
        return *this;
    }

    inline void andnot_eq(const Bitboard& o) {
        for (int i = 0; i < 6; ++i) w[i] &= ~o.w[i];
    }

    inline bool intersects(const Bitboard& o) const {
        return ((w[0] & o.w[0]) | (w[1] & o.w[1]) | (w[2] & o.w[2]) |
                (w[3] & o.w[3]) | (w[4] & o.w[4]) | (w[5] & o.w[5])) != 0ULL;
    }

    template <typename Fn>
    inline void for_each_bit(Fn&& fn) const {
        for (int i = 0; i < 6; ++i) {
            uint64_t x = w[i];
            const int base = i << 6;
            while (x) {
                int b = __builtin_ctzll(x);
                fn(base + b);
                x &= (x - 1ULL);
            }
        }
    }
};

struct Grid {
    int board_size = 19;
    int around[P][4]{};
    int count[P]{};
    int diag[P][4]{};
    int diag_count[P]{};
    Bitboard neighbor_bb[P]{};
    Bitboard radius2_bb[P]{};
    Bitboard all_board{};
    Bitboard not_left_col{};
    Bitboard not_right_col{};

    explicit Grid(int S = 19) : board_size(S) {
        for (int y = 0; y < S; ++y) {
            for (int x = 0; x < S; ++x) {
                int a = y * N + x;
                all_board.set(a);
                if (x != 0) not_left_col.set(a);
                if (x != S - 1) not_right_col.set(a);
                if (y > 0) { around[a][count[a]++] = a - N; neighbor_bb[a].set(a - N); }
                if (y < S - 1) { around[a][count[a]++] = a + N; neighbor_bb[a].set(a + N); }
                if (x > 0) { around[a][count[a]++] = a - 1; neighbor_bb[a].set(a - 1); }
                if (x < S - 1) { around[a][count[a]++] = a + 1; neighbor_bb[a].set(a + 1); }
                for (int dy : {-1, 1}) {
                    for (int dx : {-1, 1}) {
                        int ny = y + dy, nx = x + dx;
                        if (ny >= 0 && ny < S && nx >= 0 && nx < S) {
                            diag[a][diag_count[a]++] = ny * N + nx;
                        }
                    }
                }
                for (int dy = -2; dy <= 2; ++dy) {
                    for (int dx = -2; dx <= 2; ++dx) {
                        int ny = y + dy, nx = x + dx;
                        if (ny >= 0 && ny < S && nx >= 0 && nx < S) {
                            radius2_bb[a].set(ny * N + nx);
                        }
                    }
                }
            }
        }
    }

    // 4-way orthogonal dilation on 19x19 using 6-word bitboard shifts.
    inline Bitboard dilate(const Bitboard& s) const {
        Bitboard out;
        uint64_t r0 = s.w[0] & not_right_col.w[0];
        uint64_t r1 = s.w[1] & not_right_col.w[1];
        uint64_t r2 = s.w[2] & not_right_col.w[2];
        uint64_t r3 = s.w[3] & not_right_col.w[3];
        uint64_t r4 = s.w[4] & not_right_col.w[4];
        uint64_t r5 = s.w[5] & not_right_col.w[5];

        uint64_t l0 = s.w[0] & not_left_col.w[0];
        uint64_t l1 = s.w[1] & not_left_col.w[1];
        uint64_t l2 = s.w[2] & not_left_col.w[2];
        uint64_t l3 = s.w[3] & not_left_col.w[3];
        uint64_t l4 = s.w[4] & not_left_col.w[4];
        uint64_t l5 = s.w[5] & not_left_col.w[5];

        out.w[0] = (r0 << 1)
                 | (l0 >> 1) | (l1 << 63)
                 | (s.w[0] << 19)
                 | (s.w[0] >> 19) | (s.w[1] << 45);

        out.w[1] = (r1 << 1) | (r0 >> 63)
                 | (l1 >> 1) | (l2 << 63)
                 | (s.w[1] << 19) | (s.w[0] >> 45)
                 | (s.w[1] >> 19) | (s.w[2] << 45);

        out.w[2] = (r2 << 1) | (r1 >> 63)
                 | (l2 >> 1) | (l3 << 63)
                 | (s.w[2] << 19) | (s.w[1] >> 45)
                 | (s.w[2] >> 19) | (s.w[3] << 45);

        out.w[3] = (r3 << 1) | (r2 >> 63)
                 | (l3 >> 1) | (l4 << 63)
                 | (s.w[3] << 19) | (s.w[2] >> 45)
                 | (s.w[3] >> 19) | (s.w[4] << 45);

        out.w[4] = (r4 << 1) | (r3 >> 63)
                 | (l4 >> 1) | (l5 << 63)
                 | (s.w[4] << 19) | (s.w[3] >> 45)
                 | (s.w[4] >> 19) | (s.w[5] << 45);

        out.w[5] = ((r5 << 1) | (r4 >> 63)
                 | (l5 >> 1)
                 | (s.w[5] << 19) | (s.w[4] >> 45)
                 | (s.w[5] >> 19)) & Bitboard::LAST_MASK;

        if (board_size < N) {
            out &= all_board;
        }
        return out;
    }
};

inline const Grid& grid() {
    static const Grid g19(19);
    static const Grid g13(13);
    static const Grid g9(9);
    const int s = active_board_size();
    return (s == 19) ? g19 : ((s == 13) ? g13 : g9);
}

// Incrementally maintained Go board:
// - Circular stone linked lists (next_stone / group_head) for O(1) merge & compact copy
// - 384-bit Bitboards for exact O(1) liberty union, popcount, and territory flood-fill
struct FastBoard {
    int ply = 0;
    int ko = -1;
    int last = P;
    int passes = 0;
    int16_t num_groups = 0;
    int8_t cells[P]{};
    int16_t gid[P]{};
    int16_t next_stone[P]{};

    Bitboard color_bb[2]{};  // 0: black (+1), 1: white (-1)
    Bitboard empty_bb{};

    // Active groups densely packed in [0, num_groups).
    Bitboard group_libs[P]{};
    int16_t group_head[P]{};
    int16_t group_size[P]{};
    int16_t group_lib_cnt[P]{};
    int8_t group_color[P]{};

    inline int turn() const { return (ply & 1) ? -1 : 1; }
    inline bool over() const { return passes >= 2 || ply >= active_ply_limit(); }

    inline void reset() {
        ply = 0;
        ko = -1;
        last = P;
        passes = 0;
        num_groups = 0;
        std::memset(cells, 0, sizeof(cells));
        std::memset(gid, -1, sizeof(gid));
        color_bb[0].clear_all();
        color_bb[1].clear_all();
        empty_bb = grid().all_board;
    }

    // Compact copy: copies only active group slots [0, num_groups).
    inline void copy_from(const FastBoard& src) {
        ply = src.ply;
        ko = src.ko;
        last = src.last;
        passes = src.passes;
        num_groups = src.num_groups;
        std::memcpy(cells, src.cells, sizeof(cells));
        std::memcpy(gid, src.gid, sizeof(gid));
        std::memcpy(next_stone, src.next_stone, sizeof(next_stone));
        color_bb[0] = src.color_bb[0];
        color_bb[1] = src.color_bb[1];
        empty_bb = src.empty_bb;
        if (num_groups > 0) {
            std::memcpy(group_libs, src.group_libs, sizeof(Bitboard) * num_groups);
            std::memcpy(group_head, src.group_head, sizeof(int16_t) * num_groups);
            std::memcpy(group_size, src.group_size, sizeof(int16_t) * num_groups);
            std::memcpy(group_lib_cnt, src.group_lib_cnt, sizeof(int16_t) * num_groups);
            std::memcpy(group_color, src.group_color, sizeof(int8_t) * num_groups);
        }
    }

    inline void to_board(Board& out) const {
        out.ply = ply;
        out.ko = ko;
        out.last = last;
        out.passes = passes;
        std::memcpy(out.cells, cells, sizeof(cells));
    }

    inline bool matches(const Board& b) const {
        return ply == b.ply && ko == b.ko && last == b.last && passes == b.passes &&
               std::memcmp(cells, b.cells, sizeof(cells)) == 0;
    }

    // Build incremental state from raw Board snapshot using bitboard flood-fill.
    void from_board(const Board& b) {
        const Grid& g = grid();
        ply = b.ply;
        ko = b.ko;
        last = b.last;
        passes = b.passes;
        num_groups = 0;
        std::memcpy(cells, b.cells, sizeof(cells));
        std::memset(gid, -1, sizeof(gid));
        color_bb[0].clear_all();
        color_bb[1].clear_all();
        empty_bb.clear_all();

        const int S = g.board_size;
        for (int y = 0; y < S; ++y) {
            for (int x = 0; x < S; ++x) {
                int a = y * N + x;
                int8_t c = cells[a];
                if (c > 0) color_bb[0].set(a);
                else if (c < 0) color_bb[1].set(a);
                else empty_bb.set(a);
            }
        }

        for (int c_idx = 0; c_idx < 2; ++c_idx) {
            int8_t color = (c_idx == 0) ? 1 : -1;
            Bitboard rem = color_bb[c_idx];
            while (!rem.empty()) {
                int seed = rem.first_bit();
                Bitboard comp;
                comp.clear_all();
                comp.set(seed);
                while (true) {
                    Bitboard next = g.dilate(comp);
                    next &= rem;
                    next |= comp;
                    if (next == comp) break;
                    comp = next;
                }
                rem.andnot_eq(comp);
                int id = num_groups++;
                Bitboard libs = g.dilate(comp);
                libs &= empty_bb;
                group_libs[id] = libs;
                group_lib_cnt[id] = static_cast<int16_t>(libs.count());
                group_color[id] = color;

                int first = -1, prev = -1, cnt = 0;
                comp.for_each_bit([&](int s) {
                    gid[s] = static_cast<int16_t>(id);
                    if (first < 0) first = s;
                    else next_stone[prev] = static_cast<int16_t>(s);
                    prev = s;
                    cnt++;
                });
                next_stone[prev] = static_cast<int16_t>(first);
                group_head[id] = static_cast<int16_t>(first);
                group_size[id] = static_cast<int16_t>(cnt);
            }
        }
    }

    inline void delete_group(int g_id) {
        int last_g = --num_groups;
        if (g_id != last_g) {
            group_libs[g_id] = group_libs[last_g];
            group_head[g_id] = group_head[last_g];
            group_size[g_id] = group_size[last_g];
            group_lib_cnt[g_id] = group_lib_cnt[last_g];
            group_color[g_id] = group_color[last_g];
            int head = group_head[g_id];
            int s = head;
            do {
                gid[s] = static_cast<int16_t>(g_id);
                s = next_stone[s];
            } while (s != head);
        }
    }

    inline bool is_legal(int a) const {
        if (a == P) return !over();
        const Grid& g = grid();
        if (a < 0 || a >= P || over() || !g.all_board.test(a) || cells[a] != 0 || ko == a) return false;
        int us = turn();
        for (int k = 0; k < g.count[a]; ++k) {
            int j = g.around[a][k];
            int8_t cj = cells[j];
            if (cj == 0) return true;
            int id = gid[j];
            if (cj == us) {
                if (group_lib_cnt[id] > 1) return true;
            } else {
                if (group_lib_cnt[id] == 1) return true;
            }
        }
        return false;
    }

    // Incremental O(1)-group-update move execution (zero BFS).
    void play(int a) {
        int us = turn();
        ply++;
        ko = -1;
        last = a;
        if (a == P) {
            passes++;
            return;
        }
        passes = 0;
        const Grid& g = grid();
        int us_idx = (us == 1) ? 0 : 1;
        int en_idx = 1 - us_idx;

        cells[a] = static_cast<int8_t>(us);
        color_bb[us_idx].set(a);
        empty_bb.clear(a);

        // 1. Collect unique adjacent groups & remove liberty `a` from each.
        int adj_g[4];
        int n_adj = 0;
        int cap_g[4];
        int n_cap = 0;

        for (int k = 0; k < g.count[a]; ++k) {
            int j = g.around[a][k];
            int id = gid[j];
            if (id < 0) continue;
            bool dup = false;
            for (int m = 0; m < n_adj; ++m) {
                if (adj_g[m] == id) { dup = true; break; }
            }
            if (dup) continue;
            adj_g[n_adj++] = id;
            group_libs[id].clear(a);
            int rem_libs = --group_lib_cnt[id];
            if (group_color[id] != us && rem_libs == 0) {
                cap_g[n_cap++] = id;
            }
        }

        Bitboard a_empty = g.neighbor_bb[a];
        a_empty &= empty_bb;

        // 2. Process captures if any enemy group lost its last liberty.
        int taken = 0;
        int cap_point = -1;
        if (n_cap > 0) {
            for (int k = 0; k < n_cap; ++k) {
                int cg = cap_g[k];
                taken += group_size[cg];
                int head = group_head[cg];
                int s = head;
                do {
                    cells[s] = 0;
                    gid[s] = -1;
                    color_bb[en_idx].clear(s);
                    empty_bb.set(s);
                    cap_point = s;
                    s = next_stone[s];
                } while (s != head);
            }
            // Restore liberties to surviving neighbor groups & newly placed stone `a`.
            for (int k = 0; k < n_cap; ++k) {
                int cg = cap_g[k];
                int head = group_head[cg];
                int s = head;
                do {
                    for (int ni = 0; ni < g.count[s]; ++ni) {
                        int nb = g.around[s][ni];
                        if (nb == a) {
                            a_empty.set(s);
                        } else {
                            int sg = gid[nb];
                            if (sg >= 0 && !group_libs[sg].test(s)) {
                                group_libs[sg].set(s);
                                group_lib_cnt[sg]++;
                            }
                        }
                    }
                    s = next_stone[s];
                } while (s != head);
            }
            std::sort(cap_g, cap_g + n_cap, [](int x, int y) { return x > y; });
            for (int k = 0; k < n_cap; ++k) {
                delete_group(cap_g[k]);
            }
        }

        // 3. Collect fresh unique adjacent friendly groups and merge `a`.
        int fg[4];
        int nf = 0;
        for (int k = 0; k < g.count[a]; ++k) {
            int j = g.around[a][k];
            if (cells[j] != us) continue;
            int id = gid[j];
            bool dup = false;
            for (int m = 0; m < nf; ++m) {
                if (fg[m] == id) { dup = true; break; }
            }
            if (!dup) fg[nf++] = id;
        }

        if (nf == 0) {
            int id = num_groups++;
            gid[a] = static_cast<int16_t>(id);
            next_stone[a] = static_cast<int16_t>(a);
            group_head[id] = static_cast<int16_t>(a);
            group_libs[id] = a_empty;
            group_lib_cnt[id] = static_cast<int16_t>(a_empty.count());
            group_size[id] = 1;
            group_color[id] = static_cast<int8_t>(us);
        } else {
            int root_pos = 0;
            for (int m = 1; m < nf; ++m) {
                if (group_size[fg[m]] > group_size[fg[root_pos]]) root_pos = m;
            }
            int root = fg[root_pos];
            int r_head = group_head[root];
            // Splice `a` into root's circular list in O(1).
            gid[a] = static_cast<int16_t>(root);
            next_stone[a] = next_stone[r_head];
            next_stone[r_head] = static_cast<int16_t>(a);
            group_libs[root] |= a_empty;
            group_size[root]++;

            int absorb[3];
            int na = 0;
            for (int m = 0; m < nf; ++m) {
                int og = fg[m];
                if (og == root) continue;
                int o_head = group_head[og];
                // Update gid for absorbed stones and splice circular lists in O(1).
                int s = o_head;
                do {
                    gid[s] = static_cast<int16_t>(root);
                    s = next_stone[s];
                } while (s != o_head);
                std::swap(next_stone[r_head], next_stone[o_head]);
                group_libs[root] |= group_libs[og];
                group_size[root] += group_size[og];
                absorb[na++] = og;
            }
            group_lib_cnt[root] = static_cast<int16_t>(group_libs[root].count());

            if (na > 0) {
                std::sort(absorb, absorb + na, [](int x, int y) { return x > y; });
                for (int m = 0; m < na; ++m) {
                    delete_group(absorb[m]);
                }
            }
        }

        // 4. Simple ko check.
        if (taken == 1) {
            int self_g = gid[a];
            if (group_size[self_g] == 1 && group_lib_cnt[self_g] == 1) {
                ko = cap_point;
            }
        }
    }

    // Bitboard-based simultaneous territory flood-fill for exact Chinese area score.
    double area_score(int8_t* owner) const {
        const Grid& g = grid();
        Bitboard reach_b = g.dilate(color_bb[0]);
        reach_b &= empty_bb;
        while (true) {
            Bitboard next = g.dilate(reach_b);
            next &= empty_bb;
            next |= reach_b;
            if (next == reach_b) break;
            reach_b = next;
        }

        Bitboard reach_w = g.dilate(color_bb[1]);
        reach_w &= empty_bb;
        while (true) {
            Bitboard next = g.dilate(reach_w);
            next &= empty_bb;
            next |= reach_w;
            if (next == reach_w) break;
            reach_w = next;
        }

        Bitboard b_terr = reach_b;
        b_terr.andnot_eq(reach_w);
        Bitboard w_terr = reach_w;
        w_terr.andnot_eq(reach_b);

        if (owner) {
            std::memcpy(owner, cells, P);
            b_terr.for_each_bit([&](int a) { owner[a] = 1; });
            w_terr.for_each_bit([&](int a) { owner[a] = -1; });
        }

        int black_area = color_bb[0].count() + b_terr.count();
        int white_area = color_bb[1].count() + w_terr.count();
        return static_cast<double>(black_area - white_area) - active_komi();
    }

    // Deterministic ladder solver (征子计算器):
    // Checks whether `target_stone` (belonging to `esc_color`) is captured in a forced ladder.
    static bool ladder_escaper_escapes(const FastBoard& b, int target_stone, int esc_color,
                                       int depth, int& budget) {
        int g = b.gid[target_stone];
        if (g < 0 || b.cells[target_stone] != esc_color) return false;
        int libs = b.group_lib_cnt[g];
        if (libs >= 2) return true;
        if (depth <= 0 || budget <= 0) return true; // Conservative: assume escaped if inconclusive.

        // 1. Check counter-captures of any adjacent 1-liberty hunter group.
        const Grid& gr = grid();
        int checked_eg[8];
        int n_checked = 0;
        int head = b.group_head[g];
        int s = head;
        do {
            for (int k = 0; k < gr.count[s]; ++k) {
                int nb = gr.around[s][k];
                if (b.cells[nb] == -esc_color) {
                    int eg = b.gid[nb];
                    if (b.group_lib_cnt[eg] == 1) {
                        bool dup = false;
                        for (int m = 0; m < n_checked; ++m) {
                            if (checked_eg[m] == eg) { dup = true; break; }
                        }
                        if (!dup && n_checked < 8) {
                            checked_eg[n_checked++] = eg;
                            int cap_pt = b.group_libs[eg].first_bit();
                            if (cap_pt >= 0 && b.is_legal(cap_pt)) {
                                budget--;
                                FastBoard nb2;
                                nb2.copy_from(b);
                                nb2.play(cap_pt);
                                int ng = nb2.gid[target_stone];
                                if (ng >= 0) {
                                    int nlibs = nb2.group_lib_cnt[ng];
                                    if (nlibs >= 3) return true;
                                    if (nlibs == 2 && !ladder_hunter_wins(nb2, target_stone, esc_color, depth - 1, budget)) {
                                        return true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            s = b.next_stone[s];
        } while (s != head);

        // 2. Extend on the single remaining liberty.
        int lib = b.group_libs[g].first_bit();
        if (lib < 0 || !b.is_legal(lib)) return false;
        budget--;
        FastBoard nb;
        nb.copy_from(b);
        nb.play(lib);
        int ng = nb.gid[target_stone];
        if (ng < 0) return false;
        int nlibs = nb.group_lib_cnt[ng];
        if (nlibs <= 1) return false;
        if (nlibs >= 3) return true;
        return !ladder_hunter_wins(nb, target_stone, esc_color, depth - 1, budget);
    }

    static bool ladder_hunter_wins(const FastBoard& b, int target_stone, int esc_color,
                                   int depth, int& budget) {
        int g = b.gid[target_stone];
        if (g < 0 || b.cells[target_stone] != esc_color) return true;
        int libs = b.group_lib_cnt[g];
        if (libs <= 1) return true;
        if (libs >= 3) return false;
        if (depth <= 0 || budget <= 0) return false; // Conservative: do not falsely claim dead.

        int cand[2];
        int nc = 0;
        b.group_libs[g].for_each_bit([&](int pt) {
            if (nc < 2) cand[nc++] = pt;
        });
        if (nc < 2) return true;

        // Heuristic ordering: prefer blocking the liberty closer to center (more open neighbors)
        // so the working atari is tried first.
        const Grid& gr = grid();
        int score0 = 0, score1 = 0;
        for (int k = 0; k < gr.count[cand[0]]; ++k) if (b.cells[gr.around[cand[0]][k]] == 0) score0++;
        for (int k = 0; k < gr.count[cand[1]]; ++k) if (b.cells[gr.around[cand[1]][k]] == 0) score1++;
        if (score1 > score0) std::swap(cand[0], cand[1]);

        for (int i = 0; i < 2; ++i) {
            int m = cand[i];
            if (!b.is_legal(m)) continue;
            budget--;
            FastBoard nb;
            nb.copy_from(b);
            nb.play(m);
            int ng = nb.gid[target_stone];
            if (ng < 0) return true;
            // If hunter's move put itself in 1-lib atari, escaper captures it immediately.
            int mg = nb.gid[m];
            if (mg >= 0 && nb.group_lib_cnt[mg] <= 1) continue;
            if (!ladder_escaper_escapes(nb, target_stone, esc_color, depth - 1, budget)) {
                return true;
            }
            if (budget <= 0) return false;
        }
        return false;
    }

    // Returns true if playing `a` (which extends an atari group to exactly 2 liberties)
    // is caught in a forced dead ladder.
    bool is_dead_ladder_move(int a) const {
        int us = turn();
        FastBoard nb;
        nb.copy_from(*this);
        nb.play(a);
        int g = nb.gid[a];
        if (g < 0 || nb.group_lib_cnt[g] != 2) return false;
        int budget = 64;
        return ladder_hunter_wins(nb, a, us, 44, budget);
    }

    // Extract 11 neural input planes (and optional tactical soft-prior flags) with zero BFS.
    // Plane 8 (escape) is refined: only marks genuine atari escapes (>=2 libs & not a dead ladder).
    void extract_features(int8_t* x, uint8_t* tact = nullptr) const {
        const Grid& g = grid();
        std::memset(x, 0, P * PLANES);
        if (tact) std::memset(tact, 0, P);

        int us = turn();

        if (last >= 0 && last < P) x[2 * P + last] = 1;
        if (ko >= 0 && ko < P) x[3 * P + ko] = 1;
        if (us == 1) std::memset(x + 4 * P, 1, P);
        if (passes > 0) std::memset(x + 5 * P, 1, P);

        Bitboard occupied = color_bb[0];
        occupied |= color_bb[1];
        const int S = g.board_size;
        const bool compute_open = (tact != nullptr && ply < 32);

        for (int r = 0; r < S; ++r) {
            for (int c = 0; c < S; ++c) {
                const int a = r * N + c;
            int8_t ca = cells[a];
            if (ca != 0) {
                if (ca == us) x[a] = 1;
                else x[P + a] = 1;
                continue;
            }
            if (a == ko) continue;

            bool connected = false;
            bool capture = false;
            bool adj_friendly_atari = false;
            bool adj_enemy = false;
            bool adj_enemy_two_libs = false;
            bool eye = true;
            int empty_cnt = 0;

            int fgs[4];
            int nf = 0;
            int caps[4];
            int ncap = 0;

            for (int k = 0; k < g.count[a]; ++k) {
                int j = g.around[a][k];
                int8_t cj = cells[j];
                if (cj != us) eye = false;
                if (cj == 0) {
                    empty_cnt++;
                    continue;
                }
                int id = gid[j];
                int libs = group_lib_cnt[id];
                if (cj == us) {
                    if (libs > 1) connected = true;
                    else adj_friendly_atari = true;
                    bool dup = false;
                    for (int m = 0; m < nf; ++m) {
                        if (fgs[m] == id) { dup = true; break; }
                    }
                    if (!dup) fgs[nf++] = id;
                } else {
                    adj_enemy = true;
                    if (libs == 1) {
                        capture = true;
                        bool dup = false;
                        for (int m = 0; m < ncap; ++m) {
                            if (caps[m] == id) { dup = true; break; }
                        }
                        if (!dup) caps[ncap++] = id;
                    } else if (libs == 2) {
                        adj_enemy_two_libs = true;
                    }
                }
            }

            if (eye) {
                int bad = 0;
                for (int k = 0; k < g.diag_count[a]; ++k) {
                    if (cells[g.diag[a][k]] == -us) bad++;
                }
                eye = bad < (g.count[a] == 4 ? 2 : 1);
            }

            bool legal = (empty_cnt > 0) || connected || capture;
            if (!legal) {
                x[9 * P + a] = eye ? 1 : 0;
                continue;
            }

            x[6 * P + a] = 1;
            x[7 * P + a] = capture ? 1 : 0;
            x[9 * P + a] = eye ? 1 : 0;
            x[10 * P + a] = (empty_cnt >= 2) ? 1 : 0;

            // Exact post-move liberty check (>= 2 libs?) via Bitboard union + ladder solver.
            if (adj_friendly_atari || tact != nullptr) {
                bool has_two_post = (empty_cnt >= 2);
                int exact_post_libs = -1;
                if (adj_friendly_atari || (!has_two_post && (nf > 0 || capture))) {
                    Bitboard post = g.neighbor_bb[a];
                    post &= empty_bb;
                    for (int m = 0; m < nf; ++m) {
                        post |= group_libs[fgs[m]];
                    }
                    post.clear(a);
                    if (capture && (!post.has_at_least_two() || adj_friendly_atari)) {
                        for (int m = 0; m < ncap; ++m) {
                            int head = group_head[caps[m]];
                            int s = head;
                            do {
                                if (g.neighbor_bb[s].test(a)) {
                                    post.set(s);
                                } else if (nf > 0) {
                                    for (int ni = 0; ni < g.count[s]; ++ni) {
                                        int nb = g.around[s][ni];
                                        if (cells[nb] == us) {
                                            int nbg = gid[nb];
                                            for (int fi = 0; fi < nf; ++fi) {
                                                if (nbg == fgs[fi]) { post.set(s); break; }
                                            }
                                            if (post.test(s)) break;
                                        }
                                    }
                                }
                                s = next_stone[s];
                            } while (s != head);
                        }
                    }
                    if (adj_friendly_atari) {
                        exact_post_libs = post.count();
                        has_two_post = (exact_post_libs >= 2);
                    } else {
                        has_two_post = post.has_at_least_two();
                    }
                }

                bool dead_ladder = false;
                if (adj_friendly_atari && exact_post_libs == 2) {
                    dead_ladder = is_dead_ladder_move(a);
                }

                if (adj_friendly_atari && has_two_post && !dead_ladder) {
                    x[8 * P + a] = 1;
                }
                if (tact) {
                    uint8_t flags = 0;
                    if (has_two_post && adj_enemy_two_libs) flags |= TACT_ATARI_ENEMY;
                    if (!has_two_post && !capture) flags |= TACT_SELF_ATARI;
                    if (compute_open && !g.radius2_bb[a].intersects(occupied)) flags |= TACT_OPEN_AREA;
                    if (adj_enemy) flags |= TACT_ADJ_ENEMY;
                    if (dead_ladder) flags |= TACT_LADDER_DEAD;
                    tact[a] = flags;
                }
            }
            }
        }
    }
};

}  // namespace go19
