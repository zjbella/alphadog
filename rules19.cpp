// C ABI for 19x19 Go rules using bitboard-accelerated incremental FastBoard.
#include "board19.hpp"

using namespace go19;

namespace {

// Small 4-entry thread-local LRU cache of incremental FastBoards keyed by Board snapshot.
// Gives zero-BFS incremental play/features even across the stateless C Board ABI,
// while remaining 100% safe if callers mutate Board.cells directly.
struct BoardCache {
    static constexpr int SLOTS = 3;
    FastBoard fb[SLOTS];
    uint64_t stamp[SLOTS]{};
    bool valid[SLOTS]{};
    uint64_t tick = 0;
    int last_advanced = -1;

    void clear() {
        for (int i = 0; i < SLOTS; ++i) valid[i] = false;
        last_advanced = -1;
    }

    int find(const Board& b) {
        if (last_advanced >= 0 && valid[last_advanced] && fb[last_advanced].matches(b)) {
            stamp[last_advanced] = ++tick;
            return last_advanced;
        }
        for (int i = 0; i < SLOTS; ++i) {
            if (i != last_advanced && valid[i] && fb[i].matches(b)) {
                stamp[i] = ++tick;
                return i;
            }
        }
        return -1;
    }

    int alloc_slot() {
        int best = 0;
        for (int i = 0; i < SLOTS; ++i) {
            if (!valid[i]) return i;
            if (stamp[i] < stamp[best]) best = i;
        }
        return best;
    }

    const FastBoard& get(const Board& b) {
        int idx = find(b);
        if (idx >= 0) return fb[idx];
        idx = alloc_slot();
        fb[idx].from_board(b);
        valid[idx] = true;
        stamp[idx] = ++tick;
        return fb[idx];
    }

    // Zero-copy in-place advance on linear chains; copy-on-branch preserves parent slot.
    const FastBoard& play_and_cache(const Board& b, int a) {
        int src = find(b);
        int dst = -1;
        if (src >= 0) {
            if (src == last_advanced) {
                dst = src;
            } else {
                for (int i = 0; i < SLOTS; ++i) {
                    if (i == src) continue;
                    if (!valid[i]) { dst = i; break; }
                    if (dst < 0 || stamp[i] < stamp[dst]) dst = i;
                }
                fb[dst].copy_from(fb[src]);
            }
        } else {
            dst = alloc_slot();
            fb[dst].from_board(b);
        }
        fb[dst].play(a);
        valid[dst] = true;
        stamp[dst] = ++tick;
        last_advanced = dst;
        return fb[dst];
    }
};

thread_local BoardCache tls_cache;

}  // namespace

extern "C" {

void set_board_size(int size) {
    if (size != 9 && size != 13 && size != 19) return;
    if (active_board_size() != size) {
        active_board_size() = size;
        tls_cache.clear();
    }
}

int get_board_size() {
    return active_board_size();
}

int get_ply_limit() {
    return active_ply_limit();
}

double get_komi() {
    return active_komi();
}

// Input planes: own, enemy, last, ko, black, passed, legal, capture,
// genuine friendly atari escape (>=2 post-move libs), likely eye, >=2 immediate liberties.
void features(const Board& b, int8_t* x) {
    const FastBoard& fb = tls_cache.get(b);
    fb.extract_features(x, nullptr);
}

int is_legal_move(const Board& b, int a) {
    if (a < 0 || a > P || b.over()) return 0;
    if (a == P) return 1;
    const FastBoard& fb = tls_cache.get(b);
    return fb.is_legal(a) ? 1 : 0;
}

void legal_mask(const Board& b, int8_t* out) {
    if (b.over()) {
        std::memset(out, 0, P);
        return;
    }
    const FastBoard& fb = tls_cache.get(b);
    for (int a = 0; a < P; ++a) {
        out[a] = fb.is_legal(a) ? 1 : 0;
    }
}

void ladder_dead_mask(const Board& b, int8_t* out) {
    std::memset(out, 0, P);
    if (b.over()) return;
    const FastBoard& fb = tls_cache.get(b);
    int8_t dummy[PLANES * P];
    uint8_t tact[P];
    fb.extract_features(dummy, tact);
    for (int a = 0; a < P; ++a) {
        if (tact[a] & TACT_LADDER_DEAD) out[a] = 1;
    }
}

// Internal transition: callers validate moves first.
void advance(Board& b, int a) {
    const FastBoard& next = tls_cache.play_and_cache(b, a);
    next.to_board(b);
}

double area_score(const Board& b, int8_t* owner) {
    const FastBoard& fb = tls_cache.get(b);
    return fb.area_score(owner);
}

double margin(const Board& b) {
    return area_score(b, nullptr);
}

// Validate and replay an entire move sequence incrementally in one C++ call.
// Returns 1 on success, 0 on illegal move. Optionally writes legal mask (P bytes).
int replay_moves(const int* moves, int count, Board* out_board, int8_t* out_legal) {
    if (count < 0 || count > LIMIT) return 0;
    FastBoard fb;
    fb.reset();
    for (int i = 0; i < count; ++i) {
        int a = moves[i];
        if (!fb.is_legal(a)) return 0;
        fb.play(a);
    }
    fb.to_board(*out_board);
    if (out_legal) {
        if (fb.over()) {
            std::memset(out_legal, 0, P);
        } else {
            for (int a = 0; a < P; ++a) {
                out_legal[a] = fb.is_legal(a) ? 1 : 0;
            }
        }
    }
    return 1;
}

}  // extern "C"
