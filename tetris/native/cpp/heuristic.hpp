#pragma once

#include <algorithm>
#include <cstdint>

namespace heuristic {

constexpr int HMAX = 32;
constexpr int WMAX = 16;

struct Shape {
    int height, width, mask[4], top[4], bottom[4];
};

struct Placement {
    int rot, x, y, reward;
    bool terminal;
    uint16_t rows[HMAX];
    uint32_t cleared_rows;
};

extern Shape shapes[7][4];
extern int rotations[7];

bool spawn(const uint16_t* rows, int h, int w, int piece, bool project);
int placements(const uint16_t* base, int h, int w, int piece, Placement* output, bool project);

// pieces 有 count+1 项，依次为当前块和每次锁定后的来块。
// chooser 只收到本步当前块及其所有落点。
template <class Choose>
int run(uint16_t* rows, int h, int w, const int32_t* pieces, int count,
        int64_t* stats, int32_t* trace, bool project, int64_t* peak, Choose choose) {
    if (count < 0) return -1;
    std::fill(stats, stats + 9, 0);
    if (peak) *peak = -1;
    if (!spawn(rows, h, w, pieces[0], project)) {
        stats[2] = 1;
        stats[7] = 1;
        return 0;
    }
    Placement candidates[4 * WMAX];
    for (int i = 0; i < count; ++i) {
        const int piece = pieces[i];
        const int n = placements(rows, h, w, piece, candidates, project);
        if (!n) {
            stats[2] = 1;
            break;
        }
        const Placement& q = candidates[choose(candidates, n, piece)];
        std::copy(q.rows, q.rows + h, rows);
        ++stats[0];
        stats[1] += q.reward;
        // 即使这块越界终止，也把消行后的可见堆叠计入峰值。
        if (peak) {
            int top = 0;
            while (top < h && !rows[top]) ++top;
            *peak = std::max(*peak, int64_t(h - top));
        }
        stats[3] = q.rot;
        stats[4] = q.x;
        stats[5] = q.y;
        stats[6] = piece;
        stats[8] = q.reward;
        if (trace) {
            trace[3 * i] = q.rot;
            trace[3 * i + 1] = q.x;
            trace[3 * i + 2] = q.reward;
        }
        if (q.terminal) {
            stats[2] = 1;
            stats[7] = 2;
            break;
        }
        if (!spawn(rows, h, w, pieces[i + 1], project)) {
            stats[2] = 1;
            stats[7] = 1;
            break;
        }
    }
    return 0;
}

}  // namespace heuristic
