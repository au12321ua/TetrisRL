// Shared C++ top-drop placement and settlement for tetr-ai.
#include "heuristic.hpp"

namespace heuristic {
Shape shapes[7][4];
int rotations[7];

static bool fits(const uint16_t* rows, int h, int w, const Shape& s, int y, int x) {
    if (x < 0 || x + s.width > w || y < 0 || y + s.height > h) return false;
    for (int r = 0; r < s.height; ++r) if (rows[y+r] & (s.mask[r] << x)) return false;
    return true;
}
bool spawn(const uint16_t* rows, int h, int w, int p, bool project) {
    if (p < 0 || p > 6) return false;
    const Shape& s = shapes[p][0];
    if (project) return s.width <= w;
    return fits(rows, h, w, s, 0, (w - s.width >= 0 ? (w - s.width) / 2 : -1));
}
int placements(const uint16_t* base, int h, int w, int piece, Placement* output, bool project) {
    int tops[WMAX]; std::fill(tops, tops+w, h);
    unsigned seen = 0, full = (1u << w) - 1;
    for (int r = 0; r < h; ++r) {
        unsigned fresh = base[r] & ~seen; seen |= fresh;
        while (fresh) { int c = __builtin_ctz(fresh); tops[c] = r; fresh &= fresh-1; }
        if (seen == full) break;
    }
    int n = 0;
    for (int rot = 0; rot < rotations[piece]; ++rot) {
        const Shape& s = shapes[piece][rot];
        for (int x = 0; x + s.width <= w; ++x) {
            int y = h; bool fallback = false;
            for (int c = 0; c < s.width; ++c) {
                if (!project && tops[x+c] <= s.top[c]) { fallback = true; break; }
                y = std::min(y, tops[x+c] - s.bottom[c] - 1);
            }
            if (fallback) {
                if (!fits(base, h, w, s, 0, x)) continue;
                y = 0; while (fits(base, h, w, s, y+1, x)) ++y;
            }
            if (y < 0 && !project) continue;
            Placement& q = output[n++]; q.rot = rot; q.x = x; q.y = y;
            q.terminal = false;
            uint16_t pre[HMAX]; std::copy(base, base+h, pre);
            for (int r = 0; r < s.height; ++r) if (y+r >= 0) pre[y+r] |= s.mask[r] << x;
            int write = h-1, cleared = 0;
            q.cleared_rows = 0;
            for (int r = h-1; r >= 0; --r) {
                if (pre[r] == full) {
                    ++cleared;
                    q.cleared_rows |= uint32_t(1) << r;
                } else {
                    q.rows[write--] = pre[r];
                }
            }
            while (write >= 0) q.rows[write--] = 0;
            for (int r = 0; r < s.height && y+r < 0; ++r) {
                int dest = y+r+cleared;
                if (dest < 0) q.terminal = true;
                else q.rows[dest] |= s.mask[r] << x;
            }
            q.reward = cleared;
        }
    }
    return n;
}
}  // namespace heuristic

extern "C" void initialize_heuristic_shapes(const int* counts, const int* data) {
    using namespace heuristic;
    for (int p=0;p<7;++p) {
        rotations[p] = counts[p];
        for (int r=0;r<counts[p];++r) {
            const int* v = data + (p*4+r)*14;
            Shape& s = shapes[p][r]; s.height=v[0];s.width=v[1];
            for(int j=0;j<4;++j) {s.mask[j]=v[2+j];s.top[j]=v[6+j];s.bottom[j]=v[10+j];}
        }
    }
}
