// tetr-ai V2.0 当前块评分的原生移植。
// https://github.com/misakamm/tetr-ai/tree/b336d5dc36f957d0e20613bcc286cd8efc21f906
//
// MIT License
//
// Copyright (c) 2026 御坂美琴
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "heuristic.hpp"

#include <array>
#include <cstdlib>
#include <tuple>

namespace {
using namespace heuristic;

constexpr int WIDTH = 10;
constexpr unsigned FULL = (1u << WIDTH) - 1;
constexpr int DIFF_RANGE = 2 * HMAX + 1;
constexpr unsigned X0 = (1u << 0) | (1u << 9);
constexpr unsigned X1 = (1u << 1) | (1u << 8);
constexpr unsigned X2 = (1u << 2) | (1u << 7);

enum Component {
    LH4, RowsCleared, RowTransitions, ColTransitions, Holes, X0Holes, X1Holes, X2Holes,
    HoleDepth, WellScore, ShapeAdaptability, ComponentCount,
};
using Components = std::array<int64_t, ComponentCount>;
constexpr Components WEIGHTS = {
    15 * 67, 60 * 86, -60 * 100, -60 * 95, -60 * 401, -90 * 88,
    -60 * 88, -60 * 88, -60 * 75, -6, 10 * 117,
};

struct ShapeInfo {
    int original_min_x;
    int row_sum;
};
ShapeInfo shape_info[7][4];

// 每个字节保存一种方块的匹配数。宽 10 下共 17 个窗口，相加不会跨字节进位。
uint64_t single_patterns[DIFF_RANGE];
uint64_t pair_patterns[DIFF_RANGE][DIFF_RANGE];

constexpr auto make_well_scores() {
    std::array<std::array<int64_t, HMAX + 1>, 4> tables{};
    constexpr int deep_scores[] = {5330, 4890, 4890, 4010};
    for (int distance = 0; distance < 4; ++distance) {
        tables[distance][1] = 352;
        tables[distance][2] = 1760;
        for (int depth = 3; depth <= HMAX; ++depth) {
            tables[distance][depth] = 990 + (depth - 2) * deep_scores[distance];
        }
    }
    return tables;
}
constexpr auto WELL_SCORES = make_well_scores();

int64_t adaptability(const int* heights) {
    uint64_t matches = 0;
    int previous_diff = heights[1] - heights[0] + HMAX;
    matches += single_patterns[previous_diff];
    for (int c = 2; c < WIDTH; ++c) {
        int diff = heights[c] - heights[c - 1] + HMAX;
        matches += single_patterns[diff] + pair_patterns[previous_diff][diff];
        previous_diff = diff;
    }
    int64_t total = 0;
    for (int p = 1; p < 7; ++p) {
        unsigned count = matches & 0xff;
        total += count == 0 ? 0 : (count == 1 ? 4 : 6);
        matches >>= 8;
    }
    return total;
}

Components components(const Placement& q, int piece, int h) {
    Components f{};
    f[LH4] = 4 * int64_t(q.y) + shape_info[piece][q.rot].row_sum;
    f[RowsCleared] = q.reward;

    int heights[WIDTH] = {};
    unsigned previous = 0, seen = 0, first_holes = 0;
    for (int r = 0; r < h; ++r) {
        const unsigned row = q.rows[r];
        f[RowTransitions] += __builtin_popcount(((row << 1) | 1) ^ (row | (1u << WIDTH)));
        f[ColTransitions] += __builtin_popcount(previous ^ row);
        previous = row;
        const unsigned holes = seen & ~row;
        if (holes) {
            f[Holes] += __builtin_popcount(holes);
            f[X0Holes] += __builtin_popcount(holes & X0);
            f[X1Holes] += __builtin_popcount(holes & X1);
            f[X2Holes] += __builtin_popcount(holes & X2);
            if (!first_holes) first_holes = holes;
        }
        for (unsigned fresh = row & ~seen; fresh; fresh &= fresh - 1)
            heights[__builtin_ctz(fresh)] = h - r;
        seen |= row;
    }
    f[ColTransitions] += __builtin_popcount(FULL ^ previous);
    for (; first_holes; first_holes &= first_holes - 1)
        f[HoleDepth] = std::max(f[HoleDepth], int64_t(heights[__builtin_ctz(first_holes)]));

    int64_t well_sum = 0, deepest_well_score = 0;
    for (int c = 0; c < WIDTH; ++c) {
        const int left = c ? heights[c - 1] : h;
        const int right = c + 1 < WIDTH ? heights[c + 1] : h;
        const int depth = std::min(left, right) - heights[c];
        if (depth > 0) {
            const int distance = std::min({c, WIDTH - 1 - c, 3});
            const int64_t well_score = WELL_SCORES[distance][depth];
            well_sum += well_score;
            deepest_well_score = std::max(deepest_well_score, well_score);
        }
    }
    f[WellScore] = 2 * well_sum - deepest_well_score;
    f[ShapeAdaptability] = adaptability(heights);
    return f;
}

int64_t score(const Components& f) {
    int64_t total = 0;
    for (int i = 0; i < ComponentCount; ++i) total += f[i] * WEIGHTS[i];
    return total;
}

auto selection_key(const Placement& q, int piece, int h) {
    const int center_bias = std::abs(2 * q.x + shapes[piece][q.rot].width - WIDTH);
    const int original_x = q.x - shape_info[piece][q.rot].original_min_x;
    return std::tuple{q.terminal, -score(components(q, piece, h)), center_bias, original_x, q.rot};
}

int choose_tetrai(const Placement* candidates, int n, int piece, int h) {
    int best = 0;
    auto best_key = selection_key(candidates[0], piece, h);
    for (int i = 1; i < n; ++i) {
        const Placement& q = candidates[i];
        if (q.terminal && !std::get<0>(best_key)) continue;
        const auto key = selection_key(q, piece, h);
        if (key < best_key) {
            best = i;
            best_key = key;
        }
    }
    return best;
}

bool valid(int h, int w) { return h >= 1 && h <= HMAX && w == WIDTH; }
}  // namespace

extern "C" void initialize_tetrai(const int32_t* original_min_x) {
    for (int p = 0; p < 7; ++p) {
        for (int rot = 0; rot < rotations[p]; ++rot) {
            const Shape& shape = shapes[p][rot];
            ShapeInfo& info = shape_info[p][rot];
            info = {original_min_x[p * 4 + rot], 0};
            for (int r = 0; r < shape.height; ++r)
                info.row_sum += r * __builtin_popcount(unsigned(shape.mask[r]));
            if (p == 0 || shape.width < 2) continue;
            const int first = shape.bottom[1] - shape.bottom[0];
            const uint64_t bit = uint64_t(1) << (8 * (p - 1));
            for (int sign : {-1, 1}) {
                const int a = HMAX + sign * first;
                if (shape.width == 2) {
                    single_patterns[a] |= bit;
                } else {
                    const int second = shape.bottom[2] - shape.bottom[1];
                    pair_patterns[a][HMAX + sign * second] |= bit;
                }
            }
        }
    }
}

// 测试可逐块核对实际查表成员。返回位号使用本项目方块 ID。
extern "C" unsigned tetrai_pattern_mask(int length, int a, int b) {
    if (a < -HMAX || a > HMAX || b < -HMAX || b > HMAX || (length != 1 && length != 2)) return 0;
    uint64_t entry = length == 1 ? single_patterns[a + HMAX] : pair_patterns[a + HMAX][b + HMAX];
    unsigned mask = 0;
    for (int p = 1; p < 7; ++p) {
        mask |= unsigned(entry & 1) << p;
        entry >>= 8;
    }
    return mask;
}

extern "C" int tetrai_candidates(const uint16_t* rows, int h, int w, int piece,
                                 int32_t* coordinates, uint16_t* posts, int32_t* outcomes,
                                 int64_t* scores) {
    if (!valid(h, w) || piece < 0 || piece > 6) return -1;
    Placement candidates[4 * WIDTH];
    const int n = placements(rows, h, w, piece, candidates, true);
    for (int i = 0; i < n; ++i) {
        const Placement& q = candidates[i];
        coordinates[3 * i] = q.rot;
        coordinates[3 * i + 1] = q.x;
        coordinates[3 * i + 2] = q.y;
        std::copy(q.rows, q.rows + h, posts + i * h);
        outcomes[2 * i] = q.reward;
        outcomes[2 * i + 1] = q.terminal;
        const Components f = components(q, piece, h);
        int64_t* dest = scores + i * (ComponentCount + 1);
        std::copy(f.begin(), f.end(), dest);
        dest[ComponentCount] = score(f);
    }
    return n;
}

extern "C" int tetrai_run(uint16_t* rows, int h, int w, const int32_t* pieces, int count,
                          int64_t* stats, int32_t* trace, int64_t* peak) {
    if (!valid(h, w)) return -1;
    return run(rows, h, w, pieces, count, stats, trace, true, peak,
               [h](const Placement* candidates, int n, int piece) {
                   return choose_tetrai(candidates, n, piece, h);
               });
}

extern "C" int tetrai_step_batch(uint16_t* rows, const int32_t* pieces, int boards, int h,
                                 uint8_t* terminal) {
    if (!valid(h, WIDTH) || boards < 0) return -1;
    Placement candidates[4 * WIDTH];
    for (int b = 0; b < boards; ++b) {
        const int piece = pieces[b];
        if (piece < 0 || piece >= 7) return -1;
        uint16_t* board = rows + b * h;
        const int n = placements(board, h, WIDTH, piece, candidates, true);
        if (n == 0) return -1;
        const Placement& q = candidates[choose_tetrai(candidates, n, piece, h)];
        std::copy_n(q.rows, h, board);
        terminal[b] = q.terminal;
    }
    return 0;
}

// Indices are local to one piece, in the same rotation/column order as board_candidates_batch.
extern "C" int tetrai_top8(const uint16_t* rows, int boards, int h, uint8_t* out) {
    if (!valid(h, WIDTH) || boards < 0) return -1;
    for (int b = 0; b < boards; ++b) {
        for (int p = 0; p < 7; ++p) {
            Placement choices[4 * WIDTH];
            const int n = placements(rows + b * h, h, WIDTH, p, choices, true);
            if (n < 8) return -1;
            decltype(selection_key(choices[0], p, h)) keys[4 * WIDTH];
            uint8_t indices[4 * WIDTH];
            for (int j = 0; j < n; ++j) {
                indices[j] = j;
                keys[j] = selection_key(choices[j], p, h);
            }
            std::partial_sort(indices, indices + 8, indices + n,
                              [&keys](int i, int j) { return keys[i] < keys[j]; });
            std::copy_n(indices, 8, out + (b * 7 + p) * 8);
        }
    }
    return 0;
}

// Rank all seven pieces for the sampler. The player sees only the chosen piece.
extern "C" int tetrai_piece_order(const uint16_t* rows, int boards, int h, uint8_t* out) {
    if (!valid(h, WIDTH) || boards < 0) return -1;
    for (int i = 0; i < boards; ++i) {
        std::array<std::tuple<bool, int64_t, int>, 7> keys;
        for (int p = 0; p < 7; ++p) {
            Placement moves[4 * WIDTH];
            const int n = placements(rows + i * h, h, WIDTH, p, moves, true);
            bool dead = true;
            int64_t best = INT64_MIN;
            for (int j = 0; j < n; ++j) {
                if (moves[j].terminal && !dead) continue;
                const int64_t value = score(components(moves[j], p, h));
                if (moves[j].terminal < dead || value > best) {
                    dead = moves[j].terminal;
                    best = value;
                }
            }
            keys[p] = {dead, -best, p};
        }
        std::sort(keys.begin(), keys.end());
        for (int k = 0; k < 7; ++k) out[7*i+k] = std::get<2>(keys[k]);
    }
    return 0;
}
