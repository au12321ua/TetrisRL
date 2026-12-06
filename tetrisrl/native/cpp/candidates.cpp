// 原始棋盘 FVI 的批量候选生成：给定多个棋盘与当前块，按 Python board_candidates 的顺序
// （朝向升序、列升序）列出全部顶部直落落点，写出三个位行平面（消行后、消行前、方块）与消行数。
// 只读取棋盘和当前块。高 1..32、宽 1..16。
#include <cstdint>
#include <cstring>

namespace {

constexpr int MAX_HEIGHT = 32;

struct Shape {
    int height, width, mask[4];
};
Shape shapes[7][4];
int rotations[7];

bool fits(const uint16_t* rows, int height, int width, const Shape& s, int y, int x, bool project) {
    if (x < 0 || x + s.width > width || y < (project ? -4 : 0) || y + s.height > height) return false;
    for (int i = 0; i < s.height; ++i)
        if (y + i >= 0 && (rows[y + i] & (s.mask[i] << x))) return false;
    return true;
}

}  // namespace

extern "C" void initialize_candidate_shapes(const int* counts, const int* data) {
    for (int p = 0; p < 7; ++p) {
        rotations[p] = counts[p];
        for (int r = 0; r < counts[p]; ++r) {
            const int* v = data + (p * 4 + r) * 6;
            Shape& s = shapes[p][r];
            s.height = v[0];
            s.width = v[1];
            for (int i = 0; i < 4; ++i) s.mask[i] = v[2 + i];
        }
    }
}

// rows: count×height 位行；pieces: count 个当前块（-1 表示该局已结束，没有候选）。
// 输出：planes capacity×3×height，actions capacity×2（rot, x），lines capacity，group_counts count。
// 返回候选总数；容量不足返回 -1，参数无效返回 -2。
extern "C" int board_candidates_batch(const uint16_t* rows, const int32_t* pieces, int count, int height,
                                      int width, int capacity, int project, uint16_t* planes, int32_t* actions,
                                      int32_t* lines, int32_t* group_counts, int32_t* terminal) {
    if (height < 1 || height > MAX_HEIGHT || width < 1 || width > 16 || count < 0) return -2;
    const uint16_t full = static_cast<uint16_t>((1u << width) - 1);
    int total = 0;
    for (int g = 0; g < count; ++g) {
        const uint16_t* board = rows + static_cast<long>(g) * height;
        const int piece = pieces[g];
        int made = 0;
        if (piece >= 0) {
            if (piece > 6) return -2;
            for (int rot = 0; rot < rotations[piece]; ++rot) {
                const Shape& s = shapes[piece][rot];
                for (int x = 0; x + s.width <= width; ++x) {
                    // 顶部直落：从第 0 行开始逐格下移，第 0 行放不下则该落点不合法。
                    int y = project ? -4 : 0;
                    if (!fits(board, height, width, s, y, x, project)) continue;
                    while (fits(board, height, width, s, y + 1, x, project)) ++y;
                    if (total >= capacity) return -1;
                    uint16_t* post = planes + static_cast<long>(total) * 3 * height;
                    uint16_t* pre = post + height;
                    uint16_t* placed = pre + height;
                    std::memcpy(pre, board, sizeof(uint16_t) * height);
                    std::memset(placed, 0, sizeof(uint16_t) * height);
                    for (int i = 0; i < s.height; ++i) {
                        const uint16_t m = static_cast<uint16_t>(s.mask[i] << x);
                        if (y + i >= 0) {
                            pre[y + i] |= m;
                            placed[y + i] = m;
                        }
                    }
                    // 消行：保留非满行并下沉，顶部补空行
                    int write = height - 1, cleared = 0;
                    for (int r = height - 1; r >= 0; --r) {
                        if (pre[r] == full) {
                            ++cleared;
                        } else {
                            post[write--] = pre[r];
                        }
                    }
                    while (write >= 0) post[write--] = 0;
                    terminal[total] = 0;
                    for (int i = 0; i < s.height && y + i < 0; ++i) {
                        int dest = y + i + cleared;
                        if (dest < 0) terminal[total] = 1;
                        else post[dest] |= static_cast<uint16_t>(s.mask[i] << x);
                    }
                    actions[2 * total] = rot;
                    actions[2 * total + 1] = x;
                    lines[total] = cleared;
                    ++total;
                    ++made;
                }
            }
        }
        group_counts[g] = made;
    }
    return total;
}
