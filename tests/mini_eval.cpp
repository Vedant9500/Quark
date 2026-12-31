// Regression checks for Mini's king-relative, threat-aware network.
#ifndef NNUE_HIDDEN
#include "../nnue/mini/mini_meta.h"
#endif
#include "../nnue/mini_eval.h"
#include <cassert>
#include <fstream>
#include <iterator>

// Reference the untransposed L1 weights and sum the individual threat
// rows. This path is independent of both SIMD and the lookup tables.
static int reference(const nnue::Acc& acc, int stm, unsigned flags, const uint8_t* rows) {
    const auto& net = nnue::NET;
    int dots[NNUE_L1]{};
    for (int p = 0; p < 2; ++p) {
        int c = stm ^ p;
        for (int j = 0; j < NNUE_HIDDEN; ++j) {
            int value = NNUE_EXT_DIV * acc.v[c][j];
            for (unsigned mask = flags; mask; mask &= mask - 1) {
                int row = __builtin_ctz(mask) ^ (8 * c);
                int i = row * NNUE_HIDDEN + j;
                value += ((rows[i / 2] >> (4 * (i & 1))) & 15) - 8;
            }
            constexpr int shift = NNUE_S_SHIFT + (NNUE_EXT_DIV == 4 ? 2 : NNUE_EXT_DIV == 2 ? 1 : 0);
            int x = std::clamp(net.b_ft_q[j] + ((value * net.s_q[j] + (1 << (shift - 1))) >> shift), 0, 256);
            for (int k = 0; k < NNUE_L1; ++k)
                dots[k] += std::min(255, x * x >> 8) * net.l1_w_q[(p * NNUE_HIDDEN + j) * NNUE_L1 + k];
        }
    }
    int bucket = std::clamp((acc.pc - 2) / (32 / NNUE_BUCKETS), 0, NNUE_BUCKETS - 1);
    int64_t sum = net.out_b_q[bucket];
    for (int k = 0; k < NNUE_L1; ++k) {
        int64_t d = int64_t(dots[k]) + net.l1_b_q[k];
        int64_t y = std::clamp<int64_t>((d * net.l1_s_q + 32768) >> 16, 0, 256);
        sum += y * y * net.w_out_q[bucket * NNUE_L1 + k];
    }
    return int((sum * net.hdr.out_mul) >> 32);
}

int main(int argc, char** argv) {
    assert(argc == 2);
    std::ifstream input(argv[1], std::ios::binary);
    std::vector<uint8_t> data(std::istreambuf_iterator<char>(input), {});
    assert(data.size() == NNUE_NET_RAW_BYTES);
    assert(!nnue::load_bytes(data.data(), data.size() - 1));
    data[5] ^= 32;
    assert(!nnue::load_bytes(data.data(), data.size()));
    data[5] ^= 32;
    assert(nnue::load_bytes(data.data(), data.size()));

    // Check the four lookup tables against direct sums of the final 32 rows.
    const auto rows = data.data() + data.size() - 16 * NNUE_HIDDEN;
    for (int c = 0; c < 4; ++c)
        for (int mask = 0; mask < 256; ++mask)
            for (int j = 0; j < NNUE_HIDDEN; ++j) {
                int sum = 0;
                for (int bit = 0; bit < 8; ++bit) {
                    if (!(mask & (1 << bit))) continue;
                    int k = (8 * c + bit) * NNUE_HIDDEN + j;
                    sum += ((rows[k / 2] >> (4 * (k % 2))) & 15) - 8;
                }
                assert(nnue::threat_sum[c][mask][j] == sum);
            }

    // Both kings cross d/e and return. An update to one perspective must
    // preserve the piece count and the other side's incremental state.
    uint8_t board[64];
    std::fill_n(board, 64, 12);
    board[4] = 10;
    board[60] = 11;
    board[12] = 0;
    board[41] = 3;
    board[55] = 1;
    nnue::Acc acc;
    nnue::refresh_from_board(board, acc);
    // Compare fused moves against a fresh accumulator on both wings,
    // including captures, promotions and a king crossing the central files.
    auto test_move = [&](int from, int to, int piece) {
        auto after = acc;
        auto victim = board[to], mover = board[from];
        after.apply_piece(from, to, mover, piece, victim);
        board[from] = 12;
        board[to] = piece;
        if (mover >= 10 && ((from ^ to) & 4))
            nnue::refresh_side(after, mover & 1, board);
        nnue::Acc reference;
        nnue::refresh_from_board(board, reference);
        assert(after.pc == reference.pc);
        for (int c = 0; c < 2; ++c) {
            assert(after.mirror[c] == reference.mirror[c]);
            assert(after.v[c] == reference.v[c]);
        }
        board[from] = mover;
        board[to] = victim;
    };
    test_move(12, 20, 0);
    test_move(41, 26, 3);
    test_move(4, 3, 10);
    board[48] = 0;
    board[57] = 7;
    nnue::refresh_from_board(board, acc);
    test_move(48, 57, 8);
    test_move(48, 56, 2);
    test_move(41, 56, 3);
    board[48] = board[57] = 12;
    nnue::refresh_from_board(board, acc);
    for (int from : {4, 60, 3, 59}) {
        int to = from ^ 7, c = board[from] & 1;
        nnue::apply_piece(acc, c, 5, from, -1);
        nnue::apply_piece(acc, c, 5, to, 1);
        std::swap(board[from], board[to]);
        nnue::refresh_side(acc, c, board);
        nnue::Acc fresh;
        nnue::refresh_from_board(board, fresh);
        assert(acc.pc == 5);
        for (int side = 0; side < 2; ++side) {
            assert(acc.v[side] == fresh.v[side]);
            assert(acc.mirror[side] == fresh.mirror[side]);
        }
        // Horizontally reflecting the entire board must preserve both scores.
        uint8_t flipped[64];
        for (int i = 0; i < 64; ++i) flipped[i ^ 7] = board[i];
        nnue::refresh_from_board(flipped, fresh);
        for (unsigned mask : {0u, 0x55aa55aau, 0xff010001u, 0xffffffffu})
            for (int side = 0; side < 2; ++side)
                assert(nnue::evaluate(acc, side, mask) == nnue::evaluate(fresh, side, mask));
    }

    // Two groups of eight int4 weights can sum to -128 or +112.
    // Combining all four groups in byte lanes would overflow.
    for (int fill : {-1, 0, 255}) {
        if (fill >= 0) {
            std::fill(data.end() - 16 * NNUE_HIDDEN, data.end(), fill);
            assert(nnue::load_bytes(data.data(), data.size()));
        }
        for (unsigned i = 0; i < 256; ++i) {
            unsigned mask = i == 255 ? 0xffffffffu : i * 2654435761u;
            for (int side = 0; side < 2; ++side)
                assert(nnue::evaluate(acc, side, mask) == reference(acc, side, mask, rows));
        }
    }
}
