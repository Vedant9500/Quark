// Regression checks for Mini's king-relative, threat-aware network.
#include "../nnue/mini/mini_meta.h"
#include "../nnue/mini_eval.h"
#include <cassert>
#include <fstream>
#include <iterator>

int main(int argc, char** argv) {
    assert(argc == 2);
    std::ifstream input(argv[1], std::ios::binary);
    std::vector<uint8_t> data(std::istreambuf_iterator<char>(input), {});
    assert(data.size() == NNUE_NET_RAW_BYTES);
    assert(!nnue::load_bytes(data.data(), data.size() - 1));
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
}
