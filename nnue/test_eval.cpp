#include "mini_eval.h"
#include <cassert>

int main(int argc, char** argv) {
    assert(argc == 2 && nnue::load_file(argv[1]));
    // Failed loads must leave the active net intact.
    FILE* f = fopen(argv[1], "rb");
    fseek(f, 0, SEEK_END);
    std::vector<uint8_t> bytes(ftell(f));
    rewind(f);
    assert(fread(bytes.data(), 1, bytes.size(), f) == bytes.size());
    fclose(f);
    assert(!nnue::load_bytes(bytes.data(), bytes.size() - 1));
    bytes[5] ^= 2;
    assert(!nnue::load_bytes(bytes.data(), bytes.size()));

    uint8_t row[64], board[64];
    nnue::Acc acc;
    while (fread(row, 1, 64, stdin) == 64) {
        for (int side = 0; side < 2; ++side) {
            for (int sq = 0; sq < 64; ++sq) {
                int p = row[sq] - 1;
                board[sq ^ (side * 56)] = p < 0 ? 12 : (p % 6) * 2 + ((p / 6) ^ side);
            }
            nnue::refresh_from_board(board, acc);
            int32_t cp = nnue::evaluate(acc, side);
            if (!side) fwrite(&cp, sizeof(cp), 1, stdout);
            for (int sq = 0; sq < 64; ++sq) {
                if (board[sq] == 12) continue;
                int piece = board[sq];
                nnue::apply_piece(acc, piece & 1, piece / 2, sq, -1);
                board[sq] = 12;
                nnue::Acc fresh;
                nnue::refresh_from_board(board, fresh);
                assert(fresh.v[0] == acc.v[0] && fresh.v[1] == acc.v[1]);
                assert(fresh.base_white == acc.base_white);
                nnue::apply_piece(acc, piece & 1, piece / 2, sq, 1);
                board[sq] = piece;
                assert(nnue::evaluate(acc, side) == cp);
            }
            if (side) {
                // Both absolute colors must reproduce the canonical score.
                nnue::Acc canonical;
                canonical.reset();
                for (int sq = 0; sq < 64; ++sq)
                    if (row[sq]) nnue::apply_piece(canonical, row[sq] > 6, (row[sq]-1) % 6, sq, 1);
                assert(nnue::evaluate(canonical, 0) == cp);
            }
        }
    }
}
