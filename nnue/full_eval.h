#pragma once

#include "mini_eval.h"

#ifndef LAZY_MARGIN
#define LAZY_MARGIN 250
#endif

namespace nnue {

// The network is immutable during play. Each worker owns a stack, independent
// of Board copies for legality checks, move generation and perft.
struct SearchStack {
    struct Frame {
        Acc acc;
        const Board* parent;
        int move;
    };
    Frame frames[STACK_SIZE];

    void reset(const Board& root) {
        refresh_from_board(root.board, frames[0].acc);
        frames[0].parent = nullptr;
    }

    // Defer even the weight reads until a node survives the TT and draw tests.
    // The parent Board lives in the caller's search frame until we return.
    void push(int ply, const Board& parent, int move) {
        frames[ply].parent = &parent;
        frames[ply].move = move;
    }

    const Acc& get(int ply) {
        Frame& f = frames[ply];
        if (f.parent) {
            const Acc& prev = get(ply - 1);
            if (f.move) update(f.acc, prev, *f.parent, f.move);
            else f.acc = prev; // Null moves only swap the perspective.
            f.parent = nullptr;
        }
        return f.acc;
    }

    static void update(Acc& dst, const Acc& src, const Board& parent, int move) {
        const int from = move_from(move), to = move_to(move);
        const int piece = parent.board[from];
        const int placed = move_promo(move) ? move_promo(move) * 2 + parent.stm : piece;
        const int captured_sq = piece < WHITE_KNIGHT && to == parent.enpassant ? to ^ 8 : to;
        const int victim = parent.board[captured_sq];
        dst.base_white = src.base_white;
        dst.pc = int8_t(src.pc - (victim < PIECE_NONE));
        for (int side = 0; side < 2; ++side) {
            auto feature = [side](int p, int sq) { return feat_idx(p & 1, p / 2, sq, side); };
            const int removed = feature(piece, from);
            const int added = feature(placed, to);
            const int captured = victim < PIECE_NONE ? feature(victim, captured_sq) : -1;
            if (NET.hdr.flags & 1) {
                int half = NET.hdr.num_inputs / 2;
                auto base = [half](int i) { return i >= 0 && i < half ? NET.base_half[i] : 0; };
                dst.base_white += (side ? -1 : 1) * (base(added) - base(removed) - base(captured));
            }
            // One pass over the parent and one store per lane, including captures.
            const auto* sub = NET.w_ft.data() + removed * NNUE_HIDDEN;
            const auto* add = NET.w_ft.data() + added * NNUE_HIDDEN;
            const auto* prev = src.v[side].data();
            auto* __restrict out = dst.v[side].data();
            if (captured >= 0) {
                const auto* cap = NET.w_ft.data() + captured * NNUE_HIDDEN;
                for (int j = 0; j < NNUE_HIDDEN; ++j)
                    out[j] = prev[j] + add[j] - sub[j] - cap[j];
            } else {
                for (int j = 0; j < NNUE_HIDDEN; ++j)
                    out[j] = prev[j] + add[j] - sub[j];
            }
        }
        if (piece >= WHITE_KING && std::abs(to - from) == 2) {
            apply_piece(dst, parent.stm, ROOK, to + (to > from ? 1 : -2), -1);
            apply_piece(dst, parent.stm, ROOK, (from + to) / 2, 1);
        }
    }

    int score(int ply, int side) {
        return evaluate(get(ply), side);
    }

    int search_eval(int ply, const Board& board, int alpha, int beta, int depth) {
#ifdef NNUE_ONLY
        return score(ply, board.stm);
#else
        int nnue = score(ply, board.stm);
#ifdef QS_CHEAP
        // Qsearch runs on pure NNUE; main search keeps the full blend.
        if (!depth) return nnue;
#endif
#ifdef LAZY_HCE
        // Skip the expensive HCE terms when NNUE alone decides the window.
        if (nnue <= alpha - LAZY_MARGIN || nnue >= beta + LAZY_MARGIN) return nnue;
#endif
        // Combine the two raw scores before applying correction history once.
        return (board.eval() + nnue) / 2;
#endif
    }
};

} // namespace nnue
