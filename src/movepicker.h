// The searched prefix of moves is reused for history updates. The active
// stage grows from the front, while losing captures wait at the back.
struct MovePicker {
    static constexpr int capacity = MAX_MOVE + 1;
    enum Stage { Hash, Captures, GoodCaptures, Quiets, LosingCaptures };
    Stage stage = Hash;
    int hash_move, end = 0, bad = capacity;
    bool all;
    i32 *moves, *scores;

    MovePicker(int tt_move, bool full, i32* list, i32* values)
        : hash_move(tt_move), all(full), moves(list), scores(values) {}

    void skip_quiets() {
        // Captures were pushed in decreasing score order, from the back.
        reverse(moves + bad, moves + capacity);
        stage = LosingCaptures;
    }

    [[gnu::always_inline]] bool next(Board& board, auto& worker, int ply, int i) {
        if (stage == Hash) {
            stage = Captures;
            if (hash_move && (all || !board.quiet(hash_move)) && board.pseudo_legal(hash_move)) {
                moves[i] = hash_move;
                scores[i] = 100000000;
                return true;
            }
        }
        if (stage == Captures) {
            stage = GoodCaptures;
            end = i + board.movegen(moves + i, FALSE);
            for (int k = i; k < end; ++k) {
                int move = moves[k], to = move_to(move), piece = board.board[move_from(move)];
                int victim = board.board[to] / 2 % TYPE_NONE;
                scores[k] = VALUE[victim] * 16 + worker.nhist[victim][piece][to];
            }
        }
        if (stage == GoodCaptures) {
            while (i < end) {
                select(i);
                int move = moves[i];
                if (move != hash_move && board.see(move, 0)) {
                    scores[i] += 10000000;
                    return true;
                }
                discard(i);
                if (move != hash_move) moves[--bad] = move;
            }
            if (!all) return false; // Quiescence outside check skips losing captures.

            stage = Quiets;
            end = i + board.movegen(moves + i, Board::QUIETS);
#ifdef OB_FULL_NNUE
            u64 checks[6]{};
            if (worker.cur_tactical && (worker.cur_depth || board.checkers)) {
                u64 king = board.colors[!board.stm] & board.pieces[KING], occ = board.colors[0] | board.colors[1];
                checks[KNIGHT] = attack(king, occ, KNIGHT);
                checks[BISHOP] = attack(king, occ, BISHOP);
                checks[ROOK] = attack(king, occ, ROOK);
                checks[QUEEN] = checks[BISHOP] | checks[ROOK];
            }
#endif
            for (int k = i; k < end; ++k) {
                int move = moves[k], to = move_to(move), piece = board.board[move_from(move)];
#ifdef OB_FULL_NNUE
                scores[k] = (14 * worker.history_full(board, move, worker.cur_danger)
                          + 10 * worker.stack_conthist[ply][0][piece][to]
                          + 17 * worker.stack_conthist[ply + 2][0][piece][to]
                          + 26 * worker.stack_conthist[ply + 3][0][piece][to]) / 10
                          + 4800 * (worker.cur_tactical && (worker.cur_depth || board.checkers) &&
                              (checks[piece / 2] >> to & 1) &&
                              (!(worker.cur_danger >> to & 1) || board.see(move, 0)));
#else
                scores[k] = worker.qhist[board.stm][move & 4095]
                          + worker.stack_conthist[ply][0][piece][to]
                          + 2.1 * worker.stack_conthist[ply + 2][0][piece][to]
                          + 2.2 * worker.stack_conthist[ply + 3][0][piece][to];
#endif
            }
        }
        if (stage == Quiets) {
            while (i < end) {
                select(i);
                if (moves[i] != hash_move) return true;
                discard(i);
            }
            skip_quiets();
        }
        if (bad == capacity) return false;
        moves[i] = moves[bad++];
        scores[i] = -10000000;
        return true;
    }

    void discard(int i) {
        --end;
        moves[i] = moves[end];
        scores[i] = scores[end];
    }

    void select(int i) {
        int best = i;
        for (int k = i + 1; k < end; ++k)
            if (scores[k] > scores[best]) best = k;
        swap(moves[i], moves[best]);
        swap(scores[i], scores[best]);
    }
};
