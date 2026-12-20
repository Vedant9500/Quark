// Run with initialized attack tables and Zobrist keys in both builds.
int regression_tests() {
#ifdef OB_FULL
    auto position = [](string text) {
        Board board;
        istringstream input(text);
        board.from_fen(input);
        return board;
    };

    // Compare a double push, an explicit FEN target and an omitted target.
    // A pinned candidate must not hide a second, legal capture.
    auto check_ep = [&](string before, string after, int from, int to, string target, bool legal) {
        Board played = position(before + " - 0 1");
        Board fen = position(after + target + " 0 1");
        Board none = position(after + "- 0 1");
        return !played.make(move_make(from, to)) && played.hash == fen.hash &&
               played.enpassant == fen.enpassant && (fen.enpassant != SQUARE_NONE) == legal &&
               (fen.hash != none.hash) == legal;
    };
    if (!check_ep("k7/8/8/8/8/8/4P3/4K3 w -", "k7/8/8/8/4P3/8/8/4K3 b - ", E2, E4, "e3", false) ||
        !check_ep("k7/8/8/8/3p4/8/4P3/4K3 w -", "k7/8/8/8/3pP3/8/8/4K3 b - ", E2, E4, "e3", true) ||
        !check_ep("k7/3p4/8/2K1P2r/8/8/8/8 b -", "k7/8/8/2KpP2r/8/8/8/8 w - ", D7, D5, "d6", false) ||
        !check_ep("k1r5/3p4/8/2P1P3/8/8/8/2K5 b -", "k1r5/8/8/2PpP3/8/8/8/2K5 w - ", D7, D5, "d6", true)) {
        cerr << "En passant hash disagrees with legal captures\n";
        return 1;
    }

    // Two knights can reach mate with cooperation. Opposite-colored bishops
    // and a bishop plus knight also have mating positions.
    for (auto [rank, dead] : {pair{"K7", true}, {"KN6", true}, {"KB6", true},
                              {"KB1b4", true}, {"KBB5", false}, {"KNN5", false},
                              {"KBN5", false}, {"KR6", false}})
        if (position(string("7k/8/8/8/8/8/8/") + rank + " w - - 0 1").insufficient_material() != dead) {
            cerr << "Wrong material draw for " << rank << '\n';
            return 1;
        }

    // A pawn push threatening the king and a direct pawn check used to read
    // the first coefficient from the next packed table.
    if (position("7k/8/8/8/8/3p4/8/4K3 w - - 0 1").eval() != -121 ||
        position("7k/8/8/8/8/8/3p4/4K3 w - - 0 1").eval() != -187) {
        cerr << "Unexpected king threat evaluation\n";
        return 1;
    }

#ifdef OB_NNUE
    auto stack = make_unique<nnue::SearchStack>();
    auto matches = [&](const Board& board, int ply) {
        nnue::Acc ref;
        nnue::refresh_from_board(board.board, ref);
        const auto& cached = stack->get(ply);
        return cached.v[0] == ref.v[0] && cached.v[1] == ref.v[1] &&
               cached.base_white == ref.base_white &&
               stack->score(ply, board.stm) == nnue::evaluate(ref, board.stm);
    };
#endif

    // Compare every stage with the full generator. Try each move as the
    // hash move, including underpromotions, castling and check evasions.
    auto worker = make_unique<Thread>();
    fill_n(worker->stack_conthist, 4, &worker->conthist[0][0]);
    for (auto fen : {"r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
                     "bn6/kpP5/p7/2K5/8/8/8/8 w - - 0 1",
                     "4k3/8/8/8/8/8/6p1/4K2R b - - 0 1",
                     "k7/8/8/3pP3/4K3/8/8/8 w - d6 0 1",
                     "8/3p4/8/k6R/8/8/8/K7 b - - 0 1",
                     "k3r3/8/8/8/8/8/4p3/3QK3 w - - 0 1"}) {
        Board board = position(fen);
        int all[MAX_MOVE], list[MovePicker::capacity], scores[MovePicker::capacity];
        int count = board.movegen(all, TRUE);
#ifdef OB_NNUE
        stack->reset(board);
        for (int i = 0; i < count; ++i) {
            Board child = board;
            if (child.make(all[i])) continue;
            stack->push(1, board, all[i]);
            // Leave the parent pending, as happens when a move gives check.
            int replies[MAX_MOVE];
            int n = child.movegen(replies, TRUE);
            for (int j = 0; j < n; ++j) {
                Board grandchild = child;
                if (grandchild.make(replies[j])) continue;
                stack->push(2, child, replies[j]);
                if (!matches(grandchild, 2)) return 1;
            }
            if (!matches(child, 1) || !matches(board, 0)) return 1;
            stack->push(2, child, MOVE_NONE);
            Board passed = child;
            passed.stm ^= 1;
            if (!matches(passed, 2)) return 1;
        }
#endif
        sort(all, all + count);
        for (int k = -1; k < count; ++k) {
            int hash = k < 0 ? MOVE_NONE : all[k];
            MovePicker picker(hash, true, list, scores);
            int n = 0, stage = 0;
            while (n < MAX_MOVE && picker.next(board, *worker, 0, n)) {
                int m = list[n++];
                int next = m == hash ? 0 : board.quiet(m) ? 2 : board.see(m, 0) ? 1 : 3;
                if (next < stage || (n == 1 && hash && m != hash)) return 1;
                stage = next;
            }
            sort(list, list + n);
            if (n != count || !equal(all, all + count, list)) {
                cerr << "Move picker disagrees with movegen for " << fen << '\n';
                return 1;
            }
        }
    }
    Board start;
    start.startpos();
    if (start.pseudo_legal(move_make(E1, G1)) || start.pseudo_legal(move_make(A1, A4)) ||
        start.pseudo_legal(move_make(E2, E4, QUEEN)) || start.pseudo_legal(move_make(E7, E5)) ||
        !start.pseudo_legal(move_make(E2, E4))) return 1;

    // Rxe5 loses to dxe5. A quiet cutoff must still leave it available
    // in the main search, while quiescence can omit it altogether.
    Board defended = position("4k3/8/3p4/4p3/8/8/8/K3R3 w - - 0 1");
    int moves[MovePicker::capacity], scores[MovePicker::capacity];
    MovePicker picker(MOVE_NONE, true, moves, scores);
    if (!picker.next(defended, *worker, 0, 0) || !defended.quiet(moves[0])) return 1;
    picker.skip_quiets();
    if (!picker.next(defended, *worker, 0, 1) || moves[1] != move_make(E1, E5) ||
        picker.next(defended, *worker, 0, 2)) return 1;
    MovePicker captures(moves[0], false, moves, scores);
    if (captures.next(defended, *worker, 0, 0)) return 1;
#endif
    // The same pawn reaches d6 via en passant or a normal capture.
    istringstream fen("4k3/3p4/8/4P3/8/8/8/4K3 b - - 0 1");
    Board ep;
    ep.from_fen(fen);
    Board normal = ep;
    if (ep.make(move_make(D7, D5)) || ep.make(move_make(E5, D6)) ||
        normal.make(move_make(D7, D6)) || normal.make(move_make(E5, D6)) ||
        !equal(begin(ep.board), end(ep.board), normal.board) || ep.hash != normal.hash) {
        cerr << "En passant and normal capture produced different positions or hashes\n";
        return 1;
    }

    // The same pawn structure with different kings must reuse only pawn terms.
    Board a, b;
    istringstream near("7k/8/3K4/3P4/8/8/8/8 w - - 0 1");
    istringstream far("7k/8/8/3P4/8/8/8/K7 w - - 0 1");
    a.from_fen(near);
    b.from_fen(far);
    auto pawns = a.pawn_structure();
    i32 near_score = a.eval();
    i32 far_score = b.eval();
    if (pawns.passers != (1ull << D5) || b.pawn_structure().score != pawns.score ||
        near_score == far_score || a.eval() != near_score) {
        cerr << "King move changed cached pawn structure or lost the king adjustment\n";
        return 1;
    }
    // Force an index collision and check both colors of passed pawns.
    b.edit(H4, BLACK_PAWN);
    b.hash_corrhist[HASH_PAWN] = a.hash_corrhist[HASH_PAWN];
    if (b.pawn_structure().passers != ((1ull << D5) | (1ull << H4)) || a.eval() != near_score)
        return 1;

    auto limits = [](string args, int side) {
        istringstream tokens(args);
        return SearchLimits::parse(tokens, side);
    };
    string clock = "wtime 10000 btime 20000 winc 400 binc 800 movestogo 10";
    if (limits(clock, WHITE).soft != 1300 || limits(clock, BLACK).soft != 2600 ||
        limits(clock, BLACK).hard != 8000 || limits(clock + " movetime 123", WHITE).hard != 123 ||
        limits("wtime 0 winc 1000", WHITE).hard != 0) {
        cerr << "Wrong UCI time allocation\n";
        return 1;
    }

    resize_hash(0);
    if (tt_entries != 1024 * 1024 / sizeof(TTEntry)) return 1;
    resize_hash(3);
    if (tt_entries != 3 * 1024 * 1024 / sizeof(TTEntry)) return 1;

    // Only completed iterations vote. Keep the score and depth from the
    // deepest worker supporting the winning move, including promotions.
    vector<Thread> team(3);
    int queen = move_make(C7, C8, QUEEN), knight = move_make(C7, C8, KNIGHT);
    team[0].completed = {queen, 20, 12};
    team[1].completed = {knight, 10, 11};
    team[2].root_move = knight;
    if (select_result(team).move != queen) return 1;
    team[2].completed = {knight, 30, 12};
    auto pick = select_result(team);
    if (pick.move != knight || pick.score != 30 || pick.depth != 12) return 1;
    team[0].completed.score = INF - 3;
    if (select_result(team).move != queen) return 1;
    team[1].completed.score = INF - 1;
    if (select_result(team).score != INF - 1) return 1;
    team[0].completed.score = 5 - INF;
    team[1].completed.score = 3 - INF;
    if (select_result(team).score != 5 - INF) return 1;

    // Stop in the middle of a depth. Only the last completed PV may be reported.
    BOARD.startpos();
    TIME_START = now();
    CLOCK_START = TIME_START;
    LIMITS.nodes = 4096;
    STOP = 0;
    Thread engine {};
    ostringstream output;
    auto* previous = cout.rdbuf(output.rdbuf());
    LIMITS.depth = 14;
    run_search(span(&engine, 1));
    cout.rdbuf(previous);
    string log = output.str();
    auto pv = log.rfind(" pv ");
    if (engine.nodes != LIMITS.nodes || pv == string::npos ||
        log.find("bestmove " + log.substr(pv + 4, 4)) == string::npos) {
        cerr << "Interrupted search retried, reported an incomplete depth or lost bestmove\n";
        return 1;
    }
    return 0;
}
