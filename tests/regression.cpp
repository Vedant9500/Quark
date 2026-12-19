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

    // Stop in the middle of a depth. Only the last completed PV may be reported.
    BOARD.startpos();
    TIME_START = now();
    CLOCK_START = TIME_START;
    LIMITS.nodes = 4096;
    STOP = 0;
    Thread engine {};
    ostringstream output;
    auto* previous = cout.rdbuf(output.rdbuf());
    engine.start(0, 15);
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
