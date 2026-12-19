// Run with initialized attack tables and Zobrist keys in the parity build.
int regression_tests() {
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
