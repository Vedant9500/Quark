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

    // The first hard timeout poll fires at node 4096, in the middle of a depth. Unwinding
    // frames may still enter a few search() calls before the STOP check returns, so the
    // final node count overshoots 4096 by a few entries per ply on the unwind path.
    BOARD.startpos();
    TIME_START = now();
    TIME_SOFT = 60000;
    TIME_LIMIT = 0;
    STOP = 0;
    Thread engine {};
    ostringstream output;
    auto* previous = cout.rdbuf(output.rdbuf());
    engine.start(0, 15);
    cout.rdbuf(previous);
    if (engine.nodes < 4096 || engine.nodes >= 4096 + 1024 || output.str().find("nodes 4096 ") != string::npos ||
        output.str().find("bestmove ") == string::npos) {
        cerr << "Interrupted search retried, reported an incomplete depth or lost bestmove\n";
        return 1;
    }
    return 0;
}
