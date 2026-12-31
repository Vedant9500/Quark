#include "search.cpp"
#include <cassert>

#ifdef OB
#include "uci.h"
#endif

#ifdef OB_TEST
#include "../tests/regression.cpp"
#endif

#ifdef OB_MINI
u64 perft(Board& board, i32 depth, bool is_root = FALSE) {
    if (depth <= 0) {
        return 1;
    }

    u64 nodes = 0;

    i32 moves[MAX_MOVE];
    i32 count = board.movegen(moves, TRUE);

    for (i32 i = 0; i < count; i++) {
        Board child = board;

        if (child.make(moves[i])) {
            continue;
        }

        u64 children = perft(child, depth - 1);

        nodes += children;

#ifdef OB
        if (is_root) {
            cout << move_str(moves[i]) << " - " << children << std::endl;
        }
#endif
    }

    return nodes;
}

void bench()
{
    // Fens from Iris
    string FENS[] = {
        "rnbqkb1r/1ppp1p1p/p3pnp1/8/2PP4/4P3/PPQ2PPP/RNB1KBNR w KQkq - 0 1",
        "r1bqkbnr/pp1ppp1p/6p1/2p5/2PnP3/2N5/PP1PNPPP/R1BQKB1R w KQkq - 0 1",
        "rn1qkb1r/p1pppp1p/bp3np1/8/2P2N2/3P4/PP2PPPP/RNBQKB1R w KQkq - 0 1",
        "r2qkbnr/ppp2ppp/2n5/P2ppb2/3P4/2P5/1P2PPPP/RNBQKBNR w KQkq - 0 1",
        "r2q1rk1/1ppbppbp/3p1np1/p2P4/1nP5/2N2NP1/PP2PPBP/R1BQ1RK1 w - - 0 11",
        "r2qkbnr/pp1n1pp1/2p1p2p/7P/3P4/3Q1NN1/PPP2PP1/R1B1K2R w KQkq - 0 11",
        "rnbqkb1r/1p3ppp/p4n2/3p4/3p4/2N1PN2/PPQ1BPPP/R1B1K2R w KQkq - 0 9",
        "rnbq1rk1/pp2ppbp/1n4p1/2p5/3P4/1BN1PN2/PP3PPP/R1BQK2R w KQ - 0 9",
        "rnbqkb1r/1p3ppp/p4n2/2pp4/3P4/2N1PN2/PPQ2PPP/R1B1KB1R w KQkq - 0 8",
        "rnbqkbnr/pp2pppp/8/2pp4/8/1P2PN2/P1PP1PPP/RNBQKB1R b KQkq - 0 3",
        "3r1rk1/pp3pp1/1qpbp2p/3n3P/2NP3Q/8/PPPB1PP1/2KR3R b - - 8 19",
        "1nb2rk1/rp3ppp/p7/3Nb3/3N4/8/PP2BPPP/3RK2R w K - 2 17",
        "r2q1rk1/pb1nbpp1/1p2pn1p/2pp4/2PP4/2NBPNB1/PP3PPP/R2Q1RK1 w - - 0 11",
        "2r2b1k/r4p1p/p5p1/1p1N3P/3R1P2/6K1/PP4P1/7R w - - 1 25",
        "r3r1k1/5pp1/p1p2b2/7p/3R1p1P/2N2P2/PPP3P1/1K5R w - - 3 24",
        "3r2qk/pp1r1pp1/1np1p2p/7P/1BPP4/P5R1/1P2QPP1/1K2R3 b - - 0 29",
        "8/P5R1/4kp2/7p/r4r1P/8/2P5/2K4R b - - 0 38",
        "2R2bk1/7p/p5p1/1p2N3/5P2/6K1/PP1r2P1/8 b - - 5 32",
        "5bk1/7p/6p1/R3N3/5P2/P5K1/r5P1/8 b - - 0 38",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "7r/pb3p2/2pR4/2P1nP2/PP2PkB1/2N4P/6K1/8 b - - 2 47",
        "6k1/8/pB2p1p1/3p3p/7q/PB6/Q7/2R3K1 w - - 0 37",
        "8/p4p2/7p/1P6/3b1P2/2kB2P1/6K1/8 w - - 5 35",
        "1r4k1/Q4ppp/8/8/4P3/8/K4PPP/1r3BR1 w - - 1 36"
    };

    u64 nodes = 0;
    u64 time = 0;

    for (auto& fen : FENS) {
        stringstream ss(fen);

        BOARD.from_fen(ss);

        Thread engine {};

        STOP = FALSE;
        TIME_START = now();
        TIME_SOFT = UINT64_MAX;
        TIME_LIMIT = UINT64_MAX;
        VISITED_COUNT = 0;

        u64 time_1 = now();

        engine.start(0, 15, TRUE);

        u64 time_2 = now();

        nodes += engine.nodes;
        time += time_2 - time_1;
    }

    cout << nodes << " nodes " << (nodes * 1000 / max(time, u64(1))) << " nps" << endl;
}

#endif

#ifdef OB_MINI
i32 main(i32 argc, char *argv[]) {
#else
i32 main() {
#endif
#ifdef QUARK_NNUE
    if (!nnue::load_file(getenv("QUARK_NET"))) return 1;
#endif
#ifdef OB_FULL_NNUE
    if (!nnue::load_file(getenv("QUARK_NET"))) {
        cerr << "Missing or invalid QUARK_NET network\n";
        return 1;
    }
#endif
#ifdef OB_NNUE
#ifndef OB_FULL_NNUE
    if (!nnue::load_bytes(NETWORK, sizeof(NETWORK))) {
        cerr << "Invalid embedded network\n";
        return 1;
    }
#endif
#endif
    // Tables init
    mt19937_64 rng;

    for (i32 i = 0; i < 832; i++)
        KEYS[i / 64][i % 64] = rng();
#ifndef QUARK_PEXT
    for (i32 i = 0; i < 64; i++)
        DIAG[0][i ^ 56] = BSWAP(DIAG[1][i] = ray(1ull << i, 0, se) | ray(1ull << i, 0, nw));
#endif

    CASTLE_MASK[H1] = CASTLED_WK;
    CASTLE_MASK[A1] = CASTLED_WQ;
    CASTLE_MASK[H8] = CASTLED_BK;
    CASTLE_MASK[A8] = CASTLED_BQ;

#ifndef QUARK_NNUE
    for (i32 sq = 0; sq < 64; sq++)
        for (i32 type = PAWN; type < TYPE_NONE; type++)
            PST[type][sq] = MATERIAL[type] + (
                get_data(type * 8 + sq / 8 + INDEX_PST_RANK) +
                get_data(type * 8 + sq % 8 + INDEX_PST_FILE) + OFFSET_PST
            ) * SCALE;
#endif

#ifdef QUARK_PEXT
    u64* next = SLIDERS;
    for (i32 sq = 0; sq < 64; sq++) {
        u64 bit = 1ull << sq;
        auto& table = ATTACKS[sq];
        table.knight = north(nw(bit) | ne(bit)) | south(sw(bit) | se(bit)) |
                       east(ne(bit) | se(bit)) | west(nw(bit) | sw(bit));
        for (i32 rook = 0; rook < 2; rook++) {
            table.moves[rook] = next;
            u64 occ = 0;
            // The first pass has no blockers and builds the complete mask.
            // Edge squares cannot change a ray. Subsequent passes enumerate
            // subsets of that same mask in increasing PEXT index order.
            do {
#ifdef OB_MINI
                if (next == end(SLIDERS)) abort();
#endif
                for (auto step : {rook ? north : nw, rook ? south : se, rook ? east : ne, rook ? west : sw}) {
                    table.king |= step(bit);
                    for (u64 target = step(bit); target; target = step(target)) {
                        if (step(target)) table.mask[rook] |= target;
                        *next |= target;
                        if (target & occ) break;
                    }
                }
                next++;
            } while (occ = (occ - table.mask[rook]) & table.mask[rook]);
        }
    }
#ifdef OB_MINI
    if (next != end(SLIDERS)) abort();
#endif
#endif

#ifdef OB
    for (i32 sq = 0; sq < 64; sq++) {
        u64 bit = 1ull << sq;
        auto& table = ATTACKS[sq];
        table.white_pawns = sw(bit) | se(bit);
        table.black_pawns = nw(bit) | ne(bit);
        table.king = north(bit) | south(bit) | east(bit) | west(bit) |
                     nw(bit) | ne(bit) | sw(bit) | se(bit);
        table.knight = north(nw(bit) | ne(bit)) | south(sw(bit) | se(bit)) |
                       east(ne(bit) | se(bit)) | west(nw(bit) | sw(bit));
    }
#endif

#ifdef OB_TABLES
    for (i32 d = 2; d < 64; d++)
        for (i32 l = 1; l < 64; l++)
            REDt[d][l] = log(d) * log(l + 1) * LMR_FACTOR + LMR_BASE;
#endif

#ifdef OB
#if defined(__BMI2__)
    {
        u64* next = SLIDERS;
        for (i32 sq = 0; sq < 64; sq++) {
            auto& table = ATTACKS[sq];
            u64 bit = 1ull << sq, file = 0x101010101010101ull << (sq % 8);
            u64 rank = 0xffull << (sq / 8 * 8);

            // A blocker on the last square of a ray cannot change the attack.
            // Keep the origin's file and rank when the piece itself is on an edge.
            u64 edges = (0xff000000000000ffull & ~rank) | (0x8181818181818181ull & ~file);
            table.bishop_mask = (DIAG[0][sq] | DIAG[1][sq]) & ~edges;
            table.rook_mask = (file | rank) & ~bit & ~edges;

            auto fill_attacks = [&](u64 mask, auto attacks) {
                u64* start = next;
                // Subsets in ascending order correspond to consecutive PEXT indices.
                u64 occ = 0;
                do {
                    if (next == end(SLIDERS)) abort();
                    *next++ = attacks(occ);
                    occ = (occ - mask) & mask;
                } while (occ);
                return start;
            };

            table.bishop = fill_attacks(table.bishop_mask, [&](u64 occ) {
                return hyperbola(bit, occ, DIAG[0][sq]) | hyperbola(bit, occ, DIAG[1][sq]);
            });
            table.rook = fill_attacks(table.rook_mask, [&](u64 occ) {
                return hyperbola(bit, occ, bit ^ file) | ray(bit, occ, east) | ray(bit, occ, west);
            });
        }
        if (next != end(SLIDERS)) abort();
    }
#endif
#endif

#ifdef OB_TABLES
    // A non-king reply must capture the checker or block its ray.
    // Intersect opposing rays with each endpoint acting as a blocker.
    for (i32 from = 0; from < 64; from++)
        for (i32 to = 0; to < 64; to++) {
            u64 a = 1ull << from, b = 1ull << to;
            u64 replies = b;
            for (i32 type : {BISHOP, ROOK})
                if (attack(a, 0, type) & b)
                    replies |= attack(a, b, type) & attack(b, a, type);
            EVASIONS[from][to] = replies;
        }
#endif

#ifdef OB_TEST
    if (argc > 1 && string(argv[1]) == "test")
        return regression_tests();
#endif

#ifdef OB_MINI
#ifdef QUARK_NNUE
#ifdef QUARK_THREATS
    // One row per legal quiet root move for scripts/mini_root.py. Keep
    // the teacher labels out of the engine and evaluate each move once.
    if (argc > 1 && string(argv[1]) == "quiet") {
        string line;
        while (getline(cin, line)) {
            if (line == "") continue;
            stringstream fen(line);
            BOARD.from_fen(fen);
            i32 moves[MAX_MOVE], count = BOARD.movegen(moves, TRUE);
            u64 attacks;
#ifdef QUARK_ADAPTIVE
            i32 pressure;
            i32 parent = BOARD.eval(attacks, pressure);
#else
            i32 parent = BOARD.eval(attacks);
#endif
            for (i32 k = 0; k < count; k++) {
                i32 move = moves[k];
                if (!BOARD.quiet(move)) continue;
                Board child = BOARD;
                if (child.make(move)) continue;
#ifdef QUARK_ADAPTIVE
                i32 value = -child.eval(attacks, pressure);
#else
                i32 value = -child.eval(attacks);
#endif
                cout << profile_index << " ";
                print_move(move);
                cout << " " << value - parent << " " << BOARD.see(move, 0) << " " << !!child.checkers << '\n';
            }
            profile_index++;
        }
        return 0;
    }
#endif
    // Compare search width with a cold table and fresh histories for each FEN.
    if (argc > 2 && string(argv[1]) == "profile") {
        stringstream limit(argv[2]);
        i32 budget;
        if (!(limit >> budget) || budget <= 0) return 1;
        profile_limit = budget;
        trace_branches = argc > 3 && string(argv[3]) == "branches";
        trace_reductions = argc > 3 && string(argv[3]) == "reductions";
        static Thread worker;
        string line;
        while (getline(cin, line)) {
            if (line == "") continue;
            stringstream fen(line);
            BOARD.from_fen(fen);
            worker = {};
            if (trace_branches) {
                branch_count = 0;
                memset(branch_nodes, 0, sizeof(branch_nodes));
            }
            memset(TTABLE, 0, 8ull << TT_BITS);
            VISITED_COUNT = BEST_MOVE = STOP = 0;
            TIME_START = now();
            TIME_SOFT = TIME_LIMIT = UINT64_MAX;
            worker.start(0, 60, TRUE);
            profile_index++;
        }
        return 0;
    }
#endif
    // Bench
    if (argc > 1 && std::string(argv[1]) == "bench") {
        bench();
        return 0;
    }

    // Perft
    if (argc > 2 && std::string(argv[1]) == "perft") {
        if (argc > 3) {
            stringstream fen(argv[3]);
            BOARD.from_fen(fen);
        } else {
            BOARD.startpos();
        }

        u64 time_1 = now();
        u64 nodes = perft(BOARD, std::stoi(argv[2]), true);
        u64 time_2 = now();

        cout << nodes << " nodes " << (nodes * 1000 / max(time_2 - time_1, u64(1))) << " nps" << endl;

        return 0;
    }
#endif

#ifdef OB
    return uci();
#else
    // Mini UCI
#ifndef OB_TCEC
    static Thread engine;
#endif
    string token;

    while (getline(cin, token)) {
        stringstream tokens(token);
        tokens >> token;

        if (token == "uci")
            puts("uciok");
        else if (token[0] == 'i')
            puts("readyok");
#ifndef OB_TCEC
        else if (token == "ucinewgame") {
            engine = {};
#ifdef QUARK_NANO
            memset(TTABLE, 0, sizeof TTABLE);
#else
            memset(TTABLE, 0, 8ull << TT_BITS);
#endif
        }
#endif
        // Uci position
        else if (token[0] == 'p') {
            BOARD.startpos();

            tokens >> token >> token;

            for (; tokens >> token;)
                BEST_MOVE = move_make(token[0] + token[1] * 8 - 489, token[2] + token[3] * 8 - 489, token[4] % 35 * 5 % 6),
                visited[BOARD.halfmove] = BOARD.hash,
                BOARD.make(BEST_MOVE);
            VISITED_COUNT = BOARD.halfmove;
        }
        // Uci go
        else if (token[0] == 'g') {
#ifdef QUARK_NNUE
            u64 remaining = 0, increment = 0, value;
            while (tokens >> token >> value) {
                if (token == (BOARD.stm ? "btime" : "wtime")) remaining = value;
                if (token == (BOARD.stm ? "binc" : "winc")) increment = value;
            }
            STOP = FALSE;
            TIME_START = now();
            TIME_SOFT = remaining / 16 + increment * 9 / 10;
            TIME_LIMIT = TIME_START + min(remaining * 2 / 5, TIME_SOFT * 9 / 2);
            engine.start(0);
#else
            tokens >> token >> TIME_LIMIT;

            if (BOARD.stm)
                tokens >> token >> TIME_LIMIT;

            STOP = FALSE;
            TIME_START = now();
            TIME_SOFT = TIME_LIMIT / 20;
            TIME_LIMIT = TIME_START + TIME_LIMIT / 2;

            // Mini always runs one search and waits for it to finish.
#ifdef QUARK_NANO
            engine.start();
#else
            Thread{}.start(0);
#endif
#endif
        }
        // Uci quit
        else if (token[0] == 'q')
            break;
    }

#ifndef QUARK_NANO
    free(TTABLE);
#endif
#endif
};