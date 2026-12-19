// The command thread owns the position, table and worker lifetimes.
void set_position(istream& tokens) {
    VISITED_COUNT = 0;
    string token;
    tokens >> token;
    if (token == "fen") BOARD.from_fen(tokens);
    else BOARD.startpos();

    tokens >> token; // moves
    while (tokens >> token) {
        auto square = [&](int i) {
            return token[i] - 'a' + 8 * (token[i + 1] - '1');
        };
        if (token.size() != 4 && token.size() != 5) break;
        int from = square(0), to = square(2);
        int promo = token.size() == 5 ? string_view(" nbrq").find(token[4]) : PAWN;
        if (unsigned(from) >= 64 || unsigned(to) >= 64 || unsigned(promo) > QUEEN) break;
        if (BOARD.board[to] != PIECE_NONE || BOARD.board[from] <= BLACK_PAWN)
            VISITED_COUNT = 0;
        else if (VISITED_COUNT < size(VISITED))
            VISITED[VISITED_COUNT++] = BOARD.hash;
        BOARD.make(move_make(from, to, promo));
    }
}

void resize_hash(long long mb) {
    u64 count = clamp(mb, 1LL, 67108864LL) * 1024 * 1024 / sizeof(TTEntry);
    if (auto* table = static_cast<TTEntry*>(calloc(count, sizeof(TTEntry)))) {
        free(TTABLE);
        TTABLE = table;
        tt_entries = count;
    }
}

int uci() {
    // Keep move ordering and correction history between moves in a game.
    vector<Thread> engines;
    vector<jthread> workers;
    auto stop = [&] {
        STOP = true;
        start_clock(); // Release a worker waiting for stop or ponderhit.
        workers.clear();
    };

    BOARD.startpos();
    string line, command;
    while (getline(cin, line)) {
        istringstream tokens(line);
        if (!(tokens >> command)) continue;

        if (command == "uci") {
            osyncstream(cout) << "id name Quark\n"
                 << "id author Quark contributors\n"
                 << "option name Hash type spin default 8 min 1 max 67108864\n"
                 << "option name Threads type spin default 1 min 1 max 128\n"
                 << "option name Ponder type check default false\n"
                 << "uciok" << endl;
        } else if (command == "isready") {
            osyncstream(cout) << "readyok" << endl;
        } else if (command == "ponderhit") {
            if (LIMITS.ponder && !LIMITS.infinite) start_clock();
        } else if (command == "stop" || command == "quit") {
            stop();
            if (command == "quit") break;
        } else if (command == "ucinewgame") {
            stop();
            engines.clear();
            resize_hash(tt_entries * sizeof(TTEntry) / (1024 * 1024));
        } else if (command == "setoption") {
            stop();
            string key, name;
            long long value;
            if (!(tokens >> key >> name >> key >> value)) continue;
            if (name == "Hash") resize_hash(value);
            if (name == "Threads") {
                THREADS = clamp(value, 1LL, 128LL);
                engines.clear();
            }
        } else if (command == "position") {
            stop();
            set_position(tokens);
        } else if (command == "go") {
            stop();
            generation += 4;
            TIME_START = now();
            LIMITS = SearchLimits::parse(tokens, BOARD.stm);
            CLOCK_START = LIMITS.ponder || LIMITS.infinite ? 0 : TIME_START;
            SEARCH_NODES = 0;
            STOP = false;
            BEST_MOVE = BOARD.first_legal();
            engines.resize(THREADS);
            for (int id = 0; id < THREADS; id++)
                workers.emplace_back([&engines, id] { engines[id].start(id, LIMITS.depth + 1); });
        }
    }
    if (!CLOCK_START || (LIMITS.hard == UINT64_MAX && !LIMITS.nodes && LIMITS.depth == MAX_PLY - 1))
        stop();
    workers.clear();
    free(TTABLE);
    return 0;
}
