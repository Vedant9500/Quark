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

// Sum completed depths for each move and report the deepest search behind
// the winning move. Prefer the shortest win or the longest defense in mate.
SearchResult select_result(span<const Thread> engines) {
    SearchResult best = engines.front().completed;
    int votes = 0;
    for (const Thread& engine : engines) {
        auto result = engine.completed;
        if (!result.depth) continue;
        if (abs(result.score) >= WIN) {
            if (abs(best.score) < WIN || result.score > best.score)
                best = result;
            continue;
        }
        if (abs(best.score) >= WIN) continue;
        int support = 0;
        for (const Thread& voter : engines)
            if (voter.completed.move == result.move)
                support += voter.completed.depth;
        if (support > votes || (support == votes && result.depth > best.depth)) {
            votes = support;
            best = result;
        }
    }
    return best;
}

void run_search(span<Thread> engines) {
    vector<jthread> helpers;
    HELPER_NODES = 0;
    for (int id = 1; id < int(engines.size()); ++id)
        helpers.emplace_back([engines, id] { engines[id].start(id, LIMITS.depth + 1); });
    engines.front().start(0, LIMITS.depth + 1);
    CLOCK_START.wait(0);
    STOP = true;
    helpers.clear(); // Join before reading the helpers' completed iterations.

    SearchResult result = engines.front().completed;
    if (engines.size() > 1) {
        // Fixed-depth analysis must return the requested main iteration.
        if (LIMITS.depth == MAX_PLY - 1) result = select_result(engines);
        if (result.depth) result.report(engines.front().nodes + HELPER_NODES.load());
    }
    osyncstream(cout) << "bestmove " << move_str(result.depth ? result.move : BEST_MOVE) << endl;
}

int uci() {
    // Keep move ordering and correction history between moves in a game.
    vector<Thread> engines;
    jthread worker;
    auto stop = [&] {
        STOP = true;
        start_clock(); // Release a worker waiting for stop or ponderhit.
        if (worker.joinable()) worker.join();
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
            worker = jthread(run_search, span(engines));
        }
    }
    if (!CLOCK_START || (LIMITS.hard == UINT64_MAX && !LIMITS.nodes && LIMITS.depth == MAX_PLY - 1))
        stop();
    if (worker.joinable()) worker.join();
    free(TTABLE);
    return 0;
}
