// Limits are immutable while the search workers run. The clock starts on
// ponderhit for a ponder search. Infinite analysis waits for an explicit stop.
struct SearchLimits {
    int depth = MAX_PLY - 1;
    u64 nodes = 0;
    u64 soft = UINT64_MAX;
    u64 hard = UINT64_MAX;
    bool infinite = false;
    bool ponder = false;

    static SearchLimits parse(istream& input, int side) {
        SearchLimits limits;
        long long remaining = -1, increment = 0, movetime = -1, moves = 25;
        bool has_mtg = false;
        string key;
        while (input >> key) {
            if (key == "infinite") limits.infinite = true;
            else if (key == "ponder") limits.ponder = true;
            else if (key == (side ? "btime" : "wtime")) input >> remaining;
            else if (key == (side ? "binc" : "winc")) input >> increment;
            else if (key == "movestogo") { input >> moves; has_mtg = true; }
            else if (key == "movetime") input >> movetime;
            else if (key == "depth") input >> limits.depth;
            else if (key == "nodes") input >> limits.nodes;
        }
        limits.depth = clamp(limits.depth, 1, MAX_PLY - 1);
        if (!limits.infinite) {
            if (movetime >= 0) {
                limits.hard = movetime;
            } else if (remaining >= 0) {
                // Leave time for the GUI, even with a large increment.
#ifdef OB_FULL_NNUE
                double budget = has_mtg
                    ? double(remaining) / max(1LL, moves) + 0.75 * max(0LL, increment)
                    : double(remaining) / 16.0 + 0.9 * max(0LL, increment);
                limits.hard = min(0.4 * remaining, (has_mtg ? 3.5 : 4.5) * budget);
#else
                double budget = double(remaining) / max(1LL, moves) + 0.75 * max(0LL, increment);
                limits.hard = min(0.4 * remaining, 3.5 * budget);
#endif
                limits.soft = min(double(limits.hard), budget);
            }
        }
        return limits;
    }
};

SearchLimits LIMITS;
atomic<u64> CLOCK_START;
atomic<u64> SEARCH_NODES;

void start_clock() {
    CLOCK_START = now();
    CLOCK_START.notify_all();
}

bool time_up(u64 duration) {
    u64 start = CLOCK_START.load(memory_order_relaxed);
    return start && duration != UINT64_MAX && now() - start >= duration;
}
