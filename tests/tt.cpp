#include "chess.cpp"
#include <cassert>

int main() {
    assert(tt_cluster(UINT64_MAX) == TTABLE + tt_entries - 2);
    TTProbe(10).store({10, 12, 75, 12, BOUND_LOWER});
    TTProbe(11).store({11, 13, 42, 5, BOUND_EXACT});
    TTProbe(10).store({10, 14, 35, 0, BOUND_UPPER});
    assert(TTProbe(10).entry.score == 75);
    TTProbe(12).store({12, 15, 43, 3, BOUND_EXACT});
    assert(!TTProbe(11).entry.key);
    assert(TTProbe(10).entry.bound == BOUND_LOWER);
    generation = 16;
    TTProbe(12).store({12, 15, 43, 3, BOUND_LOWER});
    TTProbe(13).store({13, 16, 55, 4, BOUND_UPPER});
    assert(!TTProbe(10).entry.key);
    assert(TTProbe(12).entry.bound == BOUND_LOWER);
    assert(TTProbe(13).entry.bound == BOUND_UPPER);
    free(TTABLE);
}
