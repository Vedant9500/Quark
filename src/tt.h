static_assert(sizeof(TTEntry) == 8 && atomic_ref<TTEntry>::is_always_lock_free);
static_assert(sizeof(TTEntry) % atomic_ref<TTEntry>::required_alignment == 0);
#if defined(__linux__)
#include <sys/mman.h>
#endif

// Allocate the TT on huge pages where the kernel allows it. On systems
// with THP in madvise mode a plain calloc faults in 4K pages and the
// random TT accesses constantly miss the TLB; with THP=always this is
// a no-op. Memory stays free()-compatible (aligned_alloc).
TTEntry* alloc_tt(u64 count) {
#if defined(__linux__)
    constexpr u64 huge = 2ull << 20;
    u64 bytes = count * sizeof(TTEntry);
    if (void* table = aligned_alloc(huge, (bytes + huge - 1) & ~(huge - 1))) {
        madvise(table, bytes, MADV_HUGEPAGE);
        return static_cast<TTEntry*>(table);
    }
#endif
    return static_cast<TTEntry*>(calloc(count, sizeof(TTEntry)));
}

u64 tt_entries = 1ull << 20;
TTEntry* TTABLE = alloc_tt(tt_entries);

// Each pair fits in one cache line. Use the high product so arbitrary
// Hash sizes use every pair and the low key bits remain independent.
#ifdef OB_FULL
constexpr int cluster_size = 2;
#else
constexpr int cluster_size = 1;
#endif
#ifdef OB_FULL_NNUE
constexpr u8 TT_BOUND_MASK = 7;
constexpr u8 TT_GEN_STEP = 8;
#else
constexpr u8 TT_BOUND_MASK = 3;
constexpr u8 TT_GEN_STEP = 4;
#endif
u8 generation;
TTEntry* tt_cluster(u64 hash) {
    return TTABLE + ((__uint128_t(hash) * (tt_entries / cluster_size)) >> 64) * cluster_size;
}

struct TTProbe {
    TTEntry* slot;
    TTEntry entry;

    TTProbe(u64 hash) : slot(tt_cluster(hash)), entry{} {
        TTEntry* cluster = slot;
        int weakest = INT_MAX;
        for (int i = 0; i < cluster_size; i++) {
            auto* candidate = cluster + i;
            TTEntry old = atomic_ref(*candidate).load(memory_order_relaxed);
            if (old.key == i16(hash)) {
                entry = old;
                entry.bound &= TT_BOUND_MASK;
                slot = candidate;
                return;
            }
            // Upper bits hold a generation in steps of TT_GEN_STEP.
            int age = u8(generation - (old.bound & ~TT_BOUND_MASK));
            int quality = old.key ? old.depth - age : INT_MIN;
            if (quality < weakest) {
                weakest = quality;
                slot = candidate;
            }
        }
    }

    void store(TTEntry value) {
#ifdef OB_FULL
        TTEntry old = atomic_ref(*slot).load(memory_order_relaxed);
        if (old.key == value.key && (old.bound & ~TT_BOUND_MASK) == generation &&
            (value.bound & 3) != BOUND_EXACT && value.depth + 4 < old.depth)
            return;
        value.bound |= generation;
#endif
        atomic_ref(*slot).store(value, memory_order_relaxed);
    }
};
