static_assert(sizeof(TTEntry) == 8 && atomic_ref<TTEntry>::is_always_lock_free);
static_assert(sizeof(TTEntry) % atomic_ref<TTEntry>::required_alignment == 0);
u64 tt_entries = 1ull << 20;
TTEntry* TTABLE = static_cast<TTEntry*>(calloc(tt_entries, sizeof(TTEntry)));

// Each pair fits in one cache line. Use the high product so arbitrary
// Hash sizes use every pair and the low key bits remain independent.
#ifdef OB_FULL
constexpr int cluster_size = 2;
#else
constexpr int cluster_size = 1;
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
                entry.bound &= 3;
                slot = candidate;
                return;
            }
            // Upper six bits hold a generation in steps of four.
            int age = u8(generation - (old.bound & ~3));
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
        if (old.key == value.key && (old.bound & ~3) == generation &&
            value.bound != BOUND_EXACT && value.depth + 4 < old.depth)
            return;
        value.bound |= generation;
#endif
        atomic_ref(*slot).store(value, memory_order_relaxed);
    }
};
