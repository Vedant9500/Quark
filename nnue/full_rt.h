#pragma once

#if defined(__AVX512BW__) || defined(__AVX512VNNI__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace nnue {

#ifndef NNUE_HIDDEN
#define NNUE_HIDDEN 384
#endif
#ifndef NNUE_KING_BUCKETS
#define NNUE_KING_BUCKETS 2
#endif
#ifndef NNUE_THREATS
#define NNUE_THREATS 32
#endif
#ifndef NNUE_EXT_DIV
#define NNUE_EXT_DIV 2
#endif
#ifndef NNUE_L1
#define NNUE_L1 32
#endif
#ifndef NNUE_L2
#define NNUE_L2 32
#endif
#ifndef NNUE_BUCKETS
#define NNUE_BUCKETS 16
#endif
#ifndef NNUE_PAIRWISE
#define NNUE_PAIRWISE 1
#endif
#ifndef NNUE_S_SHIFT
#define NNUE_S_SHIFT 10
#endif
#ifndef NNUE_NET_RAW_BYTES
#define NNUE_NET_RAW_BYTES 0
#endif

constexpr int H = NNUE_HIDDEN;
constexpr int KB = NNUE_KING_BUCKETS;
constexpr int T = NNUE_THREATS;
constexpr int L1 = NNUE_L1;
constexpr int L2 = NNUE_L2;
constexpr int B = NNUE_BUCKETS;
constexpr int PW = NNUE_PAIRWISE;
constexpr int ES = (NNUE_EXT_DIV == 4) ? 2 : (NNUE_EXT_DIV == 2 ? 1 : 0);
constexpr int SH = NNUE_S_SHIFT + ES;
constexpr int L1_IN = PW ? H : 2 * H;
constexpr int L1_PAD = (L1_IN + 31) & ~31;
constexpr int L2_PAD = (L2 > 0 ? ((L1 + 31) & ~31) : 0);
constexpr int L_OUT = (L2 > 0) ? L2 : L1;

// Baked weights: W[kb] = clamp(ft_q + delta_q[kb], -127, 127).
// Zero extra overhead per incremental update.
alignas(64) static int8_t W[KB][768 * H];
alignas(64) static int8_t TS[T > 0 ? 4 : 1][256][H];
alignas(64) static int8_t LW1[L1 * L1_PAD];
#if NNUE_L2 > 0
alignas(64) static int8_t LW2[B][L2 * L2_PAD];
alignas(64) static uint16_t LS2[B];
alignas(64) static int32_t LB2[B * L2];
#endif
alignas(64) static uint16_t SQ[H];
alignas(64) static int16_t BF[H];
alignas(64) static int16_t WO[B * L_OUT];
alignas(64) static int32_t OUT_B[B];
alignas(64) static int32_t LB1[L1];
static int32_t OM = 0;
static uint16_t LS1 = 0;
static int32_t cap1, cap2[B];
static uint8_t KB_MAP[64];

inline void init_kb_map() {
    for (int sq = 0; sq < 64; ++sq) {
        int r = sq >> 3, f = sq & 7;
        int mf = f >= 4 ? f : 7 - f;
        int b = 0;
        if constexpr (KB == 1) b = 0;
        else if constexpr (KB == 2) b = (r <= 1 && mf >= 6) ? 0 : 1;
        else if constexpr (KB == 4) b = (r <= 1 ? 0 : 2) + (mf >= 6 ? 0 : 1);
        else if constexpr (KB == 8) {
            int rb = (r == 0) ? 0 : (r == 1 ? 1 : (r <= 3 ? 2 : 3));
            b = rb * 2 + (mf >= 6 ? 0 : 1);
        }
        KB_MAP[sq] = uint8_t(b);
    }
}

inline void decode_2d_i4(const uint8_t* src, int8_t* dst) {
    size_t k = 0;
    for (int j = 0; j < H; ++j) {
        for (int c = 0; c < 2; ++c) {
            for (int q = 0; q < 6; ++q) {
                int r0 = q ? 0 : 1;
                int r1 = q ? 8 : 7;
                int bs = (c * 6 + q) * 64;
                for (int r = r0; r < r1; ++r) {
                    for (int fl = 0; fl < 8; ++fl) {
                        int i = (bs + r * 8 + fl) * H + j;
                        int pr = (r == r0 && !fl) ? 0
                               : (r == r0) ? dst[i - H]
                               : (!fl) ? dst[i - 8 * H]
                               : (dst[i - 8 * H] + dst[i - H]) >> 1;
                        int res = (src[k >> 1] >> (4 * (k & 1))) & 15;
                        dst[i] = int8_t(((pr + res + 8) & 15) - 8);
                        ++k;
                    }
                }
            }
        }
    }
}

inline void decode_2d_i8(const uint8_t* src, int8_t* dst) {
    size_t k = 0;
    for (int j = 0; j < H; ++j) {
        for (int c = 0; c < 2; ++c) {
            for (int q = 0; q < 6; ++q) {
                int r0 = q ? 0 : 1;
                int r1 = q ? 8 : 7;
                int bs = (c * 6 + q) * 64;
                for (int r = r0; r < r1; ++r) {
                    for (int fl = 0; fl < 8; ++fl) {
                        int i = (bs + r * 8 + fl) * H + j;
                        int pr = (r == r0 && !fl) ? 0
                               : (r == r0) ? dst[i - H]
                               : (!fl) ? dst[i - 8 * H]
                               : (dst[i - 8 * H] + dst[i - H]) >> 1;
                        dst[i] = int8_t((pr + src[k]) & 255);
                        ++k;
                    }
                }
            }
        }
    }
}

inline void decode_flat_delta(const uint8_t* src, int8_t* dst, bool is_trit) {
    size_t k = 0;
    for (int j = 0; j < H; ++j) {
        for (int c = 0; c < 2; ++c) {
            for (int q = 0; q < 6; ++q) {
                int r0 = q ? 0 : 1;
                int r1 = q ? 8 : 7;
                int bs = (c * 6 + q) * 64;
                for (int r = r0; r < r1; ++r) {
                    for (int fl = 0; fl < 8; ++fl) {
                        int i = (bs + r * 8 + fl) * H + j;
                        if (is_trit) {
                            dst[i] = int8_t(((src[k >> 2] >> (2 * (k & 3))) & 3) - 1);
                        } else {
                            dst[i] = int8_t(((src[k >> 1] >> (4 * (k & 1))) & 15) - 8);
                        }
                        ++k;
                    }
                }
            }
        }
    }
}

inline bool load_bytes(const uint8_t* D, size_t n) {
    if (n < 32 || D[0] != 'Q' || D[1] != 'F' || D[2] != '0' || D[3] != '1') return false;
    uint16_t h, qa;
    memcpy(&h, D + 4, 2);
    uint8_t kb = D[6], t = D[7], l1 = D[8], l2 = D[9], b = D[10], flags = D[11];
    memcpy(&qa, D + 12, 2);
    uint8_t s_shift = D[14], out_shift = D[15];
    if (h != H || kb != KB || t != T || l1 != L1 || l2 != L2 || b != B ||
        qa != 256 || s_shift != NNUE_S_SHIFT || out_shift != 32 ||
        bool(flags & 1) != bool(PW)) return false;

    init_kb_map();
    bool dlt_2d = flags & 2;
    bool dlt_trit = flags & 4;
    bool ft_i8 = flags & 8;
    bool l1_i8 = flags & 64;
    bool l2_i8 = flags & 128;

    size_t o = 32;
    auto take = [&](void* dst, size_t bytes) -> bool {
        if (o + bytes > n) return false;
        memcpy(dst, D + o, bytes);
        o += bytes;
        return true;
    };
    o = 16;
    memcpy(&OM, D + 16, 4);
    memcpy(&LS1, D + 20, 2);
    o = 32;

    if (!take(SQ, H * 2) || !take(BF, H * 2) || !take(WO, B * L_OUT * 2) ||
        !take(OUT_B, B * 4) || !take(LB1, L1 * 4)) return false;

    // L1 weights: int8 flat (flag 64) or int4 packed (L1_IN * L1)
    size_t l1_bytes = l1_i8 ? (size_t(L1_IN) * L1) : ((size_t(L1_IN) * L1 + 1) / 2);
    if (o + l1_bytes > n) return false;
    memset(LW1, 0, sizeof(LW1));
    for (int j = 0; j < L1_IN; ++j) {
        for (int k = 0; k < L1; ++k) {
            size_t idx = size_t(j) * L1 + k;
            int8_t v = l1_i8 ? int8_t(D[o + idx]) : int8_t(((D[o + (idx >> 1)] >> (4 * (idx & 1))) & 15) - 8);
#if defined(__AVX512VNNI__) && (NNUE_L1 == 32)
            // Group into chunks of 4 inputs x 16 outputs for _mm512_dpbusd_epi32
            int grp = k >> 4;
            int kk = k & 15;
            LW1[grp * (L1_PAD * 16) + ((j >> 2) * 16 + kk) * 4 + (j & 3)] = v;
#else
            LW1[k * L1_PAD + j] = v;
#endif
        }
    }
    o += l1_bytes;

#if NNUE_L2 > 0
    if (!take(LS2, B * 2) || !take(LB2, B * L2 * 4)) return false;
    size_t l2_bytes = l2_i8 ? (size_t(B) * L1 * L2) : ((size_t(B) * L1 * L2 + 1) / 2);
    if (o + l2_bytes > n) return false;
    memset(LW2, 0, sizeof(LW2));
    for (int bk = 0; bk < B; ++bk) {
        for (int l = 0; l < L1; ++l) {
            for (int k = 0; k < L2; ++k) {
                size_t idx = (size_t(bk) * L1 + l) * L2 + k;
                int8_t v = l2_i8 ? int8_t(D[o + idx]) : int8_t(((D[o + (idx >> 1)] >> (4 * (idx & 1))) & 15) - 8);
#if defined(__AVX512VNNI__) && (NNUE_L2 == 32)
                int grp = k >> 4;
                int kk = k & 15;
                LW2[bk][grp * (L2_PAD * 16) + ((l >> 2) * 16 + kk) * 4 + (l & 3)] = v;
#else
                LW2[bk][k * L2_PAD + l] = v;
#endif
            }
        }
    }
    o += l2_bytes;
#endif

    // Decode FT base into W[0] temporarily
    memset(W[0], 0, sizeof(W[0]));
    size_t ft_bytes = ft_i8 ? size_t(H) * 736 : size_t(H) * 736 / 2;
    if (o + ft_bytes > n) return false;
    if (ft_i8) decode_2d_i8(D + o, W[0]);
    else decode_2d_i4(D + o, W[0]);
    o += ft_bytes;

    // Replicate base to all king buckets, then add delta[kb]
    for (int kb_i = 1; kb_i < KB; ++kb_i) memcpy(W[kb_i], W[0], sizeof(W[0]));
    if constexpr (KB > 1) {
        static int8_t dlt[768 * H];
        size_t d_bytes = dlt_trit ? (size_t(H) * 736 / 4) : (size_t(H) * 736 / 2);
        for (int kb_i = 0; kb_i < KB; ++kb_i) {
            if (o + d_bytes > n) return false;
            memset(dlt, 0, sizeof(dlt));
            if (dlt_trit) decode_flat_delta(D + o, dlt, true);
            else if (dlt_2d) decode_2d_i4(D + o, dlt);
            else decode_flat_delta(D + o, dlt, false);
            o += d_bytes;
            for (size_t i = 0; i < 768 * H; ++i) {
                int s = int(W[kb_i][i]) + int(dlt[i]);
                W[kb_i][i] = int8_t(s < -127 ? -127 : (s > 127 ? 127 : s));
            }
        }
    }

    // Threat lookup tables TS[4][256][H]
    if constexpr (T > 0) {
        size_t ext_bytes = size_t(T) * H / 2;
        if (o + ext_bytes > n) return false;
        const uint8_t* tp = D + o;
        memset(TS, 0, sizeof(TS));
        for (int c = 0; c < 4; ++c) {
            for (int m = 1; m < 256; ++m) {
                int bit = __builtin_ctz(m);
                int prev = m & (m - 1);
                for (int j = 0; j < H; ++j) {
                    size_t i = size_t(8 * c + bit) * H + j;
                    int8_t w = int8_t(((tp[i >> 1] >> (4 * (i & 1))) & 15) - 8);
                    TS[c][m][j] = int8_t(TS[c][prev][j] + w);
                }
            }
        }
        o += ext_bytes;
    }

    // Saturation starts no later than ceil(256 * 65536 / scale).
    // Clamping there first keeps the rounded product in a signed 32-bit lane.
    cap1 = (1 << 24) / std::max(1, int(LS1)) + 1;
#if NNUE_L2 > 0
    for (int i = 0; i < B; ++i)
        cap2[i] = (1 << 24) / std::max(1, int(LS2[i])) + 1;
#endif
    return o == n;
}

inline bool load_file(const char* path) {
    FILE* f = path ? fopen(path, "rb") : nullptr;
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0 || sz > 16 * 1024 * 1024) { fclose(f); return false; }
    std::vector<uint8_t> buf(sz);
    bool ok = fread(buf.data(), 1, sz, f) == size_t(sz);
    fclose(f);
    return ok && load_bytes(buf.data(), buf.size());
}

struct Acc {
    alignas(64) int16_t v[2][H];
    int mirror[2];
    int bucket[2];
    int8_t pc;
};

inline void vec_add(int16_t* dst, const int8_t* src) {
#if defined(__AVX512BW__)
    for (int j = 0; j < H; j += 32) {
        auto a = _mm512_load_si512(dst + j);
        auto b = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i*)(src + j)));
        _mm512_store_si512(dst + j, _mm512_add_epi16(a, b));
    }
#elif defined(__AVX2__)
    for (int j = 0; j < H; j += 16) {
        auto a = _mm256_load_si256((const __m256i*)(dst + j));
        auto b = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(src + j)));
        _mm256_store_si256((__m256i*)(dst + j), _mm256_add_epi16(a, b));
    }
#else
    for (int j = 0; j < H; ++j) dst[j] += src[j];
#endif
}

inline void vec_sub(int16_t* dst, const int8_t* src) {
#if defined(__AVX512BW__)
    for (int j = 0; j < H; j += 32) {
        auto a = _mm512_load_si512(dst + j);
        auto b = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i*)(src + j)));
        _mm512_store_si512(dst + j, _mm512_sub_epi16(a, b));
    }
#elif defined(__AVX2__)
    for (int j = 0; j < H; j += 16) {
        auto a = _mm256_load_si256((const __m256i*)(dst + j));
        auto b = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(src + j)));
        _mm256_store_si256((__m256i*)(dst + j), _mm256_sub_epi16(a, b));
    }
#else
    for (int j = 0; j < H; ++j) dst[j] -= src[j];
#endif
}

inline void vec_update_move(int16_t* __restrict out, const int16_t* __restrict prev,
                            const int8_t* sub, const int8_t* add, const int8_t* cap) {
#if defined(__AVX512BW__)
    for (int j = 0; j < H; j += 32) {
        auto p = _mm512_load_si512(prev + j);
        auto a = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i*)(add + j)));
        auto s = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i*)(sub + j)));
        auto x = _mm512_add_epi16(p, _mm512_sub_epi16(a, s));
        if (cap) x = _mm512_sub_epi16(x, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i*)(cap + j))));
        _mm512_store_si512(out + j, x);
    }
#elif defined(__AVX2__)
    for (int j = 0; j < H; j += 16) {
        auto p = _mm256_load_si256((const __m256i*)(prev + j));
        auto a = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(add + j)));
        auto s = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(sub + j)));
        auto x = _mm256_add_epi16(p, _mm256_sub_epi16(a, s));
        if (cap) x = _mm256_sub_epi16(x, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(cap + j))));
        _mm256_store_si256((__m256i*)(out + j), x);
    }
#else
    if (cap) {
        for (int j = 0; j < H; ++j) out[j] = int16_t(prev[j] + add[j] - sub[j] - cap[j]);
    } else {
        for (int j = 0; j < H; ++j) out[j] = int16_t(prev[j] + add[j] - sub[j]);
    }
#endif
}

inline int feat_idx(int piece_code, int sq, int side, int mirror) {
    int col = piece_code & 1;
    int t = piece_code / 2;
    int fsq = (side ? (sq ^ 56) : sq) ^ mirror;
    return ((col != side) ? 384 : 0) + t * 64 + fsq;
}

inline void refresh_side(Acc& a, int side, const uint8_t bd[64], int ksq) {
    int fsq = side ? (ksq ^ 56) : ksq;
    int m = (fsq & 4) ? 0 : 7;
    int bk = KB_MAP[fsq ^ m];
    a.mirror[side] = m;
    a.bucket[side] = bk;
    memset(a.v[side], 0, H * 2);
    const int8_t* wbk = W[bk];
    for (int i = 0; i < 64; ++i) {
        if (bd[i] < 12) {
            vec_add(a.v[side], wbk + feat_idx(bd[i], i, side, m) * H);
        }
    }
}

#if defined(__AVX512VNNI__)
// Reuse each broadcast for both halves of the 32 outputs.
template<int N>
inline void dot32(const uint8_t* inputs, const int8_t* weights, int32_t* dots) {
    __m512i sums[2][4]{};
    for (int j = 0; j < N; j += 16) {
        for (int i = 0; i < 4; ++i) {
            int32_t word;
            memcpy(&word, inputs + j + i * 4, 4);
            auto input = _mm512_set1_epi32(word);
            for (int g = 0; g < 2; ++g) {
                auto w = _mm512_loadu_si512(weights + (g * N + j + i * 4) * 16);
                sums[g][i] = _mm512_dpbusd_epi32(sums[g][i], input, w);
            }
        }
    }
    for (int g = 0; g < 2; ++g) {
        auto* t = sums[g];
        _mm512_storeu_si512(dots + g * 16,
            _mm512_add_epi32(_mm512_add_epi32(t[0], t[1]), _mm512_add_epi32(t[2], t[3])));
    }
}
#endif

inline int32_t evaluate(const Acc& a, int stm, uint64_t fl) {
    alignas(64) uint8_t a8[L1_PAD]{};
    constexpr int HALF = PW ? (H / 2) : H;

    for (int p = 0; p < 2; ++p) {
        int c = stm ^ p;
#if defined(__AVX512BW__) && (NNUE_S_SHIFT == 10) && (NNUE_HIDDEN % 32 == 0)
        auto activate = [&](int j) {
            auto v = _mm512_slli_epi16(_mm512_load_si512(a.v[c] + j), ES);
            if constexpr (T > 0) {
                auto t0 = _mm256_loadu_si256((const __m256i*)(TS[c][fl & 255] + j));
                auto t1 = _mm256_loadu_si256((const __m256i*)(TS[!c][(fl >> 8) & 255] + j));
                auto t2 = _mm256_loadu_si256((const __m256i*)(TS[c + 2][(fl >> 16) & 255] + j));
                auto t3 = _mm256_loadu_si256((const __m256i*)(TS[!c + 2][(fl >> 24) & 255] + j));
                auto ts = _mm512_add_epi16(
                    _mm512_cvtepi8_epi16(_mm256_add_epi8(t0, t1)),
                    _mm512_cvtepi8_epi16(_mm256_add_epi8(t2, t3)));
                v = _mm512_add_epi16(v, ts);
            }
            v = _mm512_slli_epi16(v, 15 - SH);
            auto x = _mm512_add_epi16(v, _mm512_mulhrs_epi16(
                v, _mm512_xor_si512(_mm512_load_si512(SQ + j), _mm512_set1_epi16(-32768))));
            x = _mm512_max_epi16(_mm512_adds_epi16(x, _mm512_load_si512(BF + j)), _mm512_setzero_si512());
            x = _mm512_min_epi16(x, _mm512_set1_epi16(256));
            return _mm512_slli_epi16(x, 4);
        };
        // Each factor is in [0,256]. Shifting both by four and taking the
        // unsigned high half computes floor(a * b / 256) directly.
        for (int j = 0; j < HALF; j += 32) {
            auto lo = activate(j);
            auto hi = PW ? activate(j + HALF) : lo;
            auto pair = _mm512_mulhi_epu16(lo, hi);
            _mm256_storeu_si256((__m256i*)(a8 + p * HALF + j), _mm512_cvtusepi16_epi8(pair));
        }
#else
        alignas(64) int16_t act[H];
        for (int j = 0; j < H; ++j) {
            int32_t ts = 0;
            if constexpr (T > 0) {
                ts = TS[c][fl & 255][j] + TS[!c][(fl >> 8) & 255][j]
                   + TS[c + 2][(fl >> 16) & 255][j] + TS[!c + 2][(fl >> 24) & 255][j];
            }
            int32_t raw = (int32_t(a.v[c][j]) << ES) + ts;
            int32_t x = BF[j] + int32_t((int64_t(raw) * SQ[j] + (1 << (SH - 1))) >> SH);
            if (x < 0) x = 0;
            if (x > 256) x = 256;
            act[j] = int16_t(x);
        }
        if constexpr (PW) {
            for (int j = 0; j < HALF; ++j) {
                int v = (int(act[j]) * int(act[j + HALF])) >> 8;
                a8[p * HALF + j] = uint8_t(v > 255 ? 255 : v);
            }
        } else {
            for (int j = 0; j < H; ++j) {
                int v = (int(act[j]) * int(act[j])) >> 8;
                a8[p * H + j] = uint8_t(v > 255 ? 255 : v);
            }
        }
#endif
    }

    int bk = std::clamp((int(a.pc) - 2) / (32 / B), 0, B - 1);
    int32_t dot1[L1]{};
#if defined(__AVX512VNNI__) && (NNUE_L1 == 32)
    dot32<L1_PAD>(a8, LW1, dot1);
#elif defined(__AVX2__)
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int k = 0; k < L1; ++k) {
        __m256i acc = _mm256_setzero_si256();
        const int8_t* row = LW1 + k * L1_PAD;
        for (int j = 0; j < L1_PAD; j += 32) {
            __m256i p = _mm256_maddubs_epi16(
                _mm256_loadu_si256((const __m256i*)(a8 + j)),
                _mm256_loadu_si256((const __m256i*)(row + j)));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p, ones16));
        }
        __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
        dot1[k] = _mm_cvtsi128_si32(s);
    }
#else
    for (int k = 0; k < L1; ++k) {
        int32_t d = 0;
        const int8_t* row = LW1 + k * L1_PAD;
        for (int j = 0; j < L1_IN; ++j) d += int(a8[j]) * int(row[j]);
        dot1[k] = d;
    }
#endif

    int64_t sum = OUT_B[bk];
#if NNUE_L2 > 0
    alignas(64) uint8_t h1_8[L2_PAD]{};
    for (int k = 0; k < L1; ++k) {
        int x = std::clamp(LB1[k] + dot1[k], 0, cap1);
        int h1 = std::min(256, (x * LS1 + 32768) >> 16);
        int32_t sq = int32_t((h1 * h1) >> 8);
        h1_8[k] = uint8_t(sq > 255 ? 255 : sq);
    }
    int32_t dot2[L2]{};
#if defined(__AVX512VNNI__) && (NNUE_L2 == 32)
    dot32<L2_PAD>(h1_8, LW2[bk], dot2);
#elif defined(__AVX2__)
    const __m256i h1v = _mm256_loadu_si256((const __m256i*)h1_8);
    for (int k = 0; k < L2; ++k) {
        __m256i p = _mm256_maddubs_epi16(h1v, _mm256_loadu_si256((const __m256i*)(LW2[bk] + k * L2_PAD)));
        __m256i acc = _mm256_madd_epi16(p, ones16);
        __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
        dot2[k] = _mm_cvtsi128_si32(s);
    }
#else
    for (int k = 0; k < L2; ++k) {
        int32_t d = 0;
        const int8_t* row = LW2[bk] + k * L2_PAD;
        for (int l = 0; l < L1; ++l) d += int(h1_8[l]) * int(row[l]);
        dot2[k] = d;
    }
#endif
    for (int k = 0; k < L2; ++k) {
        int x = std::clamp(LB2[bk * L2 + k] + dot2[k], 0, cap2[bk]);
        int h2 = std::min(256, (x * LS2[bk] + 32768) >> 16);
        sum += h2 * h2 * WO[bk * L2 + k];
    }
#else
    for (int k = 0; k < L1; ++k) {
        int x = std::clamp(LB1[k] + dot1[k], 0, cap1);
        int h1 = std::min(256, (x * LS1 + 32768) >> 16);
        sum += h1 * h1 * WO[bk * L1 + k];
    }
#endif
    return int32_t((sum * OM) >> 32);
}

// Compute the exact 32-bit threat/positional flags matching board.cpp & train_gpu.py.
// Also outputs opponent attack map (danger) and tactical flag for adaptive search.
inline uint64_t compute_threats(const Board& b, u64* out_danger = nullptr, i32* out_tactical = nullptr) {
    if constexpr (T == 0) {
        if (out_danger) *out_danger = 0;
        if (out_tactical) *out_tactical = 1;
        return 0;
    }
    u64 occ = b.colors[0] | b.colors[1], controls[2], twice[2];
    u64 flags[2]{};
    for (i32 c = 0; c < 2; ++c) {
        u64 us = b.colors[c], them = b.colors[!c], pawns = us & b.pieces[PAWN],
            cover = c ? sw(pawns) | se(pawns) : nw(pawns) | ne(pawns),
            ring = attack(us & b.pieces[KING], 0, KING), minors = 0, rooks = 0;
        controls[c] = cover | ring;
        twice[c] = cover & ring;
        for (u64 men = us & ~pawns & ~b.pieces[KING]; men; men &= men - 1) {
            i32 sq = LSB(men), tp = b.board[sq] / 2;
            u64 moves = attack(1ull << sq, occ, tp);
            twice[c] |= moves & controls[c];
            controls[c] |= moves;
            if (tp < ROOK) minors |= moves;
            if (tp == ROOK) rooks |= moves;
        }
        flags[c] = !!(cover & them & ~b.pieces[PAWN]) +
                   2 * !!(minors & them & b.pieces[ROOK]) +
                   4 * !!((minors | rooks) & them & b.pieces[QUEEN]) +
                   8 * (POPCNT(us & b.pieces[BISHOP]) > 1) +
                   16 * !!(twice[c] & attack(them & b.pieces[KING], 0, KING)) +
                   32 * !!(controls[c] & them & ~b.pieces[PAWN]);
    }
    for (i32 c = 0; c < 2; ++c) {
        u64 weak = controls[c] & b.colors[!c] & (~controls[!c] | (twice[c] & ~twice[!c]));
        flags[c] += 64 * !!(weak & b.pieces[PAWN]) + 128 * !!(weak & ~b.pieces[PAWN]);
        u64 enemy = b.colors[!c] & b.pieces[PAWN], ours = b.colors[c] & b.pieces[PAWN];
        u64 block = enemy | east(enemy) | west(enemy);
        block = c ? block << 8 : block >> 8;
        block |= c ? block << 8 : block >> 8;
        block |= c ? block << 16 : block >> 16;
        block |= c ? block << 32 : block >> 32;
        u64 passed = ours & ~block, advanced = passed & (c ? 0xffffffull : 0xffffff0000000000ull);
        u64 zone = attack(b.colors[!c] & b.pieces[KING], 0, KING);
        i32 space = POPCNT(controls[c] & ~controls[!c]) - POPCNT(controls[!c] & ~controls[c]);
        i32 extra = !!passed + 2 * !!advanced + 4 * !!((c ? south(passed) : north(passed)) & ~occ & ~controls[!c])
            + 8 * (POPCNT(zone & controls[c]) >= 3) + 16 * !!(zone & controls[c] & ~twice[!c])
            + 32 * (space > 0) + 64 * (space > 7) + 128 * !!(weak & ~controls[!c]);
        flags[c] += u64(extra) * 65536;
    }
    if (out_danger) *out_danger = controls[!b.stm];
    if (out_tactical) *out_tactical = !!((flags[0] | flags[1]) & (128 + 16 + 8 * 65536));
    return flags[0] + flags[1] * 256;
}

// Per-worker lazy accumulator stack + Finny refresh cache + thread-safe eval cache.
struct SearchStack {
    struct Frame {
        Acc acc;
        const Board* parent;
        int move;
    };
    struct FinnyEntry {
        alignas(64) int16_t v[H];
        u64 colors[2];
        u64 pieces[6];
        bool valid;
    };
    struct EvalCacheEntry {
        u64 key;
        u64 attacks;
        i32 score;
        i32 tactical;
    };

    static constexpr u64 EC_SIZE = 262144; // 6 MiB per worker (heap-allocated, zero contention)
    Frame frames[STACK_SIZE];
    FinnyEntry finny[2][2 * KB]; // [side][mirror*KB + bucket]
    std::unique_ptr<EvalCacheEntry[]> cache;

    SearchStack() : cache(std::make_unique<EvalCacheEntry[]>(EC_SIZE)) {
        memset(finny, 0, sizeof(finny));
        memset(cache.get(), 0, EC_SIZE * sizeof(EvalCacheEntry));
    }

    void reset(const Board& root) {
        Acc& a = frames[0].acc;
        a.pc = int8_t(POPCNT(root.colors[0] | root.colors[1]));
        for (int side = 0; side < 2; ++side) {
            int ksq = LSB(root.colors[side] & root.pieces[KING]);
            refresh_with_finny(a, side, root, ksq);
        }
        frames[0].parent = nullptr;
    }

    void refresh_with_finny(Acc& a, int side, const Board& b, int ksq) {
        int fsq = side ? (ksq ^ 56) : ksq;
        int m = (fsq & 4) ? 0 : 7;
        int bk = KB_MAP[fsq ^ m];
        a.mirror[side] = m;
        a.bucket[side] = bk;
        FinnyEntry& fe = finny[side][(m ? KB : 0) + bk];
        const int8_t* wbk = W[bk];
        if (!fe.valid) {
            memset(fe.v, 0, H * 2);
            for (int sq = 0; sq < 64; ++sq) {
                if (b.board[sq] < 12) vec_add(fe.v, wbk + feat_idx(b.board[sq], sq, side, m) * H);
            }
            memcpy(fe.colors, b.colors, sizeof(fe.colors));
            memcpy(fe.pieces, b.pieces, sizeof(fe.pieces));
            fe.valid = true;
        } else {
            for (int c = 0; c < 2; ++c) {
                for (int t = 0; t < 6; ++t) {
                    u64 old_bb = fe.colors[c] & fe.pieces[t];
                    u64 new_bb = b.colors[c] & b.pieces[t];
                    u64 rem = old_bb & ~new_bb;
                    u64 add = new_bb & ~old_bb;
                    int pc_code = t * 2 + c;
                    while (rem) {
                        int sq = LSB(rem); rem &= rem - 1;
                        vec_sub(fe.v, wbk + feat_idx(pc_code, sq, side, m) * H);
                    }
                    while (add) {
                        int sq = LSB(add); add &= add - 1;
                        vec_add(fe.v, wbk + feat_idx(pc_code, sq, side, m) * H);
                    }
                }
            }
            memcpy(fe.colors, b.colors, sizeof(fe.colors));
            memcpy(fe.pieces, b.pieces, sizeof(fe.pieces));
        }
        memcpy(a.v[side], fe.v, H * 2);
    }

    void push(int ply, const Board& parent, int move) {
        frames[ply].parent = &parent;
        frames[ply].move = move;
    }

    const Acc& get(int ply, const Board& cur) {
        Frame& f = frames[ply];
        if (f.parent) {
            const Acc& prev = get(ply - 1, *f.parent);
            if (!f.move) {
                f.acc = prev;
            } else {
                update(f.acc, prev, *f.parent, f.move, cur);
            }
            f.parent = nullptr;
        }
        return f.acc;
    }

    // Note: if an intermediate parent frame was lazy and gets materialized, we only
    // have its `parent` Board pointer — wait: in `update()`, we need `cur`'s board
    // ONLY for Finny refresh on a king bucket/mirror change. For intermediate frames
    // we pass a dummy and only materialize Finny on the frame we actually need!
    void update(Acc& dst, const Acc& src, const Board& parent, int move, const Board& cur_unused) {
        (void)cur_unused;
        const int from = move_from(move), to = move_to(move);
        const int piece = parent.board[from];
        const int placed = move_promo(move) ? move_promo(move) * 2 + parent.stm : piece;
        const int captured_sq = piece < WHITE_KNIGHT && to == parent.enpassant ? (to ^ 8) : to;
        const int victim = parent.board[captured_sq];
        dst.pc = int8_t(src.pc - (victim < PIECE_NONE));

        // Check if moving king changed mirror or bucket
        bool need_refresh[2]{false, false};
        if (piece >= WHITE_KING) {
            int s = parent.stm;
            int fsq = s ? (to ^ 56) : to;
            int m = (fsq & 4) ? 0 : 7;
            int bk = KB_MAP[fsq ^ m];
            if (m != src.mirror[s] || bk != src.bucket[s]) need_refresh[s] = true;
        }

        // Handle castling rook move cleanly
        bool is_castle = (piece >= WHITE_KING && std::abs(to - from) == 2);
        int rf = is_castle ? (to + (to > from ? 1 : -2)) : 0;
        int rt = is_castle ? ((from + to) / 2) : 0;
        int rp = is_castle ? (ROOK * 2 + parent.stm) : 0;

        for (int side = 0; side < 2; ++side) {
            if (need_refresh[side]) {
                // Build exact post-move board locally for Finny refresh (rare: only on bucket/mirror flip!)
                Board after = parent;
                after.board[from] = PIECE_NONE;
                if (victim < PIECE_NONE) {
                    after.colors[victim & 1] ^= 1ull << captured_sq;
                    after.pieces[victim / 2] ^= 1ull << captured_sq;
                    if (captured_sq != to) after.board[captured_sq] = PIECE_NONE;
                }
                after.colors[piece & 1] ^= 1ull << from;
                after.pieces[piece / 2] ^= 1ull << from;
                after.colors[placed & 1] |= 1ull << to;
                after.pieces[placed / 2] |= 1ull << to;
                after.board[to] = u8(placed);
                if (is_castle) {
                    after.colors[rp & 1] ^= (1ull << rf) | (1ull << rt);
                    after.pieces[ROOK] ^= (1ull << rf) | (1ull << rt);
                    after.board[rf] = PIECE_NONE;
                    after.board[rt] = u8(rp);
                }
                refresh_with_finny(dst, side, after, to);
            } else {
                dst.mirror[side] = src.mirror[side];
                dst.bucket[side] = src.bucket[side];
                const int8_t* wbk = W[src.bucket[side]];
                const int8_t* sub = wbk + feat_idx(piece, from, side, src.mirror[side]) * H;
                const int8_t* add = wbk + feat_idx(placed, to, side, src.mirror[side]) * H;
                const int8_t* cap = (victim < PIECE_NONE)
                    ? (wbk + feat_idx(victim, captured_sq, side, src.mirror[side]) * H) : nullptr;
                vec_update_move(dst.v[side], src.v[side], sub, add, cap);
                if (is_castle) {
                    vec_sub(dst.v[side], wbk + feat_idx(rp, rf, side, src.mirror[side]) * H);
                    vec_add(dst.v[side], wbk + feat_idx(rp, rt, side, src.mirror[side]) * H);
                }
            }
        }
    }

    int search_eval_ex(int ply, const Board& board, u64& danger, i32& tactical) {
        EvalCacheEntry& e = cache[board.hash & (EC_SIZE - 1)];
        if (e.key == board.hash && board.hash != 0) {
            danger = e.attacks;
            tactical = e.tactical;
            return e.score;
        }
        uint64_t fl = compute_threats(board, &danger, &tactical);
        int32_t score = evaluate(get(ply, board), board.stm, fl);
        // Removed Mini's leftover material scaling (score * (145 + 4 * pc) / 240):
        // Full already has 16 piece-count output buckets and is calibrated directly
        // in centipawns. Re-scaling down to 0.67x in endgames worsened fresh_av WDL
        // MSE by +24.7% (0.002415 -> 0.003012), hf by +5.8%, and cost ~13.9 Elo on q7.
        e = {board.hash, danger, score, tactical};
        return score;
    }

    int search_eval(int ply, const Board& board, int alpha, int beta, int depth) {
        (void)alpha; (void)beta; (void)depth;
        u64 danger; i32 tactical;
        return search_eval_ex(ply, board, danger, tactical);
    }
};

} // namespace nnue
