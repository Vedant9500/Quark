// Compact, dependency-free C++23 runtime loader & incremental accumulator
// matching nnue/model.py::forward_quantized_np() and nnue/export.py bit-for-bit.
//
// Usage:
//   1. Call nnue::load_file(path) (or nnue::load_bytes(buf, len)) at startup.
//   2. On full board load / FEN: nnue::refresh_from_board(board, acc).
//   3. On piece edit: nnue::apply_piece(acc, color, type, sq, +1 or -1).
//   4. At leaf eval: nnue::evaluate(acc, board.stm) returns centipawns.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace nnue {

struct Header {
    uint16_t hidden;
    uint16_t num_inputs;
    uint8_t encoding;
    uint8_t flags; // bit0=hybrid, bit1=half_input, bit2=L1, bit3=king mirror + threats
    uint16_t qa;
    uint8_t s_shift;
    uint8_t out_shift;
    uint16_t reserved;
    int32_t out_mul;
    int64_t b_out_q;
};
static_assert(sizeof(Header) == 24, "NNUE Header must be 24 bytes packed");

struct Net {
    Header hdr{};
    std::vector<int8_t> w_ft;       // (num_inputs, hidden) row-major
    std::vector<uint16_t> s_q;      // (hidden)
    std::vector<int16_t> b_ft_q;    // (hidden)
    std::vector<int16_t> w_out_q;   // (2 * hidden) or (buckets * l1)
    std::vector<int32_t> out_b_q;   // (buckets) if l1 > 0
    std::vector<int32_t> l1_b_q;    // (l1) if l1 > 0
    std::vector<int8_t> l1_w_q;     // (2 * hidden * l1) if l1 > 0
    std::vector<int8_t> l1_w_t;     // (l1 * np) transposed & 32-padded for SIMD
    uint16_t l1_s_q = 0;
    uint8_t l1 = 0;
    uint8_t buckets = 1;
    std::vector<int16_t> base_half; // (num_inputs / 2) if hybrid
    bool loaded = false;
};

inline Net NET;

// Known at build time for embedded nets. Keep runtime sizes for standalone readers.
inline int width() {
#ifdef NNUE_HIDDEN
    return NNUE_HIDDEN;
#else
    return NET.hdr.hidden;
#endif
}

#ifdef NNUE_THREATS
#ifndef NNUE_EXT_DIV
#define NNUE_EXT_DIV 4
#endif
static_assert(NNUE_EXT_DIV == 1 || NNUE_EXT_DIV == 2 || NNUE_EXT_DIV == 4);
constexpr int threat_shift = NNUE_EXT_DIV == 4 ? 2 : NNUE_EXT_DIV == 2 ? 1 : 0;
// Lookup tables for the sums of two groups of eight int4 features per side.
inline int8_t threat_sum[4][256][NNUE_HIDDEN];
#endif

struct Acc {
#ifdef NNUE_THREATS
    int mirror[2]{};
#endif
#ifdef NNUE_HIDDEN
    // Board copies during search must not allocate.
    std::array<int16_t, NNUE_HIDDEN> v[2]{};
#else
    std::vector<int16_t> v[2];
#endif
    int32_t base_white = 0;    // sum of base_half from White's perspective
    int8_t pc = 0;             // total pieces on board (for output buckets)

#ifdef NNUE_THREATS
    // A move changes two or three feature rows. Sum their deltas before
    // writing each accumulator lane, using the pre-move king orientation.
    void apply_piece(int from, int to, int piece, int dest, int victim) {
        const int h = width();
        pc -= victim != 12;
        for (int c = 0; c < 2; c++) {
            int mask = mirror[c] ^ (c * 56);
            auto row = [&](int t, int sq) {
                return NET.w_ft.data() + h * (384 * ((t ^ c) & 1) + 64 * (t / 2) + (sq ^ mask));
            };
            auto a = row(piece, from), b = row(dest, to);
            if (victim < 12) {
                auto d = row(victim, to);
                for (int j = 0; j < h; j++) v[c][j] += b[j] - a[j] - d[j];
            } else
                for (int j = 0; j < h; j++) v[c][j] += b[j] - a[j];
        }
    }
#endif

    void reset() {
#ifdef NNUE_THREATS
        mirror[0] = mirror[1] = 0;
#endif
#ifdef NNUE_HIDDEN
        v[0].fill(0);
        v[1].fill(0);
#else
        v[0].assign(NET.hdr.hidden, 0);
        v[1].assign(NET.hdr.hidden, 0);
#endif
        base_white = 0;
        pc = 0;
    }
};

inline int feat_idx(int piece_color, int piece_type, int sq, int perspective) {
    int rel_color = piece_color != perspective;
    int s = perspective ? (sq ^ 56) : sq;
    if (NET.hdr.flags & 2) {
        int f = s & 7;
        int mf = f <= 3 ? f : 7 - f;
        int ms = (s >> 3) * 4 + mf;
        return rel_color * 192 + piece_type * 32 + ms;
    }
    return rel_color * 384 + piece_type * 64 + s;
}

inline void apply_piece(Acc& acc, int piece_color, int piece_type, int sq, int sign) {
    const int h = width();
#ifdef NNUE_THREATS
    const int iw = feat_idx(piece_color, piece_type, sq ^ acc.mirror[0], 0);
    const int ib = feat_idx(piece_color, piece_type, sq ^ acc.mirror[1], 1);
#else
    const int iw = feat_idx(piece_color, piece_type, sq, 0);
    const int ib = feat_idx(piece_color, piece_type, sq, 1);
#endif
    const int8_t* ww = NET.w_ft.data() + iw * h;
    const int8_t* wb = NET.w_ft.data() + ib * h;
    int16_t* av0 = acc.v[0].data();
    int16_t* av1 = acc.v[1].data();
    if (sign > 0) {
        for (int j = 0; j < h; ++j) {
            av0[j] = int16_t(av0[j] + ww[j]);
            av1[j] = int16_t(av1[j] + wb[j]);
        }
    } else {
        for (int j = 0; j < h; ++j) {
            av0[j] = int16_t(av0[j] - ww[j]);
            av1[j] = int16_t(av1[j] - wb[j]);
        }
    }
    if (NET.hdr.flags & 1) {
        int half = NET.hdr.num_inputs / 2;
        if (iw < half) acc.base_white += sign * NET.base_half[iw];
        if (ib < half) acc.base_white -= sign * NET.base_half[ib];
    }
    acc.pc = int8_t(acc.pc + sign);
}

#ifdef NNUE_THREATS
// Rebuild only the side whose king changed wings. The move has already
// updated the piece count and the other perspective.
inline void refresh_side(Acc& acc, int c, const uint8_t board[64]) {
    acc.mirror[c] ^= 7;
    acc.v[c].fill(0);
    for (int i = 0; i < 64; ++i) {
        int piece = board[i];
        if (piece == 12) continue;
        int idx = feat_idx(piece % 2, piece / 2, i ^ acc.mirror[c], c);
        const auto* w = NET.w_ft.data() + width() * idx;
        for (int j = 0; j < width(); ++j) acc.v[c][j] += w[j];
    }
}
#endif

inline void decode_weights(const uint8_t* src, size_t nbytes, Header hdr, std::vector<int8_t>& out) {
    const size_t n_in = hdr.num_inputs;
    const size_t h = hdr.hidden;
    const size_t total = n_in * h;
#if !defined(NNUE_ENC) || NNUE_ENC == 8
    if (hdr.encoding == 8) {
        out.assign(total, 0);
        const size_t files = (hdr.flags & 2) ? 4 : 8;
        size_t k = 0;
        for (size_t j = 0; j < h; ++j)
            for (size_t c = 0; c < 2; ++c)
                for (size_t p = 0; p < 6; ++p) {
                    const size_t r0 = !p, r1 = p ? 8 : 7, base = (c * 6 + p) * 8 * files;
                    for (size_t r = r0; r < r1; ++r)
                        for (size_t f = 0; f < files; ++f) {
                            const int idx = (base + r * files + f) * h + j;
                            const int pred = (r == r0 && !f) ? 0
                                : r == r0 ? out[idx - h]
                                : !f ? out[idx - files * h]
                                : (out[idx - files * h] + out[idx - h]) >> 1;
                            const int nib = (src[k >> 1] >> ((k & 1) * 4)) & 15;
                            ++k;
                            out[idx] = int8_t(((pred + nib + 8) & 15) - 8);
                        }
                }
        return;
    }
#endif
#if !defined(NNUE_ENC) || NNUE_ENC < 8
    std::vector<int8_t> flat(total, 0);
    const uint8_t e = hdr.encoding;
    size_t k = 0;
#if !defined(NNUE_ENC) || NNUE_ENC == 0 || NNUE_ENC == 1
    if (e == 0 || e == 1) std::memcpy(flat.data(), src, std::min(total, nbytes));
#endif
#if !defined(NNUE_ENC) || NNUE_ENC == 2 || NNUE_ENC == 3
    if (e == 2 || e == 3)
        for (size_t i = 0; i < nbytes && k < total; ++i)
            for (int v = src[i], t = 0; t < 5 && k < total; ++t, v /= 3)
                flat[k++] = int8_t((v % 3) - 1);
#endif
#if !defined(NNUE_ENC) || NNUE_ENC == 4 || NNUE_ENC == 5
    if (e == 4 || e == 5)
        for (size_t i = 0; i < nbytes && k < total; ++i) {
            flat[k++] = int8_t((src[i] & 15) - 8);
            if (k < total) flat[k++] = int8_t((src[i] >> 4) - 8);
        }
#endif
#if !defined(NNUE_ENC) || NNUE_ENC == 6 || NNUE_ENC == 7
    if (e == 6 || e == 7)
        for (size_t i = 0; i < nbytes && k < total; ++i)
            for (int v = src[i], t = 0; t < 4 && k < total; ++t)
                flat[k++] = int8_t(((v >> (2 * t)) & 3) - 1);
#endif
#if !defined(NNUE_ENC) || (NNUE_ENC & 1)
    if (e & 1) {
        out.resize(total);
        for (size_t j = 0; j < h; ++j)
            for (size_t f = 0; f < n_in; ++f)
                out[f * h + j] = flat[j * n_in + f];
    } else
#endif
        out.swap(flat);
#endif
}

inline bool load_bytes(const uint8_t* data, size_t size) {
    if (!data || size < sizeof(Header)) return false;
    Header hdr{};
    std::memcpy(&hdr, data, sizeof(Header));
    if (!hdr.hidden || hdr.num_inputs != ((hdr.flags & 2) ? 384 : 768) ||
#ifdef NNUE_THREATS
        hdr.flags != (12 | (NNUE_EXT_DIV == 2 ? 32 : NNUE_EXT_DIV == 1 ? 16 : 0)) ||
        hdr.encoding != 8 || hdr.s_shift != 10 ||
#else
        hdr.flags > 7 ||
#endif
        hdr.qa != 256 || hdr.encoding > 8 || hdr.s_shift > 16 ||
        hdr.out_shift != 32 || hdr.out_mul <= 0)
        return false;
    const bool has_l1 = (hdr.flags & 4) != 0;
    const size_t l1 = has_l1 ? (hdr.reserved & 255) : 0;
    const size_t buckets = has_l1 ? (hdr.reserved >> 8) : 1;
    if (has_l1 ? (!l1 || !buckets || buckets > 16) : (hdr.reserved != 0))
        return false;
#ifdef NNUE_HIDDEN
    if (hdr.hidden != NNUE_HIDDEN) return false;
#endif
#ifdef NNUE_S_SHIFT
    if (hdr.s_shift != NNUE_S_SHIFT) return false;
#endif
#ifdef NNUE_ENC
    if (hdr.encoding != NNUE_ENC) return false;
#endif
#ifdef NNUE_L1
    if (l1 != NNUE_L1 || buckets != NNUE_BUCKETS) return false;
#endif
    size_t off = sizeof(Header);
    const size_t h = hdr.hidden;
    const size_t n_in = hdr.num_inputs;
    const bool hybrid = (hdr.flags & 1) != 0;
    const size_t out_n = has_l1 ? buckets * l1 : 2 * h;
    const size_t l1_bytes = has_l1 ? buckets * 4 + 2 + l1 * 4 + h * l1 : 0;

    size_t need = h * 4 + out_n * 2 + l1_bytes + (hybrid ? n_in : 0);
    const unsigned per_byte[] = {1, 5, 2, 4, 2};
    const size_t group = per_byte[hdr.encoding / 2];
    const size_t n_weights = (hdr.encoding == 8 ? n_in - n_in / 24 : n_in) * h;
#ifdef NNUE_THREATS
    // The final 32 rows are threat weights, stored two per byte.
    if (size < 16 * h) return false;
    size -= 16 * h;
#endif
    if (off + need + (n_weights + group - 1) / group != size) return false;
    for (size_t i = off + need; i < size; ++i) {
        int v = data[i];
        if (group == 5 && v >= 243) return false;
        if (group == 4 && (v & (v >> 1) & 0x55)) return false;
    }
    // Bound the output sum and product before publishing the new network.
    int64_t room = INT64_MAX / hdr.out_mul;
#if !defined(NNUE_L1) || NNUE_L1 > 0
#ifndef NNUE_L1
    if (has_l1)
#endif
    {
        for (size_t b = 0; b < buckets; ++b) {
            int32_t ob;
            std::memcpy(&ob, data + off + 4 * h + out_n * 2 + b * 4, 4);
            int64_t r = room - (ob < 0 ? -int64_t(ob) : int64_t(ob));
            for (size_t k = 0; k < l1; ++k) {
                int16_t w;
                std::memcpy(&w, data + off + 4 * h + (b * l1 + k) * 2, 2);
                r -= int64_t(w < 0 ? -w : w) * hdr.qa * hdr.qa;
                if (r < 0) return false;
            }
        }
    }
#endif
#if !defined(NNUE_L1)
    else
#endif
#if !defined(NNUE_L1) || NNUE_L1 == 0
    {
        if (hdr.b_out_q < -room || hdr.b_out_q > room) return false;
        room -= hdr.b_out_q < 0 ? -hdr.b_out_q : hdr.b_out_q;
        for (size_t j = 0; j < 2 * h; ++j) {
            int16_t w;
            std::memcpy(&w, data + off + 4 * h + 2 * j, 2);
            room -= int64_t(w < 0 ? -w : w) * hdr.qa * hdr.qa;
            if (room < 0) return false;
        }
    }
#endif

    NET.hdr = hdr;
    NET.l1 = uint8_t(l1);
    NET.buckets = uint8_t(buckets);
    NET.s_q.resize(h);
    std::memcpy(NET.s_q.data(), data + off, h * 2); off += h * 2;
    NET.b_ft_q.resize(h);
    std::memcpy(NET.b_ft_q.data(), data + off, h * 2); off += h * 2;
    NET.w_out_q.resize(out_n);
    std::memcpy(NET.w_out_q.data(), data + off, out_n * 2); off += out_n * 2;
#if !defined(NNUE_L1) || NNUE_L1 > 0
#ifndef NNUE_L1
    if (has_l1)
#endif
    {
        NET.out_b_q.resize(buckets);
        std::memcpy(NET.out_b_q.data(), data + off, buckets * 4); off += buckets * 4;
        std::memcpy(&NET.l1_s_q, data + off, 2); off += 2;
        if (!NET.l1_s_q) return false;
        NET.l1_b_q.resize(l1);
        std::memcpy(NET.l1_b_q.data(), data + off, l1 * 4); off += l1 * 4;
        NET.l1_w_q.resize(2 * h * l1);
        for (size_t i = 0; i < h * l1; ++i) {
            uint8_t b = data[off + i];
            NET.l1_w_q[2 * i] = int8_t((b & 15) - 8);
            NET.l1_w_q[2 * i + 1] = int8_t((b >> 4) - 8);
        }
        const size_t np = (2 * h + 31) & ~size_t(31);
        NET.l1_w_t.assign(l1 * np, 0);
        for (size_t j = 0; j < 2 * h; ++j)
            for (size_t k = 0; k < l1; ++k)
#if defined(__AVX512VNNI__) && NNUE_L1 == 16
                // One dword per output, four adjacent input weights per lane.
                NET.l1_w_t[(j / 4 * 16 + k) * 4 + j % 4] = NET.l1_w_q[j * l1 + k];
#else
                NET.l1_w_t[k * np + j] = NET.l1_w_q[j * l1 + k];
#endif
        off += h * l1;
    }
#endif
#if !defined(NNUE_L1)
    else
#endif
#if !defined(NNUE_L1) || NNUE_L1 == 0
    {
        NET.out_b_q.clear();
        NET.l1_b_q.clear();
        NET.l1_w_q.clear();
        NET.l1_w_t.clear();
        NET.l1_s_q = 0;
    }
#endif
    if (hybrid) {
        NET.base_half.resize(n_in / 2);
        std::memcpy(NET.base_half.data(), data + off, n_in); off += n_in;
    } else {
        NET.base_half.clear();
    }
    decode_weights(data + off, size - off, hdr, NET.w_ft);
#ifdef NNUE_THREATS
    for (int c = 0; c < 4; ++c)
        for (int mask = 1; mask < 256; ++mask)
            for (size_t j = 0; j < h; ++j) {
                size_t index = (8 * c + __builtin_ctz(mask)) * h + j;
                int nibble = (data[size + index / 2] >> (4 * (index & 1))) & 15;
                threat_sum[c][mask][j] = threat_sum[c][mask & (mask - 1)][j] + nibble - 8;
            }
#endif
    NET.loaded = true;
    return true;
}

inline bool load_file(const char* path) {
    if (!path) return false;
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz <= 0) { std::fclose(f); return false; }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    size_t rd = std::fread(buf.data(), 1, buf.size(), f);
    std::fclose(f);
    if (rd != buf.size()) return false;
    return load_bytes(buf.data(), buf.size());
}

#ifdef NNUE_THREATS
inline int32_t evaluate(const Acc& acc, int stm, unsigned flags) {
#else
inline int32_t evaluate(const Acc& acc, int stm) {
#endif
    const int h = width();
#ifdef NNUE_S_SHIFT
#ifdef NNUE_THREATS
    constexpr int shift = NNUE_S_SHIFT + threat_shift;
#else
    constexpr int shift = NNUE_S_SHIFT;
#endif
#else
    const int shift = NET.hdr.s_shift;
#endif
    const int half = (1 << shift) / 2;
    int64_t sum;
#if !defined(NNUE_L1) || NNUE_L1 > 0
#ifdef NNUE_L1
    if constexpr (true) {
        constexpr int l1 = NNUE_L1;
        constexpr int bkts = NNUE_BUCKETS;
        constexpr int np = (2 * NNUE_HIDDEN + 31) & ~31;
#else
    if (NET.l1) {
        const int l1 = NET.l1;
        const int bkts = NET.buckets;
        const int np = (2 * h + 31) & ~31;
#endif
        alignas(32) uint8_t a8[512];
        for (int j = 2 * h; j < np; ++j) a8[j] = 0;
        for (int p = 0; p < 2; ++p) {
            const int c = stm ^ p;
            const auto* a = acc.v[c].data();
#ifdef NNUE_THREATS
            // Bring piece and threat weights to the same integer scale.
            const auto* white = threat_sum[c][flags & 255];
            const auto* black = threat_sum[!c][flags >> 8 & 255];
            const auto* extra1 = threat_sum[c + 2][flags >> 16 & 255];
            const auto* extra2 = threat_sum[!c + 2][flags >> 24];
#endif
            const int base = p * h;
#if defined(__AVX512BW__) && NNUE_S_SHIFT == 10 && NNUE_ENC == 8 && NNUE_HIDDEN % 32 == 0
            // Even at 32 pieces plus all 32 threats the shifted sum fits int16.
            // Center the unsigned scale before the signed rounded multiply.
            for (int j = 0; j < h; j += 32) {
                auto v = _mm512_loadu_si512(a + j);
#ifdef NNUE_THREATS
                // A pair sums 16 signed int4 weights, so it fits in one
                // signed byte. Widen before combining the two pairs.
                auto pair_sum = [j](const int8_t* x, const int8_t* y) {
                    return _mm512_cvtepi8_epi16(_mm256_add_epi8(
                        _mm256_loadu_si256((const __m256i*)(x + j)),
                        _mm256_loadu_si256((const __m256i*)(y + j))));
                };
                v = _mm512_add_epi16(_mm512_slli_epi16(v, threat_shift),
                    _mm512_add_epi16(pair_sum(white, black), pair_sum(extra1, extra2)));
#endif
                v = _mm512_slli_epi16(v, 15 - shift);
                auto s = _mm512_xor_si512(_mm512_loadu_si512(NET.s_q.data() + j), _mm512_set1_epi16(-32768));
                auto x = _mm512_add_epi16(v, _mm512_mulhrs_epi16(v, s));
                x = _mm512_adds_epi16(x, _mm512_loadu_si512(NET.b_ft_q.data() + j));
                x = _mm512_max_epi16(x, _mm512_setzero_si512());
                x = _mm512_slli_epi16(_mm512_min_epi16(x, _mm512_set1_epi16(256)), 7);
                x = _mm512_srli_epi16(_mm512_mulhi_epu16(x, x), 6);
                _mm256_storeu_si256((__m256i*)(a8 + base + j), _mm512_cvtusepi16_epi8(x));
            }
#else
            for (int j = 0; j < h; ++j) {
#ifdef NNUE_THREATS
                const int value = NNUE_EXT_DIV * a[j] + white[j] + black[j] + extra1[j] + extra2[j];
#else
                const int value = a[j];
#endif
                const int x = std::clamp(NET.b_ft_q[j] + ((value * NET.s_q[j] + half) >> shift), 0, 256);
                a8[base + j] = uint8_t(std::min(255, (x * x) >> 8));
            }
#endif
        }
        const int bkt = std::clamp((int(acc.pc) - 2) / (32 / bkts), 0, bkts - 1);
        sum = NET.out_b_q[bkt];
        const auto* wo = NET.w_out_q.data() + bkt * l1;
        const int64_t ls = NET.l1_s_q;
#if defined(__AVX512VNNI__) && NNUE_L1 == 16
        // Split the dot products into four independent dependency chains.
        __m512i sums[4]{};
        for (int j = 0; j < np; j += 16)
            for (int i = 0; i < 4; ++i) {
                int word;
                std::memcpy(&word, a8 + j + i * 4, 4);
                sums[i] = _mm512_dpbusd_epi32(sums[i], _mm512_set1_epi32(word),
                    _mm512_loadu_si512(NET.l1_w_t.data() + (j + i * 4) * 16));
            }
        int dots[16];
        _mm512_storeu_si512(dots, _mm512_add_epi32(_mm512_add_epi32(sums[0], sums[1]),
                                                  _mm512_add_epi32(sums[2], sums[3])));
        for (int k = 0; k < l1; ++k) {
            int32_t d = NET.l1_b_q[k] + dots[k];
#else
#ifdef __AVX2__
        const __m256i ones = _mm256_set1_epi16(1);
#endif
        for (int k = 0; k < l1; ++k) {
            const int8_t* w = NET.l1_w_t.data() + k * np;
            int32_t d = NET.l1_b_q[k];
#ifdef __AVX2__
            __m256i v = _mm256_setzero_si256();
            for (int j = 0; j < np; j += 32)
                v = _mm256_add_epi32(v, _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_load_si256((const __m256i*)(a8 + j)),
                                         _mm256_loadu_si256((const __m256i*)(w + j))), ones));
            __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xEE));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x55));
            d += _mm_cvtsi128_si32(s);
#else
            for (int j = 0; j < 2 * h; ++j) d += int32_t(a8[j]) * w[j];
#endif
#endif
            const int h1 = int(std::clamp((int64_t(d) * ls + 32768) >> 16, int64_t(0), int64_t(256)));
            sum += int64_t(h1 * h1 * wo[k]);
        }
    }
#endif
#if !defined(NNUE_L1)
    else
#endif
#if !defined(NNUE_L1) || NNUE_L1 == 0
    {
        sum = NET.hdr.b_out_q;
        for (int p = 0; p < 2; ++p) {
            const auto* a = acc.v[stm ^ p].data();
            const auto* w = NET.w_out_q.data() + p * h;
            int64_t dot = 0;
            for (int j = 0; j < h; ++j) {
                const int x = std::clamp(NET.b_ft_q[j] + ((a[j] * NET.s_q[j] + half) >> shift), 0, 256);
                dot += int64_t(x * x * w[j]);
            }
            sum += dot;
        }
    }
#endif
    int64_t cp = (sum * NET.hdr.out_mul) >> 32;
    if (NET.hdr.flags & 1)
        cp += stm ? -acc.base_white : acc.base_white;
    return int32_t(cp);
}

// Convenience helper for Quark's Board::board[64] (piece = type*2 + color, 12 = empty).
inline void refresh_from_board(const uint8_t board[64], Acc& acc) {
    acc.reset();
    for (int sq = 0; sq < 64; ++sq) {
        uint8_t p = board[sq];
        if (p < 12) apply_piece(acc, p & 1, p >> 1, sq, 1);
    }
#ifdef NNUE_THREATS
    for (int i = 0; i < 64; ++i)
        if (board[i] / 2 == 5 && !(i & 4)) refresh_side(acc, board[i] & 1, board);
#endif
}

} // namespace nnue
