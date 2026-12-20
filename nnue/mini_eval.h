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

namespace nnue {

struct Header {
    uint16_t hidden;
    uint16_t num_inputs;
    uint8_t encoding;
    uint8_t flags; // bit0=hybrid, bit1=half_input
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
    std::vector<int16_t> w_out_q;   // (2 * hidden)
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

struct Acc {
#ifdef NNUE_HIDDEN
    // Board copies during search must not allocate.
    std::array<int16_t, NNUE_HIDDEN> v[2]{};
#else
    std::vector<int16_t> v[2];
#endif
    int32_t base_white = 0;    // sum of base_half from White's perspective

    void reset() {
#ifdef NNUE_HIDDEN
        v[0].fill(0);
        v[1].fill(0);
#else
        v[0].assign(NET.hdr.hidden, 0);
        v[1].assign(NET.hdr.hidden, 0);
#endif
        base_white = 0;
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
    const int iw = feat_idx(piece_color, piece_type, sq, 0);
    const int ib = feat_idx(piece_color, piece_type, sq, 1);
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
}

inline void decode_weights(const uint8_t* src, size_t nbytes, Header hdr, std::vector<int8_t>& out) {
    const size_t n_in = hdr.num_inputs;
    const size_t h = hdr.hidden;
    const size_t total = n_in * h;
    std::vector<int8_t> flat(total, 0);
    const uint8_t enc = hdr.encoding;
    size_t k = 0;

    if (enc == 0 || enc == 1) { // i8
        std::memcpy(flat.data(), src, std::min(total, nbytes));
    } else if (enc == 2 || enc == 3) { // base-3 (5 trits/byte)
        for (size_t i = 0; i < nbytes && k < total; ++i) {
            int v = src[i];
            for (int t = 0; t < 5 && k < total; ++t) {
                flat[k++] = int8_t((v % 3) - 1);
                v /= 3;
            }
        }
    } else if (enc == 4 || enc == 5) { // i4 nibble (+8 offset)
        for (size_t i = 0; i < nbytes && k < total; ++i) {
            flat[k++] = int8_t((src[i] & 15) - 8);
            if (k < total) flat[k++] = int8_t((src[i] >> 4) - 8);
        }
    } else if (enc == 6 || enc == 7) { // 2-bit ternary (4 trits/byte)
        for (size_t i = 0; i < nbytes && k < total; ++i) {
            int v = src[i];
            for (int t = 0; t < 4 && k < total; ++t) {
                flat[k++] = int8_t(((v >> (2 * t)) & 3) - 1);
            }
        }
    }

    if (enc & 1) {
        out.resize(total); // column-major -> row-major
        for (size_t j = 0; j < h; ++j)
            for (size_t f = 0; f < n_in; ++f)
                out[f * h + j] = flat[j * n_in + f];
    } else {
        out.swap(flat);
    }
}

inline bool load_bytes(const uint8_t* data, size_t size) {
    if (!data || size < sizeof(Header)) return false;
    Header hdr{};
    std::memcpy(&hdr, data, sizeof(Header));
    if (!hdr.hidden || hdr.num_inputs != ((hdr.flags & 2) ? 384 : 768) ||
        hdr.flags > 3 || hdr.qa != 256 || hdr.encoding > 7 || hdr.s_shift > 16 ||
        hdr.out_shift != 32 || hdr.out_mul <= 0 || hdr.reserved)
        return false;
#ifdef NNUE_HIDDEN
    if (hdr.hidden != NNUE_HIDDEN) return false;
#endif
#ifdef NNUE_S_SHIFT
    if (hdr.s_shift != NNUE_S_SHIFT) return false;
#endif
    size_t off = sizeof(Header);
    const size_t h = hdr.hidden;
    const size_t n_in = hdr.num_inputs;
    const bool hybrid = (hdr.flags & 1) != 0;

    size_t need = h * 2 + h * 2 + h * 4 + (hybrid ? n_in : 0);
    const unsigned per_byte[] = {1, 5, 2, 4};
    const size_t group = per_byte[hdr.encoding / 2];
    if (off + need + (n_in * h + group - 1) / group != size) return false;
    for (size_t i = off + need; i < size; ++i) {
        int v = data[i];
        if (group == 5 && v >= 243) return false;
        if (group == 4 && (v & (v >> 1) & 0x55)) return false;
    }
    // Bound the output sum and product before publishing the new network.
    int64_t room = INT64_MAX / hdr.out_mul;
    if (hdr.b_out_q < -room || hdr.b_out_q > room) return false;
    room -= hdr.b_out_q < 0 ? -hdr.b_out_q : hdr.b_out_q;
    for (size_t j = 0; j < 2 * h; ++j) {
        int16_t w;
        std::memcpy(&w, data + off + 4 * h + 2 * j, 2);
        room -= int64_t(w < 0 ? -w : w) * hdr.qa * hdr.qa;
        if (room < 0) return false;
    }

    NET.hdr = hdr;
    NET.s_q.resize(h);
    std::memcpy(NET.s_q.data(), data + off, h * 2); off += h * 2;
    NET.b_ft_q.resize(h);
    std::memcpy(NET.b_ft_q.data(), data + off, h * 2); off += h * 2;
    NET.w_out_q.resize(2 * h);
    std::memcpy(NET.w_out_q.data(), data + off, h * 4); off += h * 4;
    if (hybrid) {
        NET.base_half.resize(n_in / 2);
        std::memcpy(NET.base_half.data(), data + off, n_in); off += n_in;
    } else {
        NET.base_half.clear();
    }
    decode_weights(data + off, size - off, hdr, NET.w_ft);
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

inline int32_t evaluate(const Acc& acc, int stm) {
    const int h = width();
#ifdef NNUE_S_SHIFT
    constexpr int shift = NNUE_S_SHIFT;
#else
    const int shift = NET.hdr.s_shift;
#endif
    const int half = (1 << shift) / 2;
    int64_t sum = NET.hdr.b_out_q;
    // With QA=256 each signed product fits int32, including -32768 * 256^2.
    // Widen before summing. Fixed h and shift let the compiler vectorize
    // the two reductions independently, including non-multiple SIMD tails.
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
}

} // namespace nnue
