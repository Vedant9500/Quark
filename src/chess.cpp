#include <bits/stdc++.h>

using namespace std;

using u8 = uint8_t;
using i16 = int16_t;
using i32 = int;
using u64 = uint64_t;
using null = void;
using HTable = i16[12][64];

#define OB
#define OB_MINI
#define OB_TABLES

// The minifier selects QUARK_NANO for both nano targets. Use the same
// search and evaluation in the unminified parity build.
#ifdef OB
#ifndef CHECK_MINI
#define OB_FULL
#define OB_CORE
#else
#define QUARK_NANO 1
#define OB_CYCLE
#endif
#endif

#ifdef OB
#if defined(__BMI2__)
#include <immintrin.h>
#endif
#endif

// Constants
#define TRUE 1
#define FALSE 0

#define WHITE 0
#define BLACK 1

#define PAWN 0
#define KNIGHT 1
#define BISHOP 2
#define ROOK 3
#define QUEEN 4
#define KING 5
#define TYPE_NONE 6

#define WHITE_PAWN 0
#define BLACK_PAWN 1
#define WHITE_KNIGHT 2
#define BLACK_KNIGHT 3
#define WHITE_BISHOP 4
#define BLACK_BISHOP 5
#define WHITE_ROOK 6
#define BLACK_ROOK 7
#define WHITE_QUEEN 8
#define BLACK_QUEEN 9
#define WHITE_KING 10
#define BLACK_KING 11
#define PIECE_NONE 12

#define A1 0
#define B1 1
#define C1 2
#define D1 3
#define E1 4
#define F1 5
#define G1 6
#define H1 7
#define A2 8
#define B2 9
#define C2 10
#define D2 11
#define E2 12
#define F2 13
#define G2 14
#define H2 15
#define A3 16
#define B3 17
#define C3 18
#define D3 19
#define E3 20
#define F3 21
#define G3 22
#define H3 23
#define A4 24
#define B4 25
#define C4 26
#define D4 27
#define E4 28
#define F4 29
#define G4 30
#define H4 31
#define A5 32
#define B5 33
#define C5 34
#define D5 35
#define E5 36
#define F5 37
#define G5 38
#define H5 39
#define A6 40
#define B6 41
#define C6 42
#define D6 43
#define E6 44
#define F6 45
#define G6 46
#define H6 47
#define A7 48
#define B7 49
#define C7 50
#define D7 51
#define E7 52
#define F7 53
#define G7 54
#define H7 55
#define A8 56
#define B8 57
#define C8 58
#define D8 59
#define E8 60
#define F8 61
#define G8 62
#define H8 63
#define SQUARE_NONE 64

#define MAX_PLY 256
#define MAX_MOVE 256

#define WIN 3e4
#define INF 32000
#define DRAW 0

#define CASTLED_NONE 0
#define CASTLED_WK 1
#define CASTLED_WQ 2
#define CASTLED_BK 4
#define CASTLED_BQ 8

#define BOUND_UPPER 0
#define BOUND_LOWER 1
#define BOUND_EXACT 2

#define MOVE_NONE 0

#define HIST_MAX 16384

#ifdef QUARK_NNUE
#define CORRHIST_SIZE 65536
#else
#ifdef OB_FULL_NNUE
#define CORRHIST_SIZE 65536
#else
#define CORRHIST_SIZE 16384
#endif
#endif

#define STACK_SIZE 264

#ifdef OB
    i32 THREADS = 1;
#else
    #define TT_BITS 20
    #define TT_SHIFT 44
    #define THREADS 1
#endif

// Captures with non-negative SEE score above this threshold.
#ifdef QUARK_NNUE
#define GOOD_CAPTURE 1000000
#else
#define GOOD_CAPTURE 1e6
#endif

// Keep the reference reduction table and the inlined formula in sync.
#ifdef QUARK_NANO
#define LMR_FACTOR .51
#define LMR_BASE .79
#define LMR_MIN_DEPTH 1
#define QUIET_BASE 3
#define ASPIRATION 14
#else
#ifdef QUARK_NNUE
#ifdef QUARK_TEACHER
#define LMR_FACTOR .58
#define LMR_BASE .78
#else
#define LMR_FACTOR .51
#define LMR_BASE .72
#endif
#define LMR_MIN_DEPTH 1
#define QUIET_BASE 3
#define ASPIRATION 19
#else
#ifdef OB_FULL_NNUE
#define LMR_FACTOR .51
#define LMR_BASE .72
#define LMR_MIN_DEPTH 1
#define QUIET_BASE 3
#define ASPIRATION 19
#else
#define LMR_FACTOR .43
#define LMR_BASE .83
#define LMR_MIN_DEPTH 2
#define QUIET_BASE 1
#define ASPIRATION 9
#endif
#endif
#endif

// Time
u64 now() {
    timespec t;
    clock_gettime(1, &t);
#ifdef OB
    return u64(t.tv_sec) * 1000 + t.tv_nsec / 1000000;
#else
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
#endif
}

// Move
i32 move_make(i32 from, i32 to, i32 promo = PAWN) {
    return from | to << 6 | promo << 12;
}

i32 move_from(i32 move) {
    return move & 63;
}

i32 move_to(i32 move) {
    return move >> 6 & 63;
}

i32 move_promo(i32 move) {
    return move >> 12;
}

// Bitboard
#define LSB countr_zero
#define POPCNT popcount
#define BSWAP byteswap

u8 CASTLE_MASK[64];
#ifdef OB_TABLES
u8 REDt[64][64];
u64 EVASIONS[64][64];
#endif
#ifdef QUARK_PEXT
// The minified BMI2 targets share this layout. Each square has one
// occupancy mask and attack slice for bishops (0) and rooks (1).
struct AttackTable {
    u64 knight, king, mask[2];
    u64* moves[2];
};
AttackTable ATTACKS[64];
u64 SLIDERS[107648];
#endif

#ifdef OB
struct AttackTable {
    u64 knight, king, white_pawns, black_pawns;
    u64 bishop_mask, rook_mask;
    u64 *bishop, *rook;
};
alignas(64) AttackTable ATTACKS[64];
#if defined(__BMI2__)
// Sum of 2^popcount(mask) over the 64 bishop and rook squares.
u64 SLIDERS[5248 + 102400];
#endif
#endif

u64 BEST_MOVE,
    VISITED_COUNT,
    TIME_START,
    TIME_SOFT,
    TIME_LIMIT,
#ifndef QUARK_PEXT
    DIAG[2][64],
#endif
    KEYS[13][65],
#ifdef OB
    VISITED[STACK_SIZE];
#else
    visited[STACK_SIZE * 2];
#endif

u64 north(u64 bitboard) {
    return bitboard << 8;
}

u64 south(u64 bitboard) {
    return bitboard >> 8;
}

u64 west(u64 bitboard) {
    return bitboard >> 1 & ~0x8080808080808080;
}

u64 east(u64 bitboard) {
    return bitboard << 1 & ~(~0ull / 255);
}

u64 nw(u64 bitboard) {
    return north(west(bitboard));
}

u64 ne(u64 bitboard) {
    return north(east(bitboard));
}

u64 sw(u64 bitboard) {
    return south(west(bitboard));
}

u64 se(u64 bitboard) {
    return south(east(bitboard));
}

#ifndef QUARK_PEXT
u64 ray(u64 mask, u64 occupied, auto func) {
    mask = func(mask);

    for (i32 i = 0; i < 6; i++)
        mask |= func(mask & ~occupied);

    return mask;
}

u64 hyperbola(u64 mask, u64 occupied, u64 line) {
    return line & ((occupied & line) - mask ^ BSWAP(BSWAP(occupied & line) - BSWAP(mask)));
}

#endif

// Get non-pawn attack mask
u64 attack(u64 mask, u64 occupied, i32 type) {
#ifdef QUARK_PEXT
    auto& table = ATTACKS[LSB(mask)];
    if (type == KNIGHT) return table.knight;
    if (type == KING) return table.king;
    return (type != ROOK) * table.moves[0][__builtin_ia32_pext_di(occupied, table.mask[0])] |
           (type != BISHOP) * table.moves[1][__builtin_ia32_pext_di(occupied, table.mask[1])];
#else
#ifdef OB
    if (type == KNIGHT) return ATTACKS[LSB(mask)].knight;
    if (type == KING) return ATTACKS[LSB(mask)].king;
#else
    // Knight
    if (type < BISHOP)
        return north(nw(mask) | ne(mask)) | south(sw(mask) | se(mask)) | east(ne(mask) | se(mask)) | west(nw(mask) | sw(mask));

    // King
    if (type > QUEEN)
        return north(mask) | south(mask) | east(mask) | west(mask) | nw(mask) | ne(mask) | sw(mask) | se(mask);

#endif
    // Slider
#ifdef OB
#if defined(__BMI2__)
    {
        auto& table = ATTACKS[LSB(mask)];
        u64 attacks = 0;
        if (type != ROOK) attacks |= table.bishop[_pext_u64(occupied, table.bishop_mask)];
        if (type != BISHOP) attacks |= table.rook[_pext_u64(occupied, table.rook_mask)];
        return attacks;
    }
#endif
#endif

    return
        (type != ROOK) * (hyperbola(mask, occupied, DIAG[0][LSB(mask)]) | hyperbola(mask, occupied, DIAG[1][LSB(mask)])) |
        (type > BISHOP) * (ray(mask, occupied, north) | ray(mask, occupied, south) | ray(mask, occupied, east) | ray(mask, occupied, west));
#endif
}

// Shared states
struct TTEntry {
    i16 key,
        move,
        score;
    u8 depth,
        bound;
#ifdef OB
};
#include "tt.h"
atomic<i32> STOP;
#else
#ifdef QUARK_NANO
} TTABLE[1 << TT_BITS];
#else
} *TTABLE = (TTEntry*)calloc(1ull << TT_BITS, 8);
#endif
i32 STOP;
#endif

#ifdef OB
#include "search_limits.h"

string move_str(i32 move) {
    if (move == MOVE_NONE) return "0000";
    string str;

    str += 97 + move_from(move) % 8;
    str += 49 + move_from(move) / 8;
    str += 97 + move_to(move) % 8;
    str += 49 + move_to(move) / 8;

    if (move_promo(move)) {
        str += " nbrq"[move_promo(move)];
    }

    return str;
}
#endif

#ifdef OB
void print_bitboard(u64 bitboard) {

    for (i32 rank = 7; rank >= 0; rank--) {
        char line[] = ". . . . . . . .";

        for (i32 file = 0; file < 8; file++) {
            if (bitboard & 1ull << (file | (rank << 3))) {
                line[2 * file] = 'X';
            }
        }

        printf("%s\n", line);
    }

    printf("\n");
}
#endif