#include "eval.cpp"

#define HASH_NONPAWN_WHITE 0
#define HASH_NONPAWN_BLACK 1
#define HASH_PAWN 2

#ifdef QUARK_THREATS
// Mini uses one thread and loads one network per process. Only the raw
// evaluation and attack information are reusable across search histories.
struct EvalEntry {
    // The slot index already checks the low 19 hash bits. Use those bits
    // for the signed score and the boolean pressure flag, retaining all
    // 45 remaining key bits. A zero signature is always a cache miss.
    u64 signature, attacks;
};
static EvalEntry eval_cache[524288];
#endif

struct Board {
    u64 checkers,
        hash,
        hash_corrhist[3],
        colors[2],
        pieces[6];
#ifndef QUARK_NANO
    i32 trend;
#endif
    u8 stm,
        castled,
        halfmove,
        enpassant = SQUARE_NONE,
        board[64];

#ifdef QUARK_NNUE
    nnue::Acc acc;
#endif

#ifdef QUARK_THREATS
    null edit(i32 square, i32 piece, i32 update = 1) {
#else
    null edit(i32 square, i32 piece) {
#endif
        // Remove any pieces that exist in this square
        i32 p = board[square];
#ifdef QUARK_NNUE
#ifdef QUARK_THREATS
        if (update && p < PIECE_NONE) nnue::apply_piece(acc, p % 2, p / 2, square, -1);
        if (update && piece < PIECE_NONE) nnue::apply_piece(acc, piece % 2, piece / 2, square, 1);
#else
        if (p < PIECE_NONE) nnue::apply_piece(acc, p % 2, p / 2, square, -1);
        if (piece < PIECE_NONE) nnue::apply_piece(acc, piece % 2, piece / 2, square, 1);
#endif
#endif

        if (p < PIECE_NONE)
            pieces[p / 2] ^= 1ull << square,
            colors[p % 2] ^= 1ull << square,

            hash ^= KEYS[p][square],
            (p < WHITE_KNIGHT ? hash_corrhist[HASH_PAWN] : hash_corrhist[p % 2]) ^= KEYS[p][square];

        // Place new piece
        p = piece;

        if (p < PIECE_NONE)
            pieces[p / 2] ^= 1ull << square,
            colors[p % 2] ^= 1ull << square,

            hash ^= KEYS[p][square],
            (p < WHITE_KNIGHT ? hash_corrhist[HASH_PAWN] : hash_corrhist[p % 2]) ^= KEYS[p][square];

        board[square] = piece;
    }

#ifdef OB
    u64 attackers(u64 mask) const {
        return attackers(mask, colors[WHITE] | colors[BLACK]);
    }

    u64 attackers(u64 mask, u64 occupied) const {
        auto& table = ATTACKS[LSB(mask)];
        return
            table.black_pawns & pieces[PAWN] & colors[BLACK] |
            table.white_pawns & pieces[PAWN] & colors[WHITE] |
#else
    u64 attackers(u64 mask) {
        return
            (nw(mask) | ne(mask)) & pieces[PAWN] & colors[BLACK] |
            (sw(mask) | se(mask)) & pieces[PAWN] & colors[WHITE] |
#endif
            attack(mask, 0, KNIGHT) & pieces[KNIGHT] |
            attack(mask, 0, KING) & pieces[KING] |
#ifdef OB
            attack(mask, occupied, BISHOP) & (pieces[BISHOP] | pieces[QUEEN]) |
            attack(mask, occupied, ROOK) & (pieces[ROOK] | pieces[QUEEN]);
#else
            attack(mask, colors[WHITE] | colors[BLACK], BISHOP) & (pieces[BISHOP] | pieces[QUEEN]) |
            attack(mask, colors[WHITE] | colors[BLACK], ROOK) & (pieces[ROOK] | pieces[QUEEN]);
#endif
    }

    i32 quiet(i32 move) {
        return board[move_to(move)] > BLACK_KING && !move_promo(move) && !(board[move_from(move)] < WHITE_KNIGHT && move_to(move) == enpassant);
    }

    i32 see(i32 move, i32 threshold) {
        // Move data
        i32 from = move_from(move),
            to = move_to(move),
            side = !stm;

        // Skip special moves such as promo and enpassant
        // We don't have to handle castling here since king moves are always safe
        if (move_promo(move) || board[from] < WHITE_KNIGHT && to == enpassant)
            return TRUE;

        // Return early if capturing this piece can't beat the threshold
        if ((threshold -= VALUE[board[to] / 2]) > 0)
            return FALSE;

        // Return early if we still beat the threshold after losing the piece
        if ((threshold += VALUE[board[from] / 2]) <= 0)
            return TRUE;

#ifdef OB
        // Keep the board intact. Filter removed pieces out of the attack
        // set and use the same occupancy to reveal sliding attacks.
        u64 occupied = (colors[WHITE] | colors[BLACK]) ^ (1ull << from);
        for (;;) {
            // Find the least valuable attacker of the side to move,
            // computing attack sets lazily in value order. Most exchanges
            // are decided by a pawn or knight, skipping the slider tables.
            const auto& table = ATTACKS[to];
            u64 side_occ = colors[side] & occupied;
            i32 type;
            u64 attackers_of_type =
                (side ? table.black_pawns : table.white_pawns) & pieces[PAWN] & side_occ;
            if (attackers_of_type) type = PAWN;
            else if (attackers_of_type = table.knight & pieces[KNIGHT] & side_occ) type = KNIGHT;
            else {
                u64 bishop_att = attack(1ull << to, occupied, BISHOP);
                if (attackers_of_type = bishop_att & pieces[BISHOP] & side_occ) type = BISHOP;
                else {
                    u64 rook_att = attack(1ull << to, occupied, ROOK);
                    if (attackers_of_type = rook_att & pieces[ROOK] & side_occ) type = ROOK;
                    else if (attackers_of_type = (bishop_att | rook_att) & pieces[QUEEN] & side_occ) type = QUEEN;
                    else if (attackers_of_type = table.king & pieces[KING] & side_occ) type = KING;
                    else break;
                }
            }
            side ^= 1;
            if ((threshold = VALUE[type] - threshold) < 0) {
                side ^= type == KING && (attackers(1ull << to, occupied) & occupied & colors[side]);
                break;
            }
            occupied ^= attackers_of_type & -attackers_of_type;
        }
#else
#ifdef QUARK_NNUE
        // Lazy attack probing in value order avoids slider lookups when a
        // pawn or knight already decides the capture sequence.
        u64 occ = (colors[WHITE] | colors[BLACK]) ^ (1ull << from), sq = 1ull << to;
        for (;;) {
            u64 side_occ = colors[side] & occ, att;
            i32 type;
            if (att = (side ? nw(sq) | ne(sq) : sw(sq) | se(sq)) & pieces[PAWN] & side_occ) type = PAWN;
            else if (att = attack(sq, 0, KNIGHT) & pieces[KNIGHT] & side_occ) type = KNIGHT;
            else {
                u64 b = attack(sq, occ, BISHOP);
                if (att = b & pieces[BISHOP] & side_occ) type = BISHOP;
                else {
                    u64 r = attack(sq, occ, ROOK);
                    if (att = r & pieces[ROOK] & side_occ) type = ROOK;
                    else if (att = (b | r) & pieces[QUEEN] & side_occ) type = QUEEN;
                    else if (att = attack(sq, 0, KING) & pieces[KING] & side_occ) type = KING;
                    else break;
                }
            }
            side ^= 1;
            if ((threshold = VALUE[type] - threshold) < 0) {
                side ^= type == KING && (((side ? nw(sq) | ne(sq) : sw(sq) | se(sq)) & pieces[PAWN] |
                    attack(sq, 0, KNIGHT) & pieces[KNIGHT] | attack(sq, 0, KING) & pieces[KING] |
                    attack(sq, occ, BISHOP) & (pieces[BISHOP] | pieces[QUEEN]) |
                    attack(sq, occ, ROOK) & (pieces[ROOK] | pieces[QUEEN])) & occ & colors[side]);
                break;
            }
            occ ^= att & -att;
        }
#else
        // Record the original colors masks
        u64 whites = colors[WHITE],
            blacks = colors[BLACK];

        // Remove the moving piece
        colors[stm] ^= 1ull << from;

        // Loop until one side runs out of attackers, or fail to beat the threshold
        for (; u64 threats = attackers(1ull << to) & colors[side];) {
            // Get the least valuable attacker
            i32 type = PAWN;

            for (; type < KING && !(pieces[type] & threats); type++);

            // Flip side to move
            side ^= 1;

            // Negamax
            // Check if we beat the threshold
            if ((threshold = VALUE[type] - threshold) < 0) {
                side ^= type == KING && attackers(1ull << to) & colors[side];
                break;
            }

            // Remove this attacker
            colors[!side] ^= 1ull << LSB(pieces[type] & threats);
        }
        
        // Restore the original colors masks
        colors[WHITE] = whites;
        colors[BLACK] = blacks;
#endif
#endif

        return side != stm;
    }

#ifdef OB
    // Start the TT fetch before copying the board. Special moves and changes
    // to castling rights may miss. make() still prefetches the exact key.
    void prefetch_child(i32 move) const {
        i32 from = move_from(move), to = move_to(move), piece = board[from];
        u64 predicted = hash ^ KEYS[piece][from] ^ KEYS[piece][to] ^
                        KEYS[PIECE_NONE][enpassant] ^ KEYS[PIECE_NONE][0];
        if (board[to] != PIECE_NONE)
            predicted ^= KEYS[board[to]][to];
        __builtin_prefetch(tt_cluster(predicted));
    }
#endif

#ifdef OB_FULL
    // Only a legal en passant capture distinguishes two repetition positions.
    i32 legal_ep(i32 target, i32 side) const {
        if (target / 8 != (side ? 2 : 5) || board[target] != PIECE_NONE ||
            board[target ^ 8] != WHITE_PAWN + !side)
            return SQUARE_NONE;

        const auto& table = ATTACKS[target];
        u64 candidates = (side ? table.black_pawns : table.white_pawns) & pieces[PAWN] & colors[side];
        u64 occupied = (colors[WHITE] | colors[BLACK] | (1ull << target)) ^ (1ull << (target ^ 8));
        for (; candidates; candidates &= candidates - 1) {
            // Both pawns leave their rank. Test discovered checks and remove
            // the captured pawn from the attack set even if it gave check.
            u64 after = occupied ^ (candidates & -candidates);
            if (!(attackers(pieces[KING] & colors[side], after) & colors[!side] & after))
                return target;
        }
        return SQUARE_NONE;
    }

    bool insufficient_material() const {
        if (pieces[PAWN] | pieces[ROOK] | pieces[QUEEN]) return false;
        if (pieces[KNIGHT]) return has_single_bit(pieces[KNIGHT] | pieces[BISHOP]);
        // Any number of bishops confined to one square color, including none.
        constexpr u64 dark = 0xaa55aa55aa55aa55ull;
        return !(pieces[BISHOP] & dark) || !(pieces[BISHOP] & ~dark);
    }
#endif

    u64 make(i32 move) {
        // Get move data
        i32 from = move_from(move),
            to = move_to(move),
            piece = board[from];

        // Update halfmove
        halfmove++;
        halfmove *= board[to] > BLACK_KING && piece > BLACK_PAWN;

        // Fuse the main piece edits into one accumulator pass. Castling
        // rook moves and en passant victims still use the ordinary edits.
#ifdef QUARK_THREATS
        i32 promote = move_promo(move) ? move_promo(move) * 2 + stm : piece;
        i32 victim = board[to];
        edit(to, promote, 0);
        edit(from, PIECE_NONE, 0);
#else
        edit(to, move_promo(move) ? move_promo(move) * 2 + stm : piece);
        edit(from, PIECE_NONE);
#endif

        // Enpassant
        hash ^= KEYS[PIECE_NONE][enpassant];

        if (piece < WHITE_KNIGHT && to == enpassant)
            edit(to ^ 8, PIECE_NONE);

        enpassant = piece < WHITE_KNIGHT && abs(from - to) == 16 ? to ^ 8 : SQUARE_NONE;
#ifdef OB_FULL
        if (enpassant != SQUARE_NONE) enpassant = legal_ep(enpassant, !stm);
#endif
        hash ^= KEYS[PIECE_NONE][enpassant];

        // Castling
        hash ^= KEYS[PIECE_NONE][castled];

        if (piece > BLACK_QUEEN && (castled |= 3 << stm * 2) && abs(from - to) == 2) {
            if (attackers(1ull << (from + to) / 2) & colors[!stm])
                return TRUE;

            edit(to + (to > from ? 1 : -2), PIECE_NONE);
            edit((from + to) / 2, WHITE_ROOK + stm);
        }

        castled |= CASTLE_MASK[from] | CASTLE_MASK[to];

        hash ^= KEYS[PIECE_NONE][castled];
        hash ^= KEYS[PIECE_NONE][0];

#ifdef OB
        __builtin_prefetch(tt_cluster(hash));
#else
#ifndef OB_TCEC
        __builtin_prefetch(TTABLE + (hash >> TT_SHIFT));
#ifdef QUARK_THREATS
        __builtin_prefetch(eval_cache + (hash & 524287));
#endif
#endif
#endif

#ifdef QUARK_THREATS
        // Overlap the table loads with the main accumulator update. The
        // en passant or castling edits above use the same orientation.
        acc.apply_piece(from, to, piece, promote, victim);
        // A king crossing the center changes the orientation of one accumulator.
        if (piece >= WHITE_KING && ((from ^ to) & 4))
            nnue::refresh_side(acc, stm, board);
#endif
        // Update side to move
        stm ^= 1;

        // In check
        checkers = attackers(pieces[KING] & colors[stm]) & colors[!stm];

        // Check if not legal. Test attack types in value order and stop
        // at the first hit; legal moves still compute every type.
#ifdef OB
        {
            u64 king = pieces[KING] & colors[!stm];
            auto& table = ATTACKS[LSB(king)];
            u64 enemy = colors[stm];
            if ((stm ? table.black_pawns : table.white_pawns) & pieces[PAWN] & enemy) return TRUE;
            if (table.knight & pieces[KNIGHT] & enemy) return TRUE;
            if (table.king & pieces[KING] & enemy) return TRUE;
            u64 occ = colors[WHITE] | colors[BLACK];
            if (attack(king, occ, BISHOP) & (pieces[BISHOP] | pieces[QUEEN]) & enemy) return TRUE;
            if (attack(king, occ, ROOK) & (pieces[ROOK] | pieces[QUEEN]) & enemy) return TRUE;
            return FALSE;
        }
#else
        return attackers(pieces[KING] & colors[!stm]) & colors[stm];
#endif
    }

    null add_pawn_moves(i32*& list, u64 targets, i32 offset) {
        for (; targets;) {
            i32 to = LSB(targets);
            targets &= targets - 1;

            i32 promo = (to < 8 || to > 55) * QUEEN;
            do *list++ = move_make(to - offset, to, promo);
            while (--promo > 0);
        }
    }

    null add_moves(i32*& list, u64 targets, u64 occupied, u64 mask, i32 type) {
        for (; mask;) {
            i32 from = LSB(mask);
            mask &= mask - 1;

            u64 attacks = attack(1ull << from, occupied, type) & targets;

            for (; attacks;) {
                i32 to = LSB(attacks);
                attacks &= attacks - 1;

                *list++ = move_make(from, to);
            }
        }
    }

#ifdef OB_FULL
    // TT keys are partial. Check the piece, geometry and special move flags
    // before trying a hash move. make() still tests pins and king safety.
    bool pseudo_legal(i32 move) const {
        int from = move_from(move), to = move_to(move), promo = move_promo(move);
        u64 src = 1ull << from, dst = 1ull << to;
        if (!(src & colors[stm]) || (dst & colors[stm])) return false;
        int type = board[from] / 2;
        u64 occupied = colors[WHITE] | colors[BLACK];
        if (type == PAWN) {
            if (promo < 0 || promo > QUEEN || bool(promo) != (to / 8 == (stm ? 0 : 7)))
                return false;
            if ((dst & colors[!stm]) || to == enpassant)
                return dst & (stm ? sw(src) | se(src) : nw(src) | ne(src));
            int step = stm ? -8 : 8;
            return to == from + step || (to == from + 2 * step && from / 8 == (stm ? 6 : 1)
                                         && board[from + step] == PIECE_NONE);
        }
        if (promo) return false;
        if (type == KING && from == E1 + 56 * stm && abs(to - from) == 2) {
            bool short_side = to > from;
            return !checkers && (~castled >> (2 * stm) & (short_side ? 1 : 2))
                && !(occupied & ((short_side ? 96ull : 14ull) << (56 * stm)))
                && board[(short_side ? H1 : A1) + 56 * stm] == WHITE_ROOK + stm;
        }
        return dst & attack(src, occupied, type);
    }

    static constexpr int QUIETS = 2;
#endif
    i32 movegen(i32* list, i32 is_all) {
        i32* list_start = list;

        u64 occupied = colors[WHITE] | colors[BLACK],
            targets = is_all ? ~colors[stm] : colors[!stm],
            pawns = pieces[PAWN] & colors[stm],
            pawns_push = (stm ? south(pawns) : north(pawns)) & ~occupied & (is_all ? -1 : 0xff000000000000ff),
            pawns_targets = colors[!stm] | (enpassant < SQUARE_NONE ? 1ull << enpassant : 0);

#ifdef OB_FULL
        if (is_all == QUIETS) {
            targets = ~occupied;
            pawns_push &= ~0xff000000000000ffull;
            pawns_targets = 0;
        }
#endif
#ifdef OB_TABLES
        u64 king_targets = targets;
        u64 allowed = ~0ull;
#ifndef CHECK_MINI
        if (checkers) {
            // A double check leaves only king moves. Let make() validate
            // en passant separately, since the captured pawn is off target.
            allowed = has_single_bit(checkers) ? EVASIONS[LSB(pieces[KING] & colors[stm])][LSB(checkers)] : 0;
            targets &= allowed;
            pawns_targets &= allowed | (enpassant < SQUARE_NONE ? 1ull << enpassant : 0);
        }
#endif
        // Test the destination of each push independently. A double push
        // can interpose even if the intermediate square is outside the ray.
        add_pawn_moves(list, pawns_push & allowed, stm ? -8 : 8);
        add_pawn_moves(list, (stm ? south(pawns_push & 0xff0000000000) : north(pawns_push & 0xff0000)) & ~occupied & allowed, stm ? -16 : 16);
#else
        // Pawn
        add_pawn_moves(list, pawns_push, stm ? -8 : 8);
        add_pawn_moves(list, (stm ? south(pawns_push & 0xff0000000000) : north(pawns_push & 0xff0000)) & ~occupied, stm ? -16 : 16);
#endif
        add_pawn_moves(list, (stm ? se(pawns) : nw(pawns)) & pawns_targets, stm ? -7 : 7);
        add_pawn_moves(list, (stm ? sw(pawns) : ne(pawns)) & pawns_targets, stm ? -9 : 9);

        // King
#ifdef OB_TABLES
        add_moves(list, king_targets, occupied, pieces[KING] & colors[stm], KING);
#else
        add_moves(list, targets, occupied, pieces[KING] & colors[stm], KING);
#endif

        // Knight
        add_moves(list, targets, occupied, pieces[KNIGHT] & colors[stm], KNIGHT);
        
        // Sliders
        add_moves(list, targets, occupied, (pieces[BISHOP] | pieces[QUEEN]) & colors[stm], BISHOP);
        add_moves(list, targets, occupied, (pieces[ROOK] | pieces[QUEEN]) & colors[stm], ROOK);

        // Castling
        if (is_all && !checkers && ~castled >> stm * 2 & 1 && !(occupied & 96ull << stm * 56)) *list++ = move_make(E1 + stm * 56, G1 + stm * 56);
        if (is_all && !checkers && ~castled >> stm * 2 & 2 && !(occupied & 14ull << stm * 56)) *list++ = move_make(E1 + stm * 56, C1 + stm * 56);

        return list - list_start;
    }

#ifdef OB
    i32 first_legal() {
        i32 moves[MAX_MOVE];
        i32 count = movegen(moves, TRUE);
        for (i32 i = 0; i < count; i++) {
            Board child = *this;
            if (!child.make(moves[i])) return moves[i];
        }
        return MOVE_NONE;
    }

    // Pawn structure is shared by both sides. Keep the color masks for an
    // exact hit check and store all passers on their original squares.
    struct PawnEntry {
        u64 white, black, passers;
        i32 score;
    };

    const PawnEntry& pawn_structure() const {
        static thread_local PawnEntry cache[1024];
        auto& entry = cache[hash_corrhist[HASH_PAWN] % size(cache)];
        u64 white = colors[WHITE] & pieces[PAWN], black = colors[BLACK] & pieces[PAWN];
        if (entry.white == white && entry.black == black) return entry;

        entry = {white, black, 0, 0};
        for (int side = WHITE; side <= BLACK; ++side) {
            u64 us = side ? BSWAP(black) : white, them = side ? BSWAP(white) : black;
            // Spread blocked or attacked squares strictly south.
            u64 blocked = south(them | se(them) | sw(them));
            blocked |= blocked >> 8;
            blocked |= blocked >> 16;
            blocked |= blocked >> 32;
            u64 passed = us & ~blocked;
            entry.passers |= side ? BSWAP(passed) : passed;
            i32 score = POPCNT(us & (ne(us) | nw(us))) * PAWN_PROTECTED -
                        POPCNT(us & (north(us) | us << 16)) * PAWN_DOUBLED;
            for (u64 mask = us; mask; mask &= mask - 1) {
                i32 sq = LSB(mask);
                score += PST[PAWN][sq];
                if (west(us) & (1ull << sq))
                    score += (get_data(sq / 8 + INDEX_PHALANX) + OFFSET_PHALANX) * SCALE;
                if (passed & (1ull << sq))
                    score += (get_data(sq / 8 + INDEX_PASSER) + OFFSET_PASSER) * SCALE;
            }
            entry.score += side ? -score : score;
        }
        return entry;
    }

    i32 eval() const {
#else
#ifdef QUARK_THREATS
#ifdef QUARK_ADAPTIVE
    i32 eval(u64& danger, i32& tactical) {
#else
    i32 eval(u64& danger) {
#endif
#else
    i32 eval() {
#endif
#endif
#ifdef QUARK_NNUE
#ifdef QUARK_THREATS
        EvalEntry& memo = eval_cache[hash & 524287];
        if (memo.signature && ((memo.signature ^ hash) >> 19) == 0) {
            danger = memo.attacks;
#ifdef QUARK_ADAPTIVE
            tactical = memo.signature & 65536;
#endif
            return i16(memo.signature);
        }

        // The low two bytes describe tactical features. Bits 0..4 encode pawn and minor-piece threats,
        // attacks on the queen, the bishop pair and double attacks near the king.
        // Bits 5..7 mark attacks on pieces and weak pawn or piece targets.
        u64 occ = colors[0] | colors[1], controls[2], twice[2];
        u64 flags[2]{};
        for (i32 c = 0; c < 2; c++) {
            u64 us = colors[c], them = colors[!c], pawns = us & pieces[PAWN],
                cover = c ? sw(pawns) | se(pawns) : nw(pawns) | ne(pawns),
                ring = attack(us & pieces[KING], 0, KING), minors = 0, rooks = 0;
            controls[c] = cover | ring;
            twice[c] = cover & ring;
#ifdef QUARK_T48
            u64 ep = them & pieces[PAWN], ecov = c ? nw(ep) | ne(ep) : sw(ep) | se(ep),
                safe = ~us & ~ecov, kzone = attack(them & pieces[KING], 0, KING), es = ecov;
            es |= c ? es << 8 : es >> 8;
            es |= c ? es << 16 : es >> 16;
            es |= c ? es << 32 : es >> 32;
            i32 mob[4]{}, katt = 0, mout = 0, rsemi = 0;
#endif
            for (u64 men = us & ~pawns & ~pieces[KING]; men; men &= men - 1) {
                i32 sq = LSB(men), t = board[sq] / 2;
                u64 moves = attack(1ull << sq, occ, t);
                twice[c] |= moves & controls[c];
                controls[c] |= moves;
                if (t < ROOK) minors |= moves;
                if (t == ROOK) rooks |= moves;
#ifdef QUARK_T48
                mob[t - 1] += POPCNT(moves & safe);
                katt += !!(moves & kzone);
                if (t < ROOK) { i32 rr = c ? 7 - sq / 8 : sq / 8; mout |= rr >= 3 && rr <= 5 && (cover >> sq & 1) && !(es >> sq & 1); }
                if (t == ROOK) { u64 fm = 0x0101010101010101ull << (sq & 7); rsemi |= (fm & pieces[PAWN]) && !(fm & pawns); }
#endif
            }
            flags[c] = !!(cover & them & ~pieces[PAWN]) +
                       2 * !!(minors & them & pieces[ROOK]) +
                       4 * !!((minors | rooks) & them & pieces[QUEEN]) +
                       8 * (POPCNT(us & pieces[BISHOP]) > 1) +
                       16 * !!(twice[c] & attack(them & pieces[KING], 0, KING)) +
                       32 * !!(controls[c] & them & ~pieces[PAWN]);
#ifdef QUARK_T48
            flags[c] += ((u64)((mob[0] >= 4) + 2 * (mob[1] >= 6) + 4 * (mob[2] >= 7) + 8 * (mob[3] >= 12) +
                16 * mout + 32 * rsemi + 64 * (katt >= 2))) << 32;
#endif
        }
        for (i32 c = 0; c < 2; c++) {
            u64 weak = controls[c] & colors[!c] & (~controls[!c] | (twice[c] & ~twice[!c]));
            flags[c] += 64 * !!(weak & pieces[PAWN]) + 128 * !!(weak & ~pieces[PAWN]);
            // The upper two bytes encode passed pawns, king pressure,
            // space and undefended targets. Fill the files behind enemy
            // pawns and their neighbors to identify passers.
            u64 enemy = colors[!c] & pieces[PAWN], ours = colors[c] & pieces[PAWN];
            u64 block = enemy | east(enemy) | west(enemy);
            block = c ? block << 8 : block >> 8;
            block |= c ? block << 8 : block >> 8;
            block |= c ? block << 16 : block >> 16;
            block |= c ? block << 32 : block >> 32;
            // A passer is advanced if it has reached the sixth rank.
            u64 passed = ours & ~block, advanced = passed & (c ? 0xffffffull : 0xffffff0000000000ull);
            u64 zone = attack(colors[!c] & pieces[KING], 0, KING);
            i32 space = POPCNT(controls[c] & ~controls[!c]) - POPCNT(controls[!c] & ~controls[c]);
            i32 extra = !!passed + 2 * !!advanced + 4 * !!((c ? south(passed) : north(passed)) & ~occ & ~controls[!c])
                + 8 * (POPCNT(zone & controls[c]) >= 3) + 16 * !!(zone & controls[c] & ~twice[!c])
                + 32 * (space > 0) + 64 * (space > 7) + 128 * !!(weak & ~controls[!c]);
            flags[c] += extra * 65536;
#ifdef QUARK_T48
            flags[c] += ((u64)(POPCNT(zone & controls[c] & ~twice[!c]) >= 2) * 128) << 32;
#endif
        }
        // Quiet history needs the same opponent attack map.
        danger = controls[!stm];
#ifdef QUARK_ADAPTIVE
        // Either side has a weak non-pawn target, double control of a
        // king-ring square or control of at least three ring squares.
        tactical = (flags[0] | flags[1]) & (128 + 16 + 8 * 65536);
#endif
        i32 score = nnue::evaluate(acc, stm, flags[0] + flags[1] * 256);
#else
        i32 score = nnue::evaluate(acc, stm);
#endif
        // Reduce the influence of the network on pruning in sparse endings.
        score = score * (145 + 4 * POPCNT(colors[0] | colors[1])) / 240;
#ifdef QUARK_THREATS
#ifdef QUARK_ADAPTIVE
        if (score == i16(score))
            memo = {(hash & ~524287ull) | (u64(!!tactical) << 16) | (score & 65535), danger};
#else
        if (score == i16(score))
            memo = {(hash & ~524287ull) | (score & 65535), danger};
#endif
#endif
        return score;
#else
#ifdef QUARK_NANO
        i32 eval = 0;
        i32 phases[2] {};
#else
        i32 eval = trend / 2 + (trend / 4 << 16),
            phases[2] {};
#endif

#ifdef OB
        const auto& pawns = pawn_structure();
        eval += pawns.score;
#endif
        for (i32 color = WHITE; color < 2; color++) {
#ifdef OB
            u64 pieces[6], colors[2];
            for (i32 type = PAWN; type < TYPE_NONE; type++)
                pieces[type] = color ? BSWAP(this->pieces[type]) : this->pieces[type];
            for (i32 side = WHITE; side <= BLACK; side++)
                colors[side] = color ? BSWAP(this->colors[side]) : this->colors[side];
#endif
            u64 pawns_us = pieces[PAWN] & colors[color],
                pawns_them = pieces[PAWN] & colors[!color],
                pawns_attacks = ne(pawns_us) | nw(pawns_us),
#ifdef QUARK_NANO
                pawns_threats = se(pawns_them) | sw(pawns_them);
#else
                pawns_threats = se(pawns_them) | sw(pawns_them),
                pawns_them_push = south(pawns_them) & ~(colors[WHITE] | colors[BLACK]),
                pawns_push_threats = se(pawns_them_push) | sw(pawns_them_push);
#endif

            i32 king_us = LSB(pieces[KING] & colors[color]),
                king_them = LSB(pieces[KING] & colors[!color]);

#ifdef OB_FULL
            u64 controlled = pawns_attacks;
#endif
#ifdef OB
            eval += (POPCNT(pieces[BISHOP] & colors[color]) > 1) * BISHOP_PAIR;
            u64 passed = (color ? BSWAP(pawns.passers) : pawns.passers) & pawns_us;
            for (; passed; passed &= passed - 1) {
                i32 sq = LSB(passed);
                auto distance = [sq](i32 king) {
                    return max(abs(sq / 8 + 1 - king / 8), abs(sq % 8 - king % 8));
                };
                eval += (get_data(distance(king_us) + INDEX_KING_PASSER_US) +
                         get_data(distance(king_them) + INDEX_KING_PASSER_THEM)) * SCALE;
            }

            #pragma GCC unroll 5
            for (i32 type = KNIGHT; type < TYPE_NONE; type++) {
#else
            eval +=
                // Bishop pair
                (POPCNT(pieces[BISHOP] & colors[color]) > 1) * BISHOP_PAIR -
                // Pawn doubled
                POPCNT(pawns_us & (north(pawns_us) | pawns_us << 16)) * PAWN_DOUBLED;

            for (i32 type = PAWN; type < TYPE_NONE; type++) {
#endif
                u64 mask = pieces[type] & colors[color];
                for (; mask;) {
                    i32 square = LSB(mask);
                    mask &= mask - 1;

                    // Phase
                    phases[color] += PHASE[type];

                    // PST
                    eval += PST[type][square];
#ifdef OB
                    {
#else
                    if (!type) {
                        // The loop already guarantees a friendly pawn on square.
#ifdef QUARK_NANO
                        if (west(pawns_us) & 1ull << square)
#else
                        if (west(pawns_us) & pawns_us & 1ull << square)
#endif
                            eval += (get_data(square / 8 + INDEX_PHALANX) + OFFSET_PHALANX) * SCALE;

                        // Passed pawn (ahead only, excluding own square)
                        if (!(~0ull / 255 << square + 8 & (pawns_them | pawns_threats)))
                            eval += (
                                // Passed pawn
                                get_data(square / 8 + INDEX_PASSER) +
                                // King distance
                                get_data(max(abs(square / 8 - king_us / 8 + 1), abs(square % 8 - king_us % 8)) + INDEX_KING_PASSER_US) +
                                get_data(max(abs(square / 8 - king_them / 8 + 1), abs(square % 8 - king_them % 8)) + INDEX_KING_PASSER_THEM) +
                                OFFSET_PASSER
                            ) * SCALE;

                        // Pawn protected
                        if (1ull << square & pawns_attacks)
                            eval += PAWN_PROTECTED;
                    }
                    else {
#endif
                        // Mobility
                        u64 mobility = attack(1ull << square, colors[WHITE] | colors[BLACK], type);

                        eval += (get_data(type + INDEX_MOBILITY) + OFFSET_MOBILITY) * POPCNT(mobility & ~colors[color] & ~pawns_threats);

#ifdef OB_FULL
                        controlled |= mobility;
#endif
#ifdef QUARK_NANO
                        // Each attacker counts once per enemy non-pawn it attacks.
                        eval += POPCNT(mobility & colors[!color] & ~pieces[PAWN]) * S(22, 8);
#endif
                        // Open file
                        if (!(~0ull / 255 << square % 8 & pieces[PAWN]))
                            eval += (type > QUEEN) * KING_OPEN + (type == ROOK) * ROOK_OPEN;

                        // Semi open file
                        if (!(~0ull / 255 << square % 8 & pawns_us))
                            eval += (type > QUEEN) * KING_SEMIOPEN + (type == ROOK) * ROOK_SEMIOPEN;

                        if (type > QUEEN)
                            // Pawn shield
                            eval += POPCNT(pawns_us & 460544 << 5 * (square % 8 > 2)) * PAWN_SHIELD * (square < A2);
                        else if (pieces[QUEEN])
                            // King attacker
                            eval += POPCNT(mobility & attack(1ull << king_them, 0, KING)) * (get_data(type + INDEX_KING_ATTACK) + OFFSET_KING_ATTACK);

                        // Both threat tables contain only knight through queen.
#ifdef QUARK_NANO
                        if (type != KING && 1ull << square & pawns_threats)
                            eval -= (get_data(type + INDEX_THREAT) + OFFSET_THREAT) * SCALE;
#else
                        if (type != KING) {
                            if (1ull << square & pawns_threats)
                                eval -= (get_data(type + INDEX_THREAT) + OFFSET_THREAT) * SCALE;
                            if (1ull << square & pawns_push_threats)
                                eval -= get_data(type + INDEX_PUSH_THREAT) + OFFSET_PUSH_THREAT;
                        }
#endif

                        // Minor behind pawn
                        if (type < ROOK && 256ull << square & pieces[PAWN])
                            eval += MINOR_BEHIND_PAWN;
                    }
                }
            }

#ifdef OB
#else
            // Flip board
            for (i32 type = PAWN; type < TYPE_NONE; type++)
                pieces[type] = BSWAP(pieces[type]),
                colors[type % 2] = BSWAP(colors[type % 2]);
#endif

#ifdef OB_FULL
            // Count each controlled square once, including defended pieces.
            eval += POPCNT(controlled) * S(7, -2);
#endif
            eval = -eval;
        }

        // Scaling
        i32 strong = eval < 0,
            phase = phases[WHITE] + phases[BLACK],
            x = POPCNT(pieces[PAWN] & colors[strong]);

#ifdef OB_FULL
        phase = min(phase, 24);
#endif
        if (stm) eval = -eval;
        return (
            i16(eval) * phase +
            // Endgame eval
#ifdef OB_FULL
            // A negative packed midgame score borrowed one endgame unit.
            ((eval + 0x8000) >> 16) * (
#else
            (eval >> 16) * (
#endif
                // Scale eval down for positions with no pawns and low material difference
                !x && phases[strong] - phases[!strong] < 2 ? 1 :
                // Scale eval down with the number of pawns
                8 + x
            ) / 16 * (24 - phase)
        ) / 24 + TEMPO;
#endif
    }

#ifdef OB_MINI
    void from_fen(istream& fen) {
        memset(this, 0, sizeof(Board));
        memset(board, PIECE_NONE, 64);

        string token;

        // Set pieces
        fen >> token;

        i32 square = 56;

        for (char c : token) {
            if (isdigit(c)) {
                square += c - '0';
            }
            else if (c == '/') {
                square -= 16;
            }
            else {
                i32 piece =
                    c == 'P' ? WHITE_PAWN :
                    c == 'N' ? WHITE_KNIGHT :
                    c == 'B' ? WHITE_BISHOP :
                    c == 'R' ? WHITE_ROOK :
                    c == 'Q' ? WHITE_QUEEN :
                    c == 'K' ? WHITE_KING :
                    c == 'p' ? BLACK_PAWN :
                    c == 'n' ? BLACK_KNIGHT :
                    c == 'b' ? BLACK_BISHOP :
                    c == 'r' ? BLACK_ROOK :
                    c == 'q' ? BLACK_QUEEN :
                    c == 'k' ? BLACK_KING :
                    PIECE_NONE;

                edit(square, piece);

                square += 1;
            }
        }

#ifdef QUARK_THREATS
        for (i32 c = 0; c < 2; c++)
            if (!(LSB(pieces[KING] & colors[c]) & 4)) nnue::refresh_side(acc, c, board);
#endif
        // Side to move
        fen >> token;

        if (token == "b") {
            stm = BLACK;
            hash ^= KEYS[PIECE_NONE][0];
        }

        // Castling rights
        fen >> token;

        castled = CASTLED_WK | CASTLED_WQ | CASTLED_BK | CASTLED_BQ;

        for (char c : token) {
            if (c == 'K') castled ^= CASTLED_WK;
            if (c == 'Q') castled ^= CASTLED_WQ;
            if (c == 'k') castled ^= CASTLED_BK;
            if (c == 'q') castled ^= CASTLED_BQ;
        }

        hash ^= KEYS[PIECE_NONE][castled];

        // Enpassant square
        fen >> token;

        enpassant = SQUARE_NONE;

        if (token != "-") {
            enpassant = (token[1] - '1') * 8 + token[0] - 'a' + A1;
#endif
#ifdef OB_FULL
            enpassant = legal_ep(enpassant, stm);
#endif
#ifdef OB_MINI
            hash ^= KEYS[PIECE_NONE][enpassant];
        }

        // Halfmove counter
        fen >> token;

        halfmove = stoi(token);

        // Fullmove counter;
        fen >> token;

        // Check
        checkers = attackers(pieces[KING] & colors[stm]) & colors[!stm];
    }
#endif

    null startpos() {
        *this = {};

        for (auto& sq : board)
            sq = PIECE_NONE;

        hash ^= KEYS[PIECE_NONE][castled];

        for (i32 i = 0; i < 8; i++)
            edit(i + A1, LAYOUT[i] * 2 + WHITE),
            edit(i + A8, LAYOUT[i] * 2 + BLACK),
            edit(i + A2, WHITE_PAWN),
            edit(i + A7, BLACK_PAWN);
    }
} BOARD;