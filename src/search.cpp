#include "board.cpp"

#ifdef OB_FULL_NNUE
#include "../nnue/full_rt.h"
#endif
#ifdef OB_NNUE
#ifndef OB_FULL_NNUE
#include "../nnue/full_eval.h"
#endif
#endif

// Mini's NNUE scores and history tables use separately tuned margins.
// Keep the other targets' original constants in one place. The minifier
// substitutes the numbers directly in each packed build.
#ifdef QUARK_NNUE
#define PAWN_CORR_DIV 139
#define CONT_CORR_DIV 162
#ifdef QUARK_TEACHER
#define RFP_MARGIN 69
#define RFP_IMPROVING 50
#else
#define RFP_MARGIN 82
#define RFP_IMPROVING 43
#endif
#define NMP_MARGIN 40
#define FUTILITY_MARGIN 45
#define FUTILITY_HISTORY_DIV 24
#define FUTILITY_BASE 64
#define SEE_MARGIN 125
#define DOUBLE_MARGIN 16
#define TRIPLE_MARGIN 49
#define QUIET_LMR_DIV 10240
#define CAPTURE_LMR_DIV 2800
#define DEEPER_MARGIN 74
#define SHALLOWER_MARGIN 3
#define HISTORY_BONUS 235
#define HISTORY_CAP 1550
#define CORR_LIMIT 430
#define CORR_SCALE 3
#else
#ifdef OB_FULL_NNUE
#define PAWN_CORR_DIV 139
#define CONT_CORR_DIV 162
#define RFP_MARGIN 82
#define RFP_IMPROVING 43
#define NMP_MARGIN 40
#define FUTILITY_MARGIN 45
#define FUTILITY_HISTORY_DIV 24
#define FUTILITY_BASE 64
#define SEE_MARGIN 125
#define DOUBLE_MARGIN 16
#define TRIPLE_MARGIN 49
#define QUIET_LMR_DIV 10240
#define CAPTURE_LMR_DIV 2800
#define DEEPER_MARGIN 74
#define SHALLOWER_MARGIN 3
#define HISTORY_BONUS 235
#define HISTORY_CAP 1550
#define CORR_LIMIT 430
#define CORR_SCALE 3
#else
#define PAWN_CORR_DIV 105
#define CONT_CORR_DIV 118
#define RFP_MARGIN 70
#define RFP_IMPROVING 70
#define NMP_MARGIN 28
#define FUTILITY_MARGIN 76
#define FUTILITY_HISTORY_DIV 27
#define FUTILITY_BASE 89
#define SEE_MARGIN 74
#define DOUBLE_MARGIN 9
#define TRIPLE_MARGIN 33
#define QUIET_LMR_DIV 8432
#define CAPTURE_LMR_DIV 3990
#define DEEPER_MARGIN 50
#define SHALLOWER_MARGIN 7
#define HISTORY_BONUS 200
#define HISTORY_CAP 1715
#define CORR_LIMIT 596
#define CORR_SCALE 7
#endif
#endif

// History
null update_history(i16& entry, i32 bonus) {
    entry += bonus - entry * abs(bonus) / HIST_MAX;
}

#ifdef OB
// Only publish finished iterations. A stopped aspiration search can leave
// a different move in root_move without a usable score.
struct SearchResult {
    i32 move, score, depth;

    void report(u64 total) const {
        osyncstream info(cout);
        info << "info depth " << depth << " score ";
        if (score >= WIN) info << "mate " << (INF - score + 1) / 2;
        else if (score <= -WIN) info << "mate " << (-INF - score) / 2;
        else info << "cp " << score;
        u64 elapsed = max(now() - TIME_START, u64(1));
        info << " nodes " << total << " nps " << total * 1000 / elapsed
             << " pv " << move_str(move) << endl;
    }
};

// Helpers contribute in batches to keep shared writes off the hot path.
alignas(64) atomic<u64> HELPER_NODES;
#endif

#ifdef OB_FULL
#include "movepicker.h"
#endif

#ifdef QUARK_NNUE
#ifdef OB_MINI
// Bench only. Zero leaves the timed engine and fixed-depth bench unchanged.
u64 profile_limit, profile_index;
// Keep promotion choices separate, unlike the small time-management table.
u64 branch_nodes[5 * 4096];
i32 trace_branches, trace_reductions, branch_moves[MAX_MOVE], branch_count;

void print_move(i32 m) {
    cout << char(97 + move_from(m) % 8) << char(49 + move_from(m) / 8)
         << char(97 + move_to(m) % 8) << char(49 + move_to(m) / 8);
    if (move_promo(m)) cout << " nbrq"[move_promo(m)];
}
#endif
#endif

// Search thread
struct Thread {
#ifdef OB_NNUE
    nnue::SearchStack net;
#endif
    HTable nhist[6],
        conthist[12][64],
        *stack_conthist[STACK_SIZE];
    u64 nodes,
        nodes_table[4096];
#ifdef OB
    u64 visited[STACK_SIZE * 2];
    i16 id;
    i32 root_move;
    SearchResult completed;
#endif
#ifdef OB_FULL_NNUE
    u64 cur_danger = 0;
    i32 cur_tactical = TRUE, cur_depth = 0;
    i16 qhist[2][2][2][4096],
#else
#ifdef QUARK_NNUE
    i16 qhist[2][2][2][4096],
#else
    i16 qhist[2][4096],
#endif
#endif
        corrhist[2][CORRHIST_SIZE],
        stack_eval[STACK_SIZE],
        cutoff_count[STACK_SIZE];

#ifdef OB_FULL_NNUE
    i16& history_full(const Board& b, i32 move, u64 dng) {
        return qhist[!!(dng >> move_from(move) & 1)][!!(dng >> move_to(move) & 1)][b.stm][move & 4095];
    }
#endif

    i32 search(Board& board, i32 alpha, i32 beta, i32 ply, i32 depth, i32 is_pv = FALSE, i32 excluded = MOVE_NONE) {
        // All search variables
        i32 eval,
            score,
            best = -INF,
            is_improving = FALSE,
            quiet_count = 0,
            legals = 0,
            bound = BOUND_UPPER,
#ifdef OB_FULL
            // Allow for a hash move that is also in the generated batch.
            move_scores[MovePicker::capacity],
            move_list[MovePicker::capacity];
#else
            move_scores[MAX_MOVE],
            move_list[MAX_MOVE];
#endif

        // Clamp depth for qsearch
        depth = max(depth, 0);

        // Abort
#ifdef OB
        if (LIMITS.nodes && (THREADS == 1 ? nodes : SEARCH_NODES.fetch_add(1, memory_order_relaxed)) >= LIMITS.nodes) {
            STOP = true;
            return DRAW;
        }
        if (!(++nodes & 4095)) {
            if (id) HELPER_NODES.fetch_add(4096, memory_order_relaxed);
            else if (time_up(LIMITS.hard)) STOP = true;
        }
#else
#ifdef QUARK_NNUE
#ifdef OB_MINI
        if (profile_limit && nodes >= profile_limit) {
            STOP = TRUE;
            return DRAW;
        }
#endif
#endif
        if (!(++nodes & 4095) && now() > TIME_LIMIT)
            STOP++;
#endif

        if (STOP || ply >= MAX_PLY)
            return DRAW;

        // Oracle
#ifdef OB_FULL
        if (board.insufficient_material()) return DRAW;
#endif

#ifdef QUARK_NNUE
        if (ply && !(board.pieces[PAWN] | board.pieces[ROOK] | board.pieces[QUEEN]) &&
            POPCNT(board.colors[0] | board.colors[1]) <= 3) return DRAW;
#endif

        // Game history and the current line form one reversible sequence.
        // Three occurrences require at least eight plies. A null move resets
        // halfmove, cutting off all positions before it.
        i32 index = VISITED_COUNT + ply, matches = 0;
        visited[index] = board.hash;
#ifdef OB_FULL
        i32 limit = min(index, i32(board.halfmove));
        if (limit >= 8)
            for (i32 i = 4; i <= limit; i += 2)
#else
        if (ply)
            for (i32 i = 4; i <= index && i <= board.halfmove; i += 2)
#endif
#ifdef OB_CYCLE
                // A cycle in our search line can be repeated. Before the
                // root we need two earlier occurrences in the game.
                if (visited[index - i] == board.hash && (i <= ply || ++matches == 2))
#else
                if (visited[index - i] == board.hash && ++matches == 2)
#endif
                    return DRAW;

        // Fifty-move rule
        if (ply && board.halfmove > 99)
#ifdef OB_FULL
            return board.checkers && !board.first_legal() ? ply - INF : DRAW;
#else
            return DRAW;
#endif

#ifdef OB
        // Evaluate while the TT prefetch from make() is in flight. A TT
        // cutoff can discard this work, so leave history lookups until later.
#ifndef OB_NNUE
        const i32 static_eval = board.checkers ? 0 : board.eval();
#endif
        TTProbe slot(board.hash);
        TTEntry tt = slot.entry;
#else
#ifdef QUARK_NNUE
        // Two slots per bucket, with the same 8 MiB total capacity.
        i32 slot = board.hash >> TT_SHIFT & -2;
        if (TTABLE[slot].key != i16(board.hash) &&
            (TTABLE[slot + 1].key == i16(board.hash) ||
             TTABLE[slot].key && (!TTABLE[slot + 1].key || TTABLE[slot].depth > TTABLE[slot + 1].depth)))
            slot++;
        TTEntry tt = TTABLE[slot];
#else
        TTEntry tt = TTABLE[board.hash >> TT_SHIFT];
#endif
        if (tt.key != i16(board.hash))
            tt = {};
#endif

#ifdef QUARK_NNUE
        // Bit 2 marks positions previously searched on the principal variation.
        i32 pvnode = is_pv || (tt.bound & 4);
        tt.bound &= 3;
#endif
#ifdef OB_FULL_NNUE
        // Bit 2 marks positions previously searched on the principal variation.
        i32 pvnode = is_pv || (tt.bound & 4);
        tt.bound &= 3;
#endif
        // Convert mate distances from node-relative to root-relative.
        tt.score += abs(tt.score) >= WIN ? (tt.score > 0 ? -ply : ply) : 0;

        // Cutoff
        if (tt.key && !is_pv && !excluded && depth <= tt.depth && tt.bound != tt.score < beta)
#ifdef OB_FULL_NNUE
        {
            if (depth && tt.move && tt.score >= beta && board.quiet(tt.move) && board.board[move_from(tt.move)] < PIECE_NONE)
                update_history(stack_conthist[ply + 3][0][board.board[move_from(tt.move)]][move_to(tt.move)], 120 * min(depth, 8));
            return tt.score;
        }
#else
#ifdef QUARK_NNUE
        {
            // A hash hit might be a partial-key collision. Check the source
            // before indexing continuation history by the moving piece.
            if (depth && tt.move && tt.score >= beta && board.quiet(tt.move) && board.board[move_from(tt.move)] < PIECE_NONE)
                update_history(stack_conthist[ply + 3][0][board.board[move_from(tt.move)]][move_to(tt.move)], 120 * min(depth, 8));
#endif
            return tt.score;
#ifdef QUARK_NNUE
        }
#endif
#endif

#ifdef OB_FULL_NNUE
        // Internal iterative reduction when the TT offers no move to try first.
        if (depth >= 4 + pvnode && !tt.move && !excluded) depth--;
        // Mate-distance pruning.
        if (ply) {
            alpha = max(alpha, ply - INF);
            beta = min(beta, INF - ply - 1);
            if (alpha >= beta) return alpha;
        }
#endif

#ifdef QUARK_NNUE
        // Internal iterative reduction when the TT offers no move to try first.
        if (depth >= 4 + pvnode && !tt.move && !excluded) depth--;
        // No mate from this ply can fall outside these bounds.
        if (ply) {
            alpha = max(alpha, ply - INF);
            beta = min(beta, INF - ply - 1);
            if (alpha >= beta) return alpha;
        }
#endif
        // Static eval (best is still -INF here, so -best is INF)
        stack_eval[ply] = -best;

        // Cutoff count
        cutoff_count[ply + 1] = 0;
        
#ifdef QUARK_NNUE
        u64 danger = 0;
#ifdef QUARK_ADAPTIVE
        // In check the evaluator is skipped. Keep the tactical settings.
        i32 tactical = TRUE;
#endif
#endif
#ifdef OB_FULL_NNUE
        u64 danger = 0;
        i32 tactical = TRUE;
#endif
        // Check guard
        if (!board.checkers) {
#ifdef OB_FULL_NNUE
            const i32 static_eval = net.search_eval_ex(ply, board, danger, tactical);
#endif
#ifdef OB_NNUE
#ifndef OB_FULL_NNUE
            const i32 static_eval = net.search_eval(ply, board, alpha, beta, depth);
#endif
#endif
#ifdef OB
            eval = stack_eval[ply] = static_eval +
#else
#ifdef QUARK_THREATS
#ifdef QUARK_ADAPTIVE
            eval = stack_eval[ply] = board.eval(danger, tactical) +
#else
            eval = stack_eval[ply] = board.eval(danger) +
#endif
#else
            eval = stack_eval[ply] = board.eval() +
#endif
#endif
                // Pawn corrhist
                corrhist[board.stm][board.hash_corrhist[HASH_PAWN] % CORRHIST_SIZE] / PAWN_CORR_DIV +
                // Non-pawn corrhist
                corrhist[board.stm][board.hash_corrhist[HASH_NONPAWN_WHITE] % CORRHIST_SIZE] / 131 +
                corrhist[board.stm][board.hash_corrhist[HASH_NONPAWN_BLACK] % CORRHIST_SIZE] / 131 +
#ifdef QUARK_NANO
                // Nano also updates these entries after a null move.
                stack_conthist[ply + 3][0][0][0] / CONT_CORR_DIV +
                stack_conthist[ply + 2][0][1][0] / 210;
#else
                // Contcorrhist 1-ply
                (stack_conthist[ply + 3] != conthist[WHITE_PAWN] ? stack_conthist[ply + 3][0][0][0] / CONT_CORR_DIV : 0) +
                // Contcorrhist 2-ply
                (stack_conthist[ply + 2] != conthist[WHITE_PAWN] ? stack_conthist[ply + 2][0][1][0] / 210 : 0);
#endif

            // Use tt score as better eval
            if (tt.key && !excluded && tt.bound != tt.score < eval)
                eval = tt.score;

            // Improving
            is_improving = ply > 1 && stack_eval[ply] > stack_eval[ply - 2];

            // Razoring
            if (!is_pv && !excluded && depth < 6 && stack_eval[ply] + 159 * depth < alpha)
                depth = 0;

            // Standpat
            if (!depth && (alpha = max(alpha, best = eval)) >= beta)
                return eval;

            // Reverse futility pruning
            if (!is_pv && !excluded && depth && depth < 9 && eval < WIN && eval > beta +
#ifdef OB_FULL_NNUE
                (tactical ? RFP_MARGIN : 66) * depth - RFP_IMPROVING * is_improving)
#else
#ifdef QUARK_ADAPTIVE
                (tactical ? RFP_MARGIN : 66) * depth - RFP_IMPROVING * is_improving)
#else
                RFP_MARGIN * depth - RFP_IMPROVING * is_improving)
#endif
#endif
                return (eval + beta) / 2;

            // Null move pruning
            if (!is_pv && !excluded && depth > 2 && eval > beta + NMP_MARGIN && board.colors[board.stm] & ~board.pieces[PAWN] & ~board.pieces[KING]) {
                Board child = board;

                child.stm ^= 1;
                child.hash ^= KEYS[PIECE_NONE][0];
                child.hash ^= KEYS[PIECE_NONE][child.enpassant];
                child.enpassant = SQUARE_NONE;
                child.halfmove = 0;

#ifdef OB_NNUE
                net.push(ply + 1, board, MOVE_NONE);
#endif
                stack_conthist[ply + 4] = conthist[WHITE_PAWN];

#ifdef OB_FULL_NNUE
                score = -search(child, -beta, -alpha, ply + 1, depth - 4 - depth / 3 - min(3, (eval - beta) / 300));
#else
#ifdef QUARK_NNUE
                score = -search(child, -beta, -alpha, ply + 1, depth - 4 - depth / 3 - min(3, (eval - beta) / 300));
#else
                score = -search(child, -beta, -alpha, ply + 1, depth - 4 - depth / 3);
#endif
#endif

                if (score >= beta)
                    return score < WIN ? score : beta;
#ifdef OB_FULL_NNUE
                if (!tactical && score > beta - 57) depth--;
#endif
#ifdef QUARK_ADAPTIVE
                // A null move nearly sufficed. Still search a real reply.
                if (!tactical && score > beta - 57) depth--;
#endif
            }
        }

#ifdef OB_FULL
#ifdef OB_FULL_NNUE
        if (depth && board.checkers) {
            u64 enemy = board.colors[!board.stm], pawns = enemy & board.pieces[PAWN];
            danger = (board.stm ? sw(pawns) | se(pawns) : nw(pawns) | ne(pawns))
                   | attack(enemy & board.pieces[KING], 0, KING);
            for (u64 men = enemy & ~pawns & ~board.pieces[KING]; men; men &= men - 1) {
                i32 sq = LSB(men);
                danger |= attack(1ull << sq, enemy | board.colors[board.stm], board.board[sq] / 2);
            }
        }
#endif
        MovePicker picker(tt.move, depth || board.checkers, move_list, move_scores);
        for (i32 i = 0; i < MAX_MOVE &&
#ifdef OB_FULL_NNUE
             ((cur_danger = danger, cur_tactical = tactical, cur_depth = depth), true) &&
#endif
             picker.next(board, *this, ply, i); ++i) {
#else
        i32 move_count = board.movegen(move_list, depth || board.checkers);
#ifdef QUARK_NNUE
        // Split quiet history by whether the move escapes or enters an attack.
        auto history = [&](i32 move) -> i16& {
            return qhist[board.stm][danger >> move_from(move) & 1][danger >> move_to(move) & 1][move & 4095];
        };
#ifdef QUARK_TEACHER
        // Log weights from scripts/mini_fit_tree.py, scaled by 1000. Use the
        // existing attack map. The mask covers files c-f on ranks 3-6.
        auto policy = [&](i32 move) {
            i32 from = move_from(move), to = move_to(move), type = board.board[from] / 2;
            return 400 * i32(0x3c3c3c3c0000ull >> to & 1) +
                (type == PAWN ? 940 * ((to ^ (56 * board.stm)) >= 40) :
                 1084 * i32(danger >> from & 1) - 1328 * i32(danger >> to & 1) +
                 2119 * (type == KING && abs(to - from) == 2));
        };
#endif
#ifdef QUARK_CHECKS
        // Prioritize safe direct checks before the quiet-move limit is reached.
        // This cheap test omits pawn, castling and discovered checks.
        auto direct = [&](i32 m) {
            i32 from = move_from(m), to = move_to(m), type = board.board[from] / 2;
            u64 king = board.colors[!board.stm] & board.pieces[KING];
            return type != PAWN && type != KING &&
                (attack(king, board.colors[0] | board.colors[1], type) >> to & 1) &&
                (!(danger >> to & 1) || board.see(m, 0));
        };
#endif
        // Checked nodes skip evaluation and still need the map.
#ifdef QUARK_THREATS
        if (depth && board.checkers) {
#else
        if (depth) {
#endif
            u64 enemy = board.colors[!board.stm], pawns = enemy & board.pieces[PAWN];
            danger = board.stm ? nw(pawns) | ne(pawns) : sw(pawns) | se(pawns);
            for (u64 men = enemy & ~pawns; men; men &= men - 1) {
                i32 sq = LSB(men);
                danger |= attack(1ull << sq, enemy | board.colors[board.stm], board.board[sq] / 2);
            }
        }
#ifdef QUARK_ADAPTIVE
        u64 checks[6];
#endif
        // Search the generated hash move before scoring the rest.
        i32 first = 0;
        if (tt.move)
            for (i32 k = 0; k < move_count; k++)
                if (move_list[k] == tt.move) {
                    swap(move_list[0], move_list[k]);
                    move_scores[0] = 100000000;
                    first = 1;
                    break;
                }
        for (i32 i = 0; i < move_count; i++) {
#ifdef QUARK_ADAPTIVE
            // Compute direct check targets once, only if we need quiet scores.
            if (i == first && tactical && (depth || board.checkers)) {
                u64 king = board.colors[!board.stm] & board.pieces[KING], occ = board.colors[0] | board.colors[1];
                checks[PAWN] = checks[KING] = 0;
                checks[KNIGHT] = attack(king, occ, KNIGHT);
                checks[BISHOP] = attack(king, occ, BISHOP);
                checks[ROOK] = attack(king, occ, ROOK);
                checks[QUEEN] = checks[BISHOP] | checks[ROOK];
            }
#endif
            // Only the first non-hash iteration needs the rest of the scores.
            for (i32 k = i; i == first && k < move_count; k++) {
#else
        for (i32 k = 0; k < move_count; k++) {
#endif
            i32 move = move_list[k];
            move_scores[k] =
#ifndef QUARK_NNUE
                // Hash move
                move == tt.move ? 1e8 :
#endif
                // Quiet moves
                board.quiet(move) ?
#ifdef QUARK_NNUE
                    // Do the weighted sum in tenths to avoid FMA-dependent ties.
                    (14 * history(move) +
                     10 * stack_conthist[ply][0][board.board[move_from(move)]][move_to(move)] +
                     17 * stack_conthist[ply + 2][0][board.board[move_from(move)]][move_to(move)] +
                     26 * stack_conthist[ply + 3][0][board.board[move_from(move)]][move_to(move)]) / 10
#ifdef QUARK_CHECKS
                    + 4800 * direct(move)
#endif
#ifdef QUARK_ADAPTIVE
                    + 4800 * (tactical && (depth || board.checkers) &&
                        (checks[board.board[move_from(move)] / 2] >> move_to(move) & 1) &&
                        (!(danger >> move_to(move) & 1) || board.see(move, 0)))
#endif
#ifdef QUARK_TEACHER
                    + policy(move)
#endif
                    :
#else
                    // Quiet history
                    qhist[board.stm][move & 4095] +
                    // Conthist 4-ply
                    stack_conthist[ply][0][board.board[move_from(move)]][move_to(move)] +
                    // Conthist 2-ply
                    2.1 * stack_conthist[ply + 2][0][board.board[move_from(move)]][move_to(move)] +
                    // Conthist 1-ply
                    2.2 * stack_conthist[ply + 3][0][board.board[move_from(move)]][move_to(move)] :
#endif
                // Noisy moves
                    // MVV
                    VALUE[board.board[move_to(move)] / 2 % TYPE_NONE] * 16 +
                    // Noisy history
                    nhist[board.board[move_to(move)] / 2 % TYPE_NONE][board.board[move_from(move)]][move_to(move)] +
                    // SEE
                    board.see(move, 0) * 2e7 - 1e7;
        }

#ifndef QUARK_NNUE
        for (i32 i = 0; i < move_count; i++) {
#endif
            i32 next = i;
#ifdef QUARK_NNUE
            for (i32 k = i + 1; i >= first && k < move_count; k++)
#else
            for (i32 k = i + 1; k < move_count; k++)
#endif
                if (move_scores[k] > move_scores[next])
                    next = k;
            swap(move_list[i], move_list[next]);
            swap(move_scores[i], move_scores[next]);
#endif
#ifdef OB
            board.prefetch_child(move_list[i]);
#endif
            // Search data
            i32 move = move_list[i],
                is_quiet = board.quiet(move),
                depth_next = depth - 1;

            // Start nodes count
            u64 nodes_start = nodes;

            // Quiet pruning and SEE pruning in qsearch
#ifdef OB_FULL_NNUE
            if (!depth && !board.checkers &&
#else
#ifdef QUARK_NNUE
            // In check, a quiet escape can beat the first legal reply.
            if (!depth && !board.checkers &&
#else
            if (!depth && best > -WIN &&
#endif
#endif
                move_scores[i] < GOOD_CAPTURE)
                break;

#ifdef QUARK_REDUCED
            // Estimate the next probe depth before testing the quiet futility margin.
            i32 expected = max(0, depth - 1 - REDt[min(depth, 63)][min(legals, 63)]);
#endif
            // Quiet scores only decrease. After either test fails, only losing
            // captures can still matter.
            if (
#ifdef QUARK_NNUE
                depth &&
#endif
                ply &&
#ifdef OB_CORE
                !is_pv &&
#endif
                best > -WIN && is_quiet &&
                (quiet_count > ((QUIET_BASE + depth * depth) >> !is_improving) ||
                 (depth < 10 && !board.checkers && stack_eval[ply] +
#ifdef QUARK_REDUCED
                  45 * expected + move_scores[i] / 48 + 70 < alpha))) {
#else
                  FUTILITY_MARGIN * depth + move_scores[i] / FUTILITY_HISTORY_DIV + FUTILITY_BASE < alpha))) {
#endif
#ifdef QUARK_NNUE
                // The remaining quiets all fail the same pruning test.
                for (i32 k = move_count - 1; k > i; k--)
                    if (move_scores[k] > -GOOD_CAPTURE) {
                        move_count--;
                        move_scores[k] = move_scores[move_count];
                        move_list[k] = move_list[move_count];
                    }
#endif
#ifdef OB_FULL
                picker.skip_quiets();
#endif
                continue;
            }

            // SEE pruning in pvsearch
            if (
#ifdef QUARK_NNUE
                depth &&
#endif
                ply &&
#ifdef OB_CORE
                !is_pv &&
#endif
                best > -WIN && move_scores[i] < GOOD_CAPTURE && !board.see(move, -SEE_MARGIN * depth))
                continue;

            // Make
            if (move == excluded)
                continue;

            Board child = board;

            if (child.make(move))
                continue;

#ifdef OB_FULL_NNUE
            // ProbCut: confirm a strong capture with a reduced search before full depth.
            if (!is_pv && depth >= 5 && !excluded && !board.checkers && !is_quiet &&
                abs(beta) < WIN && (!tt.key || tt.depth < depth - 3 || tt.score >= beta + 170) &&
                board.see(move, beta + 170 - stack_eval[ply])) {
                stack_conthist[ply + 4] = &conthist[board.board[move_from(move)]][move_to(move)];
                net.push(ply + 1, board, move);
                i32 threshold = beta + 170;
                if (-search(child, -threshold, 1 - threshold, ply + 1, 0) >= threshold &&
                    -search(child, -threshold, 1 - threshold, ply + 1, depth - 4) >= threshold)
                    return beta;
            }
#endif
#ifdef QUARK_NNUE
#ifdef QUARK_PRUNE
            // Use the cost-weighted fit only after checking legality. Check and
            // exchange terms vary by move, so this cannot discard later quiets.
            if (
#ifdef QUARK_ADAPTIVE
                tactical &&
#endif
                ply && !is_pv && depth > 0 && depth <= 6 && best > -WIN && is_quiet && !board.checkers &&
                stack_eval[ply] + 150 + move_scores[i] / 110 - 24 * i32(bit_width(u64(quiet_count))) -
                5 * depth + 16 * is_improving + 91 * !!child.checkers -
                132 * ((danger >> move_to(move) & 1) && !board.see(move, 0)) < alpha)
                continue;
#endif
            // ProbCut. Confirm a promising capture with a reduced search
            // before skipping the full-depth search at this node.
            if (!is_pv && depth >= 5 && !excluded && !board.checkers && !is_quiet &&
                abs(beta) < WIN && (!tt.key || tt.depth < depth - 3 || tt.score >= beta + 170) &&
                board.see(move, beta + 170 - stack_eval[ply])) {
                stack_conthist[ply + 4] = &conthist[board.board[move_from(move)]][move_to(move)];
                i32 threshold = beta + 170;
                if (-search(child, -threshold, 1 - threshold, ply + 1, 0) >= threshold &&
                    -search(child, -threshold, 1 - threshold, ply + 1, depth - 4) >= threshold)
                    return beta;
            }
#endif
            // Singular extension
#ifdef OB_CORE
#ifdef OB_FULL_NNUE
            if (ply && depth > 5 + pvnode && !excluded && move == tt.move && tt.depth > depth - 4 && tt.bound && abs(tt.score) < WIN) {
#else
#ifdef QUARK_NNUE
            if (ply && depth > 5 + pvnode && !excluded && move == tt.move && tt.depth > depth - 4 && tt.bound && abs(tt.score) < WIN) {
#else
            if (ply && depth > 5 && !excluded && move == tt.move && tt.depth > depth - 4 && tt.bound && abs(tt.score) < WIN) {
#endif
#endif
#else
            if (ply && depth > 3 && !excluded && move == tt.move && tt.depth > depth - 4 && tt.bound && abs(tt.score) < WIN) {
#endif
#ifdef OB_CORE
                // Require a larger gap to extend deeper lines.
                i32 singular_beta = tt.score - depth;
#else
                i32 singular_beta = tt.score - depth / 2;
#endif
                
                score = search(board, singular_beta - 1, singular_beta, ply, depth_next / 2, FALSE, move);

                // Extensions
                if (score < singular_beta)
                    depth_next +=
                        // Single extension
                        1 +
                        // Double extension
                        (!is_pv && score < singular_beta - DOUBLE_MARGIN) +
                        // Triple extension
                        (!is_pv && score < singular_beta - TRIPLE_MARGIN && is_quiet);
                // The exclusion search only tested this threshold. Use
                // that lower bound for a multicut, even if it overshot.
#ifdef OB_CORE
                else if (singular_beta >= beta)
                    return singular_beta;
                else if (tt.score >= beta)
                    depth_next -= 2;
#else
                else if (score >= beta)
                    return score;
#endif
            }

#ifdef OB_NNUE
            // The same-ply singular search above can overwrite the child frame.
            net.push(ply + 1, board, move);
#endif
            // Update stack
            stack_conthist[ply + 4] = &conthist[board.board[move_from(move)]][move_to(move)];

            // Set this as a dummy value to drop straight into ZWS if we don't do LMR
            score = beta;

            // Late move reduction
            if (depth > LMR_MIN_DEPTH && legals) {
                i32 reduction =
                    // Base reduction
#ifdef OB_TABLES
                    REDt[min(depth, 63)][min(legals, 63)] -
#else
                    log(depth) * log(legals + 1) * LMR_FACTOR + LMR_BASE -
#endif
                    // PV
#ifdef OB_FULL_NNUE
                    pvnode -
#else
#ifdef QUARK_NNUE
                    pvnode -
#else
                    is_pv -
#endif
#endif
                    // History
                    (is_quiet ?
#ifdef OB_FULL_NNUE
                     0 :
#else
#ifdef QUARK_NNUE
                     0 :
#else
                     move_scores[i] / QUIET_LMR_DIV :
#endif
#endif
                     nhist[board.board[move_to(move)] / 2 % TYPE_NONE][board.board[move_from(move)]][move_to(move)] / CAPTURE_LMR_DIV) -
                    // Give check
                    !!child.checkers +
                    // Noisy tt move
                    (tt.move && !board.quiet(tt.move)) +
                    // Cutoff count
                    (cutoff_count[ply + 1] > 3)
#ifdef OB_FULL_NNUE
                    + (!tactical && !pvnode && is_quiet && !child.checkers && !is_improving && move_scores[i] < 0)
#endif
#ifdef QUARK_ADAPTIVE
                    + (!tactical && !pvnode && is_quiet && !child.checkers && !is_improving && move_scores[i] < 0)
#endif
#ifdef QUARK_TEACHER
                    + (is_quiet && !pvnode && !is_improving && depth >= 4 &&
                       move_scores[i] < 0 && !board.checkers && !child.checkers)
#endif
                    ;
#ifdef QUARK_TEACHER
                // Keep a normal search ply for captures and promising checks or PV moves.
                if (!is_quiet || ((is_pv || child.checkers) && move_scores[i] >= 0))
                    reduction = min(reduction, depth_next - 1);
#endif

#ifdef QUARK_EFFORT
                // Previous iterations already spent over 1% of this search on the move.
                if (!ply && is_quiet && 100 * nodes_table[move & 4095] > nodes)
                    reduction--;
#endif
#ifdef QUARK_LMR
                // Rounded log odds from scripts/mini_lmr.py, in tenths. Approximate
                // log2(1 + prior nodes) by the bit width, including zero.
                if (!ply && is_quiet && reduction >= 2 &&
                    21 * board.see(move, 0) + 10 * !!child.checkers +
                    6 * (board.board[move_from(move)] >= WHITE_KNIGHT && (danger >> move_from(move) & 1)) +
                    5 * i32(bit_width(nodes_table[move & 4095])) - 2 * depth >= 31)
                    reduction--;
#endif
                if (reduction > 0) {
                    score = -search(child, -alpha - 1, -alpha, ply + 1, depth_next - reduction);

#ifdef QUARK_NNUE
#ifdef OB_MINI
                    // A reduced fail-low skips the normal full-depth search.
                    // Record the information that was available before the probe.
                    if (trace_reductions && !ply && is_quiet && depth >= 6 && reduction >= 2 &&
                        score <= alpha && !STOP && abs(alpha) < 2000) {
                        cout << "lmr " << profile_index << " " << depth << " ";
                        print_move(move);
                        cout << " " << board.see(move, 0) << " " << !!child.checkers
                             << " " << (board.board[move_from(move)] >= WHITE_KNIGHT &&
                                        (danger >> move_from(move) & 1))
                             << " " << nodes_table[move & 4095] << " " << nodes_start
                             << " " << reduction << " " << alpha - score << '\n';
                    }
#endif
#endif
                    // Adjust depth only for a re-search.
                    if (score > alpha)
                        depth_next += (score > best + DEEPER_MARGIN) - (score < best + SHALLOWER_MARGIN && reduction > 1);
                }
            }

            // Zero window search (don't do it for qsearch)
            if (score > alpha && depth && legals)
#ifdef OB_FULL_NNUE
            {
                score = -search(child, -alpha - 1, -alpha, ply + 1, depth_next);
                if (is_quiet && depth_next >= 2 && score > alpha)
                    update_history(stack_conthist[ply + 3][0][board.board[move_from(move)]][move_to(move)], 135 * min(depth_next, 8));
            }
#else
#ifdef QUARK_NNUE
            {
#endif
                score = -search(child, -alpha - 1, -alpha, ply + 1, depth_next);
#ifdef QUARK_NNUE
                if (is_quiet && depth_next >= 2 && score > alpha)
                    update_history(stack_conthist[ply + 3][0][board.board[move_from(move)]][move_to(move)], 135 * min(depth_next, 8));
            }
#endif
#endif

            // Principal variation search and qsearch
            if (!depth || !legals || is_pv && score > alpha)
                score = -search(child, -beta, -alpha, ply + 1, depth_next, is_pv);

            // Update legal moves count
            legals++;

            // Abort
            if (STOP)
                return DRAW;

            // Update root moves nodes count
#ifdef OB
            if (!id && !ply)
#else
            if (!ply)
#endif
                nodes_table[move & 4095] += nodes - nodes_start;
#ifdef QUARK_NNUE
#ifdef OB_MINI
            if (trace_branches && !ply) {
                if (!branch_nodes[move]) branch_moves[branch_count++] = move;
                branch_nodes[move] += nodes - nodes_start;
            }
#endif
#endif

            // Update score
            if (score > best)
                best = score;

            // Alpha raised
            if (score > alpha) {
                alpha = score;
                tt.move = move;

                // Set exact bound
                bound = BOUND_EXACT;

                // Update pv
#ifdef OB
                if (!ply) root_move = move;
#ifdef OB_FULL_NNUE
                else if (depth >= 3 && depth <= 10 && score < beta && abs(score) < WIN)
                    depth--;
#endif
#else
                if (!ply)
                    BEST_MOVE = move;
#ifdef QUARK_NNUE
                // Each improvement inside the window trims one ply from
                // the remaining alternatives and the depth stored in the TT.
                else if (depth >= 3 && depth <= 10 && score < beta && abs(score) < WIN)
                    depth--;
#endif
#endif
            }

            // Cutoff
            if (score >= beta) {
                // Set lower bound
                bound = BOUND_LOWER;

                // Skip for qsearch
                if (depth) {
                    // Update cutoff count
                    cutoff_count[ply]++;

                    // History bonus
                    i32 bonus = min(HISTORY_BONUS * depth - 60, HISTORY_CAP) + (stack_eval[ply] <= best) * 160;

                    // Reward the cutoff first, then penalize earlier moves in search order.
                    for (i32 k = 0; k < legals; k++) {
                        i32 m = k ? move_list[k - 1] : move,
                            delta = k ? -bonus : bonus,
                            piece = board.board[move_from(m)],
                            to = move_to(m);

                        if (!board.quiet(m))
                            update_history(nhist[board.board[to] / 2 % TYPE_NONE][piece][to], delta);
                        else if (is_quiet) {
#ifdef OB_FULL_NNUE
                            update_history(history_full(board, m, danger), delta);
#else
#ifdef QUARK_NNUE
                            update_history(history(m), delta);
#else
                            update_history(qhist[board.stm][m & 4095], delta);
#endif
#endif
                            update_history(stack_conthist[ply][0][piece][to], delta);
                            update_history(stack_conthist[ply + 2][0][piece][to], delta);
                            update_history(stack_conthist[ply + 3][0][piece][to], delta);
                        }
                    }
                }

                break;
            }

            // Reuse the consumed prefix for legal moves in search order.
            // The current move is already included in legals.
            if (depth) {
                move_list[legals - 1] = move;
                quiet_count += is_quiet;
            }
        }

#ifdef OB_FULL_NNUE
        // Excluding the only legal move proves singularity, not stalemate.
        if (!legals && excluded) return alpha;
#endif
#ifdef QUARK_NNUE
        // Excluding the only legal move proves singularity, not stalemate.
        if (!legals && excluded) return alpha;
#endif
        // Return mate score
        if (!legals && board.checkers) return ply - INF;
        if (!legals && depth) return DRAW;

        // Update corrhist
        if (depth && !board.checkers && (!bound || board.quiet(tt.move)) && bound != best < stack_eval[ply]) {
            i32 bonus = clamp((best - stack_eval[ply]) * depth, -CORR_LIMIT, CORR_LIMIT) * CORR_SCALE;

            update_history(corrhist[board.stm][board.hash_corrhist[HASH_PAWN] % CORRHIST_SIZE], bonus);
            update_history(corrhist[board.stm][board.hash_corrhist[HASH_NONPAWN_WHITE] % CORRHIST_SIZE], bonus);
            update_history(corrhist[board.stm][board.hash_corrhist[HASH_NONPAWN_BLACK] % CORRHIST_SIZE], bonus);
#ifdef QUARK_NNUE
            // The null-move sentinel is shared across unrelated positions.
            if (stack_conthist[ply + 3] != conthist[WHITE_PAWN])
                update_history(stack_conthist[ply + 3][0][0][0], bonus);
            if (stack_conthist[ply + 2] != conthist[WHITE_PAWN])
                update_history(stack_conthist[ply + 2][0][1][0], bonus);
#else
#ifdef OB_FULL
            // The null-move sentinel is shared across unrelated positions.
            if (stack_conthist[ply + 3] != conthist[WHITE_PAWN])
                update_history(stack_conthist[ply + 3][0][0][0], bonus);
            if (stack_conthist[ply + 2] != conthist[WHITE_PAWN])
                update_history(stack_conthist[ply + 2][0][1][0], bonus);
#else
            update_history(stack_conthist[ply + 3][0][0][0], bonus);
            update_history(stack_conthist[ply + 2][0][1][0], bonus);
#endif
#endif
        }

        // Update transposition
#ifdef QUARK_NNUE
        if (!excluded && (!tt.key || depth + 4 >= tt.depth || bound == BOUND_EXACT))
#else
        if (!excluded)
#endif
#ifdef OB
            slot.store({i16(board.hash), tt.move,
                        i16(best + (abs(best) >= WIN ? (best > 0 ? ply : -ply) : 0)),
                        u8(min(depth, 255)),
#ifdef OB_FULL_NNUE
                        u8(bound + 4 * pvnode)});
#else
                        u8(bound)});
#endif
#else
#ifdef QUARK_NNUE
            TTABLE[slot] = { i16(board.hash), tt.move, i16(best + (abs(best) >= WIN ? (best > 0 ? ply : -ply) : 0)), u8(depth), u8(bound + 4 * pvnode) };
#else
            TTABLE[board.hash >> TT_SHIFT] = { i16(board.hash), tt.move, i16(best + (abs(best) >= WIN ? (best > 0 ? ply : -ply) : 0)), u8(depth), u8(bound) };
#endif
#endif

        return best;
    }

#ifdef OB_MINI
    null start(i32 ID = 0, i32 MAX_DEPTH = 256, i32 BENCH = FALSE) {
#else
#ifdef QUARK_NANO
    null start() {
#else
    null start(i32 ID) {
#endif
        #define MAX_DEPTH 256
#endif
#ifdef OB
        id = ID;
        completed = {};
        root_move = BEST_MOVE;
        int stable = 0, previous_move = MOVE_NONE, previous_score = 0;
        nodes = 0;
        if (!id)
            fill_n(nodes_table, 4096, 0);
        cutoff_count[0] = 0;
#endif
#ifdef QUARK_NNUE
        nodes = 0;
        memset(nodes_table, 0, sizeof(nodes_table));
        i32 completed_move = 0, stable_moves = 0;
#endif
#ifdef QUARK_NANO
        // Only histories carry over between searches. The clock and root
        // effort calculation use the nodes from this move alone.
        nodes = 0;
        for (auto& visits : nodes_table) visits = 0;
#endif
        i32 score = 0;
        Board board = BOARD;
#ifdef OB_NNUE
        net.reset(board);
#endif
#ifdef OB
        copy_n(VISITED, VISITED_COUNT, visited);
#endif

        stack_conthist[0] = stack_conthist[1] = stack_conthist[2] = stack_conthist[3] = &conthist[WHITE_PAWN][B1];

        // Iterative deepening
        for (i32 depth = 1; depth < MAX_DEPTH; depth++) {
            // Aspiration window
            i32 delta = ASPIRATION,
                alpha = score - delta,
                beta = score + delta,
                reduction = 0;

            for (;;) {
                // Search
                score = search(board, alpha, beta, 0, max(depth - reduction, 1), TRUE);

                if (STOP)
                    break;

                // Update window
                if (score <= alpha)
                    beta = (alpha + beta) / 2,
                    alpha = score - delta,
                    reduction = 0;
                else if (score >= beta)
                    beta = score + delta,
                    reduction++;
                else
                    break;

                // Scale delta
#ifdef OB_CORE
                delta += delta / 3 + 4;
#endif
#ifdef QUARK_NANO
                delta += delta / 2;
#endif
#ifdef OB_TCEC
                board.trend = clamp(board.stm ? -score : score, -81, 81);
#endif
            }

            // An interrupted search returns DRAW, not a completed score.
            if (STOP)
                break;

#ifdef OB_FULL
            board.trend = clamp(board.stm ? -score : score, -81, 81);
#endif
#ifdef QUARK_NNUE
            stable_moves = completed_move == BEST_MOVE ? stable_moves + 1 : 0;
            completed_move = BEST_MOVE;
#ifdef OB_MINI
            if (profile_limit) {
                // Emit only completed iterations, including aspiration retries in nodes.
                cout << profile_index << " " << depth << " " << nodes << " " << score << " ";
                print_move(BEST_MOVE);
                if (trace_branches)
                    for (i32 k = 0; k < branch_count; k++) {
                        cout << " ";
                        print_move(branch_moves[k]);
                        cout << " " << branch_nodes[branch_moves[k]];
                    }
                cout << '\n';
            }
#endif
#endif
            // Print info
#ifdef OB
            completed = {root_move, score, depth};
            if (!id && !BENCH) {
                completed.report(nodes + HELPER_NODES.load(memory_order_relaxed));

                // Spend less on a stable move; node-effort fraction handles tension without noisy score-drop spikes.
                stable = root_move == previous_move ? stable + 1 : 0;
#ifdef OB_FULL_NNUE
                double scale = (2.1 - 1.4 * nodes_table[root_move & 4095] / nodes)
                             * (1.18 - 0.105 * min(stable, 5));
#else
                double scale = 2 - 1.5 * nodes_table[root_move & 4095] / nodes;
                if (stable >= 3) scale *= 0.8;
                if (depth > 1 && score < previous_score - 30) scale *= 1.5;
#endif
                previous_score = score;
                previous_move = root_move;
                // Mate proven well within the horizon: play it now instead of
                // burning the full budget re-proving a shorter mate.
                if (score >= WIN && depth >= INF - score + 4)
                    STOP = true;
                if (time_up(LIMITS.hard) ||
                    (LIMITS.soft != UINT64_MAX && time_up(LIMITS.soft * scale)))
                    STOP = true;
            }
#else
#ifdef OB_MINI
            if (!BENCH)
#endif
                printf("info depth %d score cp %d pv %c%c%c%c%c\n", depth, score,
                       97 + move_from(BEST_MOVE) % 8, 49 + move_from(BEST_MOVE) / 8,
                       97 + move_to(BEST_MOVE) % 8, 49 + move_to(BEST_MOVE) / 8,
                       " nbrq"[move_promo(BEST_MOVE)]);
#ifdef QUARK_NNUE
            // Spend less on a stable move; node-effort fraction handles tension without noisy score-drop spikes.
            if (now() > TIME_START + TIME_SOFT * (2.1 - 1.4 * nodes_table[BEST_MOVE & 4095] / nodes) *
                (1.18 - .105 * min(stable_moves, 5)) ||
                (score >= WIN && depth >= INF - score + 4))
                STOP++;
#else
            if (now() > TIME_START + TIME_SOFT * (2 - 1.5 * nodes_table[BEST_MOVE & 4095] / nodes)
#ifndef QUARK_NANO
                || (score >= WIN && depth >= INF - score + 4)
#endif
            )
#ifdef QUARK_NANO
                break;
#else
                STOP++;
#endif
#endif
#endif
#ifndef QUARK_NANO
            if (STOP)
                break;
#endif
        }

#ifdef OB
        if (id) HELPER_NODES.fetch_add(nodes & 4095, memory_order_relaxed);
#else
#ifdef QUARK_NNUE
        if (completed_move) BEST_MOVE = completed_move;
#endif
        // Return best move
#ifdef OB_MINI
        if (!BENCH)
#endif
            printf("bestmove %c%c%c%c%c\n",
                   97 + move_from(BEST_MOVE) % 8, 49 + move_from(BEST_MOVE) / 8,
                   97 + move_to(BEST_MOVE) % 8, 49 + move_to(BEST_MOVE) / 8,
                   " nbrq"[move_promo(BEST_MOVE)]);
#endif
    }
};
