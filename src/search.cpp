#include "board.cpp"

#ifdef OB_NNUE
#include "../nnue/full_eval.h"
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
    i16 qhist[2][4096],
        corrhist[2][CORRHIST_SIZE],
        stack_eval[STACK_SIZE],
        cutoff_count[STACK_SIZE];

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

        // Convert mate distances from node-relative to root-relative.
        tt.score += abs(tt.score) >= WIN ? (tt.score > 0 ? -ply : ply) : 0;

        // Cutoff
        if (tt.key && !is_pv && !excluded && depth <= tt.depth && tt.bound != tt.score < beta)
            return tt.score;

#ifdef QUARK_NNUE
        // Internal iterative reduction when the TT offers no move to try first.
        if (depth >= 4 && !tt.move && !excluded) depth--;
#endif
        // Static eval (best is still -INF here, so -best is INF)
        stack_eval[ply] = -best;

        // Cutoff count
        cutoff_count[ply + 1] = 0;
        
        // Check guard
        if (!board.checkers) {
#ifdef OB_NNUE
            const i32 static_eval = net.search_eval(ply, board, alpha, beta, depth);
#endif
#ifdef OB
            eval = stack_eval[ply] = static_eval +
#else
            eval = stack_eval[ply] = board.eval() +
#endif
                // Pawn corrhist
                corrhist[board.stm][board.hash_corrhist[HASH_PAWN] % CORRHIST_SIZE] / 105 +
                // Non-pawn corrhist
                corrhist[board.stm][board.hash_corrhist[HASH_NONPAWN_WHITE] % CORRHIST_SIZE] / 131 +
                corrhist[board.stm][board.hash_corrhist[HASH_NONPAWN_BLACK] % CORRHIST_SIZE] / 131 +
                // Contcorrhist 1-ply
                stack_conthist[ply + 3][0][0][0] / 118 +
                // Contcorrhist 2-ply
                stack_conthist[ply + 2][0][1][0] / 210;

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
            if (!is_pv && !excluded && depth && depth < 9 && eval < WIN && eval > beta + 70 * depth - 70 * is_improving)
                return (eval + beta) / 2;

            // Null move pruning
            if (!is_pv && !excluded && depth > 2 && eval > beta + 28 && board.colors[board.stm] & ~board.pieces[PAWN] & ~board.pieces[KING]) {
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

                score = -search(child, -beta, -alpha, ply + 1, depth - 4 - depth / 3);

                if (score >= beta)
                    return score < WIN ? score : beta;
            }
        }

#ifdef OB_FULL
        MovePicker picker(tt.move, depth || board.checkers, move_list, move_scores);
        for (i32 i = 0; i < MAX_MOVE && picker.next(board, *this, ply, i); ++i) {
#else
        i32 move_count = board.movegen(move_list, depth || board.checkers);
#ifdef QUARK_NNUE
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
                    (10 * qhist[board.stm][move & 4095] +
                     10 * stack_conthist[ply][0][board.board[move_from(move)]][move_to(move)] +
                     21 * stack_conthist[ply + 2][0][board.board[move_from(move)]][move_to(move)] +
                     22 * stack_conthist[ply + 3][0][board.board[move_from(move)]][move_to(move)]) / 10 :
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
#ifdef QUARK_NNUE
            // In check, a quiet escape can beat the first legal reply.
            if (!depth && !board.checkers &&
#else
            if (!depth && best > -WIN &&
#endif
                move_scores[i] < GOOD_CAPTURE)
                break;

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
                 (depth < 10 && !board.checkers && stack_eval[ply] + 76 * depth + move_scores[i] / 27 + 89 < alpha))) {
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
                best > -WIN && move_scores[i] < GOOD_CAPTURE && !board.see(move, -74 * depth))
                continue;

            // Make
            if (move == excluded)
                continue;

            Board child = board;

            if (child.make(move))
                continue;

            // Singular extension
#ifdef OB_CORE
            if (ply && depth > 5 && !excluded && move == tt.move && tt.depth > depth - 4 && tt.bound && abs(tt.score) < WIN) {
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
                        (!is_pv && score < singular_beta - 9) +
                        // Triple extension
                        (!is_pv && score < singular_beta - 33 && is_quiet);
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
                    is_pv - 
                    // History
                    (is_quiet ? move_scores[i] / 8432 : nhist[board.board[move_to(move)] / 2 % TYPE_NONE][board.board[move_from(move)]][move_to(move)] / 3990) -
                    // Give check
                    !!child.checkers +
                    // Noisy tt move
                    (tt.move && !board.quiet(tt.move)) +
                    // Cutoff count
                    (cutoff_count[ply + 1] > 3);

                if (reduction > 0) {
                    score = -search(child, -alpha - 1, -alpha, ply + 1, depth_next - reduction);

                    // Adjust depth only for a re-search.
                    if (score > alpha)
                        depth_next += (score > best + 50) - (score < best + 7 && reduction > 1);
                }
            }

            // Zero window search (don't do it for qsearch)
            if (score > alpha && depth && legals)
                score = -search(child, -alpha - 1, -alpha, ply + 1, depth_next);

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
#else
                if (!ply)
                    BEST_MOVE = move;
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
                    i32 bonus = min(200 * depth - 60, 1715) + (stack_eval[ply] <= best) * 160;

                    // Reward the cutoff first, then penalize earlier moves in search order.
                    for (i32 k = 0; k < legals; k++) {
                        i32 m = k ? move_list[k - 1] : move,
                            delta = k ? -bonus : bonus,
                            piece = board.board[move_from(m)],
                            to = move_to(m);

                        if (!board.quiet(m))
                            update_history(nhist[board.board[to] / 2 % TYPE_NONE][piece][to], delta);
                        else if (is_quiet) {
                            update_history(qhist[board.stm][m & 4095], delta);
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

#ifdef QUARK_NNUE
        // Excluding the only legal move proves singularity, not stalemate.
        if (!legals && excluded) return alpha;
#endif
        // Return mate score
        if (!legals && board.checkers) return ply - INF;
        if (!legals && depth) return DRAW;

        // Update corrhist
        if (depth && !board.checkers && (!bound || board.quiet(tt.move)) && bound != best < stack_eval[ply]) {
            i32 bonus = clamp((best - stack_eval[ply]) * depth, -596, 596) * 7;

            update_history(corrhist[board.stm][board.hash_corrhist[HASH_PAWN] % CORRHIST_SIZE], bonus);
            update_history(corrhist[board.stm][board.hash_corrhist[HASH_NONPAWN_WHITE] % CORRHIST_SIZE], bonus);
            update_history(corrhist[board.stm][board.hash_corrhist[HASH_NONPAWN_BLACK] % CORRHIST_SIZE], bonus);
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
                        u8(min(depth, 255)), u8(bound)});
#else
#ifdef QUARK_NNUE
            TTABLE[slot] = { i16(board.hash), tt.move, i16(best + (abs(best) >= WIN ? (best > 0 ? ply : -ply) : 0)), u8(depth), u8(bound) };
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
        i32 completed_move = 0;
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
            completed_move = BEST_MOVE;
#endif
            // Print info
#ifdef OB
            completed = {root_move, score, depth};
            if (!id && !BENCH) {
                completed.report(nodes + HELPER_NODES.load(memory_order_relaxed));

                // Extend after a score loss, spend less on a stable move.
                stable = root_move == previous_move ? stable + 1 : 0;
                double scale = 2 - 1.5 * nodes_table[root_move & 4095] / nodes;
                if (stable >= 3) scale *= 0.8;
                if (depth > 1 && score < previous_score - 30) scale *= 1.5;
                previous_score = score;
                previous_move = root_move;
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
            if (now() > TIME_START + TIME_SOFT * (2 - 1.5 * nodes_table[BEST_MOVE & 4095] / nodes))
#ifdef QUARK_NANO
                break;
#else
                STOP++;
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
