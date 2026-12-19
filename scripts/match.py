#!/usr/bin/env python3
"""Head-to-head UCI match driver (python-chess adjudication)."""
import subprocess, sys, time, math, chess

ENGINES = {}
# name -> (path, wtime_ms_to_send_for_target_move_ms)
def make_engine(name, path, wtime):
    p = subprocess.Popen([path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    def send(s):
        p.stdin.write(s+"\n"); p.stdin.flush()
    send("uci")
    time.sleep(0.2)
    send("isready")
    # drain until readyok (best effort with timeout via simple reads)
    p.stdout.flush()
    return {"name": name, "p": p, "wtime": wtime}

def ask_move(eng, board, deadline_s=3.0):
    p = eng["p"]
    fen = board.fen()
    wt = eng["wtime"]
    p.stdin.write(f"position fen {fen}\n")
    p.stdin.write(f"go wtime {wt} btime {wt} winc 0 binc 0\n")
    p.stdin.flush()
    t0 = time.time()
    while time.time()-t0 < deadline_s:
        line = p.stdout.readline()
        if not line:
            return None
        line = line.strip()
        if line.startswith("bestmove"):
            parts = line.split()
            if len(parts) > 1:
                return parts[1]
    return None

OPENINGS = [
 "rnbqkb1r/1ppp1p1p/p3pnp1/8/2PP4/4P3/PPQ2PPP/RNB1KBNR w KQkq - 0 1",
 "r1bqkbnr/pp1ppp1p/6p1/2p5/2PnP3/2N5/PP1PNPPP/R1BQKB1R w KQkq - 0 1",
 "rn1qkb1r/p1pppp1p/bp3np1/8/2P2N2/3P4/PP2PPPP/RNBQKB1R w KQkq - 0 1",
 "r2qkbnr/ppp2ppp/2n5/P2ppb2/3P4/2P5/1P2PPPP/RNBQKBNR w KQkq - 0 1",
 "r2q1rk1/1ppbppbp/3p1np1/p2P4/1nP5/2N2NP1/PP2PPBP/R1BQ1RK1 w - - 0 11",
 "r2qkbnr/pp1n1pp1/2p1p2p/7P/3P4/3Q1NN1/PPP2PP1/R1B1K2R w KQkq - 0 11",
 "rnbqkb1r/1p3ppp/p4n2/3p4/3p4/2N1PN2/PPQ1BPPP/R1B1K2R w KQkq - 0 9",
 "rnbq1rk1/pp2ppbp/1n4p1/2p5/3P4/1BN1PN2/PP3PPP/R1BQK2R w KQ - 0 9",
 "rnbqkb1r/1p3ppp/p4n2/2pp4/3P4/2N1PN2/PPQ2PPP/R1B1KB1R w KQkq - 0 8",
 "rnbqkbnr/pp2pppp/8/2pp4/8/1P2PN2/P1PP1PPP/RNBQKB1R b KQkq - 0 3",
 "3r1rk1/pp3pp1/1qpbp2p/3n3P/2NP3Q/8/PPPB1PP1/2KR3R b - - 8 19",
 "1nb2rk1/rp3ppp/p7/3Nb3/3N4/8/PP2BPPP/3RK2R w K - 2 17",
 "r2q1rk1/pb1nbpp1/1p2pn1p/2pp4/2PP4/2NBPNB1/PP3PPP/R2Q1RK1 w - - 0 11",
 "2r2b1k/r4p1p/p5p1/1p1N3P/3R1P2/6K1/PP4P1/7R w - - 1 25",
 "r3r1k1/5pp1/p1p2b2/7p/3R1p1P/2N2P2/PPP3P1/1K5R w - - 3 24",
 "3r2qk/pp1r1pp1/1np1p2p/7P/1BPP4/P5R1/1P2QPP1/1K2R3 b - - 0 29",
 "8/P5R1/4kp2/7p/r4r1P/8/2P5/2K4R b - - 0 38",
 "2R2bk1/7p/p5p1/1p2N3/5P2/6K1/PP1r2P1/8 b - - 5 32",
 "5bk1/7p/6p1/R3N3/5P2/P5K1/r5P1/8 b - - 0 38",
 "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
 "7r/pb3p2/2pR4/2P1nP2/PP2PkB1/2N4P/6K1/8 b - - 2 47",
 "6k1/8/pB2p1p1/3p3p/7q/PB6/Q7/2R3K1 w - - 0 37",
 "8/p4p2/7p/1P6/3b1P2/2kB2P1/6K1/8 w - - 5 35",
 "1r4k1/Q4ppp/8/8/4P3/8/K4PPP/1r3BR1 w - - 1 36",
]

def play_game(engW, engB, fen, max_moves=300):
    # Reset the TT and learned move histories, including before swapping colors.
    for eng in (engW, engB):
        eng["p"].stdin.write("ucinewgame\n")
        eng["p"].stdin.flush()
    board = chess.Board(fen)
    result = None
    for ply in range(max_moves):
        if board.is_checkmate():
            result = "0-1" if board.turn == chess.WHITE else "1-0"
            break
        if board.is_stalemate() or board.is_insufficient_material() or board.is_seventyfive_moves() or board.is_fivefold_repetition():
            result = "1/2-1/2"; break
        eng = engW if board.turn == chess.WHITE else engB
        mv = ask_move(eng, board)
        if mv is None or mv == "(none)" or mv == "0000":
            result = "0-1" if board.turn == chess.WHITE else "1-0"
            break
        try:
            move = chess.Move.from_uci(mv)
        except Exception:
            result = "0-1" if board.turn == chess.WHITE else "1-0"; break
        if move not in board.legal_moves:
            result = "0-1" if board.turn == chess.WHITE else "1-0"; break
        board.push(move)
    else:
        result = "1/2-1/2"
    if result is None:
        result = "1/2-1/2"
    return result

def main():
    if len(sys.argv) < 3:
        sys.exit("Usage: python3 scripts/match.py ./quark ./opponent [target_ms] [num_openings]")
    quark_path, opponent_path = sys.argv[1:3]
    target_ms = int(sys.argv[3]) if len(sys.argv)>3 else 100
    nopen = int(sys.argv[4]) if len(sys.argv)>4 else 24
    # Both engines use a base soft limit of wtime / 20.
    quark = make_engine("Quark", quark_path, target_ms*20)
    opponent = make_engine("opponent", opponent_path, target_ms*20)
    for eng in (quark, opponent):
        eng["p"].stdin.write("setoption name Hash value 16\n"); eng["p"].stdin.flush()
    W=D=L=0
    games=0
    t0=time.time()
    for oi, fen in enumerate(OPENINGS[:nopen]):
        for swap in (False, True):
            engW, engB = (opponent, quark) if swap else (quark, opponent)
            res = play_game(engW, engB, fen)
            games+=1
            if res=="1/2-1/2": D+=1
            elif (res=="1-0" and not swap) or (res=="0-1" and swap): W+=1
            else: L+=1
            print(f"game {games} opening {oi} swap={swap} {res}  W{W} D{D} L{L}  ({time.time()-t0:.0f}s)", flush=True)
    score = W + D/2
    pct = score/games if games else 0.5
    elo = -400*math.log10(1/max(pct,1e-9)-1) if 0<pct<1 else float("inf") if pct>=1 else float("-inf")
    print(f"FINAL games={games} Quark W{W} D{D} L{L} score={pct:.3f} Elo~{elo:.1f}")
    for eng in (quark,opponent):
        try:
            eng["p"].stdin.write("quit\n"); eng["p"].stdin.flush(); eng["p"].wait(timeout=5)
        except Exception:
            eng["p"].kill()

if __name__=="__main__":
    main()
