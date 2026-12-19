import subprocess, sys, threading

def run(engine, fen, depth):
    p = subprocess.Popen([engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    def send(s):
        p.stdin.write(s+"\n"); p.stdin.flush()
    send("uci")
    send("isready")
    # consume until uciok/readyok roughly: read with timeout via thread
    out=[]
    def reader():
        for line in p.stdout:
            out.append(line.rstrip())
            if line.startswith("bestmove"):
                break
    t=threading.Thread(target=reader,daemon=True); t.start()
    import time; time.sleep(0.3)
    send(f"position fen {fen}")
    send(f"go depth {depth}")
    t.join(timeout=120)
    send("quit")
    try: p.wait(timeout=5)
    except Exception: p.kill()
    infos=[l for l in out if l.startswith("info depth")]
    return infos[-1] if infos else (out[-1] if out else "NONE")

if __name__=="__main__":
    engine=sys.argv[1]; fen=sys.argv[2]
    for d in [8,10,12,13,14,15]:
        print(engine, "depth",d, run(engine,fen,d))
