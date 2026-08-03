#!/usr/bin/env python3
"""Clasifica los resultados por-seed de un log de `swarm benchmark` por entorno y modo de fallo.

Uso: python miner/ralph/analyze_log.py miner/logs/baseline_fixed.log

Modos de fallo:
  - success      : aterrizó (score alto)
  - collision    : terminated=True & success=False (chocó / crash)
  - timeout      : truncated=True & success=False (no llegó/no aterrizó a tiempo)
  - strikes      : el seed acumuló timeouts de act() (señal de inferencia lenta / CPU)
"""
import re, sys, collections

TYPE_ENV = {1: "city", 2: "open", 3: "mountain", 4: "village", 5: "warehouse", 6: "forest"}

def main(path):
    text = open(path, errors="ignore").read()
    # línea de outcome por seed
    out_re = re.compile(
        r"map_seed=(\d+)\s+type=(\d+)\s+terminated=(\w+)\s+truncated=(\w+)\s+success=(\w+).*?strikes=(\d+)")
    score_re = re.compile(r"map_seed=(\d+)\s+type=\d+\s+result\s+success=\w+\s+score=([0-9.]+)")
    scores = {m.group(1): float(m.group(2)) for m in score_re.finditer(text)}

    per = collections.defaultdict(lambda: {"n":0,"success":0,"collision":0,"timeout":0,
                                           "strikes_seeds":0,"score_sum":0.0})
    seen = set()
    for m in out_re.finditer(text):
        seed, t, term, trunc, succ, strikes = m.groups()
        if seed in seen:  # primera aparición por seed
            continue
        seen.add(seed)
        env = TYPE_ENV.get(int(t), f"type{t}")
        d = per[env]
        d["n"] += 1
        d["score_sum"] += scores.get(seed, 0.0)
        if succ == "True":
            d["success"] += 1
        elif term == "True":
            d["collision"] += 1
        elif trunc == "True":
            d["timeout"] += 1
        if int(strikes) > 0:
            d["strikes_seeds"] += 1

    print(f"{'env':10} {'n':>3} {'mean':>6} {'succ':>5} {'coll':>5} {'tout':>5} {'strk':>5}")
    tot = collections.Counter()
    score_all = 0.0; n_all = 0
    env_means = {}
    for env in ["city","open","mountain","village","warehouse","forest"]:
        if env not in per: continue
        d = per[env]
        mean = d["score_sum"]/d["n"] if d["n"] else 0.0
        env_means[env] = mean
        print(f"{env:10} {d['n']:>3} {mean:>6.3f} {d['success']:>5} {d['collision']:>5} {d['timeout']:>5} {d['strikes_seeds']:>5}")
        for k in ("success","collision","timeout"): tot[k]+=d[k]
        score_all += d["score_sum"]; n_all += d["n"]
    overall = score_all/n_all if n_all else 0.0
    # overall como media de medias por entorno (como puntúa la subnet)
    macro = sum(env_means.values())/len(env_means) if env_means else 0.0
    print(f"\nseeds={n_all}  micro_avg={overall:.4f}  MACRO(env-mean)={macro:.4f}")
    print(f"totales: success={tot['success']} collision={tot['collision']} timeout={tot['timeout']}")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv)>1 else "miner/logs/baseline_fixed.log")
