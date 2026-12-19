#!/usr/bin/env python3
"""Sum SHARD lines from shard logs, print WDL, Elo+CI, SPRT LLR [0,5]."""
import glob, math, sys

w = d = l = crashes = 0
for path in sorted(glob.glob(sys.argv[1] + "/**/*.log", recursive=True)):
    for line in open(path):
        if line.startswith("SHARD "):
            _, sw, sd, sl, sc = line.split()
            w, d, l, crashes = w + int(sw), d + int(sd), l + int(sl), crashes + int(sc)
n = w + d + l
if n == 0:
    print("no shard results found"); sys.exit(1)
score = (w + d / 2) / n
elo = -400 * math.log10(1 / score - 1) if 0 < score < 1 else 0.0
# variance of score, normal approx
var = (w * (1 - score) ** 2 + d * (0.5 - score) ** 2 + l * score ** 2) / n
se = math.sqrt(var / n)
lo_s, hi_s = max(score - 1.96 * se, 1e-9), min(score + 1.96 * se, 1 - 1e-9)
lo = -400 * math.log10(1 / lo_s - 1); hi = -400 * math.log10(1 / hi_s - 1)
# SPRT LLR for trinomial, elo0=0 elo1=5 (same model as engine sprtLLR)
def llr(w, d, l, e0, e1):
    def probs(e):
        s = 1 / (1 + 10 ** (-e / 400))
        dr = d / n
        return max(s - dr / 2, 1e-12), max(dr, 1e-12), max(1 - s - dr / 2, 1e-12)
    p0, p1 = probs(e0), probs(e1)
    return w * math.log(p1[0]/p0[0]) + d * math.log(p1[1]/p0[1]) + l * math.log(p1[2]/p0[2])
print(f"games {n} W{w} D{d} L{l} score {100*score:.1f}% elo {elo:+.1f} "
      f"95%CI [{lo:+.1f},{hi:+.1f}] LLR {llr(w,d,l,0,5):.2f} (bounds -2.94..2.94) crashes {crashes}")
