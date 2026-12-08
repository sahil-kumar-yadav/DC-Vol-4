"""Chapter 33 lab: signal space representation.

1. Gram-Schmidt on four sampled waveforms (T = 1, 400 samples).
2. Inner products and energies from coordinates against from waveforms.
3. White noise: variance per coordinate, and irrelevance of the part
   outside the signal space.
Standard library only.
"""
import math
import random

random.seed(33)
NS = 400
T = 1.0
dt = T / NS
t = [(i + 0.5) * dt for i in range(NS)]


def ip(a, b):
    return sum(x * y for x, y in zip(a, b)) * dt


s_a = [1.0 for _ in t]
s_b = [1.0 if x < 0.5 else -1.0 for x in t]
s_c = [a + 0.5 * b for a, b in zip(s_a, s_b)]          # dependent
s_d = [math.sin(2 * math.pi * x) for x in t]
sigs = [s_a, s_b, s_c, s_d]
names = "abcd"

# ---- 1. Gram-Schmidt -------------------------------------------------
basis = []
print("Gram-Schmidt (tolerance 1e-9 on the remaining energy)")
for k, s in enumerate(sigs):
    v = list(s)
    for phi in basis:
        c = ip(v, phi)
        v = [x - c * p for x, p in zip(v, phi)]
    e = ip(v, v)
    if e > 1e-9:
        basis.append([x / math.sqrt(e) for x in v])
        print("signal %s: remaining energy %.6f -> new basis function %d"
              % (names[k], e, len(basis)))
    else:
        print("signal %s: remaining energy %.2e -> no new function"
              % (names[k], e))
print("dimension K = %d for %d signals" % (len(basis), len(sigs)))

coords = [[ip(s, p) for p in basis] for s in sigs]
print()
print("coordinates")
for k in range(4):
    print("s_%s  " % names[k] + "  ".join("%9.5f" % c for c in coords[k]))

# ---- 2. inner products ----------------------------------------------
print()
print("pair  <si,sj> waveform   <si,sj> coordinates   difference")
worst = 0.0
for i in range(4):
    for j in range(i, 4):
        w = ip(sigs[i], sigs[j])
        c = sum(x * y for x, y in zip(coords[i], coords[j]))
        worst = max(worst, abs(w - c))
        print(" %s%s   %16.8f   %16.8f   %9.2e" % (names[i], names[j], w, c,
                                                  w - c))
print("largest difference %.2e" % worst)
rec = 0.0
for k in range(4):
    r = [sum(coords[k][m] * basis[m][i] for m in range(len(basis)))
         for i in range(NS)]
    rec = max(rec, max(abs(x - y) for x, y in zip(r, sigs[k])))
print("largest sample error when rebuilding the signals from "
      "coordinates: %.2e" % rec)
d2 = sum((x - y) ** 2 for x, y in zip(coords[0], coords[3]))
dw = ip([x - y for x, y in zip(sigs[0], sigs[3])],
        [x - y for x, y in zip(sigs[0], sigs[3])])
print("distance^2 between s_a and s_d: coordinates %.6f, waveforms %.6f"
      % (d2, dw))

# ---- 3. noise ----------------------------------------------------------
print()
n0 = 0.5
sd = math.sqrt(n0 / 2 / dt)       # sample variance N0/(2 dt)
NT = 20000
acc = [[0.0, 0.0] for _ in range(len(basis))]
diff_dec = 0
for _ in range(NT):
    k = random.randrange(4)
    n = [random.gauss(0, sd) for _ in range(NS)]
    r = [x + y for x, y in zip(sigs[k], n)]
    rc = [ip(r, p) for p in basis]
    for m in range(len(basis)):
        nm = ip(n, basis[m])
        acc[m][0] += nm
        acc[m][1] += nm * nm
    # decide among a, b, d with the full waveform and with coordinates
    cand = (0, 1, 3)
    full = min(cand, key=lambda c: sum((x - y) ** 2
                                        for x, y in zip(r, sigs[c])))
    cc = min(cand, key=lambda c: sum((x - y) ** 2
                                      for x, y in zip(rc, coords[c])))
    diff_dec += (full != cc)
print("white noise, N0 = %.2f, %d trials" % (n0, NT))
print("coordinate  mean        variance    expected N0/2")
for m in range(len(basis)):
    mean = acc[m][0] / NT
    var = acc[m][1] / NT - mean * mean
    print("%d          %+.5f    %.5f     %.5f" % (m + 1, mean, var, n0 / 2))
print("decisions (a, b or d) that differ between the full waveform and "
      "the %d coordinates: %d of %d" % (len(basis), diff_dec, NT))
