"""Chapter 34 lab: M-ary orthogonal signals.

1. Exact symbol error probability (numerical integral) against simulation
   and against the union bound.
2. Eb/N0 needed for a bit error rate of 1e-5 as M grows.
Coherent detection, noise variance N0/2 per coordinate. Writes
figures/orth_ebn0.dat. Standard library only.
"""
import math
import os
import random

random.seed(34)


def Q(x):
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def ps_exact(m, esn0):
    """Symbol error probability of M orthogonal signals, Es/N0 = esn0."""
    a = math.sqrt(2 * esn0)
    lo, hi, n = a - 9.0, a + 9.0, 4000
    h = (hi - lo) / n
    tot = 0.0
    for i in range(n + 1):
        x = lo + i * h
        f = (math.exp(-0.5 * (x - a) ** 2) / math.sqrt(2 * math.pi)
             * (1 - Q(x)) ** (m - 1))
        w = 1 if i in (0, n) else (4 if i % 2 else 2)
        tot += w * f
    return 1 - tot * h / 3


def pb_from_ps(m, ps):
    return ps * (m / 2.0) / (m - 1)


# ---- 1. exact, simulated, union bound ----------------------------------
N = 200000
print("M-ary orthogonal, coherent, %d symbols per row" % N)
print("M    Es/N0 dB   Ps exact     Ps simulated   z      union bound")
for m, db in ((4, 6.0), (8, 6.0), (16, 6.0), (16, 3.0)):
    esn0 = 10 ** (db / 10)
    a = math.sqrt(2 * esn0)
    e = 0
    for _ in range(N):
        v = [random.gauss(0, 1) for _ in range(m)]
        v[0] += a
        e += (max(range(m), key=lambda i: v[i]) != 0)
    p = ps_exact(m, esn0)
    z = (e / float(N) - p) / math.sqrt(p * (1 - p) / N)
    ub = min(1.0, (m - 1) * Q(math.sqrt(esn0)))
    print("%-3d  %5.1f      %.5e  %.5e   %+.2f   %.4e"
          % (m, db, p, e / float(N), z, ub))
print("M = 2 check: exact %.6e, Q(sqrt(Es/N0)) %.6e"
      % (ps_exact(2, 4.0), Q(2.0)))

# ---- 2. Eb/N0 for Pb = 1e-5 --------------------------------------------
print()
print("Eb/N0 (dB) needed for Pb = 1e-5, Pb = Ps (M/2)/(M-1)")
print("M       k    Eb/N0 dB")
rows = []
for k in range(1, 13):
    m = 2 ** k
    lo, hi = -2.0, 14.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        ebn0 = 10 ** (mid / 10)
        pb = pb_from_ps(m, ps_exact(m, k * ebn0))
        if pb > 1e-5:
            lo = mid
        else:
            hi = mid
    rows.append((m, k, 0.5 * (lo + hi)))
    print("%-6d  %-3d  %7.3f" % (m, k, 0.5 * (lo + hi)))
print("Shannon limit 10 log10(ln 2) = %.3f dB" % (10 * math.log10(math.log(2))))

here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "..", "figures", "orth_ebn0.dat"), "w") as f:
    f.write("k ebn0\n")
    for m, k, v in rows:
        f.write("%d %.4f\n" % (k, v))
