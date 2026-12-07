"""Chapter 10 lab: inter-symbol interference, its bound and its cost.

Standard library only.  Symbols are +-1, g[k] are the samples of the
overall pulse, the decision is the sign of the sample.
"""
import itertools
import math
import random

random.seed(10)


def Q(x):
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def sigma_for(g0, ebn0_db):
    return g0 / math.sqrt(2 * 10 ** (ebn0_db / 10.0))


def pe_exact(g0, others, sigma):
    n = len(others)
    tot = 0.0
    for s in itertools.product((-1, 1), repeat=n):
        tot += Q((g0 + sum(si * gi for si, gi in zip(s, others))) / sigma)
    return tot / 2 ** n


def pe_bound(g0, others, sigma):
    d = sum(abs(x) for x in others) / g0
    if d >= 1:
        return None
    return Q(g0 * (1 - d) / sigma)


# ---- 1. three pulses, Eb/N0 = 8 dB -------------------------------------
EBN0 = 8.0
print("error probability at Eb/N0 = %.1f dB (Eb/N0 = g0^2/(2 sigma^2))" % EBN0)
print("%-22s %6s %12s %12s %12s %12s" % ("g(-1), g(0), g(1)", "D",
      "no ISI", "exact", "bound", "penalty dB"))
pulses = [(0.0, 1.0, 0.0), (0.1, 1.0, 0.3), (0.2, 1.0, 0.4), (0.3, 1.0, 0.6)]
for p in pulses:
    g0 = p[1]
    others = [p[0], p[2]]
    sig = sigma_for(g0, EBN0)
    D = sum(abs(x) for x in others) / g0
    b = pe_bound(g0, others, sig)
    print("%-22s %6.2f %12.3e %12.3e %12s %12.2f"
          % (str(p), D, Q(g0 / sig), pe_exact(g0, others, sig),
             ("%.3e" % b) if b else "-", -20 * math.log10(1 - D)
             if D < 1 else float("nan")))

# ---- 2. Monte Carlo check for one pulse --------------------------------
p = (0.1, 1.0, 0.3)
sig = sigma_for(1.0, EBN0)
NS = 500000
a = [random.choice((-1, 1)) for _ in range(NS + 2)]
err = 0
for k in range(1, NS + 1):
    y = p[1] * a[k] + p[0] * a[k + 1] + p[2] * a[k - 1] + random.gauss(0, sig)
    if (y > 0) != (a[k] > 0):
        err += 1
th = pe_exact(1.0, [0.1, 0.3], sig)
print("\nsimulation, pulse %s, %d symbols: %.3e, exact %.3e, "
      "difference %.2f std" % (str(p), NS, err / NS, th,
                               (err / NS - th) / math.sqrt(th * (1 - th) / NS)))

# ---- 3. the Eb/N0 needed for Pe = 1e-4 ---------------------------------


def needed(g0, others, target=1e-4):
    lo, hi = 0.0, 40.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if pe_exact(g0, others, sigma_for(g0, mid)) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


print("\nEb/N0 (dB) needed for Pe = 1e-4")
base = needed(1.0, [])
print("  no ISI                      %.2f" % base)
for p in pulses[1:]:
    e = needed(p[1], [p[0], p[2]])
    D = (abs(p[0]) + abs(p[2])) / p[1]
    print("  %-22s D=%.1f  %.2f  (extra %.2f dB, bound %.2f dB)"
          % (p, D, e, e - base, -20 * math.log10(1 - D)))

# ---- 4. a closed eye ---------------------------------------------------
p = (0.5, 1.0, 0.6)
D = (p[0] + p[2]) / p[1]
print("\npulse %s has D = %.2f >= 1" % (str(p), D))
for db in (8.0, 14.0, 20.0, 30.0):
    print("  Eb/N0 = %4.1f dB   exact Pe = %.3e" % (db, pe_exact(
        1.0, [p[0], p[2]], sigma_for(1.0, db))))
print("  noise-free worst case sample: %.2f" % (1.0 - p[0] - p[2]))

# ---- 5. sinc pulse with a timing error ---------------------------------


def sinc(x):
    return 1.0 if x == 0 else math.sin(math.pi * x) / (math.pi * x)


print("\nsinc pulse sampled eps*T late: peak distortion D_N, terms |k|<=N")
print("%-6s %10s %10s %10s %10s %10s" % ("eps", "N=10", "N=100",
                                           "N=1000", "N=10000", "N=100000"))
rows = {}
for eps in (0.05, 0.1, 0.2):
    row = []
    for N in (10, 100, 1000, 10000, 100000):
        s = sum(abs(sinc(k + eps)) for k in range(-N, N + 1) if k != 0)
        row.append(s / abs(sinc(eps)))
    rows[eps] = row
    print("%-6.2f" % eps + "".join("%11.3f" % v for v in row))
for eps in (0.05, 0.1, 0.2):
    print("eps = %.2f: increase per decade of N %.3f ; 2*eps*ln(10) = %.3f"
          % (eps, rows[eps][4] - rows[eps][3], 2 * eps * math.log(10)))

print("\nthe same pulse, rms instead of peak (N = 100000)")
print("eps     sum_{k!=0} sinc^2(k+eps)   1 - sinc^2(eps)   rms ISI / g0")
for eps in (0.05, 0.1, 0.2):
    q = sum(sinc(k + eps) ** 2 for k in range(-100000, 100001) if k != 0)
    print("%-7.2f %-26.6f %-17.6f %.4f"
          % (eps, q, 1 - sinc(eps) ** 2, math.sqrt(q) / abs(sinc(eps))))

# ---- 6. rectangular pulse through an RC channel ------------------------
print("\nrectangular pulse + RC lowpass, sample at the end of the bit")
print("tau/T   g0       D = e^-x/(1-e^-x)   penalty (dB)   loss of g0 (dB)")
for r in (0.25, 0.5, 1.0, 1.2, 1.5, 2.0):
    x = 1.0 / r
    g0 = 1 - math.exp(-x)
    D = math.exp(-x) / (1 - math.exp(-x))
    pen = "%.2f" % (-20 * math.log10(1 - D)) if D < 1 else "closed"
    print("%-7.3f %-9.4f %-19.4f %-14s %.2f" % (r, g0, D, pen,
                                                 20 * math.log10(g0)))
