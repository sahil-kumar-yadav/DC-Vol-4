"""Chapter 4 lab: uniform quantiser, loading, Lloyd-Max, Gray code.

Standard library only.
"""
import math
import random

random.seed(4)


def quantise(v, b, xmax=1.0):
    """Midrise uniform quantiser on [-xmax, xmax); overload is clipped."""
    levels = 2 ** b
    delta = 2.0 * xmax / levels
    m = min(max(int(math.floor(v / delta)) + levels // 2, 0), levels - 1)
    return (m - levels // 2 + 0.5) * delta


def sqnr_db(sig, b, xmax=1.0):
    p = sum(v * v for v in sig) / len(sig)
    d = sum((quantise(v, b, xmax) - v) ** 2 for v in sig) / len(sig)
    return 10 * math.log10(p / d)


# ---- 1. SQNR of a full-scale sine --------------------------------------
n = 100000
sine = [math.sin(2 * math.pi * 0.1234567 * k + 0.1) for k in range(n)]
print("full-scale sine, %d samples" % n)
print("b   SQNR measured (dB)   6.02b + 1.76 (dB)")
for b in (4, 6, 8, 10, 12):
    print("%-3d %-20.2f %.2f" % (b, sqnr_db(sine, b), 6.02 * b + 1.76))

# ---- 2. Gaussian input and the loading factor --------------------------
print("\nGaussian input, b = 8, xmax = kappa * sigma, 400000 samples")
print("kappa  SQNR measured (dB)   no-overload theory 6.02b+4.77-20log10(kappa)")
g = [random.gauss(0.0, 1.0) for _ in range(400000)]
for kappa in (2, 3, 4, 5, 6, 8):
    sig = [v / kappa for v in g]             # sigma = 1/kappa, xmax = 1
    print("%-6d %-20.2f %.2f"
          % (kappa, sqnr_db(sig, 8), 6.02 * 8 + 4.77 - 20 * math.log10(kappa)))

# ---- 3. small signals: where the even-spread assumption fails ----------
b = 6
delta = 2.0 / 2 ** b
print("\nb = 6, delta = %.5f; sine amplitude A, 100000 samples" % delta)
print("A/delta   SQNR meas (dB)   6A^2/delta^2 (dB)   corr(e, x)")
for ratio in (0.3, 0.7, 1.5, 3.0, 10.0, 30.0):
    amp = ratio * delta
    sig = [amp * math.sin(2 * math.pi * 0.1234567 * k + 0.1) for k in range(n)]
    err = [quantise(v, b) - v for v in sig]
    ps = sum(v * v for v in sig) / n
    pe = sum(e * e for e in err) / n
    cov = sum(v * e for v, e in zip(sig, err)) / n
    corr = cov / math.sqrt(ps * pe)
    print("%-9.1f %-16.2f %-19.2f %.3f"
          % (ratio, 10 * math.log10(ps / pe), 10 * math.log10(6 * ratio ** 2), corr))

# ---- 4. natural sampling: Fourier-series coefficients ------------------
d = 0.25


def sinc(v):
    return 1.0 if v == 0 else math.sin(math.pi * v) / (math.pi * v)


print("\nnatural sampling, duty d = %.2f: |c_k| numeric vs d*sinc(k d)" % d)
pts = 40000
for k in range(0, 6):
    re = im = 0.0
    for i in range(pts):
        t = (i + 0.5) / pts - 0.5            # one period, T = 1, centred
        if abs(t) < d / 2:
            re += math.cos(2 * math.pi * k * t)
            im -= math.sin(2 * math.pi * k * t)
    c = math.hypot(re, im) / pts
    print("  k = %d  numeric %.4f   formula %.4f" % (k, c, abs(d * sinc(k * d))))

# ---- 5. Lloyd-Max versus uniform for a unit Gaussian -------------------
SQ2PI = math.sqrt(2 * math.pi)


def phi(v):
    return math.exp(-0.5 * v * v) / SQ2PI


def big_phi(v):
    return 0.5 * math.erfc(-v / math.sqrt(2))


def cell_stats(a, c):
    """Probability, first and second moments of N(0,1) on (a, c)."""
    pa = 0.0 if a == -math.inf else phi(a)
    pc = 0.0 if c == math.inf else phi(c)
    p0 = (big_phi(c) if c != math.inf else 1.0) - (big_phi(a) if a != -math.inf else 0.0)
    m1 = pa - pc
    ta = 0.0 if a == -math.inf else a * phi(a)
    tc = 0.0 if c == math.inf else c * phi(c)
    m2 = p0 + ta - tc
    return p0, m1, m2


def distortion(edges, levels):
    d = 0.0
    for i, y in enumerate(levels):
        p0, m1, m2 = cell_stats(edges[i], edges[i + 1])
        d += m2 - 2 * y * m1 + y * y * p0
    return d


def lloyd_max(nlev, iters=500):
    levels = [(-2 + 4 * (i + 0.5) / nlev) for i in range(nlev)]
    for _ in range(iters):
        edges = [-math.inf] + [(levels[i] + levels[i + 1]) / 2 for i in range(nlev - 1)] + [math.inf]
        levels = []
        for i in range(nlev):
            p0, m1, _m2 = cell_stats(edges[i], edges[i + 1])
            levels.append(m1 / p0)
    edges = [-math.inf] + [(levels[i] + levels[i + 1]) / 2 for i in range(nlev - 1)] + [math.inf]
    return edges, levels


def best_uniform(nlev):
    def dist(delta):
        edges = [-math.inf] + [(i - nlev / 2 + 1) * delta for i in range(nlev - 1)] + [math.inf]
        levels = [(i - nlev / 2 + 0.5) * delta for i in range(nlev)]
        return distortion(edges, levels)
    lo, hi = 0.1, 3.0
    for _ in range(200):                      # golden-section search
        m1 = lo + 0.382 * (hi - lo)
        m2 = lo + 0.618 * (hi - lo)
        if dist(m1) < dist(m2):
            hi = m2
        else:
            lo = m1
    delta = 0.5 * (lo + hi)
    return delta, dist(delta)


print("\nunit-variance Gaussian: Lloyd-Max versus best uniform quantiser")
for nlev in (4, 8):
    edges, levels = lloyd_max(nlev)
    dlm = distortion(edges, levels)
    delta, dun = best_uniform(nlev)
    print("L = %d  Lloyd-Max D = %.5f (%.2f dB)   uniform D = %.5f (%.2f dB, step %.4f)"
          % (nlev, dlm, -10 * math.log10(dlm), dun, -10 * math.log10(dun), delta))
    print("      levels", " ".join("%.4f" % y for y in levels))
    print("      edges ", " ".join("%.4f" % e for e in edges[1:-1]))

# ---- 6. natural binary versus Gray code --------------------------------
def gray(m):
    return m ^ (m >> 1)


print("\n3-bit codes: level, natural binary, Gray")
for m in range(8):
    print("  %d  %s  %s" % (m, format(m, "03b"), format(gray(m), "03b")))
print("b  mean bit flips between adjacent levels: natural   Gray")
for b in (3, 4, 6, 8):
    nat = sum(bin(m ^ (m + 1)).count("1") for m in range(2 ** b - 1)) / (2 ** b - 1)
    gr = sum(bin(gray(m) ^ gray(m + 1)).count("1") for m in range(2 ** b - 1)) / (2 ** b - 1)
    print("%d  %.4f  %.4f" % (b, nat, gr))
