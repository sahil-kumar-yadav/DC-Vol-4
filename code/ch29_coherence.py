"""Chapter 29 lab: coherent and non-coherent detection.

Part 1: on-off keying with an envelope detector.  The envelope is Rayleigh
for "0" and Rician for "1".  Units of Chapter 18: Eb = 1, the "1" level at
the correlator output is 1, each quadrature has variance N0/4.
Part 2: BPSK with a carrier phase estimated from N pilot symbols.
Standard library only.
"""
import math
import random

random.seed(29)


def Q(x):
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def Qinv(p):
    lo, hi = 0.0, 12.0
    for _ in range(90):
        mid = (lo + hi) / 2
        if Q(mid) > p:
            lo = mid
        else:
            hi = mid
    return lo


def i0e(x):
    """exp(-x) I0(x) for x >= 0."""
    if x < 40:
        term, tot, k = 1.0, 1.0, 0
        while term > 1e-17 * tot:
            k += 1
            term *= (x / (2.0 * k)) ** 2
            tot += term
        return tot * math.exp(-x)
    s = 1.0 / math.sqrt(2 * math.pi * x)
    return s * (1 + 1 / (8 * x) + 9 / (128 * x * x))


def log_i0(x):
    return math.log(i0e(x)) + x


def rice_cdf(r, nu, sig):
    """P(R < r) by Simpson integration of the Rice density."""
    n = 4000
    h = r / n
    tot = 0.0
    for i in range(n + 1):
        t = i * h
        if t == 0.0:
            v = 0.0
        else:
            v = (t / sig ** 2) * math.exp(-(t - nu) ** 2 / (2 * sig ** 2)) \
                * i0e(nu * t / sig ** 2)
        w = 1 if i in (0, n) else (4 if i % 2 else 2)
        tot += w * v
    return tot * h / 3


def pe_threshold(thr, nu, sig):
    """equal priors: P(Rayleigh > thr) and P(Rice < thr)."""
    p0 = math.exp(-thr ** 2 / (2 * sig ** 2))
    p1 = rice_cdf(thr, nu, sig)
    return 0.5 * p0 + 0.5 * p1


# ---- 1. envelope detection of OOK --------------------------------------
print("OOK, envelope detector; units Eb = 1, nu = 1, sigma^2 = N0/4")
print("Eb/N0   ML threshold   Pe exact(ML thr)   Pe exact(thr 0.5)   "
      "Pe MC(ML thr)   coherent OOK   penalty")
NMC = 400000
for db in (4.0, 7.0, 10.0, 13.0):
    n0 = 1.0 / 10 ** (db / 10)
    sig = math.sqrt(n0 / 4)
    nu = 1.0
    lo, hi = 0.01, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if log_i0(nu * mid / sig ** 2) < nu ** 2 / (2 * sig ** 2):
            lo = mid
        else:
            hi = mid
    thr = hi
    pe = pe_threshold(thr, nu, sig)
    pe5 = pe_threshold(0.5, nu, sig)
    err = 0
    for _ in range(NMC):
        if random.random() < 0.5:
            r = math.hypot(nu + random.gauss(0, sig), random.gauss(0, sig))
            err += (r < thr)
        else:
            r = math.hypot(random.gauss(0, sig), random.gauss(0, sig))
            err += (r >= thr)
    coh = Q(math.sqrt(1 / n0))
    x_eq = Qinv(pe) ** 2
    pen = db - 10 * math.log10(x_eq)
    print("%4.0f dB  %.4f         %.4e         %.4e          %.4e      "
          "%.4e     %.2f dB" % (db, thr, pe, pe5, err / float(NMC), coh,
                                pen))

# ---- 2. pilot-aided coherent BPSK --------------------------------------
print()
db = 6.0
g = 10 ** (db / 10)
n0 = 1.0 / g
sd = math.sqrt(n0 / 2)
NT = 300000
print("BPSK at Eb/N0 = %.0f dB, phase estimated from N known pilots, "
      "%d trials per row" % (db, NT))
print("N     BER meas       Gaussian-phase theory   z      sigma_theta (deg)")
ideal = Q(math.sqrt(2 * g))
dbpsk = 0.5 * math.exp(-g)


def theory(sig_t):
    steps = 4000
    lim = min(math.pi, 8 * sig_t)
    h = 2 * lim / steps
    tot = 0.0
    for i in range(steps + 1):
        t = -lim + i * h
        w = 1 if i in (0, steps) else (4 if i % 2 else 2)
        pdf = math.exp(-t * t / (2 * sig_t ** 2)) / (sig_t * math.sqrt(2 * math.pi))
        tot += w * pdf * Q(math.sqrt(2 * g) * math.cos(t))
    return tot * h / 3


for npil in (1, 2, 4, 8, 16):
    sig_t = math.sqrt(1.0 / (2 * npil * g))
    err = 0
    for _ in range(NT):
        acc = 0j
        for _ in range(npil):
            acc += 1 + complex(random.gauss(0, sd), random.gauss(0, sd))
        ang = math.atan2(acc.imag, acc.real)         # phase error estimate
        b = random.choice((-1, 1))
        r = b + complex(random.gauss(0, sd), random.gauss(0, sd))
        z = r.real * math.cos(ang) + r.imag * math.sin(ang)
        err += (z * b < 0)
    th = theory(sig_t)
    ber = err / float(NT)
    print("%-3d   %.4e     %.4e              %5.2f  %.1f"
          % (npil, ber, th, (ber - th) / math.sqrt(th * (1 - th) / NT),
             math.degrees(sig_t)))
print("ideal coherent BPSK %.4e, DBPSK (1/2)exp(-Eb/N0) %.4e"
      % (ideal, dbpsk))
