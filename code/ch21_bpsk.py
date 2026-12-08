"""Chapter 21 lab: a complete BPSK link at the sample level.

Complex-baseband equivalent (Chapter 16): symbols a = +-1, RRC pulse of
unit energy (a = 0.35), T = 1, L = 8 samples per symbol.  Passband energy
per bit Eb = |c|^2 Ep / 2 = 1/2.  The noise in each component of the
complex envelope has two-sided density N0, i.e. variance N0 * L per sample.
Standard library only.
"""
import itertools
import math
import random

random.seed(21)
L, SPAN, A = 8, 8, 0.35
EB = 0.5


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


def sinc(x):
    return 1.0 if x == 0 else math.sin(math.pi * x) / (math.pi * x)


def rrc(t, a):
    if abs(t) < 1e-12:
        return 1 - a + 4 * a / math.pi
    if abs(abs(t) - 1.0 / (4 * a)) < 1e-9:
        x = math.pi / (4 * a)
        return (a / math.sqrt(2)) * ((1 + 2 / math.pi) * math.sin(x)
                                     + (1 - 2 / math.pi) * math.cos(x))
    num = math.sin(math.pi * t * (1 - a)) + 4 * a * t * math.cos(
        math.pi * t * (1 + a))
    return num / (math.pi * t * (1 - (4 * a * t) ** 2))


def rc(t, a):
    if abs(abs(t) - 1.0 / (2 * a)) < 1e-9:
        return (math.pi / 4) * sinc(1.0 / (2 * a))
    return sinc(t) * math.cos(math.pi * a * t) / (1 - (2 * a * t) ** 2)


g = [rrc(k / L, A) for k in range(-SPAN * L, SPAN * L + 1)]
print("RRC pulse, %d taps, energy sum(g^2)/L = %.5f" % (len(g),
      sum(v * v for v in g) / L))

NS = 40000
sym = [random.choice((-1.0, 1.0)) for _ in range(NS)]
s = [0.0] * (NS * L)
for n in range(NS * L):
    m0 = n // L
    acc = 0.0
    for m in range(m0 - SPAN, m0 + SPAN + 1):
        tap = n - m * L
        if 0 <= m < NS and abs(tap) <= SPAN * L:
            acc += sym[m] * g[tap + SPAN * L]
    s[n] = acc


def matched(r, offset=0):
    """Matched-filter output at the symbol instants (shifted by offset)."""
    out = []
    for k in range(NS):
        acc = 0.0
        for j in range(-SPAN * L, SPAN * L + 1):
            n = k * L + j + offset
            if 0 <= n < NS * L:
                acc += r[n] * g[j + SPAN * L]
        out.append(acc / L)
    return out


# ---- 1. noise-free samples and the noise variance ----------------------
y0 = matched(s)
inner = y0[20:-20]
dev = max(abs(v * a - 1) for v, a in zip(inner, sym[20:-20]))
print()
print("noise-free matched-filter samples times the symbol: largest "
      "deviation from 1: %.4f" % dev)
n0 = 0.05
sd = math.sqrt(n0 * L)
w = [random.gauss(0.0, sd) for _ in range(NS * L)]
yn = matched(w)
var = sum(v * v for v in yn) / NS
print("noise only, N0 = %.2f: variance after the matched filter %.5f "
      "(expected N0 = %.2f)" % (n0, var, n0))

# ---- 2. bit error rate -------------------------------------------------
print()
print("BPSK, %d bits, sampled at the best instant" % NS)
print("Eb/N0    BER measured   Q(sqrt(2Eb/N0))   (meas-th)/std")
for edb in (0.0, 2.0, 4.0, 6.0):
    n0 = EB / 10 ** (edb / 10)
    sd = math.sqrt(n0 * L)
    r = [v + random.gauss(0.0, sd) for v in s]
    y = matched(r)
    err = sum(1 for v, a in zip(y, sym) if v * a < 0)
    th = Q(math.sqrt(2 * EB / n0))
    ber = err / NS
    sdv = math.sqrt(th * (1 - th) / NS)
    print("%.1f dB   %.4e     %.4e         %5.2f"
          % (edb, ber, th, (ber - th) / sdv))

# ---- 3. timing error: measured against the pattern average -------------
print()
edb = 4.0
n0 = EB / 10 ** (edb / 10)
sd = math.sqrt(n0 * L)
r = [v + random.gauss(0.0, sd) for v in s]
print("sampling instant late by tau, Eb/N0 = %.0f dB" % edb)
print("tau     BER measured   exact average over 4096 patterns   "
      "(meas-ex)/std")
for off in (0, 1, 2):
    y = matched(r, off)
    err = sum(1 for v, a in zip(y, sym) if v * a < 0)
    tau = off / float(L)
    terms = [rc(tau - k, A) for k in range(-6, 7) if k]
    g0 = rc(tau, A)
    ex = sum(Q((g0 + sum(sg * c for sg, c in zip(sgn, terms)))
               / math.sqrt(n0))
             for sgn in itertools.product((-1.0, 1.0), repeat=12)) / 4096
    ber = err / NS
    sdv = math.sqrt(ex * (1 - ex) / NS)
    print("%.3f T  %.4e     %.4e                         %5.2f"
          % (tau, ber, ex, (ber - ex) / sdv))

# ---- 4. bandwidth ------------------------------------------------------
def Gs(f):
    x = abs(f)
    if x <= (1 - A) / 2:
        return 1.0
    if x >= (1 + A) / 2:
        return 0.0
    return 0.5 * (1 + math.cos(math.pi / A * (x - (1 - A) / 2)))


H, tot, cum, b99 = 0.0005, 0.0, 0.0, None
grid = [i * H for i in range(int(1.0 / H) + 1)]
for f in grid:
    tot += Gs(f) * H
for f in grid:
    cum += Gs(f) * H
    if b99 is None and cum >= 0.99 * tot:
        b99 = f
print()
print("RRC a = 0.35 transmit spectrum: 99%% of the power below %.3f/T" % b99)
print("passband width (twice that) %.3f/T, null-to-null (1+a)/T = %.3f/T"
      % (2 * b99, 1 + A))
print("bit rate per hertz: %.3f (99%%), %.3f (null-to-null)"
      % (1 / (2 * b99), 1 / (1 + A)))

# ---- 5. required Eb/N0 -------------------------------------------------
print()
print("Eb/N0 required, Q(sqrt(2 Eb/N0)) = Pe")
for pe in (1e-3, 1e-4, 1e-5, 1e-6):
    x = Qinv(pe) ** 2 / 2
    print("Pe = %.0e : %.2f dB" % (pe, 10 * math.log10(x)))

# ---- 6. data file for the figure ---------------------------------------
import os
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
with open(os.path.join(FIG, "bpsk_ber.dat"), "w") as fh:
    fh.write("db ber\n")
    for i in range(0, 121):
        d = i / 10.0
        fh.write("%.1f %.6e\n" % (d, max(Q(math.sqrt(2 * 10 ** (d / 10))),
                                          1e-15)))
print()
print("wrote figures/bpsk_ber.dat (BPSK bit error rate, 0 to 12 dB)")
