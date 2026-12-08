"""Chapter 22 lab: QPSK as two BPSK in quadrature.

Symbol-level model: a = +-1 on I, b = +-1 on Q, Eb = 1, Es = 2.
Each component of the noise has variance N0/2 (Eb = 1 units).
The envelope part uses an RRC pulse (a = 0.35, L = 8).
Standard library only.
"""
import math
import random

random.seed(22)
L, SPAN, A = 8, 8, 0.35


def Q(x):
    return 0.5 * math.erfc(x / math.sqrt(2.0))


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


# ---- 1. bit and symbol error rates -------------------------------------
NB = 400000
print("QPSK, %d symbols (two bits each), Gray labelling" % NB)
print("Eb/N0   BER meas      Q(sqrt(2Eb/N0))   SER meas      2Q-Q^2")
for edb in (2.0, 4.0, 6.0):
    n0 = 1.0 / 10 ** (edb / 10)
    sd = math.sqrt(n0 / 2)
    be = se = 0
    for _ in range(NB):
        a = random.choice((-1, 1))
        b = random.choice((-1, 1))
        i = a + random.gauss(0, sd)
        q = b + random.gauss(0, sd)
        ea, eb = (i * a < 0), (q * b < 0)
        be += ea + eb
        se += (ea or eb)
    p = Q(math.sqrt(2 / n0))
    sdv = math.sqrt(p * (1 - p) / (2 * NB))
    print("%.0f dB   %.4e   %.4e        %.4e   %.4e   (z = %.2f)"
          % (edb, be / (2.0 * NB), p, se / float(NB), 2 * p - p * p,
             (be / (2.0 * NB) - p) / sdv))

# ---- 2. I/Q phase imbalance --------------------------------------------
print()
edb = 8.0
n0 = 1.0 / 10 ** (edb / 10)
sd = math.sqrt(n0 / 2)
print("axes rotated by phi, Eb/N0 = %.0f dB, %d symbols" % (edb, NB))
print("phi    BER meas      formula       (meas-th)/std")
for deg in (0, 5, 10, 15, 20):
    ph = math.radians(deg)
    c, s_ = math.cos(ph), math.sin(ph)
    err = 0
    for _ in range(NB):
        a = random.choice((-1, 1))
        b = random.choice((-1, 1))
        i = a * c + b * s_ + random.gauss(0, sd)
        q = b * c - a * s_ + random.gauss(0, sd)
        err += (i * a < 0) + (q * b < 0)
    th = 0.5 * (Q((c + s_) / sd) + Q((c - s_) / sd))
    ber = err / (2.0 * NB)
    sdv = math.sqrt(th * (1 - th) / (2 * NB))
    print("%2d deg %.4e   %.4e   %5.2f" % (deg, ber, th, (ber - th) / sdv))
print("loss in Eb/N0 at BER 1e-4 caused by 10 deg: see the text "
      "(derived from the formula)")
lo, hi = 0.0, 10.0
ph = math.radians(10)
c, s_ = math.cos(ph), math.sin(ph)
for _ in range(60):
    mid = (lo + hi) / 2
    n0m = 1.0 / 10 ** (mid / 10)
    sdm = math.sqrt(n0m / 2)
    pe = 0.5 * (Q((c + s_) / sdm) + Q((c - s_) / sdm))
    if pe > 1e-4:
        lo = mid
    else:
        hi = mid
print("Eb/N0 needed for BER 1e-4 with 10 deg: %.2f dB (ideal 8.40 dB)"
      % hi)

# ---- 3. envelope: QPSK versus offset QPSK ------------------------------
NS = 3000
g = [rrc(k / float(L), A) for k in range(-SPAN * L, SPAN * L + 1)]


def shaped(sym, shift):
    n = len(sym) * L
    out = [0.0] * (n + 2 * SPAN * L)
    for m, v in enumerate(sym):
        base = m * L + shift
        for j, tap in enumerate(g):
            out[base + j] += v * tap
    return out


si = [random.choice((-1.0, 1.0)) for _ in range(NS)]
sq = [random.choice((-1.0, 1.0)) for _ in range(NS)]
I1 = shaped(si, 0)
Q1 = shaped(sq, 0)
Q2 = shaped(sq, L // 2)
lo_i, hi_i = 4 * SPAN * L, NS * L - 4 * SPAN * L
print()
print("envelope of the shaped signal, RRC a = 0.35, interior samples")
print("scheme        mean |s|^2   peak |s|^2   PAPR (dB)  min |s|")
for name, qq in (("QPSK", Q1), ("offset QPSK", Q2)):
    p2 = [I1[n] ** 2 + qq[n] ** 2 for n in range(lo_i, hi_i)]
    mean = sum(p2) / len(p2)
    pk = max(p2)
    print("%-12s  %.4f      %.4f      %.2f       %.4f"
          % (name, mean, pk, 10 * math.log10(pk / mean),
             math.sqrt(min(p2))))

# ---- 4. data files for the figures -------------------------------------
import os
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
with open(os.path.join(FIG, "qpsk_ser.dat"), "w") as fh:
    fh.write("db ber ser\n")
    for i in range(0, 121):
        d = i / 10.0
        p = Q(math.sqrt(2 * 10 ** (d / 10)))
        fh.write("%.1f %.6e %.6e\n" % (d, max(p, 1e-15),
                                       max(2 * p - p * p, 1e-15)))
with open(os.path.join(FIG, "qpsk_phase.dat"), "w") as fh:
    fh.write("deg ber\n")
    sd8 = math.sqrt(1.0 / 10 ** 0.8 / 2)
    for d in range(0, 31):
        c, s_ = math.cos(math.radians(d)), math.sin(math.radians(d))
        fh.write("%d %.6e\n" % (d, 0.5 * (Q((c + s_) / sd8)
                                         + Q((c - s_) / sd8))))
print()
print("wrote figures/qpsk_ser.dat and figures/qpsk_phase.dat")
