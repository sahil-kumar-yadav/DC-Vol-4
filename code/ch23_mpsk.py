"""Chapter 23 lab: error rate of M-ary PSK.

Es = 1.  gamma = Es/N0.  Noise variance N0/2 per component.
Exact SER by Craig's integral (quoted without proof in the text),
checked against M = 2, M = 4 closed forms and against Monte Carlo.
Standard library only.
"""
import math
import random

random.seed(23)


def Q(x):
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def craig(M, gamma, n=2000):
    """(1/pi) int_0^{pi-pi/M} exp(-gamma sin^2(pi/M)/sin^2 t) dt, Simpson."""
    a, b = 0.0, math.pi - math.pi / M
    k = math.sin(math.pi / M) ** 2
    h = (b - a) / n

    def f(t):
        s = math.sin(t)
        return 0.0 if s < 1e-12 else math.exp(-gamma * k / (s * s))

    acc = f(a) + f(b)
    for i in range(1, n):
        acc += (4 if i % 2 else 2) * f(a + i * h)
    return acc * h / 3 / math.pi


def approx(M, gamma):
    return 2 * Q(math.sqrt(2 * gamma) * math.sin(math.pi / M))


# ---- 1. checks of the integral against closed forms --------------------
print("Craig integral versus closed forms (Es/N0 in dB)")
print("M   gamma   integral        closed form")
for M, db in ((2, 4.0), (2, 8.0), (4, 4.0), (4, 8.0)):
    g = 10 ** (db / 10)
    if M == 2:
        ref = Q(math.sqrt(2 * g))
    else:
        q = Q(math.sqrt(g))
        ref = 2 * q - q * q
    print("%d   %4.1f   %.6e   %.6e" % (M, db, craig(M, g), ref))

# ---- 2. Monte Carlo for 8-PSK and 16-PSK -------------------------------
N = 300000
print()
print("Monte Carlo, %d symbols, nearest-phase decision" % N)
print("M    Es/N0   SER meas     Craig        2Q(..)sin    z")
for M, db in ((8, 10.0), (8, 14.0), (16, 14.0), (16, 18.0)):
    g = 10 ** (db / 10)
    sd = math.sqrt(1 / (2 * g))
    err = 0
    for _ in range(N):
        # by symmetry send symbol 0 (phase 0)
        x = 1.0 + random.gauss(0, sd)
        y = random.gauss(0, sd)
        if abs(math.atan2(y, x)) > math.pi / M:
            err += 1
    ex = craig(M, g)
    sdv = math.sqrt(ex * (1 - ex) / N)
    print("%2d   %4.1f   %.4e   %.4e   %.4e   %5.2f"
          % (M, db, err / float(N), ex, approx(M, g), (err / float(N) - ex) / sdv))

# ---- 3. Es/N0 and Eb/N0 for SER = 1e-5 ---------------------------------
def need(M, target):
    lo, hi = 0.0, 40.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if craig(M, 10 ** (mid / 10), 1000) > target:
            lo = mid
        else:
            hi = mid
    return hi


print()
print("required Es/N0 and Eb/N0 for SER = 1e-5, Gray BER = SER/k")
print("M    Es/N0 (dB)  Eb/N0 (dB)  approx Es/N0  bit/s/Hz (Rs=B)")
base = None
for M in (2, 4, 8, 16, 32):
    k = int(math.log2(M))
    es = need(M, 1e-5)
    eb = es - 10 * math.log10(k)
    lo, hi = 0.0, 40.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if approx(M, 10 ** (mid / 10)) > 1e-5:
            lo = mid
        else:
            hi = mid
    if base is None:
        base = eb
    print("%2d   %7.2f     %7.2f     %7.2f      %d   (+%.2f dB vs BPSK)"
          % (M, es, eb, hi, k, eb - base))

# ---- 4. Gray versus natural labelling at the same SER ------------------
print()
M, db = 8, 12.0
g = 10 ** (db / 10)
sd = math.sqrt(1 / (2 * g))
gray = [0, 1, 3, 2, 6, 7, 5, 4]
nat = list(range(8))
res = []
for lab in (gray, nat):
    be = se = 0
    for _ in range(N):
        s = random.randrange(8)
        ph = 2 * math.pi * s / 8
        x = math.cos(ph) + random.gauss(0, sd)
        y = math.sin(ph) + random.gauss(0, sd)
        r = int(round(math.atan2(y, x) / (2 * math.pi / 8))) % 8
        if r != s:
            se += 1
            be += bin(lab[r] ^ lab[s]).count("1")
    res.append((se / float(N), be / (3.0 * N)))
print("8-PSK, Es/N0 = %.0f dB: SER gray %.4e natural %.4e" %
      (db, res[0][0], res[1][0]))
print("BER: gray %.4e (SER/3 = %.4e), natural %.4e (ratio to SER %.3f)"
      % (res[0][1], res[0][0] / 3, res[1][1], res[1][1] / res[1][0]))

# ---- 5. data file for the figure ---------------------------------------
import os
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
with open(os.path.join(FIG, "mpsk_ser.dat"), "w") as fh:
    fh.write("db m2 m4 m8 m16 m32\n")
    for d in range(0, 36):
        row = [max(craig(M, 10 ** (d / 10.0), 1000), 1e-15)
               for M in (2, 4, 8, 16, 32)]
        fh.write("%d %s\n" % (d, " ".join("%.6e" % v for v in row)))
print()
print("wrote figures/mpsk_ser.dat (SER against Es/N0, M = 2 to 32)")
