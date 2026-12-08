"""Chapter 24 lab: square M-QAM.

Levels +-1, +-3, ..., +-(sqrt(M)-1) on each rail, d = 2.
Es = 2(M-1)/3.  gamma = Es/N0.  Noise variance N0/2 per component.
Standard library only.
"""
import math
import random

random.seed(24)


def Q(x):
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def ser_qam(M, g):
    r = math.sqrt(M)
    pr = 2 * (1 - 1 / r) * Q(math.sqrt(3 * g / (M - 1)))
    return 1 - (1 - pr) ** 2


def craig(M, gamma, n=1000):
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


def solve(fun, target):
    lo, hi = -5.0, 45.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if fun(10 ** (mid / 10)) > target:
            lo = mid
        else:
            hi = mid
    return hi


# ---- 1. geometry -------------------------------------------------------
print("square QAM geometry, d = 2")
print("M     Es      peak|s|^2   peak/avg   (dB)    formula 3(r-1)/(r+1)")
for M in (4, 16, 64, 256):
    r = int(math.sqrt(M))
    lev = [2 * i - (r - 1) for i in range(r)]
    pts = [(x, y) for x in lev for y in lev]
    es = sum(x * x + y * y for x, y in pts) / M
    pk = max(x * x + y * y for x, y in pts)
    print("%3d   %6.2f   %6.1f      %.3f      %.2f    %.3f"
          % (M, es, pk, pk / es, 10 * math.log10(pk / es),
             3.0 * (r - 1) / (r + 1)))

# ---- 2. minimum distance, QAM versus PSK at equal Es -------------------
print()
print("d_min^2 / Es at equal average energy")
print("M    QAM = 6/(M-1)   PSK = 4 sin^2(pi/M)   ratio (dB)")
for M in (4, 16, 64):
    qam = 6.0 / (M - 1)
    psk = 4 * math.sin(math.pi / M) ** 2
    print("%2d   %.4f          %.4f              %.2f"
          % (M, qam, psk, 10 * math.log10(qam / psk)))

# ---- 3. Monte Carlo SER ------------------------------------------------
N = 300000
print()
print("Monte Carlo, %d symbols, nearest-point decision per rail" % N)
print("M    Es/N0   SER meas     formula      z      BER meas   SER/4")
for M, db in ((16, 14.0), (16, 18.0), (64, 20.0), (64, 24.0)):
    r = int(math.sqrt(M))
    es = 2.0 * (M - 1) / 3
    g = 10 ** (db / 10)
    sd = math.sqrt(es / g / 2)
    lev = [2 * i - (r - 1) for i in range(r)]
    # Gray labelling per rail
    gray = [i ^ (i >> 1) for i in range(r)]
    se = be = 0
    for _ in range(N):
        i = random.randrange(r)
        j = random.randrange(r)
        x = lev[i] + random.gauss(0, sd)
        y = lev[j] + random.gauss(0, sd)
        ri = min(max(int(math.floor((x + r) / 2.0)), 0), r - 1)
        rj = min(max(int(math.floor((y + r) / 2.0)), 0), r - 1)
        if ri != i or rj != j:
            se += 1
            be += bin(gray[ri] ^ gray[i]).count("1")
            be += bin(gray[rj] ^ gray[j]).count("1")
    th = ser_qam(M, g)
    k = int(math.log2(M))
    sdv = math.sqrt(th * (1 - th) / N)
    print("%2d   %4.1f   %.4e   %.4e   %5.2f  %.4e  %.4e"
          % (M, db, se / float(N), th, (se / float(N) - th) / sdv,
             be / float(k * N), se / float(k * N)))

# ---- 4. Eb/N0 for SER = 1e-5 -------------------------------------------
print()
print("required Eb/N0 for SER = 1e-5")
print("M     bits  QAM Es/N0   QAM Eb/N0   PSK Eb/N0   QAM advantage (dB)")
for M in (4, 16, 64, 256):
    k = int(math.log2(M))
    eq = solve(lambda g: ser_qam(M, g), 1e-5)
    ebq = eq - 10 * math.log10(k)
    if M <= 64:
        ep = solve(lambda g: craig(M, g), 1e-5)
        ebp = ep - 10 * math.log10(k)
        print("%3d   %d     %6.2f      %6.2f      %6.2f      %5.2f"
              % (M, k, eq, ebq, ebp, ebp - ebq))
    else:
        print("%3d   %d     %6.2f      %6.2f      (n/a)" % (M, k, eq, ebq))

# ---- 5. data file for the figure ---------------------------------------
import os
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
with open(os.path.join(FIG, "qam_ser.dat"), "w") as fh:
    fh.write("db q16 q64 q256 p16 p64\n")
    for i in range(0, 61):
        d = i / 2.0
        eb = 10 ** (d / 10.0)
        row = []
        for M in (16, 64, 256):
            row.append(ser_qam(M, eb * math.log2(M)))
        for M in (16, 64):
            row.append(craig(M, eb * math.log2(M)))
        fh.write("%.1f %s\n" % (d, " ".join("%.6e" % max(v, 1e-15)
                                             for v in row)))
print()
print("wrote figures/qam_ser.dat (SER against Eb/N0, QAM and PSK)")
