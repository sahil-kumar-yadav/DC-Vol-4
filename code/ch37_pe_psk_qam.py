"""Chapter 37 lab: error probability of BPSK, QPSK and square QAM.

1. Exact square-QAM formula against simulation (Gray labels).
2. Eb/N0 needed for Pb = 1e-5, using Pb = Ps / k for Gray labels.
Writes figures/pe_curves.dat. Noise variance N0/2 per axis.
Standard library only.
"""
import math
import os
import random

random.seed(37)


def Q(x):
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def ps_qam(m, esn0):
    """Exact SER of square M-QAM (M = 4 gives QPSK), Es/N0 = esn0."""
    q = Q(math.sqrt(3.0 * esn0 / (m - 1)))
    p = 2 * (1 - 1 / math.sqrt(m)) * q
    return 1 - (1 - p) ** 2


def pb_qam(m, ebn0):
    k = int(round(math.log2(m)))
    return ps_qam(m, k * ebn0) / k


def gray(n):
    return n ^ (n >> 1)


def sim_qam(m, ebn0_db, n):
    k = int(round(math.log2(m)))
    side = int(math.sqrt(m))
    lev = [2 * i - (side - 1) for i in range(side)]
    es = 2 * (m - 1) / 3.0
    ebn0 = 10 ** (ebn0_db / 10)
    n0 = es / (k * ebn0)
    sd = math.sqrt(n0 / 2)
    se = be = 0
    half = k // 2
    for _ in range(n):
        ix = random.randrange(side)
        iy = random.randrange(side)
        x = lev[ix] + random.gauss(0, sd)
        y = lev[iy] + random.gauss(0, sd)
        jx = min(range(side), key=lambda i: abs(x - lev[i]))
        jy = min(range(side), key=lambda i: abs(y - lev[i]))
        if jx != ix or jy != iy:
            se += 1
            be += (bin(gray(ix) ^ gray(jx)).count("1")
                   + bin(gray(iy) ^ gray(jy)).count("1"))
    return se / float(n), be / float(n * k)


N = 400000
print("square QAM, Gray labels, %d symbols per row" % N)
print("M    Eb/N0   Ps exact    Ps sim      z      Pb sim      Ps/k")
for m, db in ((4, 6.0), (16, 8.0), (16, 10.0), (64, 11.0), (64, 13.0)):
    k = int(round(math.log2(m)))
    ps_s, pb_s = sim_qam(m, db, N)
    ebn0 = 10 ** (db / 10)
    ps = ps_qam(m, k * ebn0)
    z = (ps_s - ps) / math.sqrt(ps * (1 - ps) / N)
    print("%-3d  %4.1f    %.4e  %.4e  %+.2f   %.4e  %.4e"
          % (m, db, ps, ps_s, z, pb_s, ps / k))

print()
print("Eb/N0 (dB) needed for Pb = 1e-5 (Pb = Ps/k)")
print("scheme    Eb/N0 dB   gap to BPSK")
need = {}
for name, m in (("BPSK", 2), ("QPSK", 4), ("16-QAM", 16), ("64-QAM", 64),
                ("256-QAM", 256)):
    lo, hi = 0.0, 30.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if m == 2:
            pb = Q(math.sqrt(2 * 10 ** (mid / 10)))
        else:
            pb = pb_qam(m, 10 ** (mid / 10))
        if pb > 1e-5:
            lo = mid
        else:
            hi = mid
    need[name] = 0.5 * (lo + hi)
for name in ("BPSK", "QPSK", "16-QAM", "64-QAM", "256-QAM"):
    print("%-8s  %7.3f    %6.3f" % (name, need[name],
                                    abs(need[name] - need["BPSK"])))

here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "..", "figures", "pe_curves.dat"), "w") as f:
    f.write("db bpsk qam16 qam64\n")
    for i in range(0, 161):
        db = i * 0.1
        e = 10 ** (db / 10)
        f.write("%.1f %.6e %.6e %.6e\n"
                % (db, Q(math.sqrt(2 * e)), pb_qam(16, e), pb_qam(64, e)))
