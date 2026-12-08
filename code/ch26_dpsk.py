"""Chapter 26 lab: differential encoding and differential detection.

Symbol-level model, Eb = 1 (BPSK) so each component of the complex noise
has variance N0/2.  Standard library only.
"""
import cmath
import math
import random

random.seed(26)


def Q(x):
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def cn(sd):
    return complex(random.gauss(0, sd), random.gauss(0, sd))


# ---- 1. differential encoding removes the phase ambiguity --------------
bits = [random.randrange(2) for _ in range(20)]
d = [0]
for b in bits:
    d.append(d[-1] ^ b)             # d_k = d_{k-1} xor b_k, d_0 = 0 reference
tx = [1 - 2 * v for v in d]         # BPSK symbols +-1
print("20 data bits, differential encoding, reference symbol first")
print("data    :", "".join(map(str, bits)))
print("coded   :", "".join(map(str, d)))
for rot in (0, 1):
    rx = [(-1) ** rot * v for v in tx]      # carrier phase 0 or pi
    hard = [0 if v > 0 else 1 for v in rx]
    direct = hard[1:]
    diff = [hard[k] ^ hard[k - 1] for k in range(1, len(hard))]
    nd = sum(a != b for a, b in zip(direct, bits))
    nf = sum(a != b for a, b in zip(diff, bits))
    print("phase %3d deg: coded bits differ from data in %2d of 20; "
          "differential decoding wrong in %d" % (180 * rot, nd, nf))

# ---- 2. coherent detection + differential decoding ---------------------
N = 400000
print()
print("coherent BPSK decisions, then differential decoding, %d bits" % N)
print("Eb/N0    BER meas      2p(1-p)       p = Q(sqrt(2Eb/N0))   z (corr.)")
for db in (4.0, 6.0, 8.0):
    n0 = 1.0 / 10 ** (db / 10)
    sd = math.sqrt(n0 / 2)
    p = Q(math.sqrt(2 / n0))
    prev = 1.0
    prev_hat = 1
    err = 0
    for _ in range(N):
        b = random.randrange(2)
        sym = prev * (1 - 2 * b)
        r = sym + random.gauss(0, sd)
        hat = 1 if r > 0 else -1
        bhat = 0 if hat == prev_hat else 1
        if bhat != b:
            err += 1
        prev, prev_hat = sym, hat
    th = 2 * p * (1 - p)
    ber = err / float(N)
    # adjacent differential decisions share one coherent decision, so the
    # indicators are correlated: var(sum) = N (v + 2 c)
    v = th * (1 - th)
    c = p * (1 - p) - th * th
    sdv = math.sqrt((v + 2 * c) / N)
    print("%.0f dB    %.4e   %.4e   %.4e          %5.2f"
          % (db, ber, th, p, (ber - th) / sdv))

# ---- 3. differential detection of DBPSK, unknown phase -----------------
print()
print("DBPSK with differential detection Re{r_k conj(r_{k-1})}, random "
      "constant phase, %d bits" % N)
print("Eb/N0    BER meas      (1/2)exp(-Eb/N0)   z      coherent BPSK")
ex = {}
for db in (4.0, 6.0, 8.0, 10.0):
    n0 = 1.0 / 10 ** (db / 10)
    sd = math.sqrt(n0 / 2)
    ph = cmath.exp(1j * random.uniform(0, 2 * math.pi))
    prev_s = 1.0
    prev_r = ph * prev_s + cn(sd)
    err = 0
    for _ in range(N):
        b = random.randrange(2)
        s = prev_s * (1 - 2 * b)
        r = ph * s + cn(sd)
        z = (r * prev_r.conjugate()).real
        bhat = 0 if z > 0 else 1
        if bhat != b:
            err += 1
        prev_s, prev_r = s, r
    th = 0.5 * math.exp(-1 / n0)
    ber = err / float(N)
    coh = Q(math.sqrt(2 / n0))
    print("%2.0f dB    %.4e   %.4e         %5.2f  %.4e"
          % (db, ber, th, (ber - th) / math.sqrt(th * (1 - th) / N), coh))
print("required Eb/N0, inverting (1/2) exp(-x) = Pe  versus coherent BPSK")
for pe in (1e-3, 1e-4, 1e-5):
    xd = math.log(1 / (2 * pe))
    lo, hi = 0.0, 12.0
    for _ in range(90):
        mid = (lo + hi) / 2
        if Q(mid) > pe:
            lo = mid
        else:
            hi = mid
    xc = hi * hi / 2
    print("Pe = %.0e: DBPSK %.2f dB, coherent %.2f dB, penalty %.2f dB"
          % (pe, 10 * math.log10(xd), 10 * math.log10(xc),
             10 * math.log10(xd / xc)))

# ---- 4. DQPSK: phase differences with Gray mapping ---------------------
print()
NQ = 300000
gray = {0: 0, 1: 1, 2: 3, 3: 2}     # bits <-> phase step k*pi/2
inv = {v: k for k, v in gray.items()}


def dqpsk(db):
    # unit-radius symbols: Es = 1, Eb = 1/2, so N0 = 0.5 / (Eb/N0)
    n0 = 0.5 / 10 ** (db / 10)
    sd = math.sqrt(n0 / 2)
    ph = cmath.exp(1j * random.uniform(0, 2 * math.pi))
    prev = 1 + 0j
    prev_r = ph * prev + cn(sd)
    be = 0
    for _ in range(NQ):
        v = random.randrange(4)
        k = inv[v]
        cur = prev * cmath.exp(1j * math.pi / 2 * k)
        r = ph * cur + cn(sd)
        ang = cmath.phase(r * prev_r.conjugate())
        kh = int(round(ang / (math.pi / 2))) % 4
        be += bin(gray[kh] ^ v).count("1")
        prev, prev_r = cur, r
    return be / (2.0 * NQ)


print("DQPSK, Gray-coded phase steps, %d symbols per point" % NQ)
print("Eb/N0    BER differential detection   BER coherent QPSK (theory)")
grid = []
for db in (7.0, 8.0, 9.0, 10.0, 11.0):
    b = dqpsk(db)
    th = Q(math.sqrt(2 * 10 ** (db / 10)))
    grid.append((db, b, th))
    print("%4.1f dB   %.4e                  %.4e" % (db, b, th))


def interp(vals, target):
    # vals: list of (db, ber); log-linear interpolation of dB for a BER
    for (d1, b1), (d2, b2) in zip(vals, vals[1:]):
        if b1 >= target >= b2:
            t = (math.log10(b1) - math.log10(target)) / (
                math.log10(b1) - math.log10(b2))
            return d1 + t * (d2 - d1)
    return None


dd = interp([(g[0], g[1]) for g in grid], 1e-3)
lo, hi = 0.0, 12.0
for _ in range(90):
    mid = (lo + hi) / 2
    if Q(mid) > 1e-3:
        lo = mid
    else:
        hi = mid
cc = 10 * math.log10(hi * hi / 2)
print("Eb/N0 for BER 1e-3 by interpolation: DQPSK %.2f dB, coherent QPSK "
      "%.2f dB, penalty %.2f dB" % (dd, cc, dd - cc))

# ---- 5. data file for the figure ---------------------------------------
import os
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
with open(os.path.join(FIG, "dpsk_ber.dat"), "w") as fh:
    fh.write("db coh diffcoh dbpsk\n")
    for i in range(0, 121):
        d = i / 10.0
        g = 10 ** (d / 10)
        p = Q(math.sqrt(2 * g))
        fh.write("%.1f %.6e %.6e %.6e\n" % (d, max(p, 1e-15),
                                           max(2 * p * (1 - p), 1e-15),
                                           max(0.5 * math.exp(-g), 1e-15)))
print()
print("wrote figures/dpsk_ber.dat (coherent, differential decoding, DBPSK)")
