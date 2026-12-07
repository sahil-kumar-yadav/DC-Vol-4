"""Chapter 7 lab: baseband PAM, its energy, its error rate, a lowpass link.

Standard library only.
"""
import math
import random

random.seed(7)


def Q(x):
    return 0.5 * math.erfc(x / math.sqrt(2.0))


# ---- 1. symbol rate and bandwidth --------------------------------------
RB = 9600.0
print("bit rate Rb = %d bit/s" % RB)
print("M    bits/symbol   Rs (symbol/s)   Rs/2 (Hz)")
for M in (2, 4, 8, 16):
    k = int(math.log2(M))
    print("%-4d %-13d %-15.1f %.1f" % (M, k, RB / k, RB / k / 2))

# ---- 2. energy of M-PAM ------------------------------------------------
print("\nM-PAM levels +-A, +-3A, ..., +-(M-1)A, A = 1")
print("M    Es (average)   (M^2-1)/3   Eb = Es/log2(M)   d^2/Eb   vs M=2 (dB)")
base = None
for M in (2, 4, 8, 16):
    levels = [(2 * i - (M - 1)) for i in range(M)]
    Es = sum(a * a for a in levels) / M
    k = math.log2(M)
    Eb = Es / k
    d2 = 4.0 / Eb  # (2A)^2 with A = 1, per unit Eb
    if base is None:
        base = d2
    print("%-4d %-14.4f %-11.4f %-17.4f %-8.4f %.2f"
          % (M, Es, (M * M - 1) / 3.0, Eb, d2, 10 * math.log10(d2 / base)))

# ---- 3. symbol and bit error rate over AWGN ----------------------------
NSYM = 200000


def gray(n):
    return n ^ (n >> 1)


def simulate(M, ebn0_db):
    k = int(math.log2(M))
    Es_over_A2 = (M * M - 1) / 3.0
    Eb = 1.0
    A = math.sqrt(Eb * k / Es_over_A2)  # so that Eb = 1
    sigma = math.sqrt(Eb / (2 * 10 ** (ebn0_db / 10.0)))  # N0/2 = sigma^2
    # Gray labels: level index i carries the bits of gray(i)
    labels = [gray(i) for i in range(M)]
    sym_err = 0
    bit_err = 0
    for _ in range(NSYM):
        i = random.randrange(M)
        x = (2 * i - (M - 1)) * A
        y = x + random.gauss(0.0, sigma)
        j = int(math.floor(y / (2 * A) + M / 2.0))
        j = min(max(j, 0), M - 1)
        if j != i:
            sym_err += 1
            bit_err += bin(labels[i] ^ labels[j]).count("1")
    ser_theory = 2 * (M - 1) / M * Q(A / sigma)
    return sym_err / NSYM, ser_theory, bit_err / (NSYM * k), A / sigma


print("\nsymbol error rate, %d symbols per point, Gray bit labels" % NSYM)
print("M   Eb/N0(dB)   A/sigma   SER measured   SER theory   BER measured"
      "   SER/log2(M)")
for M in (2, 4, 8):
    for db in (6.0, 10.0):
        ser, th, ber, ratio = simulate(M, db)
        print("%-3d %-11.1f %-9.4f %-14.3e %-12.3e %-14.3e %.3e"
              % (M, db, ratio, ser, th, ber, th / math.log2(M)))

# ---- 4. a first-order lowpass link -------------------------------------
print("\nrectangular pulse of width T through an RC lowpass (time constant tau)")
print("tau/T   B3dB*T   g0 (formula)   g0 (sim)   g1 (formula)   g1 (sim)"
      "   g1/g0")
STEPS = 2000
for ratio in (0.1, 0.25, 0.5, 1.0, 2.0):
    tau = ratio  # T = 1
    dt = 1.0 / STEPS
    a = math.exp(-dt / tau)
    y = 0.0
    out = []
    for n in range(2 * STEPS):
        x = 1.0 if n < STEPS else 0.0
        y = a * y + (1 - a) * x
        out.append(y)
    g0_sim = out[STEPS - 1]
    g1_sim = out[2 * STEPS - 1]
    g0 = 1 - math.exp(-1.0 / tau)
    g1 = g0 * math.exp(-1.0 / tau)
    b3 = 1.0 / (2 * math.pi * tau)
    print("%-7.2f %-8.3f %-14.4f %-10.4f %-14.4f %-9.4f %.4f"
          % (ratio, b3, g0, g0_sim, g1, g1_sim, g1 / g0))
