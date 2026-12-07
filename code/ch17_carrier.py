"""Chapter 17 lab: coherent demodulation and its enemies.

T = 1, fc = 4/T, 32 samples per symbol, BPSK with a rectangular pulse
(A = sqrt(2), so Eb = A^2 T / 2 = 1).  Standard library only.
"""
import cmath
import math
import random

random.seed(17)
SPS, FC = 32, 4
A = math.sqrt(2.0)
DT = 1.0 / SPS
TS = [(k + 0.5) * DT for k in range(SPS)]
C = [math.cos(2 * math.pi * FC * t) for t in TS]
S = [math.sin(2 * math.pi * FC * t) for t in TS]


def Q(x):
    return 0.5 * math.erfc(x / math.sqrt(2.0))


# ---- 1. noise-free output of the correlator against the phase error ----
print("local carrier cos(2 pi fc t + theta); output / (A/2) for a = +1")
print("theta (deg)   output/(A/2)   cos(theta)   loss (dB)")
for deg in (0, 10, 30, 45, 60, 90):
    th = math.radians(deg)
    z = sum(A * c * math.cos(2 * math.pi * FC * t + th)
            for c, t in zip(C, TS)) * DT / (A / 2)
    loss = -20 * math.log10(abs(math.cos(th))) if deg < 90 else float("inf")
    print("%5d         %9.6f      %9.6f   %s"
          % (deg, z, math.cos(th), "%.2f" % loss if deg < 90 else "infinite"))

# ---- 2. BER with a constant phase error --------------------------------
EBN0 = 10 ** (6.0 / 10)
N0 = 1.0 / EBN0
sig = math.sqrt(N0 / 2 * SPS)
nb = 60000
phis = (0, 20, 40, 60)
errs = {p: 0 for p in phis}
for _ in range(nb):
    a = random.choice((-1.0, 1.0))
    nc = ns = 0.0
    for c, s in zip(C, S):
        w = random.gauss(0.0, sig)
        nc += w * c
        ns += w * s
    nc *= DT
    ns *= DT
    for p in phis:
        th = math.radians(p)
        z = a * (A / 2) * math.cos(th) + nc * math.cos(th) - ns * math.sin(th)
        if z * a < 0:
            errs[p] += 1
print()
print("BPSK, Eb/N0 = 6 dB, %d bits, constant phase error theta" % nb)
print("theta   BER measured   Q(sqrt(2Eb/N0) cos theta)   (meas-th)/std")
for p in phis:
    th = Q(math.sqrt(2 * EBN0) * math.cos(math.radians(p)))
    ber = errs[p] / nb
    sd = math.sqrt(th * (1 - th) / nb)
    print("%3d     %.4e     %.4e                %5.2f"
          % (p, ber, th, (ber - th) / sd))

# ---- 3. frequency offset: I/Q correlator over one symbol ---------------
print()
print("local carrier at fc + df, I/Q correlator, a = +1: gain and phase")
print("df*T     |z|/(A/2)   sinc(df T)   arg z (rad)   -pi df T")
for dfT in (0.0, 0.05, 0.1, 0.25, 0.5):
    # I/Q mixing and ideal low-pass leave only the baseband term
    zb = sum((A / 2) * cmath.exp(-1j * 2 * math.pi * dfT * t)
             for t in TS) * DT
    sc = 1.0 if dfT == 0 else math.sin(math.pi * dfT) / (math.pi * dfT)
    print("%.2f     %.6f    %.6f     %+.5f      %+.5f"
          % (dfT, abs(zb) / (A / 2), sc, cmath.phase(zb), -math.pi * dfT))

# ---- 4. how soon does a frequency offset cause errors? -----------------
print()
print("noise-free BPSK, constant offset df: first wrong decision")
print("df*T      first error at symbol   formula 1/(4 df T) - 1/2")
for dfT in (0.001, 0.01, 0.05):
    n = 0
    while True:
        ph = 2 * math.pi * dfT * (n + 0.5)       # phase at the symbol middle
        if math.cos(ph) < 0:
            break
        n += 1
    print("%.3f     %5d                   %7.1f"
          % (dfT, n, 1 / (4 * dfT) - 0.5))

# ---- 5. squaring loop: estimate the carrier phase ----------------------
print()
print("squaring estimator theta_hat = arg(sum r_k^2)/2, Eb/N0 = 6 dB,")
print("true theta = 0.700 rad, 3000 trials per length")
print("symbols N   mean error   std of error   std*sqrt(N)")
th0 = 0.7
sg = math.sqrt(1 / (2 * EBN0))           # per component, unit-energy symbols
for nsym in (25, 50, 100, 200, 400):
    es = []
    for _ in range(3000):
        acc = 0j
        for _ in range(nsym):
            a = random.choice((-1.0, 1.0))
            r = a * cmath.exp(1j * th0) + complex(random.gauss(0, sg),
                                                  random.gauss(0, sg))
            acc += r * r
        es.append(cmath.phase(acc) / 2 - th0)
    m = sum(es) / len(es)
    sd = math.sqrt(sum((e - m) ** 2 for e in es) / len(es))
    print("%5d      %+.5f      %.5f        %.4f" % (nsym, m, sd,
                                                    sd * math.sqrt(nsym)))

# ---- 6. the phase ambiguity --------------------------------------------
print()
print("true phase 2.200 rad, no noise, 1000 BPSK symbols")
th0 = 2.2
bits = [random.choice((-1.0, 1.0)) for _ in range(1000)]
acc = sum((b * cmath.exp(1j * th0)) ** 2 for b in bits)
est = cmath.phase(acc) / 2
dec = [1.0 if (b * cmath.exp(1j * (th0 - est))).real > 0 else -1.0
       for b in bits]
wrong = sum(1 for d, b in zip(dec, bits) if d != b)
print("estimate %.4f rad (true %.4f, true - pi = %.4f)"
      % (est, th0, th0 - math.pi))
print("bits decided wrongly: %d of 1000" % wrong)
dd = [dec[i] * dec[i - 1] for i in range(1, 1000)]
db = [bits[i] * bits[i - 1] for i in range(1, 1000)]
print("differences between neighbouring bits wrong: %d of 999"
      % sum(1 for u, v in zip(dd, db) if u != v))
