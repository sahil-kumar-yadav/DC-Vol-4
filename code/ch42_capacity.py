"""Chapter 42 lab: capacity of the AWGN channel.

Per real channel use, noise variance s2 = N0/2, signal power P = 1:
  Gaussian input:  C = 0.5 log2(1 + 1/s2)
  BPSK input (+1/-1):  I = 1 - E[log2(1 + exp(-2 y / s2))], y ~ N(1, s2)
Eb/N0 for a rate R (bit per real use) is Es/N0 / R = 1/(2 s2 R).
Standard library only.
"""
import math
import random

random.seed(42)


def gauss_cap(snr):
    return 0.5 * math.log2(1 + snr)


def bpsk_info(snr):
    s2 = 1.0 / snr
    sd = math.sqrt(s2)
    lo, hi, n = 1 - 10 * sd, 1 + 10 * sd, 4000
    h = (hi - lo) / n
    tot = 0.0
    for i in range(n + 1):
        y = lo + i * h
        z = -2 * y / s2
        # log2(1 + e^z) without overflow
        lg = (z + math.log1p(math.exp(-z))) if z > 30 else math.log1p(
            math.exp(z))
        f = (math.exp(-(y - 1) ** 2 / (2 * s2)) / math.sqrt(2 * math.pi * s2)
             * lg / math.log(2))
        tot += f * (1 if i in (0, n) else (4 if i % 2 else 2))
    return 1 - tot * h / 3


print("1. Gaussian input against BPSK input (bit per real channel use)")
print("SNR dB   C (Gaussian)   I (BPSK)    BPSK / Gaussian")
for db in (-10, -5, 0, 5, 10, 15):
    snr = 10 ** (db / 10)
    c, b = gauss_cap(snr), bpsk_info(snr)
    print("%4d     %.5f        %.5f     %.4f" % (db, c, b, b / c))

# Monte Carlo check of the BPSK integral at 0 dB
print()
snr = 1.0
s2 = 1.0 / snr
sd = math.sqrt(s2)
N = 400000
vals = []
for _ in range(N):
    y = 1 + random.gauss(0, sd)
    z = -2 * y / s2
    lg = (z + math.log1p(math.exp(-z))) if z > 30 else math.log1p(
        math.exp(z))
    vals.append(1 - lg / math.log(2))
mean = sum(vals) / N
sdv = math.sqrt(sum((v - mean) ** 2 for v in vals) / (N - 1))
print("2. Monte Carlo of I(BPSK) at 0 dB, %d samples: %.5f +- %.5f; "
      "integral %.5f; z = %+.2f" % (N, mean, sdv / math.sqrt(N),
                                    bpsk_info(1.0),
                                    (mean - bpsk_info(1.0)) /
                                    (sdv / math.sqrt(N))))

print()
print("3. Smallest Eb/N0 (dB) for rate R (bit per real use)")
print("R       Gaussian: (2^(2R)-1)/(2R)   BPSK input")
for r in (0.9, 0.5, 0.2, 0.1, 0.02):
    eg = 10 * math.log10((2 ** (2 * r) - 1) / (2 * r))
    lo, hi = 1e-4, 1e4         # SNR bracket
    for _ in range(80):
        mid = math.sqrt(lo * hi)
        if bpsk_info(mid) < r:
            lo = mid
        else:
            hi = mid
    snr = math.sqrt(lo * hi)
    eb = 10 * math.log10(snr / (2 * r))
    print("%-6.2f  %8.4f                    %8.4f" % (r, eg, eb))
print("limit R -> 0: 10 log10(ln 2) = %.4f dB" % (10 * math.log10(
    math.log(2))))
