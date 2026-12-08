"""Chapter 38 lab: signal-to-noise ratio of a sampled digital signal.

Rectangular-pulse BPSK with L samples per symbol, real white noise of
variance sigma^2 = N0 fs / 2 per sample (two-sided density N0/2 over the
sampling rate fs). The lab measures the SNR and compares it with
Eb/N0 and the bandwidth. Standard library only.
"""
import math
import random

random.seed(38)

TS = 1.0                     # symbol (bit) time
EBN0_DB = 6.0
EB_N0 = 10 ** (EBN0_DB / 10)
A = 1.0                      # amplitude, Eb = A^2 Ts = 1
EB = A * A * TS
N0 = EB / EB_N0
NSYM = 20000

print("BPSK, rectangular pulses, Eb = %.1f, Eb/N0 = %.1f dB (N0 = %.5f)"
      % (EB, EBN0_DB, N0))
print("L    fs      sigma^2   measured SNR     SNR in band fs/2   "
      "2Eb/(N0 L)   check")
for L in (4, 8, 16):
    fs = L / TS
    var = N0 * fs / 2
    sd = math.sqrt(var)
    sig = noise = 0.0
    n = 0
    for _ in range(NSYM):
        b = random.choice((-A, A))
        for _ in range(L):
            nz = random.gauss(0, sd)
            sig += b * b
            noise += nz * nz
            n += 1
    snr = sig / noise
    # band fs/2 holds all the noise: SNR = A^2 / (N0 fs / 2)
    th = A * A / var
    # in terms of Eb/N0: A^2/(N0 fs/2) = 2 Eb / (N0 L)
    th2 = 2 * EB_N0 / L
    print("%-3d  %-5.1f   %.5f   %.4f (%.2f dB)    %.4f            "
          "%.4f       %s" % (L, fs, var, snr, 10 * math.log10(snr), th,
                              th2, "equal" if abs(th - th2) < 1e-12
                              else "DIFFERENT"))

# ---- SNR in a narrower band -------------------------------------------
print()
print("Filtering to a bandwidth B keeps the signal and reduces the noise "
      "to N0 B")
print("signal power A^2 = 1; noise power N0 B; SNR_B = 1/(N0 B)")
print("B/Rs   SNR_B    SNR_B (dB)   Eb/N0 (dB) = SNR_B + 10log10(B Ts)")
for bts in (0.5, 1.0, 2.0, 4.0):
    snrb = 1.0 / (N0 * bts / TS)
    print("%.1f    %.4f   %6.2f       %.2f"
          % (bts, snrb, 10 * math.log10(snrb),
             10 * math.log10(snrb) + 10 * math.log10(bts)))

# ---- measurement noise: SNR estimated from M samples -------------------
print()
print("Estimating the SNR from M samples (unit signal, noise variance v)")
v = 0.25
print("true SNR = %.2f (%.2f dB); 2000 repetitions" % (1 / v,
                                                      10 * math.log10(1 / v)))
print("M      mean dB    std dB")
for m in (10, 100, 1000):
    est = []
    for _ in range(2000):
        xs = [1.0 + random.gauss(0, math.sqrt(v)) for _ in range(m)]
        mu = sum(xs) / m
        s2 = sum((x - mu) ** 2 for x in xs) / (m - 1)
        est.append(10 * math.log10(mu * mu / s2))
    mu = sum(est) / len(est)
    sd = math.sqrt(sum((e - mu) ** 2 for e in est) / (len(est) - 1))
    print("%-5d  %.3f      %.3f" % (m, mu, sd))
