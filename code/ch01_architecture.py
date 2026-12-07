"""Chapter 1 lab: one complete digital link, end to end.

Sensor signal -> 8-bit quantiser -> bits -> BPSK -> AWGN -> sign detector
-> bits -> reconstructed signal.  Standard library only.
"""
import math
import random

random.seed(1)


def q_func(x):
    """Gaussian tail probability Q(x)."""
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def q_inverse(p):
    """Solve Q(x) = p by bisection."""
    lo, hi = 0.0, 10.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if q_func(mid) > p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def to_index(x, b):
    """Uniform midrise quantiser on [-1, 1): level index 0 .. 2^b - 1."""
    levels = 2 ** b
    m = int(math.floor((x + 1.0) * levels / 2.0))
    return min(max(m, 0), levels - 1)


def to_value(m, b):
    return -1.0 + (m + 0.5) * 2.0 / (2 ** b)


def to_bits(m, b):
    return [(m >> (b - 1 - i)) & 1 for i in range(b)]


def from_bits(bits):
    m = 0
    for bit in bits:
        m = 2 * m + bit
    return m


# ---- 1. the source: a slow sensor signal, sampled at 100 Hz for 2 s ----
FS, B_BITS, N_SAMPLES = 100.0, 8, 200
x = [0.6 * math.sin(2 * math.pi * 5 * n / FS)
     + 0.3 * math.sin(2 * math.pi * 12 * n / FS + 0.5)
     for n in range(N_SAMPLES)]
idx = [to_index(v, B_BITS) for v in x]
xq = [to_value(m, B_BITS) for m in idx]
bits = [bit for m in idx for bit in to_bits(m, B_BITS)]
p_x = sum(v * v for v in x) / N_SAMPLES
mse_q = sum((a - b) ** 2 for a, b in zip(x, xq)) / N_SAMPLES
rb = FS * B_BITS
print("source: fs = %.0f Hz, b = %d bits, %d samples -> %d bits"
      % (FS, B_BITS, N_SAMPLES, len(bits)))
print("bit rate Rb = fs*b = %.0f bit/s, bit period Tb = %.3f ms"
      % (rb, 1e3 / rb))
print("signal power %.4f, quantisation-only SQNR = %.2f dB"
      % (p_x, 10 * math.log10(p_x / mse_q)))

# ---- 2. rates for M-ary signalling -------------------------------------
print("\nM   bits/symbol   Rs (baud)   Ts (ms)   Es/Eb")
for m in (2, 4, 16, 64):
    k = int(math.log2(m))
    print("%-3d %-13d %-11.1f %-9.3f %d" % (m, k, rb / k, 1e3 * k / rb, k))

# ---- 3. the link: BPSK over AWGN, many frames --------------------------
FRAMES = 500
print("\nBPSK over AWGN, %d frames of %d bits" % (FRAMES, len(bits)))
print("Eb/N0 (dB)  bit errors   BER measured   BER theory     SQNR (dB)")
for ebn0_db in (4, 8, 10, 12):
    ebn0 = 10 ** (ebn0_db / 10.0)
    sigma = math.sqrt(1.0 / (2.0 * ebn0))       # Eb = 1, N0/2 = sigma^2
    errors, sq_err = 0, 0.0
    for _ in range(FRAMES):
        rx = [1 if (1.0 if bit else -1.0) + random.gauss(0, sigma) > 0
              else 0 for bit in bits]
        errors += sum(1 for a, b in zip(bits, rx) if a != b)
        y = [to_value(from_bits(rx[i * B_BITS:(i + 1) * B_BITS]), B_BITS)
             for i in range(N_SAMPLES)]
        sq_err += sum((a - b) ** 2 for a, b in zip(x, y))
    ber = errors / (FRAMES * len(bits))
    sqnr = 10 * math.log10(p_x / (sq_err / (FRAMES * N_SAMPLES)))
    print("%-11d %-13d %-14.3e %-14.3e %.2f"
          % (ebn0_db, errors, ber, q_func(math.sqrt(2 * ebn0)), sqnr))

# ---- 4. what the link must deliver -------------------------------------
x_req = q_inverse(1e-5)
print("\nBPSK needs Eb/N0 = %.2f dB for BER = 1e-5" % (10 * math.log10(x_req ** 2 / 2)))
ebn0_db = 10 * math.log10(x_req ** 2 / 2)
for bw in (800.0, 1600.0, 3200.0):
    snr_db = ebn0_db + 10 * math.log10(rb / bw)
    print("noise bandwidth %5.0f Hz: SNR = Eb/N0 + 10log10(Rb/B) = %.2f dB"
          % (bw, snr_db))
