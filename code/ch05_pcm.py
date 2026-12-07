"""Chapter 5 lab: pulse code modulation, companding and channel errors.

Standard library only.  The mu-law here is the continuous law; the
G.711 coder uses a segmented (piecewise-linear) approximation of it.
"""
import math
import random

random.seed(5)

# ---- 1. bit-rate arithmetic --------------------------------------------
print("telephone (G.711 style): 8000 samples/s * 8 bit = %d bit/s" % (8000 * 8))
print("CD audio: 44100 * 16 * 2 = %d bit/s" % (44100 * 16 * 2))
print("24 voice slots + 1 framing bit per 125 us frame: %d bit/frame, %d bit/s"
      % (24 * 8 + 1, (24 * 8 + 1) * 8000))
print("32 slots of 8 bit per 125 us frame: %d bit/frame, %d bit/s"
      % (32 * 8, 32 * 8 * 8000))

# ---- 2. mu-law companding ----------------------------------------------
MU = 255.0
B = 8
L = 2 ** B


def compress(x):
    return math.copysign(math.log1p(MU * abs(x)) / math.log1p(MU), x)


def expand(y):
    return math.copysign(math.expm1(abs(y) * math.log1p(MU)) / MU, y)


def uniform_q(v, b=B):
    levels = 2 ** b
    delta = 2.0 / levels
    m = min(max(int(math.floor(v / delta)) + levels // 2, 0), levels - 1)
    return (m - levels // 2 + 0.5) * delta


def laplace(sigma):
    scale = sigma / math.sqrt(2)
    return random.choice((-1.0, 1.0)) * random.expovariate(1.0 / scale)


print("\nmu = %.0f, b = %d: compressor values" % (MU, B))
for x in (0.001, 0.01, 0.1, 0.5, 1.0):
    print("  x = %-6g  y = %.4f" % (x, compress(x)))
print("flat SQNR 3L^2/ln^2(1+mu) = %.2f dB"
      % (10 * math.log10(3 * L ** 2 / math.log1p(MU) ** 2)))

print("\nLaplacian input, std sigma (full scale = 1), 200000 samples")
print("sigma    dBFS    uniform 8-bit (dB)   mu-law 8-bit (dB)   mu-law theory (dB)")
d_y = 2.0 / L
for sigma in (0.001, 0.003, 0.01, 0.03, 0.1, 0.25):
    n = 200000
    ps = pu = pm = 0.0
    for _ in range(n):
        v = max(-1.0, min(1.0, laplace(sigma)))
        ps += v * v
        pu += (uniform_q(v) - v) ** 2
        pm += (expand(uniform_q(compress(v))) - v) ** 2
    d_th = (d_y ** 2 / 12.0) * (math.log1p(MU) / MU) ** 2 * (
        1 + 2 * MU * sigma / math.sqrt(2) + MU ** 2 * sigma ** 2)
    print("%-8g %-7.1f %-20.2f %-19.2f %.2f"
          % (sigma, 20 * math.log10(sigma), 10 * math.log10(ps / pu),
             10 * math.log10(ps / pm), 10 * math.log10(sigma ** 2 / d_th)))

# ---- 3. channel bit errors in PCM --------------------------------------
print("\nbit errors in 8-bit natural-binary PCM, uniform input on [-1, 1)")
print("p        D_total/D_q measured   1 + 4p(L^2-1)   SQNR meas (dB)   L^2/(1+4p(L^2-1)) (dB)")
n = 1000000
for p in (1e-2, 1e-3, 1e-4):
    dq = dt = ps = 0.0
    for _ in range(n):
        v = random.uniform(-1.0, 1.0)
        m = min(int((v + 1.0) * L / 2.0), L - 1)
        mc = m
        for i in range(B):
            if random.random() < p:
                mc ^= 1 << i
        step = 2.0 / L
        vq = -1.0 + (m + 0.5) * step
        vc = -1.0 + (mc + 0.5) * step
        ps += v * v
        dq += (vq - v) ** 2
        dt += (vc - v) ** 2
    th = 1 + 4 * p * (L ** 2 - 1)
    print("%-8g %-22.2f %-15.2f %-16.2f %.2f"
          % (p, dt / dq, th, 10 * math.log10(ps / dt),
             10 * math.log10(L ** 2 / th)))

# ---- 4. BER needed so that channel errors do not spoil the quantiser ---
def q_func(x):
    return 0.5 * math.erfc(x / math.sqrt(2))


def ebn0_for_ber(target):
    lo, hi = 0.0, 10.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if q_func(mid) > target:
            lo = mid
        else:
            hi = mid
    return 10 * math.log10((0.5 * (lo + hi)) ** 2 / 2)


print("\nb = 8: BER p at which channel errors add 1 dB / 3 dB to the error power")
for loss_db in (1.0, 3.0):
    ratio = 10 ** (loss_db / 10)
    p = (ratio - 1) / (4 * (L ** 2 - 1))
    print("  %.0f dB: p = %.3e, BPSK needs Eb/N0 = %.2f dB"
          % (loss_db, p, ebn0_for_ber(p)))
for b in (4, 8, 12, 16):
    p3 = (2 - 1) / (4 * (4 ** b - 1))
    print("  b = %-2d: p(3 dB) = %.3e" % (b, p3))
