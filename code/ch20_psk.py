"""Chapter 20 lab: the phase-shift-keying signal set.

T = 1.  Standard library only.
"""
import cmath
import math
import random

random.seed(20)


def psk(M):
    return [cmath.exp(2j * math.pi * m / M) for m in range(M)]


# ---- 1. geometry of the signal set -------------------------------------
print("M-PSK points c_m = exp(j 2 pi m / M)  (Es = 1 for each point)")
print("M    max | |c|^2 - 1 |   d_min (all pairs)   2 sin(pi/M)   "
      "d_min^2 / Es")
for M in (2, 4, 8, 16):
    c = psk(M)
    dm = min(abs(c[i] - c[j]) for i in range(M) for j in range(i + 1, M))
    print("%-4d %.1e           %.6f          %.6f      %.4f"
          % (M, max(abs(abs(v) ** 2 - 1) for v in c), dm,
             2 * math.sin(math.pi / M), dm * dm))

# ---- 2. modulator and demodulator on sampled passband waveforms --------
SPS, FC = 32, 4
TS = [(k + 0.5) / SPS for k in range(SPS)]
cs = [math.cos(2 * math.pi * FC * t) for t in TS]
sn = [math.sin(2 * math.pi * FC * t) for t in TS]
print()
print("passband symbol x(t) = Re{c exp(j 2 pi fc t)}, fc T = 4, 32 samples;")
print("correlate with 2cos and -2sin over T, then atan2")
for M in (2, 4, 8, 16):
    worst = 0.0
    for m, c in enumerate(psk(M)):
        x = [(c * cmath.exp(2j * math.pi * FC * t)).real for t in TS]
        zi = sum(a * b for a, b in zip(x, cs)) * 2 / SPS
        zq = -sum(a * b for a, b in zip(x, sn)) * 2 / SPS
        ang = cmath.phase(complex(zi, zq))
        err = abs(cmath.phase(cmath.exp(1j * (ang - cmath.phase(c)))))
        worst = max(worst, err, abs(abs(complex(zi, zq)) - 1))
    print("M = %-3d largest error in angle or amplitude: %.1e" % (M, worst))

# ---- 3. labelling ------------------------------------------------------
M = 8


def hd(a, b):
    return bin(a ^ b).count("1")


gray = [m ^ (m >> 1) for m in range(M)]
nat = list(range(M))
print()
print("8-PSK labels around the circle")
print("Gray    :", " ".join(format(g, "03b") for g in gray))
print("natural :", " ".join(format(g, "03b") for g in nat))
for name, lab in (("Gray", gray), ("natural", nat)):
    d = [hd(lab[i], lab[(i + 1) % M]) for i in range(M)]
    print("%-8s Hamming distance of the 8 neighbouring pairs: %s  mean %.3f"
          % (name, d, sum(d) / M))

# ---- 4. envelope of shaped M-PSK ---------------------------------------
L, SPAN, A = 8, 8, 0.35


def rrc(t, a):
    if abs(t) < 1e-12:
        return 1 - a + 4 * a / math.pi
    if abs(abs(t) - 1.0 / (4 * a)) < 1e-9:
        x = math.pi / (4 * a)
        return (a / math.sqrt(2)) * ((1 + 2 / math.pi) * math.sin(x)
                                     + (1 - 2 / math.pi) * math.cos(x))
    num = math.sin(math.pi * t * (1 - a)) + 4 * a * t * math.cos(
        math.pi * t * (1 + a))
    return num / (math.pi * t * (1 - (4 * a * t) ** 2))


h = [rrc(k / L, A) for k in range(-SPAN * L, SPAN * L + 1)]
NS = 3000
print()
print("complex envelope |x_l|^2 of RRC (a=0.35) shaped M-PSK, %d symbols" % NS)
print("M     rectangular pulse   RRC: peak/average (dB)   "
      "RRC: smallest |x_l| / rms")
for M in (2, 4, 8, 16):
    pts = psk(M)
    sym = [random.choice(pts) for _ in range(NS)]
    y = []
    for n in range(NS * L):
        acc = 0j
        m0 = n // L
        for m in range(m0 - SPAN, m0 + SPAN + 1):
            tap = n - m * L
            if 0 <= m < NS and abs(tap) <= SPAN * L:
                acc += sym[m] * h[tap + SPAN * L]
        y.append(acc)
    mid = [abs(v) ** 2 for v in y[200 * L:-200 * L]]
    avg = sum(mid) / len(mid)
    print("%-5d 0.00 dB (constant)   %8.2f                  %.4f"
          % (M, 10 * math.log10(max(mid) / avg), math.sqrt(min(mid) / avg)))

# ---- 5. how much phase error can a noise-free decision stand? ----------
print()
print("noise-free decisions with a local-carrier phase error theta:")
print("M     largest error-free theta (deg)    pi/M (deg)")
for M in (2, 4, 8, 16):
    pts = psk(M)
    lo, hi = 0.0, math.pi
    for _ in range(60):
        mid = (lo + hi) / 2
        ok = True
        for m, c in enumerate(pts):
            r = c * cmath.exp(-1j * mid)
            k = round(cmath.phase(r) / (2 * math.pi / M)) % M
            if k != m:
                ok = False
        if ok:
            lo = mid
        else:
            hi = mid
    print("%-5d %8.4f                         %8.4f"
          % (M, math.degrees(lo), 180.0 / M))
