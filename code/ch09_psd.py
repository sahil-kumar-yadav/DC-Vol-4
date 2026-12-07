"""Chapter 9 lab: the power spectral density of line-coded random bits.

Each bit is two half-bit levels (a staircase), so the exact Fourier
transform of a block is a short sum.  Time unit: one bit, T = 1.
Standard library only.
"""
import cmath
import math
import random

random.seed(9)

HALF = {  # bit -> (first half, second half) for the memoryless codes
    "polar NRZ": {0: (-1, -1), 1: (1, 1)},
    "unipolar NRZ": {0: (0, 0), 1: (1, 1)},
    "polar RZ": {0: (-1, 0), 1: (1, 0)},
    "Manchester": {0: (-1, 1), 1: (1, -1)},
}


def block(name, bits):
    out = []
    if name == "AMI":
        sign = 1
        for b in bits:
            if b:
                out.extend((sign, 0))
                sign = -sign
            else:
                out.extend((0, 0))
        return out
    for b in bits:
        out.extend(HALF[name][b])
    return out


def sinc(x):
    return 1.0 if x == 0 else math.sin(math.pi * x) / (math.pi * x)


# theory, T = 1: the continuous part of the PSD
def theory(name, f):
    if name == "polar NRZ":
        return sinc(f) ** 2
    if name == "unipolar NRZ":
        return 0.25 * sinc(f) ** 2
    if name == "polar RZ":
        return 0.25 * sinc(f / 2) ** 2
    if name == "Manchester":
        return sinc(f / 2) ** 2 * math.sin(math.pi * f / 2) ** 2
    if name == "AMI":
        return 0.25 * sinc(f / 2) ** 2 * math.sin(math.pi * f) ** 2


NAMES = ["polar NRZ", "unipolar NRZ", "polar RZ", "Manchester", "AMI"]
FREQS = [0.125, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5]
K = 64  # bits per block
NBLK = 3000
DELTA = 0.5  # half-bit

print("averaged periodograms, %d blocks of %d bits, T = 1" % (NBLK, K))
print("S(f) measured / theory (continuous part)")
print("%-13s" % "f*T" + "".join("%12.3f" % f for f in FREQS))
kernel = {}
for f in FREQS:
    kernel[f] = [cmath.exp(-2j * math.pi * f * (n + 0.5) * DELTA)
                 for n in range(2 * K)]
for name in NAMES:
    acc = {f: 0.0 for f in FREQS}
    for _ in range(NBLK):
        bits = [random.randrange(2) for _ in range(K)]
        x = block(name, bits)
        for f in FREQS:
            kk = kernel[f]
            X = sum(x[n] * kk[n] for n in range(2 * K))
            X *= DELTA * sinc(f * DELTA)
            acc[f] += abs(X) ** 2 / K
    meas = [acc[f] / NBLK for f in FREQS]
    print("%-13s" % name + "".join("%12.4f" % m for m in meas))
    print("%-13s" % "  theory" + "".join("%12.4f" % theory(name, f)
                                         for f in FREQS))
    worst = max(abs(m - theory(name, f)) / max(theory(name, f), 1e-9)
                for m, f in zip(meas, FREQS) if theory(name, f) > 0.02)
    print("%-13s worst relative difference %.1f %% (where S > 0.02)"
          % ("", 100 * worst))

# ---- power inside a band -----------------------------------------------
print("\none-sided bandwidth (in units of 1/T) holding a fraction of the power")
STEP = 0.005
FMAX = 400.0
print("%-13s %8s %8s %8s %10s" % ("code", "90 %", "95 %", "99 %", "S(0)"))
for name in ["polar NRZ", "polar RZ", "Manchester", "AMI"]:
    n = int(FMAX / STEP)
    vals = [theory(name, i * STEP) for i in range(n + 1)]
    total = 0.0
    cum = []
    for i in range(1, n + 1):
        total += 0.5 * (vals[i] + vals[i - 1]) * STEP
        cum.append(total)
    res = []
    for frac in (0.90, 0.95, 0.99):
        for i, c in enumerate(cum):
            if c >= frac * total:
                res.append((i + 1) * STEP)
                break
    print("%-13s %8.2f %8.2f %8.2f %10.4f"
          % (name, res[0], res[1], res[2], theory(name, 0.0)))
    if name == "polar NRZ":
        # share inside the first null
        k = int(1.0 / STEP)
        print("  polar NRZ: share of the power within |f|<1/T: %.4f"
              % (cum[k - 1] / total))
    if name == "Manchester":
        print("  Manchester: total (one-sided) power %.4f" % (2 * total))
