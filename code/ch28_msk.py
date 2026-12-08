"""Chapter 28 lab: minimum shift keying.

T = 1, L = 8 samples per symbol interval.  Complex-envelope model with
Eb = 1/2 and noise of variance N0 L per component per sample.
Standard library only.
"""
import cmath
import math
import random
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
random.seed(28)
L = 8


def Q(x):
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def fft(x):
    n = len(x)
    j = 0
    x = list(x)
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            x[i], x[j] = x[j], x[i]
    size = 2
    while size <= n:
        w = cmath.exp(-2j * math.pi / size)
        for st in range(0, n, size):
            wk = 1 + 0j
            for k in range(size // 2):
                a = x[st + k]
                b = x[st + k + size // 2] * wk
                x[st + k] = a + b
                x[st + k + size // 2] = a - b
                wk *= w
        size *= 2
    return x


def oqpsk(aI, aQ):
    """half-sine offset QPSK: I pulses at 2mT, Q pulses at (2m+1)T."""
    n = (2 * len(aI) + 1) * L
    s = [0j] * n
    for m, (ai, aq) in enumerate(zip(aI, aQ)):
        for i in range(2 * L):
            p = math.sin(math.pi * i / (2 * L))
            k1 = 2 * m * L + i
            k2 = (2 * m + 1) * L + i
            if k1 < n:
                s[k1] += ai * p
            if k2 < n:
                s[k2] += 1j * aq * p
    return s


# ---- 1. offset QPSK with half-sine pulses is CPFSK with h = 1/2 --------
M = 400
aI = [random.choice((-1, 1)) for _ in range(M)]
aQ = [random.choice((-1, 1)) for _ in range(M)]
s = oqpsk(aI, aQ)
mid = s[2 * L:(2 * M - 2) * L]           # interior samples (no edge)
env = [abs(v) for v in mid]
print("half-sine offset QPSK, %d bits: envelope min %.6f max %.6f"
      % (2 * M, min(env), max(env)))
# phase at the symbol instants, sampled at pulse edges (i + 0.5 shifted)
ph = [cmath.phase(v) for v in mid]
unwrapped = [ph[0]]
for p in ph[1:]:
    d = p - unwrapped[-1]
    d -= 2 * math.pi * round(d / (2 * math.pi))
    unwrapped.append(unwrapped[-1] + d)
step = max(abs(b - a) for a, b in zip(unwrapped, unwrapped[1:]))
print("largest sample-to-sample phase step %.4f rad (an h = 1/2 CPFSK "
      "has at most pi/2/L = %.4f)" % (step, math.pi / 2 / L))
incr = [unwrapped[k + L] - unwrapped[k] for k in range(0, len(unwrapped) - L, L)]
dev = max(abs(abs(v) - math.pi / 2) for v in incr)
print("phase change over each symbol interval: all +-pi/2 within %.2e rad"
      % dev)
alpha = [1 if v > 0 else -1 for v in incr]
# rebuild as CPFSK from the recovered symbols
rebuilt = []
cur = unwrapped[0]
for a in alpha:
    for i in range(L):
        rebuilt.append(cur + a * math.pi / 2 * i / L)
    cur += a * math.pi / 2
err = max(abs(cmath.exp(1j * r) - cmath.exp(1j * u))
          for r, u in zip(rebuilt, unwrapped))
print("CPFSK rebuilt from the recovered symbols: largest difference %.2e"
      % err)

# ---- 2. bit error rate: offset-QPSK receiver and one-symbol receiver ---
NB = 60000
print()
print("MSK, %d bits: half-sine correlators over 2T on I and Q" % NB)
print("Eb/N0    BER meas      Q(sqrt(2Eb/N0))   z")
pulse = [math.sin(math.pi * i / (2 * L)) for i in range(2 * L)]
ep = sum(v * v for v in pulse) / L
for db in (2.0, 4.0, 6.0, 8.0):
    n0 = 0.5 / 10 ** (db / 10)
    sd = math.sqrt(n0 * L)
    err = 0
    for _ in range(NB):
        a = random.choice((-1, 1))
        y = sum(pulse[i] * (a * pulse[i] + random.gauss(0, sd))
                for i in range(2 * L)) / L
        if y * a < 0:
            err += 1
    th = Q(math.sqrt(2 * 0.5 / n0))
    print("%.0f dB    %.4e   %.4e         %5.2f"
          % (db, err / float(NB), th,
             (err / float(NB) - th) / math.sqrt(th * (1 - th) / NB)))
print("pulse energy sum(p^2)/L = %.4f (should be 1)" % ep)

print()
print("MSK as CPFSK, observing ONE symbol interval with the two tones")
print("Eb/N0    BER meas      Q(sqrt(Eb/N0))    z")
for db in (4.0, 6.0, 8.0):
    n0 = 0.5 / 10 ** (db / 10)
    sd = math.sqrt(n0 * L)
    err = 0
    for _ in range(NB):
        a = random.choice((-1, 1))
        wavef = [cmath.exp(1j * a * math.pi / 2 * (i + 0.5) / L)
                 for i in range(L)]
        r = [v + complex(random.gauss(0, sd), random.gauss(0, sd))
             for v in wavef]
        mp = sum((r[i] * cmath.exp(-1j * math.pi / 2 * (i + 0.5) / L)).real
                 for i in range(L)) / L
        mm = sum((r[i] * cmath.exp(1j * math.pi / 2 * (i + 0.5) / L)).real
                 for i in range(L)) / L
        if (1 if mp > mm else -1) != a:
            err += 1
    th = Q(math.sqrt(0.5 / n0))
    print("%.0f dB    %.4e   %.4e          %5.2f"
          % (db, err / float(NB), th,
             (err / float(NB) - th) / math.sqrt(th * (1 - th) / NB)))

# ---- 3. spectrum: simulation against the closed form -------------------
NBK, NBLK = 4096, 6
N = NBK * L
win = [0.5 - 0.5 * math.cos(2 * math.pi * k / N) for k in range(N)]
acc = [0.0] * N
for _ in range(NBLK):
    a = [random.choice((-1, 1)) for _ in range(NBK // 2)]
    b = [random.choice((-1, 1)) for _ in range(NBK // 2)]
    x = oqpsk(a, b)[:N]
    X = fft([x[k] * win[k] for k in range(N)])
    for k in range(N):
        acc[k] += abs(X[k]) ** 2
df = L / float(N)
tot = sum(acc) * df


def formula(f):
    den = 1 - 16 * f * f
    if abs(den) < 1e-9:
        return 1.0              # limit at f = 1/4: (16/pi^2)(pi/4)^2
    return (16 / math.pi ** 2) * (math.cos(2 * math.pi * f) / den) ** 2


steps = 400000
fmax = 100.0
cum = 0.0
prev = formula(0.0)
d = fmax / steps
b99 = None
for i in range(1, steps + 1):
    f = i * d
    v = formula(f)
    cum += 0.5 * (prev + v) * d
    prev = v
    if b99 is None and 2 * cum >= 0.99:
        b99 = f
print()
print("MSK spectrum S(f), T = 1: simulation (Hann, %d blocks, smoothed over "
      "0.01/T) against S(f) = (16/pi^2) [cos(2 pi f)/(1-16 f^2)]^2" % NBLK)
print("f        simulated     formula      ratio")
SM = 20                          # +-20 bins, i.e. +-0.005/T
for f in (0.0, 0.125, 0.25, 0.5, 0.625, 1.0, 1.5, 2.0, 3.0):
    k = int(round(f / df))
    sim = sum(acc[(k + m) % N] for m in range(-SM, SM + 1)) / (2 * SM + 1) / tot
    print("%.3f    %.3e     %.3e    %.3f" % (f, sim, formula(f),
                                              sim / formula(f)))
print("total power from the formula (integral to 100/T, x2): %.4f"
      % (2 * cum))
print("99%% bandwidth from the formula: %.3f/T (two-sided)" % (2 * b99))
print("S(0) = 16/pi^2 = %.4f" % (16 / math.pi ** 2))
