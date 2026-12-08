"""Chapter 27 lab: continuous-phase frequency-shift keying (CPFSK).

Complex envelope s(t) = exp(j phi(t)), T = 1, phi rises by +-pi h in each
symbol (full-response, rectangular frequency pulse).  Standard library only.
"""
import cmath
import itertools
import math
import random

random.seed(27)
L = 16


def phase_path(alpha, h, L=L):
    """phase at the sample instants (len(alpha)*L + 1 values), start 0."""
    ph = [0.0]
    for a in alpha:
        base = ph[-1]
        for i in range(1, L + 1):
            ph.append(base + math.pi * h * a * i / L)
    return ph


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


# ---- 1. continuity and the phase tree ----------------------------------
alpha = [random.choice((-1, 1)) for _ in range(200)]
print("h      largest sample-to-sample phase step (rad)   envelope "
      "|s| (min, max)")
for h in (0.25, 0.5, 0.7, 1.0):
    ph = phase_path(alpha, h)
    step = max(abs(b - a) for a, b in zip(ph, ph[1:]))
    env = [abs(cmath.exp(1j * p)) for p in ph]
    print("%.2f   %.4f  (pi h / L = %.4f)                   %.4f  %.4f"
          % (h, step, math.pi * h / L, min(env), max(env)))

print()
print("number of distinct phase values (mod 2 pi) at the symbol instants")
print("h       distinct   rule (h = m/p: p states if m even, 2p if m odd)")
for h, rule in ((0.25, "m=1, p=4: 8"), (0.5, "m=1, p=2: 4"),
                (2.0 / 3.0, "m=2, p=3: 3"), (0.7, "m=7, p=10: 20")):
    ph = phase_path([random.choice((-1, 1)) for _ in range(3000)], h)
    vals = set(round((p % (2 * math.pi)) / (2 * math.pi) * 1000) % 1000
               for p in ph[::L])
    print("%.4f  %3d        %s" % (h, len(vals), rule))

# ---- 2. power spectrum and 99 percent bandwidth ------------------------
NB, NBLK = 4096, 6
print()
print("power spectrum from %d blocks of %d symbols (Hann window), "
      "T = 1, L = %d" % (NBLK, NB, L))
N = NB * L
win = [0.5 - 0.5 * math.cos(2 * math.pi * k / N) for k in range(N)]
print("h      99% bandwidth (two-sided, in 1/T)   power beyond +-3/T")
spec = {}
for h in (0.25, 0.5, 0.7, 1.0):
    acc = [0.0] * N
    for _ in range(NBLK):
        a = [random.choice((-1, 1)) for _ in range(NB)]
        ph = phase_path(a, h)
        x = [cmath.exp(1j * ph[k]) * win[k] for k in range(N)]
        X = fft(x)
        for k in range(N):
            acc[k] += abs(X[k]) ** 2
    df = L / float(N)
    fr = [(k if k < N // 2 else k - N) * df for k in range(N)]
    tot = sum(acc)
    order = sorted(range(N), key=lambda k: abs(fr[k]))
    cum, b99 = 0.0, None
    for k in order:
        cum += acc[k]
        if cum >= 0.99 * tot:
            b99 = abs(fr[k])
            break
    out3 = sum(acc[k] for k in range(N) if abs(fr[k]) > 3.0) / tot
    print("%.2f   %.3f                               %.2e"
          % (h, 2 * b99, out3))
    spec[h] = (fr, acc, tot * df)

# rectangular-pulse BPSK for comparison: S(f) = sinc^2(f), total power 1
steps = 2000000
fmax = 200.0
cum = 0.0
prev = 1.0
df = fmax / steps
for i in range(1, steps + 1):
    f = i * df
    v = (math.sin(math.pi * f) / (math.pi * f)) ** 2
    cum += 0.5 * (prev + v) * df
    prev = v
    if 2 * cum >= 0.99:
        print("BPSK, rectangular pulse: 99%% bandwidth %.2f/T (integral of "
              "sinc^2, exact total 1)" % (2 * f))
        break

# ---- 3. minimum distance of merged error events ------------------------
print()
print("d^2/Eb of merged error events (Eb = T/2), observation up to N symbols")
print("h       N=1     N=2     N=3     N=4     N=5     orthogonal FSK 2, "
      "BPSK 4")
for h in (0.25, 0.5, 0.715, 1.0):
    row = []
    best = None
    for n in range(1, 6):
        for a in itertools.product((-1, 1), repeat=n):
            if a[0] != 1:
                continue
            for b in itertools.product((-1, 1), repeat=n):
                if b[0] != -1:
                    continue
                pa = phase_path(a, h, 8)
                pb = phase_path(b, h, 8)
                dphi = pa[-1] - pb[-1]
                if abs(dphi / (2 * math.pi) - round(dphi / (2 * math.pi))
                       ) > 1e-9:
                    continue
                d2 = sum(abs(cmath.exp(1j * u) - cmath.exp(1j * v)) ** 2
                         for u, v in zip(pa[:-1], pb[:-1])) / 8.0
                if best is None or d2 < best:
                    best = d2
        row.append(best)
    print("%.3f  %s" % (h, "  ".join("%.3f" % v if v is not None else "  -  "
                                     for v in row)))

# ---- 4. data files for the figures -------------------------------------
import os
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
SM = 20
hs = (0.25, 0.5, 0.7, 1.0)
with open(os.path.join(FIG, "cpm_psd.dat"), "w") as fh:
    fh.write("f h25 h50 h70 h100\n")
    for i in range(0, 151):
        f = 0.02 * i
        row = []
        for h in hs:
            fr, acc, tt = spec[h]
            k = int(round(f / (L / float(N))))
            v = sum(acc[(k + m) % N] for m in range(-SM, SM + 1)) \
                / (2 * SM + 1) / tt
            row.append(max(v, 1e-9))
        fh.write("%.2f %s\n" % (f, " ".join("%.5e" % v for v in row)))
with open(os.path.join(FIG, "cpm_tree.dat"), "w") as fh:
    fh.write("t phi\n")
    for seq in itertools.product((-1, 1), repeat=4):
        ph = phase_path(seq, 0.5, 4)
        for k, v in enumerate(ph):
            fh.write("%.4f %.5f\n" % (k / 4.0, v / math.pi))
        fh.write("nan nan\n")
print()
print("wrote figures/cpm_psd.dat and figures/cpm_tree.dat")
