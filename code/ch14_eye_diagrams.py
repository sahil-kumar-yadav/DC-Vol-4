"""Chapter 14 lab: eye diagrams, eye opening, timing and noise.

T = 1 throughout.  Standard library only.  The script also writes the
trace files figures/eye_*.dat used by the figures of the chapter.
"""
import itertools
import math
import os
import random

random.seed(14)
HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "figures")


def Q(x):
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def sinc(x):
    return 1.0 if x == 0 else math.sin(math.pi * x) / (math.pi * x)


def rc(t, a):
    if a > 0 and abs(abs(t) - 1.0 / (2 * a)) < 1e-9:
        return (math.pi / 4) * sinc(1.0 / (2 * a))
    return sinc(t) * math.cos(math.pi * a * t) / (1 - (2 * a * t) ** 2)


def lowpass(tau):
    """Rectangle of width T through a one-pole low-pass of time constant tau."""
    r = math.exp(-1.0 / tau)

    def g(t):
        if t <= 0:
            return 0.0
        if t <= 1.0:
            return 1 - math.exp(-t / tau)
        return (1 - r) * math.exp(-(t - 1.0) / tau)
    return g


def gaussian(bt):
    sg = math.sqrt(math.log(2.0)) / (2 * math.pi * bt)
    return lambda t: Q((t - 0.5) / sg) - Q((t + 0.5) / sg)


PULSES = {
    "RC a=0.35": (lambda t: rc(t, 0.35), 0.0),
    "RC a=1.00": (lambda t: rc(t, 1.0), 0.0),
    "Gaussian BT=0.3": (gaussian(0.3), 0.0),
    "one-pole tau=0.8T": (lowpass(0.8), 1.0),
    "one-pole tau=2.0T": (lowpass(2.0), 1.0),
}
K = 200          # neighbours used in the peak-distortion sums


def isi_terms(g, t0, eps, kmax=K):
    return [g(t0 + eps - k) for k in range(-kmax, kmax + 1) if k != 0]


# ---- 1. opening of the eye: worst case, exhaustive, random runs --------
def random_opening(g, t0, eps, n):
    a = [random.choice((-1, 1)) for _ in range(n)]
    lo, hi = 1e9, -1e9
    for m in range(8, n - 8):
        y = sum(a[m + k] * g(t0 + eps - k) for k in range(-6, 7))
        if a[m] == 1:
            lo = min(lo, y)
        else:
            hi = max(hi, y)
    return lo - hi


print("binary PAM, a = +-1; eye opening (neighbours: 6 on each side)")
print("pulse                        g0      D     2g0(1-D)  exhaustive"
      "  500 sym  20000 sym")
BEST = {}
for name, (g, t0) in PULSES.items():
    best = max((2 * (g(t0 + e / 100.0) - sum(abs(v) for v in
               isi_terms(g, t0, e / 100.0, 60))), e / 100.0)
               for e in range(-50, 51))
    BEST[name] = best[1]
cases = [(name, BEST[name]) for name in PULSES]
cases.append(("RC a=0.35", 0.15))
cases.append(("RC a=1.00", 0.15))
for name, eps in cases:
    g, t0 = PULSES[name]
    g0 = g(t0 + eps)
    terms = [g(t0 + eps - k) for k in range(-6, 7) if k != 0]
    D6 = sum(abs(c) for c in terms) / g0
    lo = min(g0 + sum(s * c for s, c in zip(sg, terms))
             for sg in itertools.product((-1.0, 1.0), repeat=12))
    exh = 2 * lo     # symmetric eye: opening = 2 x lowest +1 level
    assert abs(exh - 2 * g0 * (1 - D6)) < 1e-9
    r1 = random_opening(g, t0, eps, 500)
    r2 = random_opening(g, t0, eps, 20000)
    label = "%s, eps=%.2f" % (name, eps)
    print("%-26s %.4f  %.4f   %7.4f   %7.4f    %7.4f  %7.4f"
          % (label, g0, D6, 2 * g0 * (1 - D6), exh, r1, r2))

# ---- 2. timing sensitivity ---------------------------------------------
print()
print("RC pulses: D(eps) = sum |g(i+eps)| / g(eps), i != 0, and the height")
print("of the eye relative to its ideal height, (1 - D) g(eps)/g(0)")
print("eps     a=0.35: D      height     a=1.00: D      height")
for eps in (0.0, 0.05, 0.1, 0.2, 0.3):
    row = []
    for al in (0.35, 1.0):
        g = lambda t, al=al: rc(t, al)
        g0 = g(eps)
        D = sum(abs(g(i + eps)) for i in range(-K, K + 1) if i != 0) / g0
        row.append((D, (1 - D) * g0 / g(0)))
    print("%.2f    %.4f    %8.4f    %.4f    %8.4f"
          % (eps, row[0][0], row[0][1], row[1][0], row[1][1]))

# ---- 3. width of the eye -----------------------------------------------
print()
print("horizontal opening: range of sampling instants with D < 1")
for name, (g, t0) in PULSES.items():
    ok = []
    for e in range(-100, 101):
        eps = e / 100.0
        g0 = g(t0 + eps)
        if g0 <= 0:
            continue
        D = sum(abs(v) for v in isi_terms(g, t0, eps, 60)) / g0
        if D < 1:
            ok.append(eps)
    if ok:
        print("%-18s from %+.2f T to %+.2f T  (width %.2f T)"
              % (name, min(ok), max(ok), max(ok) - min(ok)))
    else:
        print("%-18s eye closed at every sampling instant" % name)

# ---- 4. noise: exact average over ISI patterns against a simulation ----
print()
g = lambda t: rc(t, 0.35)
eps, ratio = 0.15, 4.0           # timing error 0.15 T, g(eps)/sigma = 4
g0 = g(eps)
sigma = g0 / ratio
terms = [g(eps - k) for k in range(-6, 7) if k != 0]
exact = 0.0
for signs in itertools.product((-1.0, 1.0), repeat=12):
    isi = sum(s * c for s, c in zip(signs, terms))
    exact += Q((g0 + isi) / sigma)
exact /= 2 ** 12
D6 = sum(abs(c) for c in terms) / g0
print("RC a=0.35, timing error 0.15 T, g/sigma = 4 (12.04 dB)")
print("no ISI, no timing error : Q(4)                     = %.3e" % Q(4.0))
print("worst-case bound        : Q(g(1-D)/sigma), D=%.4f   = %.3e"
      % (D6, Q(ratio * (1 - D6))))
print("exact average over the 4096 ISI patterns          = %.3e" % exact)
nbits = 400000
a = [random.choice((-1, 1)) for _ in range(nbits + 12)]
err = 0
for m in range(6, nbits + 6):
    z = g0 + a[m] * sum(a[m + k] * g(eps - k) for k in range(-6, 7) if k)
    z += random.gauss(0.0, sigma)
    if z < 0:
        err += 1
ber = err / nbits
sd = math.sqrt(exact * (1 - exact) / nbits)
print("simulation, %d bits                         = %.3e" % (nbits, ber))
print("(simulation - exact)/std = %.2f" % ((ber - exact) / sd))

# ---- 5. trace files for the figures ------------------------------------
os.makedirs(FIG, exist_ok=True)
print()
for name, tag in (("RC a=0.35", "rc35"), ("one-pole tau=0.8T", "lp08"),
                  ("one-pole tau=2.0T", "lp20")):
    g, t0 = PULSES[name]
    eps = BEST[name]
    lines = []
    for _ in range(150):
        a = [random.choice((-1.0, 1.0)) for _ in range(25)]
        for i in range(-20, 21):
            t = i / 20.0
            y = sum(a[12 + k] * g(t0 + eps + t - k) for k in range(-10, 11))
            lines.append("%.3f %.4f" % (t, y))
        lines.append("nan nan")
    path = os.path.join(FIG, "eye_%s.dat" % tag)
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote figures/eye_%s.dat  (150 traces, %s)" % (tag, name))
