"""Chapter 13 lab: pulse shapes, windowed filters, Gaussian pulses.

T = 1 throughout.  Standard library only.
"""
import math
import random

random.seed(13)


def Q(x):
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def sinc(x):
    return 1.0 if x == 0 else math.sin(math.pi * x) / (math.pi * x)


def rc_spec(f, a):
    x = abs(f)
    if x <= (1 - a) / 2:
        return 1.0
    if x >= (1 + a) / 2:
        return 0.0
    return 0.5 * (1 + math.cos(math.pi / a * (x - (1 - a) / 2)))


def halfsine_power(f):
    d = 1 - 4 * f * f
    if abs(d) < 1e-9:
        return 0.25
    return 4 * math.cos(math.pi * f) ** 2 / (math.pi ** 2 * d * d)


def gauss(f, bt):
    return math.exp(-0.5 * math.log(2.0) * (f / bt) ** 2)


# power spectra |P(f)|^2 of the transmit pulse (unit-amplitude, T = 1)
SPEC = {
    "rectangular": lambda f: sinc(f) ** 2,
    "half-sine": halfsine_power,
    "RC pulse, a=0.35": lambda f: rc_spec(f, 0.35) ** 2,
    "RRC pulse, a=0.35": lambda f: rc_spec(f, 0.35),
    "RRC pulse, a=0.22": lambda f: rc_spec(f, 0.22),
    "Gaussian BT=0.5": lambda f: sinc(f) ** 2 * gauss(f, 0.5) ** 2,
    "Gaussian BT=0.3": lambda f: sinc(f) ** 2 * gauss(f, 0.3) ** 2,
}

# ---- 1. fractional-power bandwidth -------------------------------------
FMAX, H = 400.0, 0.002
N = int(FMAX / H)
print("one-sided bandwidth (in 1/T) holding 99% and 99.9% of the power")
print("pulse                 99%      99.9%")
EXACT = {"rectangular": 0.5, "half-sine": 0.25}   # one-sided energy
for name, S in SPEC.items():
    pw = [S(i * H) for i in range(N + 1)]
    # trapezoid cumulative integral
    cum, tot = [0.0], 0.0
    for i in range(N):
        tot += 0.5 * (pw[i] + pw[i + 1]) * H
        cum.append(tot)
    if name in EXACT:
        tot = EXACT[name]
    res = []
    for frac in (0.99, 0.999):
        target = frac * tot
        k = next(i for i, c in enumerate(cum) if c >= target)
        res.append(k * H)
    print("%-20s %6.3f   %7.3f" % (name, res[0], res[1]))

# ---- 2. truncating and windowing the sinc pulse ------------------------
L = 8


def design(span, window):
    taps = []
    for k in range(-span * L, span * L + 1):
        t = k / L
        w = 1.0
        if window == "hamming":
            w = 0.54 + 0.46 * math.cos(math.pi * k / (span * L))
        taps.append(sinc(t) * w)
    return taps


def resp(taps, f):
    m = len(taps) // 2
    re = sum(c * math.cos(2 * math.pi * f * (k - m) / L)
             for k, c in enumerate(taps))
    return abs(re)


print()
print("sinc pulse cut to +-span symbols (8 samples per symbol)")
print("span  window       max|g(kT)|, k!=0   ripple f<0.3   stopband peak f>0.8")
for span in (4, 8):
    for window in ("rectangular", "hamming"):
        taps = design(span, window)
        m = len(taps) // 2
        zk = max(abs(taps[m + k * L]) for k in range(1, span + 1))
        h0 = resp(taps, 0.0)
        rip = max(abs(resp(taps, 0.005 * i) / h0 - 1) for i in range(61))
        sb = max(resp(taps, 0.8 + 0.005 * i) / h0 for i in range(0, 640))
        print("%-5d %-12s %-18.1e %-14.4f %6.1f dB"
              % (span, window, zk, rip, 20 * math.log10(sb)))

# ---- 3. Gaussian pulse: rectangle through a Gaussian filter ------------
print()
print("rectangle through a Gaussian filter of 3 dB bandwidth B = BT/T")
print("BT    g(0)     g(T)/g(0)  g(2T)/g(0)  sum |g(kT)|/g(0), k=1..6 (both sides)")
for bt in (0.3, 0.5, 1.0):
    sg = math.sqrt(math.log(2.0)) / (2 * math.pi * bt)

    def g(t, sg=sg):
        return Q((t - 0.5) / sg) - Q((t + 0.5) / sg)

    g0 = g(0.0)
    isi = 2 * sum(abs(g(k)) for k in range(1, 7)) / g0
    print("%.1f   %.4f   %.4f     %.5f     %.4f"
          % (bt, g0, g(1.0) / g0, g(2.0) / g0, isi))

# ---- 4. peak-to-average power of shaped binary PAM ---------------------
SPS = 8


def rrc(t, a):
    if abs(t) < 1e-12:
        return 1 - a + 4 * a / math.pi
    if a > 0 and abs(abs(t) - 1.0 / (4 * a)) < 1e-9:
        x = math.pi / (4 * a)
        return (a / math.sqrt(2)) * ((1 + 2 / math.pi) * math.sin(x)
                                     + (1 - 2 / math.pi) * math.cos(x))
    num = math.sin(math.pi * t * (1 - a)) + 4 * a * t * math.cos(
        math.pi * t * (1 + a))
    return num / (math.pi * t * (1 - (4 * a * t) ** 2))


NSYM = 4000
sym = [random.choice((-1.0, 1.0)) for _ in range(NSYM)]
print()
print("peak-to-average power ratio (PAPR) of binary PAM")
print("worst case: signs of the symbols chosen to add up at the peak;")
print("run: %d random symbols" % NSYM)
print("pulse          worst case (dB)   this run (dB)")
for name, a in (("rect (NRZ)", None), ("RRC a=1.00", 1.0), ("RRC a=0.50", 0.5),
                ("RRC a=0.35", 0.35), ("RRC a=0.22", 0.22),
                ("RRC a=0.10", 0.10)):
    if a is None:
        y = [s for s in sym for _ in range(SPS)]
        worst = 1.0
    else:
        span = 10
        h = [rrc(k / SPS, a) for k in range(-span * SPS, span * SPS + 1)]
        y = []
        for n in range(NSYM * SPS):
            acc = 0.0
            m0 = n // SPS
            for m in range(m0 - span, m0 + span + 1):
                tap = n - m * SPS
                if 0 <= m < NSYM and abs(tap) <= span * SPS:
                    acc += sym[m] * h[tap + span * SPS]
            y.append(acc)
        pk_w = max(sum(abs(rrc(i + tau / 16.0, a)) for i in range(-300, 301))
                   for tau in range(16))
        energy = 1.0
        worst = pk_w ** 2 / energy
    mid = y[200 * SPS:-200 * SPS]
    pk = max(v * v for v in mid)
    av = sum(v * v for v in mid) / len(mid)
    print("%-14s %9.2f         %6.2f" % (name, 10 * math.log10(worst),
                                          10 * math.log10(pk / av)))

# ---- 5. direct against polyphase implementation ------------------------
a = 0.35
span = 8
h = [rrc(k / SPS, a) for k in range(-span * SPS, span * SPS + 1)]
ns = 64
x = [random.choice((-1.0, 1.0)) for _ in range(ns)]
up = [0.0] * (ns * SPS)
for i, s in enumerate(x):
    up[i * SPS] = s
nout = ns * SPS + len(h) - 1
direct, mult_d = [0.0] * nout, 0
for n in range(nout):
    for k in range(len(h)):
        j = n - k
        if 0 <= j < len(up):
            direct[n] += up[j] * h[k]
poly, mult_p = [0.0] * nout, 0
lo, hi = 20 * SPS, (ns - 20) * SPS     # count in the steady state only
for n in range(nout):
    for k in range(n % SPS, len(h), SPS):
        j = n - k
        if 0 <= j < len(up) and j % SPS == 0:
            poly[n] += x[j // SPS] * h[k]
            if lo <= n < hi:
                mult_p += 1
print()
print("RRC a=0.35, %d taps (8 per symbol), %d symbols" % (len(h), ns))
print("largest |direct - polyphase| : %.1e" % max(
    abs(u - v) for u, v in zip(direct, poly)))
print("multiplications per output sample, direct (zeros included): %d"
      % len(h))
print("multiplications per output sample, polyphase              : %.3f"
      % (mult_p / (hi - lo)))
print("ratio %.2f" % (len(h) / (mult_p / (hi - lo))))

# ---- 6. data files for the figures of the chapter ----------------------
import os

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                   "figures")
os.makedirs(FIG, exist_ok=True)
t4r, t4h = design(4, "rectangular"), design(4, "hamming")
h0r, h0h = resp(t4r, 0.0), resp(t4h, 0.0)
with open(os.path.join(FIG, "psh_window.dat"), "w") as fh:
    fh.write("f rect hamming\n")
    for i in range(0, 401):
        f = 0.005 * i
        fh.write("%.3f %.2f %.2f\n" % (
            f, 20 * math.log10(max(resp(t4r, f) / h0r, 1e-6)),
            20 * math.log10(max(resp(t4h, f) / h0h, 1e-6))))
with open(os.path.join(FIG, "psh_gauss.dat"), "w") as fh:
    fh.write("t g03 g05 g10\n")
    for i in range(-50, 51):
        t = 0.05 * i
        row = []
        for bt in (0.3, 0.5, 1.0):
            sg = math.sqrt(math.log(2.0)) / (2 * math.pi * bt)
            row.append(Q((t - 0.5) / sg) - Q((t + 0.5) / sg))
        fh.write("%.2f %.5f %.5f %.5f\n" % (t, row[0], row[1], row[2]))
print()
print("wrote figures/psh_window.dat and figures/psh_gauss.dat")
