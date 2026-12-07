"""Chapter 12 lab: raised cosine and root raised cosine pulses.

T = 1 throughout.  Standard library only.
"""
import math
import operator
import random

random.seed(12)


def Q(x):
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def sinc(x):
    return 1.0 if x == 0 else math.sin(math.pi * x) / (math.pi * x)


def rc_pulse(t, a):
    """sinc(t) cos(pi a t) / (1 - (2 a t)^2), with the removable point."""
    if a > 0 and abs(abs(t) - 1.0 / (2 * a)) < 1e-9:
        return (math.pi / 4) * sinc(1.0 / (2 * a))
    return sinc(t) * math.cos(math.pi * a * t) / (1 - (2 * a * t) ** 2)


def rc_spectrum(f, a):
    x = abs(f)
    if x <= (1 - a) / 2:
        return 1.0
    if x >= (1 + a) / 2:
        return 0.0
    return 0.5 * (1 + math.cos(math.pi / a * (x - (1 - a) / 2)))


def rrc_pulse(t, a):
    if abs(t) < 1e-12:
        return 1 - a + 4 * a / math.pi
    if a > 0 and abs(abs(t) - 1.0 / (4 * a)) < 1e-9:
        x = math.pi / (4 * a)
        return (a / math.sqrt(2)) * ((1 + 2 / math.pi) * math.sin(x)
                                     + (1 - 2 / math.pi) * math.cos(x))
    num = math.sin(math.pi * t * (1 - a)) + 4 * a * t * math.cos(
        math.pi * t * (1 + a))
    return num / (math.pi * t * (1 - (4 * a * t) ** 2))


# ---- 1. the closed form against the inverse transform ------------------
A = 0.35
n = 20000
print("RC, alpha = %.2f: closed form against the integral of G(f) cos(2 pi f t)"
      % A)
print("t       integral       closed form")
for t in (0.0, 0.3, 0.7, 1.0, 1.5, 2.5):
    lo, hi = -(1 + A) / 2, (1 + A) / 2
    h = (hi - lo) / n
    tot = 0.0
    for i in range(n + 1):
        f = lo + i * h
        w = 1 if i in (0, n) else (4 if i % 2 else 2)
        tot += w * rc_spectrum(f, A) * math.cos(2 * math.pi * f * t)
    print("%-7.2f %-14.6f %.6f" % (t, tot * h / 3.0, rc_pulse(t, A)))

# ---- 2. zero crossings, the removable point, aliasing ------------------
print("\nlargest |g(k)| for k = 1..50, and the value at t = 1/(2 alpha)")
print("alpha   max|g(k)|     g(1/(2a))   neighbours (t +- 1e-4)")
for a in (0.22, 0.35, 0.5, 1.0):
    mx = max(abs(rc_pulse(float(k), a)) for k in range(1, 51))
    t0 = 1.0 / (2 * a)
    print("%-7.2f %-13.2e %-11.6f %.6f %.6f"
          % (a, mx, rc_pulse(t0, a), rc_pulse(t0 - 1e-4, a),
             rc_pulse(t0 + 1e-4, a)))
worst = 0.0
for a in (0.22, 0.35, 0.5, 1.0):
    for i in range(400):
        f = (i + 0.5) / 400.0
        s = sum(rc_spectrum(f - m, a) for m in range(-4, 5))
        worst = max(worst, abs(s - 1.0))
print("largest |sum_m G(f-m) - 1| over alpha = 0.22, 0.35, 0.5, 1 : %.2e"
      % worst)

# ---- 3. tails and the cost of a timing error ---------------------------


def window_max(a, t0):
    return max(abs(rc_pulse(t0 + i / 200.0, a)) for i in range(200))


print("\nlargest |g(t)| for 10<=t<11 and 40<=t<41 (ratio 4 means 1/t, "
      "ratio 64 means 1/t^3);")
print("peak distortion for a timing error of 0.1 T")
print("alpha  max 10..11   max 40..41   ratio   D (N=100)   D (N=10000)   "
      "W*T=(1+a)/2   Rs/W")
for a in (0.0, 0.22, 0.35, 0.5, 1.0):
    m1 = window_max(a, 10.0)
    m2 = window_max(a, 40.0)
    row = []
    for N in (100, 10000):
        s = sum(abs(rc_pulse(k + 0.1, a)) for k in range(-N, N + 1) if k != 0)
        row.append(s / abs(rc_pulse(0.1, a)))
    print("%-6.2f %-12.2e %-12.2e %-7.1f %-11.4f %-13.4f %-13.3f %.3f"
          % (a, m1, m2, m1 / m2, row[0], row[1], (1 + a) / 2, 2 / (1 + a)))

# ---- 4. root raised cosine: its autocorrelation is the RC pulse --------
SPS = 8
print("\nRRC alpha = %.2f, %d samples per symbol: autocorrelation at "
      "integer lags" % (A, SPS))
print("span (+-symbols)   energy    worst |r(k)/r(0)|, k=1..6 (dB)   "
      "r(0.5)-g(0.5)")
for L in (2, 4, 8, 16, 32):
    p = [rrc_pulse(i / SPS, A) for i in range(-L * SPS, L * SPS + 1)]
    e = sum(x * x for x in p)

    def r(lag):
        return sum(p[i] * p[i + lag] for i in range(len(p) - lag))

    worst = max(abs(r(k * SPS) / r(0)) for k in range(1, 7))
    half = r(SPS // 2) / r(0) - rc_pulse(0.5, A)
    print("%-18d %-9.4f %-33.1f %.2e" % (L, e / SPS, 20 * math.log10(worst),
                                         half))

# ---- 5. BPSK over AWGN with a matched pair and with a boxcar -----------
L = 8
p = [rrc_pulse(i / SPS, A) for i in range(-L * SPS, L * SPS + 1)]
en = math.sqrt(sum(x * x for x in p))
p = [x / en for x in p]  # unit energy per symbol: Eb = 1
ntap = len(p)
NSYM = 100000
EBN0_DB = 4.0
sigma = math.sqrt(1.0 / (2 * 10 ** (EBN0_DB / 10.0)))
bits = [random.randrange(2) for _ in range(NSYM)]
a = [2 * b - 1 for b in bits]
tx = [0.0] * ((NSYM - 1) * SPS + ntap)
for k, ak in enumerate(a):
    base = k * SPS
    for j in range(ntap):
        tx[base + j] += ak * p[j]
rx = [x + random.gauss(0, sigma) for x in tx]

# (a) matched RRC
errs = 0
worst_isi = 0.0
for k in range(NSYM):
    seg = tx[k * SPS:k * SPS + ntap]
    worst_isi = max(worst_isi, abs(sum(map(operator.mul, seg, p)) - a[k]))
    y = sum(map(operator.mul, rx[k * SPS:k * SPS + ntap], p))
    if (y > 0) != (a[k] > 0):
        errs += 1
th = Q(math.sqrt(2 * 10 ** (EBN0_DB / 10.0)))
std = math.sqrt(th * (1 - th) / NSYM)
print("\nBPSK, %d bits, Eb/N0 = %.1f dB, RRC alpha = %.2f, span +-%d"
      % (NSYM, EBN0_DB, A, L))
print("noise-free: largest |y - a| with the matched pair: %.2e" % worst_isi)
print("matched RRC receive filter: BER %.4e, Q(sqrt(2Eb/N0)) %.4e, "
      "difference %.2f std" % (errs / NSYM, th, (errs / NSYM - th) / std))

# (b) a one-symbol boxcar, unit energy, centred on the symbol
c = (ntap - 1) // 2
box = [1.0 / math.sqrt(SPS)] * SPS
off = c - SPS // 2
gain = sum(p[off + j] * box[j] for j in range(SPS))
errs = 0
for k in range(NSYM):
    y = sum(map(operator.mul, rx[k * SPS + off:k * SPS + off + SPS], box))
    if (y > 0) != (a[k] > 0):
        errs += 1
print("boxcar receive filter: signal gain %.4f (matched: 1), BER %.4e"
      % (gain, errs / NSYM))
print("  Q(gain*sqrt(2Eb/N0)) = %.4e  (ignores the ISI of the boxcar)"
      % Q(gain * math.sqrt(2 * 10 ** (EBN0_DB / 10.0))))
