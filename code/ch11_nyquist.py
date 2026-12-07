"""Chapter 11 lab: the Nyquist criterion, checked numerically.

T = 1 throughout.  Standard library only.
"""
import math

ALPHA = 0.5


def sinc(x):
    return 1.0 if x == 0 else math.sin(math.pi * x) / (math.pi * x)


# spectra G(f); the Nyquist condition is  sum_m G(f - m) = 1
def g_rect(f):  # bandwidth 1/2, the narrowest one
    return 1.0 if abs(f) < 0.5 else 0.0


def g_tri(f):  # bandwidth 1
    return max(0.0, 1.0 - abs(f))


def g_trap(f):  # linear roll-off, alpha = 0.5, bandwidth 0.75
    a = abs(f)
    if a <= (1 - ALPHA) / 2:
        return 1.0
    if a >= (1 + ALPHA) / 2:
        return 0.0
    return ((1 + ALPHA) / 2 - a) / ALPHA


def g_narrow(f):  # a rectangle of bandwidth 0.4 < 1/2
    return 1.0 if abs(f) < 0.4 else 0.0


def g_gauss(f):  # smooth, but not a Nyquist spectrum
    return math.exp(-f * f / (2 * 0.3 ** 2))


def g_skew(f):  # linear edge centred at 0.6 instead of 1/2
    a = abs(f)
    if a <= 0.4:
        return 1.0
    if a >= 0.8:
        return 0.0
    return (0.8 - a) / 0.4


SPECTRA = [("rectangle, W=0.50", g_rect, 0.5),
           ("triangle, W=1.00", g_tri, 1.0),
           ("trapezoid a=0.5, W=0.75", g_trap, 0.75),
           ("rectangle, W=0.40", g_narrow, 0.4),
           ("Gaussian, s=0.3", g_gauss, 2.0),
           ("edge centred at 0.6, W=0.8", g_skew, 0.8)]

# ---- 1. alias sums -----------------------------------------------------
print("largest |sum_m G(f-m) - 1| over 200 points of [0, 1), |m| <= 6")
for name, G, W in SPECTRA:
    worst = 0.0
    for i in range(200):
        f = (i + 0.5) / 200.0
        s = sum(G(f - m) for m in range(-6, 7))
        worst = max(worst, abs(s - 1.0))
    print("  %-26s %.6f" % (name, worst))

# ---- 2. the pulse samples g(k) = integral of G(f) cos(2 pi f k) df -----
print("\ng(k) from numerical integration (Simpson, 40000 intervals)")
print("%-26s" % "k" + "".join("%10d" % k for k in range(0, 6)))


def samples(G, W, ks):
    n = 40000
    a, b = -W, W
    h = (b - a) / n
    out = []
    for k in ks:
        tot = 0.0
        for i in range(n + 1):
            f = a + i * h
            w = 1 if i in (0, n) else (4 if i % 2 else 2)
            tot += w * G(f) * math.cos(2 * math.pi * f * k)
        out.append(tot * h / 3.0)
    return out


for name, G, W in SPECTRA:
    vals = samples(G, min(W, 4.0), range(0, 6))
    print("%-26s" % name + "".join("%10.5f" % v for v in vals))

# ---- 3. the pulses in the time domain and the cost of a timing error ---


def p_sinc(t):
    return sinc(t)


def p_sinc2(t):
    return sinc(t) ** 2


def p_trap(t):
    return sinc(t) * sinc(ALPHA * t)


print("\nclosed forms, g(t) = sinc(t), sinc(t)^2, sinc(t) sinc(0.5 t): g(k) for"
      " k = 1..4")
for nm, p in (("sinc", p_sinc), ("sinc^2", p_sinc2), ("trapezoid", p_trap)):
    print("  %-10s" % nm + "".join("%12.2e" % p(k) for k in range(1, 5)))

print("\npeak distortion D_N for a timing error eps = 0.1 T (terms |k| <= N)")
print("%-12s %10s %10s %10s %10s" % ("pulse", "N=10", "N=100", "N=1000",
                                     "N=10000"))
for nm, p in (("sinc", p_sinc), ("sinc^2", p_sinc2), ("trapezoid", p_trap)):
    row = []
    for N in (10, 100, 1000, 10000):
        s = sum(abs(p(k + 0.1)) for k in range(-N, N + 1) if k != 0)
        row.append(s / abs(p(0.1)))
    print("%-12s" % nm + "".join("%11.4f" % v for v in row))

# ---- 4. below the minimum bandwidth: what the alias sum looks like -----
print("\nrectangle with W = 0.4: alias sum at f = 0.45")
print("  G(0.45) + G(-0.55) = %.1f, must be 1" % (g_narrow(0.45)
                                                  + g_narrow(-0.55)))

# ---- 5. bandwidth efficiency -------------------------------------------
print("\nsymbols per second per Hz of bandwidth, Rs/W = 1/(T W)")
for nm, W in (("rectangle", 0.5), ("trapezoid a=0.5", 0.75), ("triangle", 1.0)):
    print("  %-16s W*T = %.2f   Rs/W = %.3f" % (nm, W, 1.0 / W))
