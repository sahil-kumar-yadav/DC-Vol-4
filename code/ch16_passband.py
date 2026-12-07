"""Chapter 16 lab: complex envelope, I/Q mixing, bandpass noise.

T = 1 throughout, 32 samples per symbol, carrier fc = 6/T.  The signals
are periodic in the record (circular filtering), so every FFT filter below
is exact.  Standard library only.
"""
import cmath
import math
import random

random.seed(16)
SPS, NSYM, FC = 32, 256, 6
N = SPS * NSYM
FS = float(SPS)


def fft(x, inverse=False):
    n = len(x)
    if n == 1:
        return list(x)
    ev = fft(x[0::2], inverse)
    od = fft(x[1::2], inverse)
    sgn = 1 if inverse else -1
    out = [0j] * n
    for k in range(n // 2):
        w = cmath.exp(sgn * 2j * math.pi * k / n) * od[k]
        out[k] = ev[k] + w
        out[k + n // 2] = ev[k] - w
    return out


def ifft(X):
    return [v / len(X) for v in fft(X, True)]


def lowpass(x, fcut):
    """Ideal low-pass, cutoff fcut (in 1/T), applied by FFT."""
    X = fft([complex(v) for v in x])
    for k in range(N):
        f = (k if k <= N // 2 else k - N) * FS / N
        if abs(f) > fcut:
            X[k] = 0
    return ifft(X)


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


def shape(sym):
    h = {k: rrc(k / SPS, 0.35) for k in range(-8 * SPS, 8 * SPS + 1)}
    y = [0.0] * N
    for m, a in enumerate(sym):
        for k, c in h.items():
            y[(m * SPS + k) % N] += a * c
    return y


# ---- 1. build a QPSK-like passband signal ------------------------------
I = shape([random.choice((-1.0, 1.0)) for _ in range(NSYM)])
Qd = shape([random.choice((-1.0, 1.0)) for _ in range(NSYM)])
# remove the sidelobes left by cutting the filter: |f| <= 1/T exactly
I = [v.real for v in lowpass(I, 1.0)]
Qd = [v.real for v in lowpass(Qd, 1.0)]
xl = [complex(a, b) for a, b in zip(I, Qd)]
cs = [math.cos(2 * math.pi * FC * n / SPS) for n in range(N)]
sn = [math.sin(2 * math.pi * FC * n / SPS) for n in range(N)]
x = [a * c - b * s for a, b, c, s in zip(I, Qd, cs, sn)]
x2 = [(v * cmath.exp(2j * math.pi * FC * n / SPS)).real
      for n, v in enumerate(xl)]
print("x = I cos - Q sin against Re{x_l exp(j 2 pi fc t)}: largest "
      "difference %.1e" % max(abs(a - b) for a, b in zip(x, x2)))

# ---- 2. power and energy -----------------------------------------------
Px = sum(v * v for v in x) / N
Pl = sum(abs(v) ** 2 for v in xl) / N
print("average power: P_x = %.6f   P_l = %.6f   P_x / P_l = %.6f"
      % (Px, Pl, Px / Pl))

# ---- 3. bandwidth: baseband against passband ---------------------------
X = fft([complex(v) for v in x])
Ib = fft([complex(v) for v in I])


def width(spec, centre, frac, lo, hi):
    """Smallest w with frac of the power of [lo, hi) in centre +- w/2."""
    pw = [(((k if k <= N // 2 else k - N) * FS / N), abs(spec[k]) ** 2)
          for k in range(N)]
    pw = [(f, v) for f, v in pw if lo <= f < hi]
    tot = sum(v for _, v in pw)
    w = 0.0
    while sum(v for f, v in pw if abs(f - centre) <= w / 2) < frac * tot:
        w += 2.0 / (N / FS) * 0.5
    return w


b_bb = width(Ib, 0.0, 0.99, 0.0, FS / 2) / 2      # one-sided: f99
b_rf = width(X, float(FC), 0.99, 0.0, FS / 2)     # around +fc
print("99%% of the power: baseband I(t), up to f = %.3f /T" % b_bb)
print("99%% of the power: passband x(t), width around fc = %.3f /T" % b_rf)
print("RF width / baseband one-sided width = %.3f" % (b_rf / b_bb))

# ---- 4. demodulation: mix and filter -----------------------------------
yi = lowpass([2 * a * c for a, c in zip(x, cs)], 3.0)
yq = lowpass([-2 * a * s for a, s in zip(x, sn)], 3.0)
print("mix with 2cos, 2sin, low-pass: largest error in I %.1e, in Q %.1e"
      % (max(abs(a.real - b) for a, b in zip(yi, I)),
         max(abs(a.real - b) for a, b in zip(yq, Qd))))

# ---- 5. analytic signal and the envelope -------------------------------
Xa = fft([complex(v) for v in x])
for k in range(N):
    f = (k if k <= N // 2 else k - N)
    if f < 0:
        Xa[k] = 0
    elif 0 < f < N // 2:
        Xa[k] *= 2
za = ifft(Xa)
env_err = max(abs(abs(za[n]) - abs(xl[n])) for n in range(N))
ph_err = max(abs(za[n] * cmath.exp(-2j * math.pi * FC * n / SPS) - xl[n])
             for n in range(N))
print("analytic signal: |z| - |x_l| %.1e ; z exp(-j2 pi fc t) - x_l %.1e"
      % (env_err, ph_err))

# ---- 6. phase error of the local carrier -------------------------------
phi = math.radians(30.0)
yi2 = lowpass([2 * a * math.cos(2 * math.pi * FC * n / SPS + phi)
               for n, a in enumerate(x)], 3.0)
yq2 = lowpass([-2 * a * math.sin(2 * math.pi * FC * n / SPS + phi)
               for n, a in enumerate(x)], 3.0)
pred = [v * cmath.exp(-1j * phi) for v in xl]
print("local carrier phase +30 deg: (I', Q') against x_l exp(-j theta): %.1e"
      % max(abs(complex(a.real, b.real) - p)
            for a, b, p in zip(yi2, yq2, pred)))

# ---- 7. bandpass noise -------------------------------------------------
w = [random.gauss(0.0, 1.0) for _ in range(N)]
W = fft([complex(v) for v in w])
for k in range(N):
    f = abs((k if k <= N // 2 else k - N) * FS / N)
    if abs(f - FC) > 1.0:          # keep fc - 1 <= |f| <= fc + 1  (B = 2/T)
        W[k] = 0
n_bp = [v.real for v in ifft(W)]
ni = [v.real for v in lowpass([2 * a * c for a, c in zip(n_bp, cs)], 3.0)]
nq = [v.real for v in lowpass([-2 * a * s for a, s in zip(n_bp, sn)], 3.0)]
Pn = sum(v * v for v in n_bp) / N
Pi = sum(v * v for v in ni) / N
Pq = sum(v * v for v in nq) / N
cov = sum(a * b for a, b in zip(ni, nq)) / N
nl = [complex(a, b) for a, b in zip(ni, nq)]
pseudo = abs(sum(v * v for v in nl) / N)
print()
print("white noise, variance 1 per sample, kept in 5 <= |f| <= 7 (B = 2/T)")
print("fraction of the band: %.4f   power of n(t): %.4f"
      % (2.0 * 2.0 / FS, Pn))
print("power of n_I: %.4f   power of n_Q: %.4f   (P_I + P_Q)/2: %.4f"
      % (Pi, Pq, (Pi + Pq) / 2))
print("correlation of n_I and n_Q: %.4f"
      % (cov / math.sqrt(Pi * Pq)))
print("|E[n_l^2]| / E|n_l|^2: %.4f" % (pseudo / (Pi + Pq)))
