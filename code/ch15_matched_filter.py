"""Chapter 15 lab: the matched filter.

T = 1 throughout.  Standard library only.
"""
import math
import random

random.seed(15)


def Q(x):
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def sinc(x):
    return 1.0 if x == 0 else math.sin(math.pi * x) / (math.pi * x)


M = 64                       # samples per symbol for the integrals
DT = 1.0 / M
T = [(k + 0.5) * DT for k in range(M)]
S = [math.sin(math.pi * t) for t in T]          # half-sine pulse


def dot(u, v):
    return sum(a * b for a, b in zip(u, v)) * DT


def rho(s, h):
    """Normalised correlation of the signal with the time-reversed filter."""
    return dot(s, h) / math.sqrt(dot(s, s) * dot(h, h))


# ---- 1. output SNR of various filters, signal = half-sine --------------
Es = dot(S, S)
print("half-sine pulse, energy Es = %.4f; SNR_out = rho^2 * 2Es/N0" % Es)
print("filter (impulse response h(T-t) shown)      rho     rho^2   loss (dB)")
cands = {
    "matched: s(t)": S,
    "boxcar (integrate and dump)": [1.0] * M,
    "triangle": [1 - abs(2 * t - 1) for t in T],
    "sin^2": [math.sin(math.pi * t) ** 2 for t in T],
    "matched, delayed by T/8": [math.sin(math.pi * (t - 0.125))
                                if t >= 0.125 else 0.0 for t in T],
    "rising ramp": list(T),
}
for name, h in cands.items():
    r = rho(S, h)
    print("%-42s %.4f  %.4f  %6.2f" % (name, r, r * r, -10 * math.log10(r * r)))

best = 0.0
for _ in range(2000):
    h = [0.0] * M
    for _ in range(4):                  # random smooth filter
        a, ph = random.uniform(-1, 1), random.uniform(0, 6.28)
        k = random.randint(1, 4)
        for i, t in enumerate(T):
            h[i] += a * math.sin(2 * math.pi * k * t / 2 + ph)
    best = max(best, rho(S, h) ** 2)
print("best rho^2 among 2000 random smooth filters: %.4f (never above 1)"
      % best)

# ---- 2. a small error in h costs only second order ---------------------
print()
print("h = s + e*n, n unit-norm and orthogonal to s: rho^2 = 1/(1+e^2/Es)")
n = [random.gauss(0, 1) for _ in range(M)]
c = dot(n, S) / dot(S, S)
n = [a - c * b for a, b in zip(n, S)]
nn = math.sqrt(dot(n, n))
n = [a / nn for a in n]
print("e/sqrt(Es)   rho^2 (computed)   1/(1+e^2/Es)")
for e in (0.0, 0.1, 0.3, 1.0):
    h = [a + e * math.sqrt(Es) * b for a, b in zip(S, n)]
    print("%.1f          %.6f           %.6f"
          % (e, rho(S, h) ** 2, 1 / (1 + e * e)))

# ---- 3. correlator and filter give the same number ---------------------
r = [random.gauss(0, 1) for _ in range(M)]
corr = dot(r, S)
hrev = S[::-1]                            # h(t) = s(T - t)
filt = sum(hrev[(M - 1) - k] * r[k] for k in range(M)) * DT
print()
print("correlator output          : %.12f" % corr)
print("filter h(t)=s(T-t), at t = T: %.12f" % filt)
print("difference                 : %.1e" % abs(corr - filt))

# ---- 4. BER with a matched and a boxcar receiver -----------------------
EBN0_DB = 6.0
nb = 100000
eb = Es
n0 = eb / 10 ** (EBN0_DB / 10)
sig = math.sqrt(n0 / 2 * M)               # per-sample noise std
box = [1.0] * M
print()
print("antipodal half-sine pulses, Eb/N0 = %.1f dB, %d bits" % (EBN0_DB, nb))
errs = {"matched": 0, "boxcar": 0}
for _ in range(nb):
    a = random.choice((-1.0, 1.0))
    rr = [a * s + random.gauss(0.0, sig) for s in S]
    if dot(rr, S) * a < 0:
        errs["matched"] += 1
    if dot(rr, box) * a < 0:
        errs["boxcar"] += 1
rb = rho(S, box)
for name, th in (("matched", Q(math.sqrt(2 * 10 ** (EBN0_DB / 10)))),
                 ("boxcar", Q(rb * math.sqrt(2 * 10 ** (EBN0_DB / 10))))):
    ber = errs[name] / nb
    sd = math.sqrt(th * (1 - th) / nb)
    print("%-8s BER %.4e   theory %.4e   (meas - theory)/std = %5.2f"
          % (name, ber, th, (ber - th) / sd))

# ---- 5. coloured noise: matched to the signal or to signal and noise ---
def solve(A, b):
    n = len(b)
    A = [row[:] + [b[i]] for i, row in enumerate(A)]
    for i in range(n):
        p = max(range(i, n), key=lambda r_: abs(A[r_][i]))
        A[i], A[p] = A[p], A[i]
        for r_ in range(i + 1, n):
            f = A[r_][i] / A[i][i]
            for c_ in range(i, n + 1):
                A[r_][c_] -= f * A[i][c_]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (A[i][n] - sum(A[i][j] * x[j] for j in range(i + 1, n))) / A[i][i]
    return x


s6 = [math.sin(math.pi * (k + 0.5) / 6) for k in range(6)]
print()
print("six-sample half-sine in noise with correlation c^|i-j|, unit variance")
print("c      SNR h=s   SNR h=R^-1 s   loss of h=s (dB)")
for c in (0.0, 0.5, 0.8, 0.95):
    R = [[c ** abs(i - j) for j in range(6)] for i in range(6)]
    snr_naive = sum(a * a for a in s6) ** 2 / sum(
        s6[i] * R[i][j] * s6[j] for i in range(6) for j in range(6))
    hopt = solve(R, s6)
    snr_opt = sum(a * b for a, b in zip(s6, hopt))
    print("%.2f   %7.4f   %9.4f      %6.2f"
          % (c, snr_naive, snr_opt, 10 * math.log10(snr_opt / snr_naive)))
R = [[0.8 ** abs(i - j) for j in range(6)] for i in range(6)]
hopt = solve(R, s6)
mx = max(abs(v) for v in hopt)
print("h = R^-1 s for c = 0.8, scaled: " + " ".join("%.3f" % (v / mx)
                                                    for v in hopt))
print("s, scaled                     : " + " ".join("%.3f" % (v / max(s6))
                                                    for v in s6))

# ---- 6. timing error: the output is the autocorrelation ----------------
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


def rc(t, a):
    if a > 0 and abs(abs(t) - 1.0 / (2 * a)) < 1e-9:
        return (math.pi / 4) * sinc(1.0 / (2 * a))
    return sinc(t) * math.cos(math.pi * a * t) / (1 - (2 * a * t) ** 2)


print()
print("matched-filter output at a timing error tau, divided by its peak")
print("tau    rectangle  half-sine  RRC a=0.35 (numeric)  RC a=0.35 (closed)")
span, dt = 14.0, 1.0 / 40
grid = [-span + i * dt for i in range(int(2 * span / dt) + 1)]
p = [rrc(t, 0.35) for t in grid]
r0 = sum(v * v for v in p) * dt
for tau in (0.0, 0.05, 0.1, 0.2):
    k = int(round(tau / dt))
    num = sum(p[i] * p[i + k] for i in range(len(p) - k)) * dt / r0
    rect = 1 - tau
    hs = ((1 - tau) * math.cos(math.pi * tau) + math.sin(math.pi * tau)
          / math.pi)
    print("%.2f   %.4f     %.4f     %.4f                %.4f"
          % (tau, rect, hs, num, rc(tau, 0.35)))
