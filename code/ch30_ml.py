"""Chapter 30 lab: maximum-likelihood detection.

1. ML (largest Gaussian likelihood) against nearest point.
2. Unequal energies: correlator with and without the energy term.
3. Coloured noise: ML (Mahalanobis distance) against Euclidean distance.
Standard library only.
"""
import math
import random

random.seed(30)


def Q(x):
    return 0.5 * math.erfc(x / math.sqrt(2.0))


# ---- 1. ML equals minimum distance in white Gaussian noise -------------
def qam16():
    lev = (-3, -1, 1, 3)
    return [(x, y) for x in lev for y in lev]


def psk8():
    return [(math.cos(2 * math.pi * m / 8), math.sin(2 * math.pi * m / 8))
            for m in range(8)]


N = 100000
print("ML (largest likelihood p(r|s)) against minimum distance, %d points "
      "each" % N)
print("set      N0      decisions that differ   SER of ML detector")
for name, pts, n0 in (("16-QAM", qam16(), 2.0), ("16-QAM", qam16(), 0.8),
                      ("8-PSK", psk8(), 0.15), ("8-PSK", psk8(), 0.05)):
    sd = math.sqrt(n0 / 2)
    diff = err = 0
    for _ in range(N):
        k = random.randrange(len(pts))
        x = pts[k][0] + random.gauss(0, sd)
        y = pts[k][1] + random.gauss(0, sd)
        lik = [math.exp(-((x - p[0]) ** 2 + (y - p[1]) ** 2) / n0)
               for p in pts]
        ml = max(range(len(pts)), key=lambda i: lik[i])
        md = min(range(len(pts)),
                 key=lambda i: (x - pts[i][0]) ** 2 + (y - pts[i][1]) ** 2)
        diff += (ml != md)
        err += (ml != k)
    print("%-7s  %.2f    %5d                   %.4e"
          % (name, n0, diff, err / float(N)))

# ---- 2. unequal energies -----------------------------------------------
print()
levels = [0.0, 1.0, 2.0, 3.0]       # unipolar 4-ASK, Ed = 1
NS = 200000
print("unipolar 4-ASK, levels 0,1,2,3, %d symbols" % NS)
print("N0      SER: ML (r s - s^2/2)   SER: correlator only (r s)   "
      "formula 2(M-1)/M Q(sqrt(Ed/2N0))")
for n0 in (0.5, 0.2, 0.1):
    sd = math.sqrt(n0 / 2)
    e1 = e2 = 0
    for _ in range(NS):
        k = random.randrange(4)
        r = levels[k] + random.gauss(0, sd)
        m1 = max(range(4), key=lambda i: r * levels[i] - levels[i] ** 2 / 2)
        m2 = max(range(4), key=lambda i: r * levels[i])
        e1 += (m1 != k)
        e2 += (m2 != k)
    th = 2 * 3 / 4.0 * Q(math.sqrt(1.0 / (2 * n0)))
    print("%.2f    %.4e               %.4e                   %.4e"
          % (n0, e1 / float(NS), e2 / float(NS), th))

# ---- 3. coloured noise -------------------------------------------------
print()
rho = 0.8
s0 = (1.0, 0.0)
s1 = (-1.0, 0.0)
sd = 0.6
NC = 400000
# noise covariance C = sd^2 [[1, rho], [rho, 1]]
det = sd ** 4 * (1 - rho * rho)
inv = [[sd ** 2 / det, -rho * sd ** 2 / det],
       [-rho * sd ** 2 / det, sd ** 2 / det]]
dx = (s0[0] - s1[0], s0[1] - s1[1])
d2 = dx[0] * (inv[0][0] * dx[0] + inv[0][1] * dx[1]) + \
    dx[1] * (inv[1][0] * dx[0] + inv[1][1] * dx[1])
print("two points (+1,0), (-1,0); noise sigma = %.1f per axis, correlation "
      "%.1f, %d trials" % (sd, rho, NC))
e_euc = e_ml = 0
for _ in range(NC):
    u = random.gauss(0, 1)
    v = random.gauss(0, 1)
    n1 = sd * u
    n2 = sd * (rho * u + math.sqrt(1 - rho * rho) * v)
    if random.random() < 0.5:
        r = (1.0 + n1, n2)
        t = 0
    else:
        r = (-1.0 + n1, n2)
        t = 1

    def maha(s):
        a = (r[0] - s[0], r[1] - s[1])
        return a[0] * (inv[0][0] * a[0] + inv[0][1] * a[1]) + \
            a[1] * (inv[1][0] * a[0] + inv[1][1] * a[1])
    d_e0 = (r[0] - s0[0]) ** 2 + (r[1] - s0[1]) ** 2
    d_e1 = (r[0] - s1[0]) ** 2 + (r[1] - s1[1]) ** 2
    e_euc += ((0 if d_e0 < d_e1 else 1) != t)
    e_ml += ((0 if maha(s0) < maha(s1) else 1) != t)
print("Euclidean distance rule: BER %.4e  theory Q(1/sigma) = %.4e"
      % (e_euc / float(NC), Q(1 / sd)))
print("ML (Mahalanobis) rule  : BER %.4e  theory Q(d_M/2) = %.4e "
      "(d_M^2 = %.3f)" % (e_ml / float(NC), Q(math.sqrt(d2) / 2), d2))
print("gain of ML over Euclidean: %.2f dB in squared distance"
      % (10 * math.log10(d2 / (4 / sd ** 2))))
