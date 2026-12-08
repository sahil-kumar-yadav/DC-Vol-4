"""Chapter 32 lab: decision regions and decision boundaries.

1. Boundary angles of 8-PSK found by scanning, against 22.5 + 45 k degrees.
2. Boundaries between three points with unequal priors: scan against formula.
3. 16-QAM: error probability of the corner, edge and inner regions.
Noise variance N0/2 per axis. Standard library only.
"""
import math
import random

random.seed(32)


def Q(x):
    return 0.5 * math.erfc(x / math.sqrt(2.0))


# ---- 1. 8-PSK boundaries ---------------------------------------------
pts = [(math.cos(2 * math.pi * m / 8), math.sin(2 * math.pi * m / 8))
       for m in range(8)]


def nearest(x, y):
    return min(range(8), key=lambda i: (x - pts[i][0]) ** 2
               + (y - pts[i][1]) ** 2)


print("8-PSK: angles (degrees) where the nearest point changes, "
      "radius 0.9, step 0.001 deg")
prev = nearest(0.9, 0.0)
found = []
for k in range(1, 360001):
    a = k * 0.001
    x, y = 0.9 * math.cos(math.radians(a)), 0.9 * math.sin(math.radians(a))
    c = nearest(x, y)
    if c != prev:
        found.append(a)
        prev = c
print(" ".join("%.3f" % a for a in found[:8]))
print("expected 22.5 + 45k:", " ".join("%.3f" % (22.5 + 45 * k)
                                        for k in range(8)))

# ---- 2. unequal priors, three points on a line ------------------------
print()
s = [-1.0, 0.0, 3.0]
pr = [0.2, 0.5, 0.3]
n0 = 1.5
print("points %s, priors %s, N0=%.1f" % (s, pr, n0))


def map_idx(r):
    # ln of p(r|s_i) P_i  with Gaussian variance N0/2
    sc = [-(r - s[i]) ** 2 / n0 + math.log(pr[i]) for i in range(3)]
    return max(range(3), key=lambda i: sc[i])


prev = map_idx(-5.0)
r = -5.0
scan = []
while r < 8.0:
    r += 0.00001
    c = map_idx(r)
    if c != prev:
        scan.append((prev, c, r))
        prev = c
for (i, j, rr) in scan:
    th = (s[i] + s[j]) / 2 + n0 / (2 * (s[j] - s[i])) * math.log(
        pr[i] / pr[j])
    print("boundary between %d and %d: scan %.4f   formula %.4f   "
          "midpoint %.4f" % (i, j, rr, th, (s[i] + s[j]) / 2))

# ---- 3. 16-QAM region types ----------------------------------------
print()
lev = (-3, -1, 1, 3)
n0 = 2.0
sd = math.sqrt(n0 / 2)
q = Q(1.0 / sd)           # half distance 1 per axis
N = 300000
print("16-QAM, d=2, N0=%.1f, q = Q(sqrt(d^2/2N0)) = %.5f, %d trials per "
      "type" % (n0, q, N))
print("type    sim            formula        z")
types = (("corner", (3, 3), 1 - (1 - q) ** 2),
         ("edge", (3, 1), 1 - (1 - 2 * q) * (1 - q)),
         ("inner", (1, 1), 1 - (1 - 2 * q) ** 2))


def dec(v):
    return min(lev, key=lambda L: abs(v - L))


for name, (a, b), th in types:
    e = 0
    for _ in range(N):
        x = a + random.gauss(0, sd)
        y = b + random.gauss(0, sd)
        e += (dec(x) != a or dec(y) != b)
    p = e / float(N)
    z = (p - th) / math.sqrt(th * (1 - th) / N)
    print("%-6s  %.5e   %.5e   %+.2f" % (name, p, th, z))
avg = (4 * types[0][2] + 8 * types[1][2] + 4 * types[2][2]) / 16
print("average over the 16 points (formula) = %.5e" % avg)
