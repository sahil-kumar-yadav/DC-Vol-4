"""Chapter 35 lab: probability of error, bounds and approximations.

1. Q(x) against its simple exponential bounds.
2. Symbol error rate: simulation, union bound, nearest-neighbour term
   (all pairs, 8-PSK and 16-QAM). Writes figures/qbounds.dat.
Noise variance N0/2 per axis. Standard library only.
"""
import math
import os
import random

random.seed(35)


def Q(x):
    return 0.5 * math.erfc(x / math.sqrt(2.0))


print("Q(x) against exp(-x^2/2)/2 (Chernoff) and "
      "exp(-x^2/2)/(x sqrt(2 pi)) (tail)")
print("x      Q(x)        Chernoff    ratio    tail form   ratio")
for x in (1.0, 2.0, 3.0, 4.0, 5.0):
    ch = 0.5 * math.exp(-x * x / 2)
    tl = math.exp(-x * x / 2) / (x * math.sqrt(2 * math.pi))
    print("%.1f    %.4e  %.4e  %.3f    %.4e  %.3f"
          % (x, Q(x), ch, ch / Q(x), tl, tl / Q(x)))

here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "..", "figures", "qbounds.dat"), "w") as f:
    f.write("x q chernoff tail\n")
    for i in range(5, 61):
        x = i / 10.0
        f.write("%.1f %.6e %.6e %.6e\n"
                % (x, Q(x), 0.5 * math.exp(-x * x / 2),
                   math.exp(-x * x / 2) / (x * math.sqrt(2 * math.pi))))

psk8 = [(math.cos(2 * math.pi * m / 8), math.sin(2 * math.pi * m / 8))
        for m in range(8)]
qam16 = [(x, y) for x in (-3, -1, 1, 3) for y in (-3, -1, 1, 3)]


def energy(pts):
    return sum(x * x + y * y for x, y in pts) / len(pts)


def union(pts, n0):
    tot = 0.0
    for i, p in enumerate(pts):
        for j, q in enumerate(pts):
            if i != j:
                d = math.hypot(p[0] - q[0], p[1] - q[1])
                tot += Q(d / math.sqrt(2 * n0))
    return tot / len(pts)


def nn_term(pts, n0):
    dmin = min(math.hypot(p[0] - q[0], p[1] - q[1])
               for i, p in enumerate(pts) for j, q in enumerate(pts)
               if i != j)
    cnt = 0
    for i, p in enumerate(pts):
        for j, q in enumerate(pts):
            if i != j and abs(math.hypot(p[0] - q[0], p[1] - q[1])
                              - dmin) < 1e-9:
                cnt += 1
    return cnt / float(len(pts)) * Q(dmin / math.sqrt(2 * n0))


N = 300000
print()
print("symbol error rate, %d symbols per row" % N)
print("set     Es/N0   simulated    union bound  ratio   nearest-nb  ratio")
for name, pts, dbs in (("8-PSK", psk8, (8.0, 12.0, 16.0)),
                       ("16-QAM", qam16, (10.0, 14.0, 18.0))):
    es = energy(pts)
    for db in dbs:
        n0 = es / 10 ** (db / 10)
        sd = math.sqrt(n0 / 2)
        e = 0
        for _ in range(N):
            k = random.randrange(len(pts))
            x = pts[k][0] + random.gauss(0, sd)
            y = pts[k][1] + random.gauss(0, sd)
            best = min(range(len(pts)),
                       key=lambda i: (x - pts[i][0]) ** 2
                       + (y - pts[i][1]) ** 2)
            e += (best != k)
        sim = e / float(N)
        ub = union(pts, n0)
        nn = nn_term(pts, n0)
        print("%-6s  %4.1f    %.4e   %.4e   %.3f   %.4e   %.3f"
              % (name, db, sim, ub, ub / sim, nn, nn / sim))
