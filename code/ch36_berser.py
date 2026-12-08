"""Chapter 36 lab: bit error rate against symbol error rate.

Gray and natural bit mappings for 8-PSK and 16-QAM, and random bit
labels on 8 orthogonal signals. Pb/Ps is measured and compared with the
nearest-neighbour value (mean Hamming distance to the nearest
neighbours divided by k). Noise variance N0/2 per axis.
Standard library only.
"""
import math
import random

random.seed(36)


def gray(n):
    return n ^ (n >> 1)


def ham(a, b):
    return bin(a ^ b).count("1")


def run(pts, labels, k, n0, n, cands=None):
    sd = math.sqrt(n0 / 2)
    se = be = 0
    for _ in range(n):
        i = random.randrange(len(pts))
        x = pts[i][0] + random.gauss(0, sd)
        y = pts[i][1] + random.gauss(0, sd)
        j = min(range(len(pts)),
                key=lambda m: (x - pts[m][0]) ** 2 + (y - pts[m][1]) ** 2)
        if j != i:
            se += 1
            be += ham(labels[i], labels[j])
    return se / float(n), be / float(n * k)


def nn_ratio(pts, labels, k):
    dmin = min(math.hypot(p[0] - q[0], p[1] - q[1])
               for i, p in enumerate(pts) for j, q in enumerate(pts)
               if i != j)
    tot = cnt = 0
    for i, p in enumerate(pts):
        for j, q in enumerate(pts):
            if i != j and abs(math.hypot(p[0] - q[0], p[1] - q[1])
                              - dmin) < 1e-9:
                tot += ham(labels[i], labels[j])
                cnt += 1
    return tot / float(cnt) / k


psk8 = [(math.cos(2 * math.pi * m / 8), math.sin(2 * math.pi * m / 8))
        for m in range(8)]
lev = (-3, -1, 1, 3)
qam16 = [(x, y) for x in lev for y in lev]       # index 4*ix + iy


def qam_labels(gray_map):
    lab = []
    for ix in range(4):
        for iy in range(4):
            a = gray(ix) if gray_map else ix
            b = gray(iy) if gray_map else iy
            lab.append(a * 4 + b)
    return lab


N = 400000
print("Pb/Ps, %d symbols per row; nn = nearest-neighbour value" % N)
print("set      mapping   Es/N0   Ps          Pb          Pb/Ps   nn "
      "value   1/k")
cases = (("8-PSK", psk8, 3, 0.15, "Gray", [gray(m) for m in range(8)]),
         ("8-PSK", psk8, 3, 0.15, "natural", list(range(8))),
         ("8-PSK", psk8, 3, 0.07, "Gray", [gray(m) for m in range(8)]),
         ("8-PSK", psk8, 3, 0.07, "natural", list(range(8))),
         ("16-QAM", qam16, 4, 0.5, "Gray", qam_labels(True)),
         ("16-QAM", qam16, 4, 0.5, "natural", qam_labels(False)),
         ("16-QAM", qam16, 4, 0.2, "Gray", qam_labels(True)),
         ("16-QAM", qam16, 4, 0.2, "natural", qam_labels(False)))
for name, pts, k, n0, mp, lab in cases:
    es = sum(x * x + y * y for x, y in pts) / len(pts)
    ps, pb = run(pts, lab, k, n0, N)
    print("%-7s  %-8s  %4.1f   %.4e  %.4e  %.3f   %.3f      %.3f"
          % (name, mp, 10 * math.log10(es / n0), ps, pb, pb / ps,
             nn_ratio(pts, lab, k), 1.0 / k))

# ---- orthogonal signals, M = 8 ----------------------------------------
m = 8
a = math.sqrt(2 * 10 ** (0.4))      # Es/N0 = 4 dB
se = be = 0
for _ in range(N):
    v = [random.gauss(0, 1) for _ in range(m)]
    v[0] += a
    j = max(range(m), key=lambda i: v[i])
    if j != 0:
        se += 1
        be += ham(0, j)
print()
print("8 orthogonal signals, Es/N0 = 4 dB: Ps %.4e, Pb/Ps %.4f, "
      "theory (M/2)/(M-1) = %.4f" % (se / float(N), be / float(se * 3),
                                      (m / 2.0) / (m - 1)))
