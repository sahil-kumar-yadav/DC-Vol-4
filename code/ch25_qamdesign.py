"""Chapter 25 lab: non-square QAM and hexagonal constellations.

All constellations have minimum distance d = 2 and are shifted to zero
mean.  Es is the average energy.  Standard library only.
"""
import math
import random

random.seed(25)


def Q(x):
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def square(M):
    r = int(round(math.sqrt(M)))
    lev = [2 * i - (r - 1) for i in range(r)]
    return [(x, y) for x in lev for y in lev]


def rect(nx, ny):
    lx = [2 * i - (nx - 1) for i in range(nx)]
    ly = [2 * i - (ny - 1) for i in range(ny)]
    return [(x, y) for x in lx for y in ly]


def cross(n, cut):
    """n x n grid with a cut x cut block removed at each corner."""
    pts = rect(n, n)
    top = n - 1
    out = []
    for (x, y) in pts:
        ix, iy = (x + top) // 2, (y + top) // 2
        cx = ix < cut or ix >= n - cut
        cy = iy < cut or iy >= n - cut
        if not (cx and cy):
            out.append((x, y))
    return out


def energy(p):
    return sum(x * x + y * y for x, y in p) / len(p)


def peak(p):
    return max(x * x + y * y for x, y in p)


def mindist(p):
    return min(math.hypot(a[0] - b[0], a[1] - b[1])
               for i, a in enumerate(p) for b in p[i + 1:])


def mean_neighbours(p):
    cnt = 0
    for i, a in enumerate(p):
        for j, b in enumerate(p):
            if i != j and abs(math.hypot(a[0] - b[0], a[1] - b[1]) - 2) < 1e-6:
                cnt += 1
    return cnt / float(len(p))


# ---- 1. cross versus rectangular ---------------------------------------
print("size  shape           M    Es      peak/Es   min dist  neighbours")
for name, p in (("square 16", square(16)), ("rect 4x8", rect(4, 8)),
                ("cross 6x6-4", cross(6, 1)), ("square 64", square(64)),
                ("rect 8x16", rect(8, 16)),
                ("cross 12x12-16", cross(12, 2))):
    es = energy(p)
    print("%-15s %4d  %7.2f  %6.3f    %.3f     %.3f"
          % (name, len(p), es, peak(p) / es, mindist(p),
             mean_neighbours(p)))
e32r = energy(rect(4, 8))
e32c = energy(cross(6, 1))
e128r = energy(rect(8, 16))
e128c = energy(cross(12, 2))
print("saving of cross over rectangle: 32 points %.2f dB, 128 points "
      "%.2f dB" % (10 * math.log10(e32r / e32c),
                   10 * math.log10(e128r / e128c)))

# ---- 2. error rate of 32-QAM cross -------------------------------------
N = 200000
pts = cross(6, 1)
es = energy(pts)
nbar = mean_neighbours(pts)
print()
print("cross 32-QAM, Es = %.1f, average neighbours %.4f, %d symbols"
      % (es, nbar, N))
print("Es/N0    SER measured   Nbar Q(sqrt(d^2/2N0))   ratio")
for db in (12.0, 15.0, 18.0):
    n0 = es / 10 ** (db / 10)
    sd = math.sqrt(n0 / 2)
    err = 0
    for _ in range(N):
        s = random.choice(pts)
        x = s[0] + random.gauss(0, sd)
        y = s[1] + random.gauss(0, sd)
        best = min(pts, key=lambda q: (q[0] - x) ** 2 + (q[1] - y) ** 2)
        if best != s:
            err += 1
    th = nbar * Q(math.sqrt(4.0 / (2 * n0)))
    print("%.0f dB    %.4e     %.4e            %.3f"
          % (db, err / float(N), th, err / float(N) / th))

# ---- 3. hexagonal packing ----------------------------------------------
print()
print("lattices with d = 2, the M points nearest a centre, mean removed")
print("M     Es square  Es circ-sq  Es hex   hex vs square  hex vs circ-sq")
hx = [(2 * i + j, math.sqrt(3) * j) for i in range(-30, 31)
      for j in range(-30, 31)]
sq = [(2 * i, 2 * j) for i in range(-30, 31) for j in range(-30, 31)]


def best_energy(lat, M, centres):
    best = None
    for cx, cy in centres:
        sel = sorted(lat, key=lambda p: (p[0] - cx) ** 2
                     + (p[1] - cy) ** 2)[:M]
        mx = sum(p[0] for p in sel) / M
        my = sum(p[1] for p in sel) / M
        e = sum((p[0] - mx) ** 2 + (p[1] - my) ** 2 for p in sel) / M
        if best is None or e < best:
            best = e
    return best


hc = ((0, 0), (1, 0), (0.5, math.sqrt(3) / 2), (1.0, math.sqrt(3) / 3))
sc = ((0, 0), (1, 1), (1, 0), (0.1, 0.05))
for M in (16, 64, 256):
    es_sq = energy(square(M))
    es_cs = best_energy(sq, M, sc)
    es_hx = best_energy(hx, M, hc)
    print("%-5d %8.3f   %8.3f   %8.3f   %.3f dB       %.3f dB"
          % (M, es_sq, es_cs, es_hx, 10 * math.log10(es_sq / es_hx),
             10 * math.log10(es_cs / es_hx)))
print("asymptotic density gain of hexagonal over square: %.3f dB"
      % (10 * math.log10(2 / math.sqrt(3))))
print("square-QAM energy growth, 16 to 256 points: %.2f dB"
      % (10 * math.log10(energy(square(256)) / energy(square(16)))))

# ---- 4. data for the figure --------------------------------------------
import os
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
with open(os.path.join(FIG, "cross32.dat"), "w") as fh:
    fh.write("x y\n")
    for x, y in pts:
        fh.write("%d %d\n" % (x, y))
with open(os.path.join(FIG, "rect32.dat"), "w") as fh:
    fh.write("x y\n")
    for x, y in rect(4, 8):
        fh.write("%d %d\n" % (x, y))
print()
print("wrote figures/cross32.dat and figures/rect32.dat")
