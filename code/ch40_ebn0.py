"""Chapter 40 lab: Eb/N0 and Es/N0 in a simulation.

Symbol-rate model after a unit-energy matched filter: the decision
variable is a + n, a from the constellation scaled so that Eb = 1, and n
has variance N0/2 per component, N0 = Eb / (Eb/N0).
1. Calibration check: measured noise variance and Es/N0.
2. The calibration mistake: noise set from Es/N0 instead of Eb/N0.
3. Conversion table. Standard library only.
"""
import math
import random

random.seed(40)


def Q(x):
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def gray(n):
    return n ^ (n >> 1)


def make(name):
    """Constellation with Eb = 1: E|a|^2 = k, labels, k."""
    if name == "BPSK":
        pts = [(-1.0, 0.0), (1.0, 0.0)]
        lab = [0, 1]
        k = 1
    elif name == "QPSK":
        s = 1.0                     # Es = 2 s^2 = 2 -> s = 1
        pts = [(s * x, s * y) for x in (-1, 1) for y in (-1, 1)]
        lab = [2 * (x > 0) + (y > 0) for x, y in pts]
        k = 2
    else:
        lev = (-3, -1, 1, 3)
        sc = math.sqrt(4.0 / 10.0)   # E|a|^2 = 10 sc^2 = 4
        pts = [(sc * x, sc * y) for x in lev for y in lev]
        lab = [gray(ix) * 4 + gray(iy) for ix in range(4) for iy in range(4)]
        k = 4
    return pts, lab, k


def run(name, n0, n):
    pts, lab, k = make(name)
    sd = math.sqrt(n0 / 2)
    sig = 0.0
    nv = 0.0
    be = 0
    for _ in range(n):
        i = random.randrange(len(pts))
        nx, ny = random.gauss(0, sd), random.gauss(0, sd)
        x, y = pts[i][0] + nx, pts[i][1] + ny
        sig += pts[i][0] ** 2 + pts[i][1] ** 2
        nv += nx * nx + ny * ny
        j = min(range(len(pts)), key=lambda m: (x - pts[m][0]) ** 2
                + (y - pts[m][1]) ** 2)
        be += bin(lab[i] ^ lab[j]).count("1")
    return sig / n, nv / (2 * n), be / float(n * k), k


N = 300000
print("1. calibration: Eb = 1, N0 = 1/(Eb/N0), %d symbols per row" % N)
print("scheme   Eb/N0   N0/2      measured var   Es/N0 dB measured  "
      "expected   BER")
for name in ("BPSK", "QPSK", "16-QAM"):
    for db in (4.0, 8.0):
        n0 = 1.0 / 10 ** (db / 10)
        es, var, ber, k = run(name, n0, N)
        print("%-7s  %.0f dB   %.5f   %.5f        %.3f              %.3f"
              "      %.4e" % (name, db, n0 / 2, var, 10 * math.log10(es / n0),
                              db + 10 * math.log10(k), ber))

print()
print("2. calibration mistake: noise set from Es/N0 = 6 dB instead of "
      "Eb/N0 = 6 dB")
print("scheme   BER correct   BER wrong     theory wrong (BPSK/QPSK)")
for name in ("BPSK", "QPSK", "16-QAM"):
    k = make(name)[2]
    n0_ok = 1.0 / 10 ** 0.6
    n0_bad = (k * 1.0) / 10 ** 0.6          # Es = k Eb used as if it were Eb
    ok = run(name, n0_ok, N)[2]
    bad = run(name, n0_bad, N)[2]
    th = ("%.4e" % Q(math.sqrt(2 * 10 ** (0.6) / k))) if k < 4 else "-"
    print("%-7s  %.4e   %.4e   %s" % (name, ok, bad, th))

print()
print("3. Es/N0 = Eb/N0 + 10 log10(k r), r = code rate (r = 1: uncoded)")
print("k   r      10log10(k r)")
for k, r in ((1, 1.0), (2, 1.0), (4, 1.0), (6, 1.0), (2, 0.5), (4, 0.5),
             (6, 0.75)):
    print("%d   %.2f   %6.2f dB" % (k, r, 10 * math.log10(k * r)))
