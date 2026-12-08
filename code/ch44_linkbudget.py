"""Chapter 44 lab: link budget of a digital link.

Free-space propagation, Eb/N0 at the receiver from the transmit power,
antenna gains, losses, noise temperature and bit rate; margin against
the Eb/N0 required for a bit error rate of 1e-5. The three links are
made-up examples with assumed numbers. Standard library only.
"""
import math
import random

random.seed(44)
K_BOLTZ = 1.380649e-23
C_LIGHT = 299792458.0


def Q(x):
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def db(x):
    return 10 * math.log10(x)


def fspl_db(d_m, f_hz):
    lam = C_LIGHT / f_hz
    return db((4 * math.pi * d_m / lam) ** 2)


def need_qam(m):
    k = int(math.log2(m))
    lo, hi = 0.0, 30.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        e = 10 ** (mid / 10)
        if m == 2:
            pb = Q(math.sqrt(2 * e))
        else:
            q = Q(math.sqrt(3.0 * k * e / (m - 1)))
            p = 2 * (1 - 1 / math.sqrt(m)) * q
            pb = (1 - (1 - p) ** 2) / k
        if pb > 1e-5:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# 1. free-space loss: formula against the engineering shortcut
print("1. Free-space loss: 20 log10(4 pi d f / c) against "
      "32.44 + 20 log10(d_km) + 20 log10(f_MHz)")
print("d          f           exact (dB)   shortcut (dB)")
for d, f in ((50.0, 2.4e9), (30e3, 6e9), (35786e3, 12e9)):
    sc = 32.44 + 20 * math.log10(d / 1e3) + 20 * math.log10(f / 1e6)
    print("%-10.0f %-10.2e  %8.3f     %8.3f" % (d, f, fspl_db(d, f), sc))
print("k = 1.380649e-23 J/K = %.2f dBW/K/Hz" % db(K_BOLTZ))

links = (
    # name, f, d, Pt_W, Gt_dB, Gr_dB, other loss dB, T_sys K, Rb, M
    ("Indoor wireless", 2.4e9, 50.0, 0.1, 2.0, 2.0, 30.0, 290 * 3.98,
     24e6, 16),
    ("Terrestrial microwave", 6e9, 50e3, 0.1, 30.0, 30.0, 3.0,
     290 * 2.51, 20e6, 4),
    ("Geostationary downlink", 12e9, 35786e3, 20.0, 30.0, 40.0, 2.0,
     150.0, 10e6, 4),
)
print()
print("2. Link budgets")
res = []
for name, f, d, pt, gt, gr, lo, ts, rb, m in links:
    fs = fspl_db(d, f)
    pr = db(pt) + gt + gr - fs - lo
    n0 = db(K_BOLTZ * ts)
    ebn0 = pr - db(rb) - n0
    # direct linear computation
    lin = (pt * 10 ** (gt / 10) * 10 ** (gr / 10)
           / (10 ** (fs / 10) * 10 ** (lo / 10))) / (rb * K_BOLTZ * ts)
    req = need_qam(m)
    res.append((name, ebn0, req, m))
    print("%s: f = %.2e Hz, d = %.0f m, %d-QAM, Rb = %.3g bit/s"
          % (name, f, d, m, rb))
    print("  Pt %.1f dBW + Gt %.1f + Gr %.1f - FSPL %.2f - other %.1f = Pr "
          "%.2f dBW" % (db(pt), gt, gr, fs, lo, pr))
    print("  N0 = k T = %.2f dBW/Hz (T = %.0f K); Rb = %.2f dB(bit/s)"
          % (n0, ts, db(rb)))
    print("  Eb/N0 = %.2f dB (linear check %.2f dB); required %.2f dB; "
          "margin %.2f dB" % (ebn0, db(lin), req, ebn0 - req))

print()
print("3. Range at zero margin (all else fixed): distance grows by "
      "10^(margin/20)")
for (name, f, d, pt, gt, gr, lo, ts, rb, m), (_, ebn0, req, _) in zip(
        links, res):
    d0 = d * 10 ** ((ebn0 - req) / 20)
    print("%-24s %.4g m -> %.4g m (check: margin at that range %.3f dB)"
          % (name, d, d0, (ebn0 - 20 * math.log10(d0 / d)) - req))

print()
print("4. Geostationary downlink with extra loss (for example rain):")
print("   Eb/N0, margin and QPSK bit error rate (formula and simulation)")
name, f, d, pt, gt, gr, lo, ts, rb, m = links[2]
base = res[2][1]
print("extra dB  Eb/N0 dB  margin dB  Pb formula   Pb simulated  z")
n = 400000
for xl in (0.0, 2.0, 4.0, 6.0):
    eb = base - xl
    e = 10 ** (eb / 10)
    th = Q(math.sqrt(2 * e))
    if th > 1e-4:
        sd = math.sqrt(1.0 / (2 * e))
        err = 0
        for _ in range(n):
            a = random.choice((-1.0, 1.0))
            err += ((a + random.gauss(0, sd) > 0) != (a > 0))
        sim = err / float(n)
        z = (sim - th) / math.sqrt(th * (1 - th) / n)
        print("%-8.1f  %7.2f   %7.2f    %.4e   %.4e    %+.2f"
              % (xl, eb, eb - res[2][2], th, sim, z))
    else:
        print("%-8.1f  %7.2f   %7.2f    %.4e   (not simulated)"
              % (xl, eb, eb - res[2][2], th))
