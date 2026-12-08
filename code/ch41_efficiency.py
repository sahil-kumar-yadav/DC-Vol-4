"""Chapter 41 lab: bandwidth efficiency against power efficiency.

For each scheme: bandwidth efficiency eta = Rb / B (bit/s/Hz) and the
Eb/N0 needed for a bit error rate of 1e-5. Linear modulations use a
raised-cosine pulse with roll-off 0.25, B = (1 + alpha) Rs. Coherent
orthogonal FSK uses the minimum tone spacing, B = M / (2 Ts). The
Shannon value (2^eta - 1)/eta is the smallest Eb/N0 at that eta that any
scheme can need (derived in Chapter 42). Writes figures/eff_*.dat.
Standard library only.
"""
import math
import os

ALPHA = 0.25
TARGET = 1e-5


def Q(x):
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def ps_qam(m, esn0):
    q = Q(math.sqrt(3.0 * esn0 / (m - 1)))
    p = 2 * (1 - 1 / math.sqrt(m)) * q
    return 1 - (1 - p) ** 2


def ps_psk(m, esn0):
    """Craig's integral, Simpson with 2000 intervals."""
    n = 2000
    hi = math.pi - math.pi / m
    h = hi / n
    s = 0.0
    for i in range(n + 1):
        th = i * h
        if th == 0.0:
            f = 0.0
        else:
            f = math.exp(-esn0 * math.sin(math.pi / m) ** 2
                         / math.sin(th) ** 2)
        s += f * (1 if i in (0, n) else (4 if i % 2 else 2))
    return s * h / 3 / math.pi


def ps_orth(m, esn0):
    a = math.sqrt(2 * esn0)
    lo, hi, n = a - 9.0, a + 9.0, 4000
    h = (hi - lo) / n
    tot = 0.0
    for i in range(n + 1):
        x = lo + i * h
        f = (math.exp(-0.5 * (x - a) ** 2) / math.sqrt(2 * math.pi)
             * (1 - Q(x)) ** (m - 1))
        tot += f * (1 if i in (0, n) else (4 if i % 2 else 2))
    return 1 - tot * h / 3


def need(pb_of_ebn0):
    lo, hi = -2.0, 30.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if pb_of_ebn0(10 ** (mid / 10)) > TARGET:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def shannon(eta):
    return 10 * math.log10((2 ** eta - 1) / eta)


rows = []
rows.append(("BPSK", 1, 1 / (1 + ALPHA),
             need(lambda e: Q(math.sqrt(2 * e)))))
rows.append(("QPSK", 2, 2 / (1 + ALPHA),
             need(lambda e: Q(math.sqrt(2 * e)))))
rows.append(("8-PSK", 3, 3 / (1 + ALPHA),
             need(lambda e: ps_psk(8, 3 * e) / 3)))
for m in (16, 64, 256):
    k = int(math.log2(m))
    rows.append(("%d-QAM" % m, k, k / (1 + ALPHA),
                 need(lambda e, m=m, k=k: ps_qam(m, k * e) / k)))

print("Linear modulation, raised cosine alpha = %.2f, Pb = %.0e (Gray, "
      "Pb = Ps/k)" % (ALPHA, TARGET))
print("scheme    k  eta (bit/s/Hz)  Eb/N0 needed (dB)  Shannon at eta (dB)"
      "  gap (dB)")
for name, k, eta, e in rows:
    print("%-8s  %d  %.3f           %7.3f            %7.3f            "
          "%6.3f" % (name, k, eta, e, shannon(eta), e - shannon(eta)))

frows = []
for k in range(1, 7):
    m = 2 ** k
    e = need(lambda e, m=m, k=k: ps_orth(m, k * e) * (m / 2.0) / (m - 1))
    frows.append((m, k, 2.0 * k / m, e))
print()
print("Coherent orthogonal FSK, minimum tone spacing, B = M/(2 Ts)")
print("M    k  eta (bit/s/Hz)  Eb/N0 needed (dB)  Shannon at eta (dB)"
      "  gap (dB)")
for m, k, eta, e in frows:
    print("%-4d %d  %.4f          %7.3f            %7.3f            "
          "%6.3f" % (m, k, eta, e, shannon(eta), e - shannon(eta)))

print()
eta_msk = 1 / 1.182
e_msk = need(lambda e: Q(math.sqrt(2 * e)))
print("MSK: 99%% bandwidth 1.182/T from Chapter 28 -> eta = %.3f, "
      "Eb/N0 = %.3f dB, Shannon %.3f dB" % (eta_msk, e_msk, shannon(eta_msk)))

here = os.path.dirname(os.path.abspath(__file__))
fig = os.path.join(here, "..", "figures")
with open(os.path.join(fig, "eff_linear.dat"), "w") as f:
    f.write("eta ebn0\n")
    for name, k, eta, e in rows:
        f.write("%.4f %.4f\n" % (eta, e))
with open(os.path.join(fig, "eff_fsk.dat"), "w") as f:
    f.write("eta ebn0\n")
    for m, k, eta, e in frows:
        f.write("%.5f %.4f\n" % (eta, e))
with open(os.path.join(fig, "eff_cap.dat"), "w") as f:
    f.write("eta ebn0\n")
    eta = 0.02
    while eta < 8.0:
        f.write("%.5f %.4f\n" % (eta, shannon(eta)))
        eta *= 1.06
