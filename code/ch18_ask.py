"""Chapter 18 lab: on-off keying and M-level ASK.

T = 1, fc = 4/T, rectangular pulses, 32 samples per symbol.  The
correlator outputs are Z_c = sum r cos dt and Z_s = sum r sin dt; for white
noise of density N0/2 their noise parts are independent N(0, N0/4) (checked
in part 1).  Standard library only.
"""
import math
import random

random.seed(18)
SPS, FC = 32, 4
DT = 1.0 / SPS
TS = [(k + 0.5) * DT for k in range(SPS)]
C = [math.cos(2 * math.pi * FC * t) for t in TS]
S = [math.sin(2 * math.pi * FC * t) for t in TS]


def Q(x):
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def Qinv(p):
    lo, hi = 0.0, 10.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if Q(mid) > p:
            lo = mid
        else:
            hi = mid
    return lo


def db(x):
    return 10 * math.log10(x)


# ---- 1. the correlator noise is N(0, N0/4), independent ----------------
N0 = 0.5
sig = math.sqrt(N0 / 2 * SPS)
nc, ns = [], []
for _ in range(20000):
    a = b = 0.0
    for c, s in zip(C, S):
        w = random.gauss(0.0, sig)
        a += w * c
        b += w * s
    nc.append(a * DT)
    ns.append(b * DT)
vc = sum(v * v for v in nc) / len(nc)
vs = sum(v * v for v in ns) / len(ns)
cc = sum(u * v for u, v in zip(nc, ns)) / len(nc) / math.sqrt(vc * vs)
print("sample-level noise, N0 = %.2f: variance of Z_c %.4f, of Z_s %.4f,"
      % (N0, vc, vs))
print("N0/4 = %.4f, correlation of Z_c and Z_s %.4f" % (N0 / 4, cc))

# ---- 2. OOK: coherent and envelope detection ---------------------------
# Eb = 1 (average), so the energy of a '1' is 2 and the amplitude A = 2.
print()
nb = 100000
print("OOK, %d bits per row; s = b A cos(2 pi fc t + phase), Eb = 1" % nb)
print("Eb/N0   coherent BER   Q(sqrt(Eb/N0))   (c-th)/std   "
      "envelope BER  (thr 0.5)   best thr   BER      penalty")
for edb in (4.0, 7.0, 10.0):
    n0 = 1.0 / 10 ** (edb / 10)
    sd = math.sqrt(n0 / 4)
    thr_list = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
    ec = 0
    en = {t: 0 for t in thr_list}
    for _ in range(nb):
        b = random.choice((0, 1))
        ph = random.uniform(0, 2 * math.pi)
        zc = random.gauss(0, sd)
        zs = random.gauss(0, sd)
        # coherent: carrier phase known, mean of Z is b (A/2 = 1)
        if (b + zc > 0.5) != (b == 1):
            ec += 1
        # envelope: phase unknown, mean of (Zc, Zs) = b (cos ph, sin ph)
        r = math.hypot(b * math.cos(ph) + zc, b * math.sin(ph) + zs)
        for t in thr_list:
            if (r > t) != (b == 1):
                en[t] += 1
    th = Q(math.sqrt(10 ** (edb / 10)))
    ber = ec / nb
    sdv = math.sqrt(th * (1 - th) / nb)
    bt = min(thr_list, key=lambda t: en[t])
    print("%4.1f dB   %.3e      %.3e         %5.2f        %.3e"
          "              %.2f       %.3e  %.2f dB"
          % (edb, ber, th, (ber - th) / sdv, en[0.50] / nb, bt, en[bt] / nb,
             edb - db(Qinv(en[bt] / nb) ** 2)))
print("(the best threshold is picked on the same data, so its BER is a "
      "little optimistic)")

# ---- 3. unipolar four-level ASK --------------------------------------
M = 4
levels = list(range(M))
Es_over_Ed = (M - 1) * (2 * M - 1) / 6.0
Ed = 2.0 / Es_over_Ed                               # Eb = Es/2 = 1
mu = math.sqrt(Ed / 2)                              # step in the Z domain
print()
print("four-level unipolar ASK: levels 0,1,2,3; Es = %.2f Ed, Eb = Es/2"
      % Es_over_Ed)
print("Eb/N0   SER measured   2(M-1)/M Q(sqrt(Ed/2N0))   (meas-th)/std"
      "   bipolar 4-PAM SER")
ns_ = 300000
for edb in (10.0, 12.0, 14.0):
    n0 = 1.0 / 10 ** (edb / 10)
    sd = math.sqrt(n0 / 4)
    err = 0
    for _ in range(ns_):
        k = random.randrange(M)
        z = k * mu + random.gauss(0, sd)
        dec = min(M - 1, max(0, int(math.floor(z / mu + 0.5))))
        if dec != k:
            err += 1
    th = 2 * (M - 1) / M * Q(math.sqrt(Ed / (2 * n0)))
    ser = err / ns_
    sdv = math.sqrt(th * (1 - th) / ns_)
    pam = 2 * (M - 1) / M * Q(math.sqrt(6 * math.log2(M) / (M * M - 1)
                                        * 10 ** (edb / 10)))
    print("%4.1f dB  %.4e       %.4e                  %5.2f           %.3e"
          % (edb, ser, th, (ser - th) / sdv, pam))
print("argument^2 / (Eb/N0): unipolar %.4f, bipolar %.4f, ratio %.3f = %.2f dB"
      % (Ed / 2, 6 * 2 / 15.0, 6 * 2 / 15.0 / (Ed / 2),
         db(6 * 2 / 15.0 / (Ed / 2))))

# ---- 4. the carrier line -----------------------------------------------
print()
print("fraction of the transmitted power in the carrier line = "
      "(E a)^2 / E a^2")
for name, lv in (("OOK a in {0,1}", [0, 1]), ("4-ASK a in {0,1,2,3}",
                                              [0, 1, 2, 3]),
                 ("BPSK a in {-1,+1}", [-1, 1])):
    seq = [random.choice(lv) for _ in range(200000)]
    m = sum(seq) / len(seq)
    m2 = sum(v * v for v in seq) / len(seq)
    mean = sum(lv) / len(lv)
    msq = sum(v * v for v in lv) / len(lv)
    print("%-22s measured %.4f   exact %.4f" % (name, m * m / m2,
                                                mean * mean / msq))

# ---- 5. sensitivity to the received amplitude -------------------------
print()
print("OOK threshold fixed at its nominal value; received amplitude "
      "times g; Eb/N0 = 10 dB")
n0 = 1.0 / 10 ** (10.0 / 10)
sd = math.sqrt(n0 / 4)
nb = 200000
print("g      OOK BER measured   OOK theory     BPSK BER measured   BPSK theory")
for g in (1.0, 0.8, 0.6):
    eo = eb_ = 0
    for _ in range(nb):
        b = random.choice((0, 1))
        if (g * b + random.gauss(0, sd) > 0.5) != (b == 1):
            eo += 1
        a = random.choice((-1.0, 1.0))
        if (g * a * math.sqrt(2) / 2 + random.gauss(0, sd)) * a < 0:
            eb_ += 1
    tho = 0.5 * Q(0.5 / sd) + 0.5 * Q((g - 0.5) / sd)
    thb = Q(g * math.sqrt(2) / 2 / sd)
    print("%.1f    %.3e          %.3e      %.3e           %.3e"
          % (g, eo / nb, tho, eb_ / nb, thb))

# ---- 6. theory curves for the figure of the chapter --------------------
import os

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                   "figures")
os.makedirs(FIG, exist_ok=True)
with open(os.path.join(FIG, "ask_ber.dat"), "w") as fh:
    fh.write("db bpsk ook pam4 ask4\n")
    for i in range(0, 65):
        d = 0.25 * i
        x = 10 ** (d / 10)
        fh.write("%.2f %.4e %.4e %.4e %.4e\n" % (
            d, Q(math.sqrt(2 * x)), Q(math.sqrt(x)),
            1.5 * Q(math.sqrt(0.8 * x)), 1.5 * Q(math.sqrt(x / 3.5))))
print()
print("wrote figures/ask_ber.dat (BPSK, OOK, 4-PAM, unipolar 4-ASK)")
