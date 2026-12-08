"""Chapter 19 lab: binary and M-ary frequency-shift keying.

T = 1.  Standard library only.  Parts 2-4 work in signal space; part 1
checks the signal-space geometry on sampled waveforms.
"""
import math
import random

random.seed(19)


def Q(x):
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def Qinv(p):
    lo, hi = 0.0, 12.0
    for _ in range(90):
        mid = (lo + hi) / 2
        if Q(mid) > p:
            lo = mid
        else:
            hi = mid
    return lo


# ---- 1. correlation of two tones ---------------------------------------
N = 8192
FC = 16
print("tones cos(2 pi f t + phase) on [0,T], f1 = 16/T, f2 = f1 + df")
print("df*T    rho (phase 0)   sin(2 pi dfT)/(2 pi dfT)   max |rho| over "
      "relative phase")


def rho(dfT, phi):
    acc = e1 = e2 = 0.0
    for k in range(N):
        t = (k + 0.5) / N
        a = math.cos(2 * math.pi * FC * t)
        b = math.cos(2 * math.pi * (FC + dfT) * t + phi)
        acc += a * b
        e1 += a * a
        e2 += b * b
    return acc / math.sqrt(e1 * e2)


for dfT in (0.0, 0.25, 0.5, 0.715, 1.0, 1.5):
    r0 = rho(dfT, 0.0)
    th = 1.0 if dfT == 0 else math.sin(2 * math.pi * dfT) / (2 * math.pi * dfT)
    mx = max(abs(rho(dfT, 2 * math.pi * i / 24)) for i in range(24))
    print("%.3f   %+.5f        %+.5f                    %.5f"
          % (dfT, r0, th, mx))

# smallest rho
best = min(range(1, 2000), key=lambda i: math.sin(2 * math.pi * i / 1000.0)
           / (2 * math.pi * i / 1000.0))
x = best / 1000.0
print("minimum of sin(2 pi x)/(2 pi x): %.4f at x = %.3f"
      % (math.sin(2 * math.pi * x) / (2 * math.pi * x), x))

# ---- 2. coherent binary FSK in signal space ----------------------------
print()
nb = 400000
print("coherent binary FSK, %d bits; Pe = Q(sqrt(Eb (1-rho)/N0))" % nb)
print("rho       Eb/N0    BER measured   theory      (meas-th)/std")
for rh in (0.0, -0.2172):
    for edb in (6.0, 8.0):
        eb = 10 ** (edb / 10)           # Eb = Eb/N0 with N0 = 1
        s1 = (math.sqrt(eb), 0.0)
        s2 = (rh * math.sqrt(eb), math.sqrt(1 - rh * rh) * math.sqrt(eb))
        sd = math.sqrt(0.5)
        err = 0
        for _ in range(nb):
            tx = s1 if random.random() < 0.5 else s2
            r = (tx[0] + random.gauss(0, sd), tx[1] + random.gauss(0, sd))
            d1 = (r[0] - s1[0]) ** 2 + (r[1] - s1[1]) ** 2
            d2 = (r[0] - s2[0]) ** 2 + (r[1] - s2[1]) ** 2
            rx = s1 if d1 < d2 else s2
            if rx is not tx:
                err += 1
        th = Q(math.sqrt(eb * (1 - rh)))
        ber = err / nb
        s = math.sqrt(th * (1 - th) / nb)
        print("%+.4f   %.0f dB    %.4e     %.4e   %5.2f"
              % (rh, edb, ber, th, (ber - th) / s))
print("gain of rho = -0.2172 over rho = 0: %.2f dB"
      % (10 * math.log10(1.2172)))

# ---- 3. non-coherent binary FSK ----------------------------------------
print()
print("non-coherent binary orthogonal FSK, %d bits, random carrier phase" % nb)
print("Eb/N0    BER measured   (1/2) exp(-Eb/2N0)   (meas-th)/std   "
      "coherent Q(sqrt(Eb/N0))")
for edb in (4.0, 8.0, 12.0):
    eb = 10 ** (edb / 10)
    sd = math.sqrt(0.5)
    err = 0
    for _ in range(nb):
        ph = random.uniform(0, 2 * math.pi)
        sig = (math.sqrt(eb) * math.cos(ph), math.sqrt(eb) * math.sin(ph))
        e1 = (sig[0] + random.gauss(0, sd)) ** 2 \
            + (sig[1] + random.gauss(0, sd)) ** 2
        e2 = random.gauss(0, sd) ** 2 + random.gauss(0, sd) ** 2
        if e2 > e1:
            err += 1
    th = 0.5 * math.exp(-eb / 2)
    ber = err / nb
    s = math.sqrt(th * (1 - th) / nb)
    print("%4.1f dB  %.4e     %.4e          %5.2f           %.4e"
          % (edb, ber, th, (ber - th) / s, Q(math.sqrt(eb))))

# ---- 4. M-ary orthogonal FSK -------------------------------------------
print()
ns = 200000
print("coherent orthogonal M-FSK, M = 4, %d symbols, natural binary labels" % ns)
print("Es/N0    SER measured   (M-1)Q(sqrt(Es/N0))   BER/SER   M/(2(M-1))")
for edb in (4.0, 6.0, 8.0):
    es = 10 ** (edb / 10)
    sd = math.sqrt(0.5)
    M = 4
    se = be = 0
    for _ in range(ns):
        m = random.randrange(M)
        z = [random.gauss(0, sd) for _ in range(M)]
        z[m] += math.sqrt(es)
        d = max(range(M), key=lambda i: z[i])
        if d != m:
            se += 1
            be += bin(d ^ m).count("1")
    bound = (M - 1) * Q(math.sqrt(es))
    print("%4.1f dB  %.4e     %.4e            %.4f    %.4f"
          % (edb, se / ns, bound, be / 2.0 / se, M / (2.0 * (M - 1))))

print()
print("Eb/N0 needed for SER = 1e-5 (union bound), and bandwidth, M-FSK")
print("M    bits  Eb/N0 (dB)   min bandwidth M/(2T)   bits/s/Hz")
for M in (2, 4, 8, 16, 32):
    k = math.log2(M)
    lo, hi = 0.1, 400.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if (M - 1) * Q(math.sqrt(k * mid)) > 1e-5:
            lo = mid
        else:
            hi = mid
    print("%-4d %-5d %8.2f      %8.1f /T             %.3f"
          % (M, k, 10 * math.log10(hi), M / 2.0, k / (M / 2.0)))
