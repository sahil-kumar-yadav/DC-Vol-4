"""Chapter 39 lab: energy per symbol and energy per bit.

Complex-envelope symbols a_n are sent with a pulse g(t) of length T on a
carrier: x(t) = Re{ sum a_n g(t - nT) exp(j 2 pi fc t) }. The lab
measures the energy of the real passband waveform from its samples and
compares it with Es = E[|a|^2] Eg / 2 and Eb = Es / k.
Standard library only.
"""
import math
import random

random.seed(39)

T = 1.0
FC = 10.0            # carrier frequency (cycles per T)
SPS = 80             # samples per symbol; dt = T / SPS
DT = T / SPS
NSYM = 4000


def pulses():
    t = [(i + 0.5) * DT for i in range(SPS)]
    return (("rectangular", [1.0 for _ in t]),
            ("half-sine", [math.sin(math.pi * x / T) for x in t]),
            ("Hann", [0.5 * (1 - math.cos(2 * math.pi * x / T)) for x in t]))


def constellation(name):
    if name == "BPSK":
        return [complex(-1, 0), complex(1, 0)], 1
    if name == "QPSK":
        return [complex(a, b) for a in (-1, 1) for b in (-1, 1)], 2
    return [complex(a, b) for a in (-3, -1, 1, 3) for b in (-3, -1, 1, 3)], 4


print("%d symbols, T = 1, fc = %.0f/T, %d samples per symbol" % (NSYM, FC,
                                                                SPS))
print("pulse         Eg exact    Eg from samples")
EXACT = {"rectangular": 1.0, "half-sine": 0.5, "Hann": 0.375}
for pname, g in pulses():
    eg = sum(x * x for x in g) * DT
    print("%-12s  %.6f    %.6f" % (pname, EXACT[pname], eg))

print()
print("modulation  pulse        E|a|^2   Es (formula)  Es (measured)  "
      "Eb=Es/k   Eb measured   ratio meas/formula")
for mname in ("BPSK", "QPSK", "16-QAM"):
    pts, k = constellation(mname)
    mean_a2 = sum(abs(p) ** 2 for p in pts) / len(pts)
    for pname, g in pulses():
        eg = sum(x * x for x in g) * DT
        es_f = mean_a2 * eg / 2.0
        tot = 0.0
        for n in range(NSYM):
            a = random.choice(pts)
            for i in range(SPS):
                t = n * T + (i + 0.5) * DT
                x = (a * g[i] * complex(math.cos(2 * math.pi * FC * t),
                                        math.sin(2 * math.pi * FC * t))).real
                tot += x * x * DT
        es_m = tot / NSYM
        print("%-10s  %-12s %.2f     %.5f       %.5f        %.5f   "
              "%.5f      %.5f" % (mname, pname, mean_a2, es_f, es_m,
                                  es_f / k, es_m / k, es_m / es_f))

print()
print("Es/Eb for the three schemes (formula): %s" % ", ".join(
    "%s %d (%.2f dB)" % (m, constellation(m)[1],
                         10 * math.log10(constellation(m)[1]))
    for m in ("BPSK", "QPSK", "16-QAM")))
