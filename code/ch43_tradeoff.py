"""Chapter 43 lab: the bandwidth-power trade-off.

AWGN channel, C = B log2(1 + P/(N0 B)). Standard library only.
"""
import math

LN2 = math.log(2)

print("1. Fixed power: P/N0 = 1e6 Hz; capacity against bandwidth")
pn0 = 1e6
print("B (MHz)    C (Mbit/s)   eta = C/B    SNR = P/(N0 B) (dB)")
for b in (0.1, 0.5, 1.0, 2.0, 5.0, 20.0, 100.0, 1000.0):
    bh = b * 1e6
    c = bh * math.log2(1 + pn0 / bh)
    print("%-9.1f  %.4f       %.4f      %7.2f" % (b, c / 1e6, c / bh,
                                                10 * math.log10(pn0 / bh)))
print("limit B -> infinity: (P/N0) log2 e = %.4f Mbit/s" % (
    pn0 * math.log2(math.e) / 1e6))

print()
print("2. Smallest Eb/N0 against eta = R/B: (2^eta - 1)/eta")
print("eta     Eb/N0 (dB)    change per +1 bit/s/Hz since previous row (dB)")
prev = None
for eta in (0.01, 1, 2, 3, 4, 5, 6, 8, 10, 12):
    e = 10 * math.log10((2 ** eta - 1) / eta)
    print("%-6.2f  %8.3f      %s" % (eta, e, "-" if prev is None else
                                    "%.3f" % ((e - prev[1]) / (eta - prev[0]))))
    prev = (eta, e)
print("limit eta -> 0: %.3f dB; slope at large eta: 10 log10 2 = %.3f dB "
      "per bit/s/Hz" % (10 * math.log10(LN2), 10 * math.log10(2)))

print()
print("3. Fixed rate R = 1 Mbit/s: power needed against bandwidth")
print("B (MHz)   P/N0 needed (MHz)   relative to B->inf (dB)   "
      "Eb/N0 (dB)")
r = 1e6
pmin = r * LN2
for b in (0.25, 0.5, 1.0, 2.0, 4.0, 10.0, 100.0):
    bh = b * 1e6
    p = bh * (2 ** (r / bh) - 1)
    print("%-8.2f  %-12.4f        %7.3f                   %7.3f"
          % (b, p / 1e6, 10 * math.log10(p / pmin),
             10 * math.log10(p / r)))
print("minimum P/N0 (B -> infinity) = R ln2 = %.4f MHz; Eb/N0 = %.3f dB"
      % (pmin / 1e6, 10 * math.log10(LN2)))

print()
print("4. Consistency: C(B) from section 1 at B = 1 MHz solved back for B")
c = 1e6 * math.log2(1 + 1.0)
lo, hi = 1e3, 1e9
for _ in range(100):
    mid = math.sqrt(lo * hi)
    if mid * math.log2(1 + pn0 / mid) < c:
        lo = mid
    else:
        hi = mid
print("C = %.1f bit/s  ->  B = %.3f Hz" % (c, math.sqrt(lo * hi)))
