"""Chapter 3 lab: the analog-to-digital converter as a system.

(1) successive-approximation (SAR) conversion, (2) oversampling and
quantisation noise, (3) aperture jitter.  Standard library only.
"""
import math
import random

random.seed(3)


# ---- 1. successive-approximation conversion ----------------------------
def sar(x, bits, vref):
    """Binary search for the code of x in [0, vref).  Returns code, trace."""
    code, trace = 0, []
    lsb = vref / 2 ** bits
    for i in range(bits - 1, -1, -1):
        trial = code | (1 << i)
        keep = x >= trial * lsb
        trace.append((trial * lsb, keep))
        if keep:
            code = trial
    return code, trace


code, trace = sar(0.7, 4, 1.0)
print("SAR, x = 0.7 V, b = 4, Vref = 1 V (LSB = %.4f V)" % (1.0 / 16))
for k, (thr, keep) in enumerate(trace, 1):
    print("  comparison %d: x >= %.4f V ? %s" % (k, thr, "yes" if keep else "no"))
print("  code = %s = %d" % (format(code, "04b"), code))
bad = 0
for _ in range(100000):
    v = random.random()
    c, _t = sar(v, 10, 1.0)
    if c != int(v * 1024):
        bad += 1
print("100000 random inputs, b = 10: SAR code differs from floor(x/LSB) "
      "in %d cases; comparisons per conversion = 10" % bad)

print("\nb   LSB for 2 V range (V)   ideal SQNR 6.02b+1.76 (dB)")
for b in (8, 10, 12, 16):
    print("%-3d %-23.6f %.2f" % (b, 2.0 / 2 ** b, 6.02 * b + 1.76))


# ---- 2. oversampling ---------------------------------------------------
def lowpass(fc_over_fs, taps=255):
    """Hamming-windowed sinc low-pass FIR, cut-off fc/fs (cycles/sample)."""
    mid = taps // 2
    h = []
    for k in range(taps):
        n = k - mid
        s = 2 * fc_over_fs if n == 0 else math.sin(2 * math.pi * fc_over_fs * n) / (math.pi * n)
        w = 0.54 - 0.46 * math.cos(2 * math.pi * k / (taps - 1))
        h.append(s * w)
    g = sum(h)
    return [v / g for v in h]


def quantise(v, b):
    levels = 2 ** b
    m = min(max(int(math.floor((v + 1) * levels / 2)), 0), levels - 1)
    return -1 + (m + 0.5) * 2 / levels


print("\nOversampling: signal band B = 1 (arbitrary units), 8-bit quantiser")
print("OSR   fs/B  total error power   in-band error power   "
      "reduction (dB)  10log10(OSR)")
b_bits = 8
for osr in (1, 2, 4, 8, 16):
    fs = 2.0 * osr
    n_tot = 6000
    sig = []
    for n in range(n_tot):
        t = n / fs
        sig.append(0.5 * math.sin(2 * math.pi * 0.31 * t + 0.3)
                   + 0.3 * math.sin(2 * math.pi * 0.77 * t + 1.1)
                   + 0.1 * math.sin(2 * math.pi * 0.53 * t + 2.0))
    err = [quantise(v, b_bits) - v for v in sig]
    p_tot = sum(e * e for e in err) / n_tot
    if osr == 1:
        p_band = p_tot
    else:
        h = lowpass(1.0 / fs)
        half = len(h) // 2
        filt = [sum(h[k] * err[n - half + k] for k in range(len(h)))
                for n in range(half, n_tot - half)]
        p_band = sum(e * e for e in filt) / len(filt)
    print("%-5d %-5.0f %-19.3e %-21.3e %-15.2f %.2f"
          % (osr, fs, p_tot, p_band, 10 * math.log10(p_tot / p_band),
             10 * math.log10(osr)))

# ---- 3. aperture jitter ------------------------------------------------
print("\nAperture jitter: sine, rms jitter 10 ps, 200000 samples")
print("f_in (MHz)   SNR measured (dB)   theory -20log10(2 pi f sigma_t)  ENOB")
sigma_t = 10e-12
for f_in in (1e6, 10e6, 100e6):
    n_s = 200000
    p_sig = p_err = 0.0
    for n in range(n_s):
        t = n * 1.0e-7 * 0.123456789          # irrational-ish spacing
        dt = random.gauss(0.0, sigma_t)
        ideal = math.sin(2 * math.pi * f_in * t)
        real = math.sin(2 * math.pi * f_in * (t + dt))
        p_sig += ideal * ideal
        p_err += (real - ideal) ** 2
    snr = 10 * math.log10(p_sig / p_err)
    th = -20 * math.log10(2 * math.pi * f_in * sigma_t)
    print("%-12.0f %-19.2f %-32.2f %.2f" % (f_in / 1e6, snr, th, (th - 1.76) / 6.02))
