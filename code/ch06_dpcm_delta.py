"""Chapter 6 lab: DPCM and delta modulation.  Standard library only."""
import math
import random

random.seed(6)


def uniform_q(v, b, xmax):
    levels = 2 ** b
    delta = 2.0 * xmax / levels
    m = min(max(int(math.floor(v / delta)) + levels // 2, 0), levels - 1)
    return (m - levels // 2 + 0.5) * delta


# ---- 1. a correlated source: x[n] = rho x[n-1] + w[n], variance 1 ------
rho, n = 0.9, 200000
x = [random.gauss(0.0, 1.0)]
for _ in range(n - 1):
    x.append(rho * x[-1] + random.gauss(0.0, math.sqrt(1 - rho ** 2)))
r0 = sum(v * v for v in x) / n
r1 = sum(x[k] * x[k - 1] for k in range(1, n)) / (n - 1)
rho_hat = r1 / r0
print("AR(1) source, rho = %.2f: sigma_x^2 = %.4f, rho_hat = %.4f" % (rho, r0, rho_hat))
print("prediction error variance, predictor a x[n-1]:")
for a in (0.0, 0.5, 0.9, rho_hat, 1.0):
    ve = sum((x[k] - a * x[k - 1]) ** 2 for k in range(1, n)) / (n - 1)
    th = r0 * (1 - 2 * a * rho_hat + a * a)
    print("  a = %.4f  measured %.4f   formula %.4f" % (a, ve, th))
print("prediction gain 1/(1-rho^2) = %.3f = %.2f dB"
      % (1 / (1 - rho ** 2), 10 * math.log10(1 / (1 - rho ** 2))))

# ---- 2. PCM versus closed-loop DPCM, b = 4 -----------------------------
bits = 4
xmax_pcm = 4.0
sig_e = math.sqrt(1 - rho ** 2)
xmax_dpcm = 4.0 * sig_e
a = rho
d_pcm = sum((uniform_q(v, bits, xmax_pcm) - v) ** 2 for v in x) / n
y_prev, d_dp, e_var, q_var = 0.0, 0.0, 0.0, 0.0
y_open_prev, d_open = 0.0, 0.0
x_prev = 0.0
for k in range(n):
    e = x[k] - a * y_prev                       # closed loop: predict from y
    eq = uniform_q(e, bits, xmax_dpcm)
    y = a * y_prev + eq
    d_dp += (y - x[k]) ** 2
    e_var += e * e
    q_var += (eq - e) ** 2
    y_prev = y
    e_open = x[k] - a * x_prev                  # open loop: predict from x
    eq_open = uniform_q(e_open, bits, xmax_dpcm)
    y_open = a * y_open_prev + eq_open          # decoder uses its own output
    d_open += (y_open - x[k]) ** 2
    y_open_prev, x_prev = y_open, x[k]
print("\nb = 4 bits, unit-variance source")
print("PCM  (xmax = %.2f):        SQNR = %.2f dB" % (xmax_pcm, 10 * math.log10(r0 / d_pcm)))
print("DPCM closed loop (xmax_e = %.3f): SQNR = %.2f dB; error variance "
      "of the difference signal %.4f (open-loop value %.4f)"
      % (xmax_dpcm, 10 * math.log10(r0 / (d_dp / n)), e_var / n, 1 - rho ** 2))
print("  y - x equals the quantiser error q: mean square of y-x = %.6f, "
      "of q = %.6f" % (d_dp / n, q_var / n))
print("DPCM open loop:   SQNR = %.2f dB; mean-square error %.6f = %.2f * "
      "quantiser noise %.6f (theory 1/(1-a^2) = %.2f)"
      % (10 * math.log10(r0 / (d_open / n)), d_open / n,
         (d_open / n) / (q_var / n), q_var / n, 1 / (1 - a * a)))
print("measured DPCM gain over PCM: %.2f dB (ideal prediction gain %.2f dB)"
      % (10 * math.log10(d_pcm / (d_dp / n)), 10 * math.log10(1 / (1 - rho ** 2))))


# ---- 3. delta modulation -----------------------------------------------
def lowpass(fc_over_fs, taps=201):
    mid = taps // 2
    h = []
    for k in range(taps):
        m = k - mid
        s = 2 * fc_over_fs if m == 0 else math.sin(2 * math.pi * fc_over_fs * m) / (math.pi * m)
        h.append(s * (0.54 - 0.46 * math.cos(2 * math.pi * k / (taps - 1))))
    g = sum(h)
    return [v / g for v in h]


def delta_mod(sig, step, adaptive=False, k_adapt=1.5, smin=0.005, smax=1.0):
    est, out, bits_out, st, last = 0.0, [], [], step, 0
    for v in sig:
        bit = 1 if v >= est else -1
        if adaptive:
            st = min(smax, st * k_adapt) if (bit == last) else max(smin, st / k_adapt)
            last = bit
        est += st * bit
        out.append(est)
        bits_out.append(bit)
    return out, bits_out


fs, f0, bw = 64000.0, 1013.7, 4000.0
step = 0.05
h = lowpass(bw / fs)
half = len(h) // 2
print("\ndelta modulation: fs = %.0f Hz, tone %.0f Hz, band %.0f Hz, step %.2f"
      % (fs, f0, bw, step))
a_max = step * fs / (2 * math.pi * f0)
print("slope-overload limit A_max = step*fs/(2 pi f0) = %.4f" % a_max)
print("A       max |error|   error power   step^2/3   in-band SNR (dB)   formula (dB)")
for amp in (0.2, 0.4, 0.5, 0.6, 0.8):
    ns = 6000
    sig = [amp * math.sin(2 * math.pi * f0 * k / fs) for k in range(ns)]
    est, _b = delta_mod(sig, step)
    err = [est[k] - sig[k] for k in range(ns)]
    seg = err[300:]
    p_err = sum(e * e for e in seg) / len(seg)
    filt = [sum(h[j] * err[k - half + j] for j in range(len(h)))
            for k in range(half + 300, ns - half)]
    p_band = sum(e * e for e in filt) / len(filt)
    snr = 10 * math.log10((amp ** 2 / 2) / p_band)
    th = 10 * math.log10((amp ** 2 / 2) / (2 * bw * step ** 2 / (3 * fs)))
    print("%-7.2f %-13.4f %-12.5f %-10.5f %-18.2f %.2f"
          % (amp, max(abs(e) for e in seg), p_err, step ** 2 / 3, snr, th))

# ---- 3b. the cube law: double fs, keep the tone just below overload ----
print("\nsine A = 0.4 at 1013.7 Hz, step chosen 5 percent above the overload limit")
print("fs (kHz)   step      in-band SNR (dB)   change per doubling (dB)")
prev = None
for fs2 in (32000.0, 64000.0, 128000.0):
    step2 = 1.05 * 2 * math.pi * f0 * 0.4 / fs2
    taps = int(201 * fs2 / 64000.0) // 2 * 2 + 1
    h2 = lowpass(bw / fs2, taps)
    half2 = len(h2) // 2
    ns = 4000 + 2 * taps
    sig = [0.4 * math.sin(2 * math.pi * f0 * k / fs2) for k in range(ns)]
    est, _b = delta_mod(sig, step2)
    err = [est[k] - sig[k] for k in range(ns)]
    filt = [sum(h2[j] * err[k - half2 + j] for j in range(len(h2)))
            for k in range(half2 + 300, ns - half2)]
    p_band = sum(e * e for e in filt) / len(filt)
    snr = 10 * math.log10((0.4 ** 2 / 2) / p_band)
    print("%-10.0f %-9.5f %-18.2f %s"
          % (fs2 / 1000, step2, snr, "-" if prev is None else "%.2f" % (snr - prev)))
    prev = snr

# ---- 4. one bit error in delta modulation ------------------------------
ns = 400
sig = [0.3 * math.sin(2 * math.pi * f0 * k / fs) for k in range(ns)]
est, bits_dm = delta_mod(sig, step)
for leak, label in ((1.0, "ideal integrator"), (0.98, "leaky integrator (0.98)")):
    def decode(bs):
        y, o = 0.0, []
        for bit in bs:
            y = leak * y + step * bit
            o.append(y)
        return o
    good = decode(bits_dm)
    bad_bits = list(bits_dm)
    bad_bits[100] = -bad_bits[100]
    bad = decode(bad_bits)
    diff = [bad[k] - good[k] for k in range(ns)]
    print("%s: output change just after the error %.3f, 50 samples later "
          "%.3f, at the end %.3f" % (label, diff[100], diff[150], diff[-1]))

# ---- 5. adaptive delta modulation --------------------------------------
print("\nfixed step %.2f versus adaptive (K = 1.5), in-band SNR (dB)" % step)
print("A       fixed   adaptive")
for amp in (0.02, 0.1, 0.4, 0.8):
    ns = 6000
    sig = [amp * math.sin(2 * math.pi * f0 * k / fs) for k in range(ns)]
    res = []
    for adaptive in (False, True):
        est, _b = delta_mod(sig, step, adaptive=adaptive)
        err = [est[k] - sig[k] for k in range(ns)]
        filt = [sum(h[j] * err[k - half + j] for j in range(len(h)))
                for k in range(half + 300, ns - half)]
        p_band = sum(e * e for e in filt) / len(filt)
        res.append(10 * math.log10((amp ** 2 / 2) / p_band))
    print("%-7.2f %-7.2f %.2f" % (amp, res[0], res[1]))
