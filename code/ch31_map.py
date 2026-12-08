"""Chapter 31 lab: maximum a posteriori (MAP) detection.

1. Binary antipodal signalling with unequal priors: MAP against ML.
2. Calibration of the posterior probability.
Convention: Eb = 1, symbols +1 and -1, noise variance N0/2.
Standard library only.
"""
import math
import random

random.seed(31)


def Q(x):
    return 0.5 * math.erfc(x / math.sqrt(2.0))


N = 400000
print("BPSK, Eb=1, P(+1)=P0, %d symbols per row" % N)
print("Eb/N0   P0     thr(MAP)  Pe ML sim   Pe ML th   Pe MAP sim  "
      "Pe MAP th   Pe always-likelier")
for db in (0.0, 3.0):
    n0 = 1.0 / 10 ** (db / 10)
    sd = math.sqrt(n0 / 2)
    for p0 in (0.5, 0.3, 0.1, 0.02):
        t = (n0 / 4) * math.log((1 - p0) / p0)
        e_ml = e_map = 0
        for _ in range(N):
            s = 1 if random.random() < p0 else -1
            r = s + random.gauss(0, sd)
            e_ml += ((1 if r > 0 else -1) != s)
            e_map += ((1 if r > t else -1) != s)
        th_ml = p0 * Q(math.sqrt(2 / n0)) + (1 - p0) * Q(math.sqrt(2 / n0))
        th_map = (p0 * Q((1 - t) / sd) + (1 - p0) * Q((1 + t) / sd))
        print("%4.1f dB %.2f  %8.4f  %.4e  %.4e  %.4e  %.4e  %.4f"
              % (db, p0, t, e_ml / float(N), th_ml, e_map / float(N),
                 th_map, min(p0, 1 - p0)))

# ---- 2. posterior probability calibration ------------------------------
print()
n0 = 1.0 / 10 ** (0.3)          # 3 dB
sd = math.sqrt(n0 / 2)
p0 = 0.3
NC = 600000
bins = [(0.0, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.9),
        (0.9, 1.0)]
cnt = [0] * len(bins)
hit = [0] * len(bins)
mean_post = [0.0] * len(bins)
for _ in range(NC):
    s = 1 if random.random() < p0 else -1
    r = s + random.gauss(0, sd)
    # P(+1 | r) = 1 / (1 + (1-p0)/p0 * exp(-4 r / N0))
    z = -4 * r / n0 + math.log((1 - p0) / p0)
    post = 1.0 / (1.0 + math.exp(z)) if z < 700 else 0.0
    for i, (a, b) in enumerate(bins):
        if a <= post < b or (b == 1.0 and post == 1.0):
            cnt[i] += 1
            hit[i] += (s == 1)
            mean_post[i] += post
            break
print("posterior P(+1|r) at 3 dB, P0=0.3, %d symbols" % NC)
print("bin           count    mean posterior   fraction that was +1   z")
for i, (a, b) in enumerate(bins):
    m = mean_post[i] / cnt[i]
    f = hit[i] / float(cnt[i])
    z = (f - m) / math.sqrt(m * (1 - m) / cnt[i])
    print("%.1f-%.1f   %8d      %.4f           %.4f           %+.2f"
          % (a, b, cnt[i], m, f, z))
