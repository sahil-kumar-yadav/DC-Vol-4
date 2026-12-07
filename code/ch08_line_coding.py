"""Chapter 8 lab: line codes compared in the time domain.

Every bit is sent as two half-bit levels, so RZ and Manchester can be
described by the same tools.  Standard library only.
"""
import math
import random

random.seed(8)


def Q(x):
    return 0.5 * math.erfc(x / math.sqrt(2.0))


# memoryless codes: bit -> (first half, second half)
MEMORYLESS = {
    "unipolar NRZ": {0: (0, 0), 1: (1, 1)},
    "polar NRZ": {0: (-1, -1), 1: (1, 1)},
    "unipolar RZ": {0: (0, 0), 1: (1, 0)},
    "polar RZ": {0: (-1, 0), 1: (1, 0)},
    "Manchester": {0: (-1, 1), 1: (1, -1)},
}


def encode(name, bits):
    out = []
    if name in MEMORYLESS:
        table = MEMORYLESS[name]
        for b in bits:
            out.extend(table[b])
    elif name == "AMI (RZ)":
        sign = 1
        for b in bits:
            if b:
                out.extend((sign, 0))
                sign = -sign
            else:
                out.extend((0, 0))
    elif name == "diff. Manchester":
        level = 1
        for b in bits:
            if b == 0:
                level = -level  # a transition at the start of a 0 bit
            out.extend((level, -level))  # always a transition mid-bit
            level = -level
    return out


NAMES = ["unipolar NRZ", "polar NRZ", "unipolar RZ", "polar RZ",
         "AMI (RZ)", "Manchester", "diff. Manchester"]
N = 200000
rand_bits = [random.randrange(2) for _ in range(N)]

# ---- 1. mean, power, transitions ---------------------------------------
print("%d random equiprobable bits; levels are per half bit" % N)
print("%-17s %8s %9s %16s %16s %16s"
      % ("code", "mean", "power", "trans/bit rand", "trans/bit zeros",
         "trans/bit ones"))
for name in NAMES:
    row = []
    for bits in (rand_bits, [0] * 20000, [1] * 20000):
        w = encode(name, bits)
        t = sum(1 for i in range(1, len(w)) if w[i] != w[i - 1])
        row.append(t / len(bits))
    w = encode(name, rand_bits)
    mean = sum(w) / len(w)
    power = sum(v * v for v in w) / len(w)
    print("%-17s %8.4f %9.4f %16.4f %16.4f %16.4f"
          % (name, mean, power, row[0], row[1], row[2]))

# ---- 2. running sum (the DC problem) -----------------------------------
print("\nlargest |running sum of the levels| over the %d-bit stream" % N)
for name in NAMES:
    w = encode(name, rand_bits)
    s = 0
    big = 0
    for v in w:
        s += v
        big = max(big, abs(s))
    print("  %-17s %d" % (name, big))

# ---- 3. distance between the two bit waveforms -------------------------
print("\nmemoryless codes: Eb (average), d^2 = sum (s1-s0)^2, d^2/Eb")
for name, tab in MEMORYLESS.items():
    e1 = sum(v * v for v in tab[1])
    e0 = sum(v * v for v in tab[0])
    eb = 0.5 * (e1 + e0)
    d2 = sum((a - b) ** 2 for a, b in zip(tab[1], tab[0]))
    print("  %-14s Eb = %.2f   d^2 = %.2f   d^2/Eb = %.2f"
          % (name, eb, d2, d2 / eb))

# ---- 4. bit error rate at Eb/N0 = 6 dB (correlation receiver) ----------
EBN0_DB = 6.0
NB = 200000
print("\nBER at Eb/N0 = %.1f dB, %d bits, correlation receiver" % (EBN0_DB, NB))
print("%-14s %12s %14s %10s" % ("code", "measured", "Q(sqrt(d2/(2N0)))",
                                 "diff/std"))
for name, tab in MEMORYLESS.items():
    e1 = sum(v * v for v in tab[1])
    e0 = sum(v * v for v in tab[0])
    eb = 0.5 * (e1 + e0)
    sigma = math.sqrt(eb / (2 * 10 ** (EBN0_DB / 10.0)))  # N0/2 per sample
    s1, s0 = tab[1], tab[0]
    mid = [(a + b) / 2.0 for a, b in zip(s1, s0)]
    diff = [a - b for a, b in zip(s1, s0)]
    errs = 0
    for _ in range(NB):
        b = random.randrange(2)
        s = s1 if b else s0
        z = sum(diff[i] * (s[i] + random.gauss(0, sigma) - mid[i])
                for i in range(2))
        if (z > 0) != (b == 1):
            errs += 1
    d2 = sum(x * x for x in diff)
    th = Q(math.sqrt(d2 / (2 * 2 * sigma ** 2)))
    std = math.sqrt(th * (1 - th) / NB)
    print("%-14s %12.3e %14.3e %10.2f"
          % (name, errs / NB, th, (errs / NB - th) / std))

# ---- 5. AMI: every single error breaks the alternation -----------------
print("\nAMI single-error detection, 2000 trials of 100 bits")


def violations(w):
    last = 0
    v = 0
    for x in w[0::2]:  # the first half carries the mark
        if x != 0:
            if x == last:
                v += 1
            last = x
    return v


results = {"mark flips sign": 0, "mark deleted": 0, "mark inserted": 0}
TR = 2000
for _ in range(TR):
    bits = [random.randrange(2) for _ in range(100)]
    w = encode("AMI (RZ)", bits)
    marks = [i for i in range(0, len(w), 2) if w[i] != 0]
    spaces = [i for i in range(0, len(w), 2) if w[i] == 0]
    i = random.choice(marks)
    x = list(w)
    x[i] = -x[i]
    results["mark flips sign"] += violations(x) > 0
    x = list(w)
    x[i] = 0
    results["mark deleted"] += violations(x) > 0
    x = list(w)
    x[random.choice(spaces)] = random.choice((-1, 1))
    results["mark inserted"] += violations(x) > 0
print("clean stream has %d violations" % violations(w))
for k, v in results.items():
    print("  %-16s detected in %d of %d trials" % (k, v, TR))
