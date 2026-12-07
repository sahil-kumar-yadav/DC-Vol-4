"""Chapter 2 lab: information, entropy and Huffman coding.

A process-plant alarm source with six states; then a skewed binary
source and its block extensions.  Standard library only.
"""
import heapq
import itertools
import math
import random

random.seed(2)


def entropy(p):
    return -sum(q * math.log2(q) for q in p if q > 0)


def huffman(probs):
    """Return {symbol index: codeword string} for the probabilities."""
    tie = itertools.count()
    heap = [(q, next(tie), {i: ""}) for i, q in enumerate(probs)]
    heapq.heapify(heap)
    while len(heap) > 1:
        p1, _, c1 = heapq.heappop(heap)
        p2, _, c2 = heapq.heappop(heap)
        merged = {s: "0" + w for s, w in c1.items()}
        merged.update({s: "1" + w for s, w in c2.items()})
        heapq.heappush(heap, (p1 + p2, next(tie), merged))
    return heap[0][2]


# ---- 1. self-information and entropy of the alarm source ---------------
names = ["normal", "low flow", "high temp", "high press", "trip", "fire"]
p = [0.55, 0.20, 0.12, 0.07, 0.04, 0.02]
print("sum of probabilities = %.2f" % sum(p))
print("state        p      I = -log2 p (bit)")
for n, q in zip(names, p):
    print("%-12s %.2f   %.4f" % (n, q, -math.log2(q)))
h = entropy(p)
print("entropy H = %.4f bit/symbol; log2 M = %.4f; fixed length = %d bits"
      % (h, math.log2(len(p)), math.ceil(math.log2(len(p)))))

# ---- 2. Shannon lengths, Kraft sum, Huffman ----------------------------
shannon_len = [math.ceil(-math.log2(q)) for q in p]
print("\nShannon lengths ceil(-log2 p):", shannon_len,
      " Kraft sum = %.4f" % sum(2.0 ** -l for l in shannon_len),
      " average = %.4f" % sum(q * l for q, l in zip(p, shannon_len)))
code = huffman(p)
lens = [len(code[i]) for i in range(len(p))]
l_avg = sum(q * l for q, l in zip(p, lens))
print("Huffman code:")
for i, n in enumerate(names):
    print("  %-12s %s" % (n, code[i]))
print("Huffman lengths", lens, " Kraft sum = %.4f" % sum(2.0 ** -l for l in lens))
print("average length L = %.4f; H = %.4f; efficiency H/L = %.4f; "
      "H <= L < H+1: %s" % (l_avg, h, h / l_avg, h <= l_avg < h + 1))

# ---- 3. encode and decode a random stream ------------------------------
n_sym = 200000
stream = random.choices(range(len(p)), weights=p, k=n_sym)
bitstr = "".join(code[s] for s in stream)
decode = {w: s for s, w in code.items()}
out, cur = [], ""
for ch in bitstr:
    cur += ch
    if cur in decode:
        out.append(decode[cur])
        cur = ""
print("\n%d symbols -> %d bits: %.4f bit/symbol (statistical, theory %.4f)"
      % (n_sym, len(bitstr), len(bitstr) / n_sym, l_avg))
print("round trip exact:", out == stream, "; fixed length would use",
      3 * n_sym, "bits")

# ---- 4. skewed binary source and block extensions ----------------------
print("\nbinary entropy Hb(p):")
for q in (0.5, 0.2, 0.1, 0.05, 0.01):
    print("  p = %.2f  Hb = %.4f" % (q, entropy([q, 1 - q])))
q = 0.1
hb = entropy([q, 1 - q])
print("\nsource P(1) = %.1f, H = %.4f bit/symbol" % (q, hb))
print("n  L_n/n    H + 1/n   efficiency H/(L_n/n)")
for n in (1, 2, 3, 4, 6):
    probs = []
    for blk in itertools.product((0, 1), repeat=n):
        k = sum(blk)
        probs.append(q ** k * (1 - q) ** (n - k))
    c = huffman(probs)
    ln = sum(pr * len(c[i]) for i, pr in enumerate(probs))
    print("%d  %.4f   %.4f    %.4f" % (n, ln / n, hb + 1.0 / n, hb / (ln / n)))

# ---- 5. one flipped bit: how long until the decoder is back in step? ---
trials = 2000
counts = []
for _ in range(trials):
    start = random.randrange(1000, 100000)
    s_start = sum(len(code[s]) for s in stream[:start])
    bounds, pos = set(), s_start
    for s in stream[start:start + 400]:
        pos += len(code[s])
        bounds.add(pos)
    flip = s_start + random.randrange(len(code[stream[start]]))
    window_bits = list(bitstr[s_start:s_start + 2000])
    window_bits[flip - s_start] = "1" if window_bits[flip - s_start] == "0" else "0"
    pos, cur, n_dec = s_start, "", 0
    for ch in window_bits:
        cur += ch
        pos += 1
        if cur in decode:
            n_dec += 1
            cur = ""
            if pos in bounds:
                break
    counts.append(n_dec)
print("\nsingle bit flip in the Huffman stream, %d trials:" % trials)
print("  symbols decoded before the parse is back in step: mean %.2f, "
      "maximum %d" % (sum(counts) / trials, max(counts)))
print("  fixed 3-bit code: one codeword is damaged, the decoder is never lost")
