# How to measure this repo (and any GEMM) without fooling yourself

Every number in the README was produced under these rules. Three of the four were adopted because
a measurement was already wrong without them, so they are written down as rules with the incident
that bought them, not as tidy advice.

## 1. Pin to physical cores, and check the topology before believing `0-N`

`lscpu` reports CPU 0 and CPU 1 as **hyperthread siblings of the same core** on this machine. So
`taskset -c 0-7` is four physical cores, and no pinning at all lets threads migrate onto E-cores
mid-run.

Same configuration, 1024³:

| pinning | measured | spread |
|---|---|---|
| none | 252 – 427 GFLOPS | 63 % |
| `0,2,4,6,8,10,12,14` (8 physical P-cores) | 412 – 425 GFLOPS | 3 % |

**Rule:** establish the CPU→core map first, then pin. A 60 % spread is not a property of the code.

## 2. Interleave the two things you are comparing

Absolute numbers on a shared laptop drift by 20–30 % over a session — the same `static` schedule
measured 751–765 GFLOPS at 2048³ in one window and 625 in another.

So A/B comparisons run **both sides inside the same window, alternating**, and never against a
number copied from an earlier table. This is the only reason the schedule result (+22 %) is
trustworthy: `static` was re-measured next to `dynamic`, in the same run.

**Rule:** a comparison against a remembered number is not a comparison.

## 3. Gate before you benchmark, and never quote a timing from a kernel that has not passed

The 6×16 kernel's first version looked **15 % faster** and was wrong: the high-half stores wrote to
the same address as the low half, so columns 8–15 were never written. The value gate reported 54
failures immediately; the timing looked like a triumph.

**Rule:** correctness gate runs before the stopwatch, every time. A fast wrong kernel benchmarks
nothing, and it will not look wrong in the timing.

## 4. Test the idea you just wrote down

Writing a plausible optimisation into a document is a commitment to measure it. In this repo:

- a dense-compatibility→CSR hypothesis (in a sibling audit) — refuted, CSR cost 3–5× the memory
- a histogram reduction of an `O(n⁴)` enumeration — refuted, dedup ratio 1.07
- software prefetch of the B panel — 370.5 vs 373.3, inside noise
- vectorised packing (memcpy vs element loop) — no measurable difference
- tile traversal order, five premises — 0.98–1.03 every time
- cache-oblivious recursion — 0.63–0.73× of a fair flat baseline

Each is recorded in the README as a dead end with its numbers. A refuted idea left out of the file
gets re-derived by the next person, including by the author three hours later.

## 5. Sweep the configuration space before adding cleverness

On this kernel, with the code untouched:

| change | 1024³ | 2048³ |
|---|---|---|
| `(nt, kt)`: 128/64 → 256/512 | +48 % | +45 % |
| schedule: static → dynamic | neutral | +22 % |
| parallel packing | +6 % | +4 % |
| **tile traversal order** | **0.98–1.03** | **0.99–1.03** |

The clever idea (a space-filling curve for locality) was worth zero on five different premises.
A two-parameter grid search was worth nearly half the performance. And the optimum **moved when the
kernel changed** — `nt=512/kt=512` was best for the 12×8 kernel, `nt=256/kt=512` for 6×16 — so it
is re-swept, never inherited.

## 6. Know which limit you are at before optimising against it

`perf` (needs `perf_event_paranoid` ≤ 3, so root here) on the tuned path at 1024³ / 8 threads:

| counter | value | reads as |
|---|---|---|
| IPC | 4.07 | not stalled on latency |
| LLC load misses | 31.6 k | not DRAM-bound |
| branch misses | 249 k | not branch-bound |
| disassembly | 0 spills | not register-starved |

That said "issue-limited": half the instructions were broadcasts feeding the other half's FMAs.
Halving the broadcasts (12×8 → 6×16) then bought a measured +6 %/+12–19 %. When the counter changes
the prediction and the prediction comes true, the model is probably right.

The scaling curve said something different again — marginal GFLOPS per added thread fell
+102 → +82 → +40 — which is a shared-resource ceiling, so more partitioning is not the next fix.

## 7. Report ranges, not points, when the machine is shared

Every table in the README that could move, did. Numbers are given as ranges or as interleaved
pairs with the window stated. A single number with no window is a claim about the weather.

## What this buys

The repository's own headline result is that its central idea measured as zero while its
configuration measured as +48 %. That is only credible because every gain here is attached to a
gate, a pinning setup, an interleaved comparison, and a recorded refutation of the alternative.
