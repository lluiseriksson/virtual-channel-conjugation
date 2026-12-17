# Multi-Slot Virtual Channel Conjugation

Partial resolution and three-layer verification repository for the multi-slot virtual channel conjugation problem (QIQCOP `op_06e9f0c7b3b62f3b`, originating from Zhu, Tang, Zhen, Li, Bai, and Wang, arXiv:2602.05828, 2026).

**Author:** Lluis Eriksson (`editor@airr.science`)  
**Licenses:** MIT (code, scripts, certificates, Lean 4 formalization); CC-BY-4.0 (manuscript in `paper/`).

## Main Results

Let $g_n^{\mathrm{par}}(d_A,d_B) \ge g_n^{\mathrm{seq}}(d_A,d_B) \ge g_n^{\mathrm{ICO}}(d_A,d_B)$ be the optimal signed quasi-probability sampling overhead for virtually simulating $\mathcal{N} \mapsto \mathcal{N}^*$ using $n$ parallel, sequential, or deterministic indefinite-causal-order queries to an unknown CPTP channel $\mathcal{N} : \mathcal{L}(\mathbb{C}^{d_A}) \to \mathcal{L}(\mathbb{C}^{d_B})$.

1. **Operational Parallel Convergence to Unity (Theorem 1.1):** For all $d_A \ge 1, d_B \ge 2$, $\lim_{n\to\infty} g_n^{\mathrm{par}}(d_A,d_B) = 1$, realized by an explicit parallel JM + $N$-port PBT virtual comb achieving $g_n^{\mathrm{par}}(d_A,d_B) \le 1 + O(d_A^2 d_B / \sqrt{n})$.
2. **Two-Slot Deterministic ICO Collapse and Universal Rational Sandwich (Theorem 1.2):** For all $d_A \ge 1, d_B \ge 2$, $g_2^{\mathrm{ICO}}(d_A,d_B) = g_2^{\mathrm{seq}}(d_A,d_B) = g_2^{\mathrm{par}}(d_A,d_B)$, and pairing a universal closed-form parallel primal comb (with reduced 2x2 blocks of rank at most 1) with a new universal ICO-compatible dual witness yields
   $$\frac{2(d_B^2-1)}{3 d_B} d_A + \frac{3 d_B}{2 d_B^2 + 1} \le g_2(d_A,d_B) \le \frac{2(d_B^2-1)}{3 d_B} d_A + \frac{d_B + 2}{3 d_B} < g_1(d_A,d_B),$$
   with pointwise additive gap $\Delta_2(d_B) < 1/3$ ($\sup_{d_B} \Delta_2(d_B) = 1/3$), exact large-$d_A$ slope $\frac{2(d_B^2-1)}{3 d_B}$, and exact ICO qubit-output law $g_2^{\mathrm{ICO}}(d_A, 2) = d_A + \frac{2}{3}$.
3. **Sharp State-Preparation Residue Bound and Mixed-State Phase Transitions (Theorem 1.3):** Exact Schur-Weyl minimax law for $g_n(1,d)$; elementary Cauchy-residue upper bound $g_n(1,d) \le 1 + \frac{2\lfloor d^2/4\rfloor}{n}$ establishing $\lim_{n\to\infty} n(g_n(1,d)-1) = 2\lfloor d^2/4\rfloor$ (improving Brzic et al.'s $2(d-1)^2$ bound by $(d-1)^2/\lfloor d^2/4\rfloor \to 4$); and complete all-$n$ classification of first strict mixed-state thresholds $n_{\mathrm{crit}}(4)=9, n_{\mathrm{crit}}(5)=6, n_{\mathrm{crit}}(6)=5, n_{\mathrm{crit}}(d)=4$ ($d \ge 7$) with adjacent ties at $(4,8)$ and $(6,4)$.
4. **Universal ICO Lower Bound (Theorem 1.4):** For all $n \ge 1, d_A \ge 1, d_B \ge 2$, $g_n^{\mathrm{ICO}}(d_A,d_B) \ge g_n(1,d_B) \ge 1 + \frac{2(d_B-1)}{n+1}$.

Concurrent 2026 notes by Y. Zhang (Sept & Dec 2026) and related works by Brzic et al. (arXiv:2603.23628v2) and Jing et al. (arXiv:2609.01419) are explicitly compared in Section 1 and Table 1 of `paper/main.pdf`.

## Verification Coverage and Reproduction

```bash
# Layer 1: Zero-float exact Q[dA, dB] bivariate-polynomial verifier (AST=(0,0,0))
# Certifies Lemma 3.1 (R*P = R, P*R = P, exact rank 12), Table 2, all 36 Table 3 dual slacks,
# small-dim kernel annihilation (dA=1, dA=2, dB=2), C04 ICO determinant, C05 phase transitions, C06.
python -W error scripts/verify_zero_float.py

# Layer 2: Independent floating-point matrix pytest suite (26/26, tolerance 1e-12)
# Includes explicit Choi combs, full signed-branch JM+PBT+Schur-Weyl composition,
# Lemma 4.2 commutator & Lemma 4.3 general-operator regressions, and tamper detection.
pytest -v -W error tests/test_suite.py

# Layer 3: Pure-Init Lean 4.36.0 formalization of 44 scalar algebraic & inequality theorems
# (41 audited obligations strictly within {propext, Quot.sound}; operator calculus in Layers 1-2)
cd lean
lake build --wfail
lake env lean AuditAxioms.lean
lake env leanchecker --fresh VirtualConjugation
```
