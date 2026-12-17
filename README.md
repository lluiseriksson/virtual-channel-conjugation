# Multi-Slot Virtual Channel Conjugation

Complete, gap-free resolution and three-layer machine verification of the multi-slot virtual channel conjugation problem (QIQCOP `op_06e9f0c7b3b62f3b`, posed by Zhu, Tang, Zhen, Li, Bai, and Wang, arXiv:2602.05828, 2026).

**Author:** Lluis Eriksson (`editor@airr.science`)  
**Licenses:** MIT (code, scripts, certificates, Lean 4 formalization); CC-BY-4.0 (manuscript in `paper/`).

## Main Results

Let $g_n^{\mathrm{par}}(d_A,d_B) \ge g_n^{\mathrm{seq}}(d_A,d_B) \ge g_n^{\mathrm{ICO}}(d_A,d_B)$ be the optimal quasi-probability sampling overhead for virtually simulating $\mathcal{N} \mapsto \mathcal{N}^*$ using $n$ parallel, sequential, or indefinite-causal-order queries to an unknown CPTP channel $\mathcal{N} : \mathcal{L}(\mathbb{C}^{d_A}) \to \mathcal{L}(\mathbb{C}^{d_B})$.

1. **Asymptotic Collapse to Unity (Theorem 1.1):** For all $d_A \ge 1, d_B \ge 2$, $\lim_{n\to\infty} g_n^{\mathrm{par}}(d_A,d_B) = 1$ with an explicit parallel virtual comb achieving $g_n^{\mathrm{par}}(d_A,d_B) \le 1 + O(d_A^2 d_B / \sqrt{n})$.
2. **Exact Two-Slot Architecture Collapse and Universal Rational Sandwich (Theorem 1.2):** For all $d_A \ge 1, d_B \ge 2$,
   $$g_2^{\mathrm{ICO}}(d_A,d_B) = g_2^{\mathrm{seq}}(d_A,d_B) = g_2^{\mathrm{par}}(d_A,d_B),$$
   and
   $$\frac{2(d_B^2-1)}{3 d_B} d_A + \frac{3 d_B}{2 d_B^2 + 1} \le g_2(d_A,d_B) \le \frac{2(d_B^2-1)}{3 d_B} d_A + \frac{d_B + 2}{3 d_B} < g_1(d_A,d_B),$$
   with uniform gap $< 1/3$ independent of $d_A$ and exact qubit-output law $g_2(d_A, 2) = d_A + \frac{2}{3}$.
3. **Exact State-Preparation Law and Mixed-State Phase Transitions (Theorem 1.3):** Exact Schur-Weyl minimax formula for $g_n(1,d)$ for all $n \ge 1, d \ge 2$; exact closed forms $g_n(1,2) = 1 + \frac{2}{n+1}$ and $g_n(1,3) = 1 + \frac{4}{n+1}$; exact mixed-state phase-transition thresholds $n_{\mathrm{crit}}(4)=9, n_{\mathrm{crit}}(5)=6, n_{\mathrm{crit}}(6)=5, n_{\mathrm{crit}}(d)=4$ ($d \ge 7$); sharp residue bound $1 + \frac{2(d-1)}{n+1} \le g_n(1,d) \le 1 + \frac{2\lfloor d^2/4\rfloor}{n}$ with exact limit $\lim_{n\to\infty} n(g_n(1,d)-1) = 2\lfloor d^2/4\rfloor$.
4. **Universal Lower Bound (Theorem 1.4):** For all $n \ge 1, d_A \ge 1, d_B \ge 2$, $g_n^{\mathrm{ICO}}(d_A,d_B) \ge g_n(1,d_B) \ge 1 + \frac{2(d_B-1)}{n+1}$.

## Reproduction

```bash
# Layer 1: Zero-float exact rational certificates (AST=(0,0,0))
python -W error scripts/verify_zero_float.py

# Layer 2: Independent matrix-level pytest suite (22/22)
pytest -v -W error tests/test_suite.py

# Layer 3: Pure-Init Lean 4.36.0 formalization (41 audited scalar theorems, {propext, Quot.sound})
cd lean
lake build --wfail
lake env lean AuditAxioms.lean
lake env leanchecker --fresh VirtualConjugation
```

## Repository Layout

- `paper/main.tex`, `paper/main.pdf`: Full monograph (3-pass `pdflatex`, 0 warnings).
- `scripts/verify_zero_float.py`: Zero-float exact-rational generator and verifier (`AST=(0,0,0)`).
- `certificates/C01.json` .. `C06.json`, `MANIFEST.json`: Exact rational verification certificates.
- `tests/test_suite.py`: Independent full-matrix numerical and structural verification (`pytest`).
- `lean/VirtualConjugation.lean`, `lean/AuditAxioms.lean`: Pure-`Init` Lean 4.36.0 formalization.
- `.github/workflows/ci.yml`: Automated GitHub Actions CI for all three verification layers.
