#!/usr/bin/env python3
"""
Exact zero-float rational/integer verification engine for:
  "Multi-Slot Virtual Channel Conjugation: Exact Two-Slot Architecture Collapse,
   State-Transposition Phase Transitions, and Asymptotic Overhead Convergence to Unity"
  Author: Lluis Eriksson

Enforces AST_AUDIT = (0, 0, 0):
  - Zero float literals
  - Zero float() calls
  - Zero floating-point library imports (numpy, scipy, math, cmath, mpmath, decimal)
All arithmetic is performed strictly in Python int and fractions.Fraction.
"""

import ast
import hashlib
import json
from fractions import Fraction
from itertools import permutations
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CERT_DIR = ROOT / "certificates"
CERT_DIR.mkdir(parents=True, exist_ok=True)


def run_ast_audit(path: Path) -> tuple[int, int, int]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    banned_modules = {"numpy", "scipy", "math", "cmath", "mpmath", "decimal", "torch", "jax"}
    float_lits = 0
    float_calls = 0
    banned_imports = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            float_lits += 1
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "float":
                float_calls += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in banned_modules:
                    banned_imports += 1
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in banned_modules:
                banned_imports += 1
    return (float_lits, float_calls, banned_imports)


# ==============================================================================
# Exact rational S_3 x S_3 representation & 13-diagram channel contraction
# ==============================================================================
PERMS = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (2, 1, 0), (1, 2, 0), (2, 0, 1)]

# In Q[sqrt(3)], store numbers as exact pairs (a, b) representing a + b*sqrt(3), a, b in Fraction!
def q3_add(x, y):
    return (x[0] + y[0], x[1] + y[1])

def q3_mul(x, y):
    return (x[0] * y[0] + 3 * x[1] * y[1], x[0] * y[1] + x[1] * y[0])

def q3_scale(c: Fraction, x):
    return (c * x[0], c * x[1])

Z = (Fraction(0), Fraction(0))
ONE = (Fraction(1), Fraction(0))
MONE = (Fraction(-1), Fraction(0))
HALF = (Fraction(1, 2), Fraction(0))
MHALF = (Fraction(-1, 2), Fraction(0))
SQ3H = (Fraction(0), Fraction(1, 2))
MSQ3H = (Fraction(0), Fraction(-1, 2))

# Orthogonal standard irrep M of S_3 in basis (|+>, |->) where s12 = diag(1, -1)
REPS_Q3 = {
    (0, 1, 2): (ONE,  [[ONE, Z], [Z, ONE]],       ONE),
    (0, 2, 1): (ONE,  [[ONE, Z], [Z, MONE]],      MONE),
    (1, 0, 2): (ONE,  [[MHALF, SQ3H], [SQ3H, HALF]],  MONE),
    (2, 1, 0): (ONE,  [[MHALF, MSQ3H], [MSQ3H, HALF]], MONE),
    (1, 2, 0): (ONE,  [[MHALF, MSQ3H], [SQ3H, MHALF]], ONE),
    (2, 0, 1): (ONE,  [[MHALF, SQ3H], [MSQ3H, MHALF]], ONE),
}


def unit_coeffs_q3(kind: str, a: int, b: int):
    if kind == "T":
        return [q3_scale(Fraction(1, 6), REPS_Q3[p][0]) for p in PERMS]
    if kind == "A":
        return [q3_scale(Fraction(1, 6), REPS_Q3[p][2]) for p in PERMS]
    return [q3_scale(Fraction(1, 3), REPS_Q3[p][1][a][b]) for p in PERMS]


def build_18_basis_exact():
    a_irr = [("T", 1), ("M", 2), ("A", 1)]
    b_irr = [("T", 1), ("M", 2), ("A", 1)]
    basis = []
    labels = []

    def par(l, i):
        return 1 if (l == "T" or (l == "M" and i == 0)) else -1

    for la, da in a_irr:
        for lb, db in b_irr:
            states = [(ia, ib) for ia in range(da) for ib in range(db)]
            for grp in [
                [s for s in states if par(la, s[0]) * par(lb, s[1]) == 1],
                [s for s in states if par(la, s[0]) * par(lb, s[1]) == -1],
            ]:
                m = len(grp)
                for r in range(m):
                    for col in range(r, m):
                        ia1, ib1 = grp[r]
                        ia2, ib2 = grp[col]
                        mat = [[Fraction(0)] * 6 for _ in range(6)]
                        if r == col:
                            ua = unit_coeffs_q3(la, ia1, ia1)
                            ub = unit_coeffs_q3(lb, ib1, ib1)
                            for i in range(6):
                                for j in range(6):
                                    prod = q3_mul(ua[i], ub[j])
                                    assert prod[1] == 0, "Unexpected irrational part"
                                    mat[i][j] = prod[0]
                            lbl = f"({la}{ia1},{lb}{ib1})"
                        else:
                            ua1 = unit_coeffs_q3(la, ia1, ia2)
                            ub1 = unit_coeffs_q3(lb, ib1, ib2)
                            ua2 = unit_coeffs_q3(la, ia2, ia1)
                            ub2 = unit_coeffs_q3(lb, ib2, ib1)
                            for i in range(6):
                                for j in range(6):
                                    s = q3_add(q3_mul(ua1[i], ub1[j]), q3_mul(ua2[i], ub2[j]))
                                    assert s[1] == 0, "Unexpected irrational part"
                                    mat[i][j] = s[0]
                            lbl = f"({la}{ia1}{ia2},{lb}{ib1}{ib2})"
                        basis.append(mat)
                        labels.append(lbl)
    assert len(basis) == 18
    return basis, labels


def canonical_diagram(p, q):
    def a_row(k): return (0, "Ar") if k == 0 else (k, "Ac")
    def a_col(k): return (0, "Ac") if k == 0 else (k, "Ar")
    def b_row(k): return (0, "Br") if k == 0 else (k, "Bc")
    def b_col(k): return (0, "Bc") if k == 0 else (k, "Br")
    a_m, b_m = {}, {}
    for k in range(3):
        u, v = a_row(k), a_col(p[k])
        a_m[u] = v; a_m[v] = u
        u, v = b_row(k), b_col(q[k])
        b_m[u] = v; b_m[v] = u

    def rem(m, u, v):
        if m[u] == v:
            del m[u]; del m[v]
            return 1
        mu, mv = m[u], m[v]
        del m[u]; del m[v]
        m[mu] = mv; m[mv] = mu
        return 0

    active = {1, 2}
    dA_pow = 0
    changed = True
    while changed:
        changed = False
        for r in list(active):
            if b_m.get((r, "Br")) == (r, "Bc"):
                del b_m[(r, "Br")]; del b_m[(r, "Bc")]
                dA_pow += rem(a_m, (r, "Ar"), (r, "Ac"))
                active.remove(r)
                changed = True

    best_sig = None
    for perm in permutations(sorted(active)):
        rmap = {old: idx + 1 for idx, old in enumerate(perm)}
        def ren(node): return node if node[0] == 0 else (rmap[node[0]], node[1])
        a_sig = tuple(sorted(tuple(sorted((ren(u), ren(v)))) for u, v in a_m.items() if u < v))
        b_sig = tuple(sorted(tuple(sorted((ren(u), ren(v)))) for u, v in b_m.items() if u < v))
        sig = (len(active), a_sig, b_sig)
        if best_sig is None or sig < best_sig:
            best_sig = sig
    return dA_pow, best_sig


def build_action_and_causality(basis, dA: int, dB: int):
    sigs = {}
    for p in PERMS:
        for q in PERMS:
            da_p, sig = canonical_diagram(p, q)
            sigs.setdefault(sig, []).append((p, q, da_p))
    _, target_sig = canonical_diagram((1, 0, 2), (1, 0, 2))
    sig_list = sorted(sigs.keys())
    assert len(sig_list) == 13

    M_act = [[Fraction(0)] * 18 for _ in range(13)]
    y_act = [Fraction(0)] * 13
    for s_idx, sig in enumerate(sig_list):
        if sig == target_sig:
            y_act[s_idx] = Fraction(1)
        for p, q, da_p in sigs[sig]:
            ip = PERMS.index(p)
            iq = PERMS.index(q)
            w = Fraction(dA ** da_p)
            for k in range(18):
                M_act[s_idx][k] += w * basis[k][ip][iq]

    tr0_I = [Fraction(dB), Fraction(0), Fraction(1), Fraction(1), Fraction(0), Fraction(0)]
    tr0_S = [Fraction(0), Fraction(dB), Fraction(0), Fraction(0), Fraction(1), Fraction(1)]
    tr12A = [Fraction(dA * dA), Fraction(dA), Fraction(dA), Fraction(dA), Fraction(1), Fraction(1)]

    tp_vec = [Fraction(0)] * 18
    C_caus = [[Fraction(0)] * 18 for _ in range(4)]
    for k in range(18):
        v0 = [sum(basis[k][i][j] * tr0_I[j] for j in range(6)) for i in range(6)]
        v1 = [sum(basis[k][i][j] * tr0_S[j] for j in range(6)) for i in range(6)]
        tp_vec[k] = sum(tr12A[i] * v0[i] for i in range(6))
        C_caus[0][k] = sum(REPS_Q3[PERMS[i]][0][0] * v1[i] for i in range(6))
        C_caus[1][k] = sum(REPS_Q3[PERMS[i]][1][0][0][0] * v1[i] for i in range(6))
        C_caus[2][k] = sum(REPS_Q3[PERMS[i]][1][1][1][0] * v1[i] for i in range(6))
        C_caus[3][k] = sum(REPS_Q3[PERMS[i]][2][0] * v1[i] for i in range(6))
    return M_act, y_act, tp_vec, C_caus, sig_list, target_sig


# ==============================================================================
# C01 + C02: Exact Universal Primal 2-Slot Parallel Comb (Theorem 1.2)
# ==============================================================================
def primal_coeffs_exact(dA: int, dB: int):
    # Returns (cp[18], cm[18]) for any dA >= 1, dB >= 2
    scT = Fraction(1, (dA + 1) * (dA + 2))
    scM = Fraction(1, dA + 1)
    dB2 = dB * dB

    x_pad = Fraction(3, (dA + 1) * (dA + 2) * (dB + 1))

    cp = [Fraction(0)] * 18
    cm = [Fraction(0)] * 18

    # T0 row (0:T, 1:M0, 2:M1, 3:A)
    cp[0] = 6 * scT
    cp[1] = Fraction(0)
    cp[2] = 3 * scT + x_pad
    cp[3] = Fraction(0)

    cm[0] = Fraction(0)
    cm[1] = 3 * scT
    cm[2] = x_pad
    cm[3] = 6 * scT

    # M0/M1 rows
    cp[4] = Fraction(0)
    cp[5] = scM * Fraction((dB - 1) * (dB - 2), 2 * dB2)
    cp[6] = scM * Fraction(3 * (dB + 1) ** 2, 4 * dB2)
    cp[7] = scM * Fraction(3 * (dB2 - 1), 4 * dB2)
    cp[8] = scM * Fraction(3 * (dB - 1) ** 2, 4 * dB2)
    cp[9] = scM * Fraction(2 * dB2 + 1, 4 * dB2)
    cp[10] = scM * Fraction(2 * dB2 + 1, 4 * dB2)
    cp[11] = scM * Fraction(2 * dB2 + 1, 4 * dB2)
    cp[12] = Fraction(0)
    cp[13] = scM * Fraction((dB + 1) * (dB + 2), 2 * dB2)

    cm[4] = scM * Fraction((dB - 1) * (dB - 2), 2 * dB2)
    cm[5] = Fraction(0)
    cm[6] = scM * Fraction(2 * dB2 + 1, 4 * dB2)
    cm[7] = -scM * Fraction(2 * dB2 + 1, 4 * dB2)
    cm[8] = scM * Fraction(2 * dB2 + 1, 4 * dB2)
    cm[9] = scM * Fraction(3 * (dB - 1) ** 2, 4 * dB2)
    cm[10] = -scM * Fraction(3 * (dB2 - 1), 4 * dB2)
    cm[11] = scM * Fraction(3 * (dB + 1) ** 2, 4 * dB2)
    cm[12] = scM * Fraction((dB + 1) * (dB + 2), 2 * dB2)
    cm[13] = Fraction(0)

    return cp, cm


def check_psd_18(vec, is_dual=False):
    # Scalar indices: 0,1,2,3, 4,5, 12,13, 14,15,16,17
    # 2x2 Block E: (6, 7, 8); 2x2 Block O: (9, 10, 11)
    # For dual slacks, off-diagonal entry is vec[7]/2 and vec[10]/2!
    for idx in [0, 1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 17]:
        assert vec[idx] >= 0, f"Negative scalar at idx={idx}: {vec[idx]}"
    scale_off = Fraction(1, 2) if is_dual else Fraction(1)
    for (i00, ioff, i11) in [(6, 7, 8), (9, 10, 11)]:
        a, b, c = vec[i00], vec[i11], vec[ioff] * scale_off
        assert a >= 0 and b >= 0 and a * b - c * c >= 0, f"2x2 block not PSD: {(a, b, c)}"


def verify_c01_c02(basis):
    records = []
    for dA in range(1, 7):
        for dB in range(2, 7):
            M_act, y_act, tp_vec, C_caus, _, _ = build_action_and_causality(basis, dA, dB)
            cp, cm = primal_coeffs_exact(dA, dB)
            check_psd_18(cp, is_dual=False)
            check_psd_18(cm, is_dual=False)

            # Exact parallel causality on all 4 rows
            for r in range(4):
                assert sum(C_caus[r][k] * cp[k] for k in range(18)) == 0
                assert sum(C_caus[r][k] * cm[k] for k in range(18)) == 0

            # Exact channel conjugation on all 13 canonical diagrams
            diff = [cp[k] - cm[k] for k in range(18)]
            for s_idx in range(13):
                val = sum(M_act[s_idx][k] * diff[k] for k in range(18))
                assert val == y_act[s_idx], f"Action mismatch at ({dA},{dB}) diag {s_idx}"

            gp = sum(tp_vec[k] * cp[k] for k in range(18))
            gm = sum(tp_vec[k] * cm[k] for k in range(18))
            assert gp - gm == 1
            ub = gp + gm
            expected_ub = Fraction(2 * dA * (dB * dB - 1) + dB + 2, 3 * dB)
            assert ub == expected_ub
            g1 = Fraction(dA * (dB - 1) + 1)
            saving = g1 - ub
            expected_saving = Fraction((dB - 1) * (dA * (dB - 2) + 2), 3 * dB)
            assert saving == expected_saving and saving > 0
            records.append({
                "dA": dA, "dB": dB,
                "g1": str(g1), "g2_ub": str(ub), "saving": str(saving),
                "gamma_plus": str(gp), "gamma_minus": str(gm),
            })
    return {
        "certificate": "C02",
        "title": "Universal All-(dA, dB) Exact Rational Two-Slot Parallel Virtual Comb",
        "cases_verified": len(records),
        "all_psd": True,
        "all_parallel_causal": True,
        "all_13_diagrams_exact": True,
        "all_strictly_below_g1": True,
        "samples": records,
    }


# ==============================================================================
# C03: Exact Universal Rational ICO Dual Witness (Theorem 1.2)
# ==============================================================================
def dual_witness_exact(dA: int, dB: int):
    """Exact closed-form rational ICO dual witness (y[13], zp[4], zm[4]) for all dA >= 1, dB >= 2."""
    D1 = 2 * dB * dB + 1
    D3 = 3 * dB * D1
    D2 = dB * D1

    y0 = Fraction(dB * dB + 2, D1)
    y1 = Fraction(9 * dA * dB * dB + 4 * dB**4 - 2 * dB**2 - 2, D3)
    y2 = Fraction(4 * dA * dB**4 - 2 * dA * dB**2 - 2 * dA + 9 * dB**2, D3)
    y3 = -Fraction(
        3 * dA**2 * dB**3 - 12 * dA**2 * dB**2 + 6 * dA**2 * dB
        + 2 * dA * dB**4 - 24 * dA * dB**3 + 17 * dA * dB**2 - 12 * dA * dB + 8 * dA
        + 6 * dB**3 - 24 * dB**2 + 12 * dB,
        D3,
    )
    y4 = Fraction(
        3 * dA**2 * dB**2 - 2 * dA**2 * dB
        + 6 * dA * dB**3 - 4 * dA * dB**2 + 3 * dA * dB - 2 * dA
        - 2 * dB**3 + 6 * dB**2 - 2 * dB,
        D2,
    )
    y5 = -Fraction(
        2 * dA**2 * dB**4 - 2 * dA**2 * dB**3 + 9 * dA**2 * dB**2 - 4 * dA**2 * dB + 4 * dA**2
        + 9 * dA * dB**3 - 36 * dA * dB**2 + 18 * dA * dB
        - 22 * dB**3 + 8 * dB**2 - 8 * dB + 4,
        D3,
    )
    y6 = Fraction(
        2 * dA**2 * dB**3 - 10 * dA**2 * dB**2 + dA**2 * dB - 2 * dA**2
        - 6 * dA * dB**3 + 27 * dA * dB**2 - 12 * dA * dB
        + 16 * dB**3 - 2 * dB**2 + 8 * dB - 4,
        D3,
    )
    y7 = Fraction(
        11 * dA**2 * dB**3 - 4 * dA**2 * dB**2 + 4 * dA**2 * dB - 2 * dA**2
        - 9 * dA * dB**3 + 36 * dA * dB**2 - 18 * dA * dB
        - 2 * dB**4 + 13 * dB**3 - 13 * dB**2 + 8 * dB - 6,
        D3,
    )
    y8 = Fraction(
        2 * (
            8 * dA**2 * dB**3 - dA**2 * dB**2 + 4 * dA**2 * dB - 2 * dA**2
            - 6 * dA * dB**3 + 27 * dA * dB**2 - 12 * dA * dB
            + 10 * dB**3 - 11 * dB**2 + 5 * dB - 4
        ),
        D3,
    )
    y9 = Fraction(0)
    y10 = y3
    y11 = -Fraction(
        2 * dA**2 * dB**3 - 3 * dA**2 * dB**2
        - 6 * dA * dB**3 + 4 * dA * dB**2 - 3 * dA * dB + 2 * dA
        - 6 * dB**2 + 4 * dB,
        D2,
    )
    y12 = y4

    zp0 = -Fraction((dA + 1) * (dA + 2) * (5 * dB * dB - 2), D3)
    zp1 = Fraction(2 * dB * (dA - 1) * (dA + 1), D1)
    zp2 = -zp1
    zp3 = Fraction(0)

    zm0 = Fraction(0)
    zm1 = Fraction(0)
    zm2 = Fraction(0)
    zm3 = -Fraction((dA - 2) * (dA - 1) * (dB - 2) * (11 * dB * dB - 4 * dB + 2), D3 * (dB + 2))

    return [y0, y1, y2, y3, y4, y5, y6, y7, y8, y9, y10, y11, y12], [zp0, zp1, zp2, zp3], [zm0, zm1, zm2, zm3]


def verify_c03_dual(basis):
    records = []
    for dA in range(1, 7):
        for dB in range(2, 7):
            M_act, y_act, tp_vec, C_caus, _, _ = build_action_and_causality(basis, dA, dB)
            y_sol, zp_sol, zm_sol = dual_witness_exact(dA, dB)

            sp_vec = [
                tp_vec[k] - sum(M_act[s][k] * y_sol[s] for s in range(13)) - sum(C_caus[r][k] * zp_sol[r] for r in range(4))
                for k in range(18)
            ]
            sm_vec = [
                tp_vec[k] + sum(M_act[s][k] * y_sol[s] for s in range(13)) - sum(C_caus[r][k] * zm_sol[r] for r in range(4))
                for k in range(18)
            ]
            check_psd_18(sp_vec, is_dual=True)
            check_psd_18(sm_vec, is_dual=True)

            dual_obj = sum(y_sol[s] * y_act[s] for s in range(13))
            expected_lb = Fraction(2 * (dB * dB - 1) * dA, 3 * dB) + Fraction(3 * dB, 2 * dB * dB + 1)
            assert dual_obj == expected_lb, f"Dual obj mismatch at ({dA},{dB}): {dual_obj} != {expected_lb}"

            ub = Fraction(2 * dA * (dB * dB - 1) + dB + 2, 3 * dB)
            gap = ub - dual_obj
            expected_gap = Fraction((dB - 2) * (dB - 1) * (2 * dB + 1), 3 * dB * (2 * dB * dB + 1))
            assert gap == expected_gap and gap >= 0 and gap < Fraction(1, 3)
            if dB == 2:
                assert gap == 0 and dual_obj == Fraction(3 * dA + 2, 3)

            records.append({
                "dA": dA, "dB": dB,
                "g2_lb": str(dual_obj), "g2_ub": str(ub), "gap": str(gap),
            })
    return {
        "certificate": "C03",
        "title": "Universal All-(dA, dB) Closed-Form Exact Rational ICO Dual Witness & Two-Sided Sandwich",
        "cases_verified": len(records),
        "all_dual_blocks_psd": True,
        "exact_zero_gap_at_dB_2": True,
        "uniform_gap_below_one_third": True,
        "samples": records,
    }


# ==============================================================================
# C04: Exact 4x4 ICO-to-Parallel Collapse Determinant (Theorem 1.2(a))
# ==============================================================================
def det_exact(M):
    n = len(M)
    A = [[Fraction(x) for x in row] for row in M]
    sign = 1
    det = Fraction(1)
    for col in range(n):
        piv = None
        for r in range(col, n):
            if A[r][col] != 0:
                piv = r
                break
        if piv is None:
            return Fraction(0)
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
            sign = -sign
        pv = A[col][col]
        det *= pv
        for r in range(col + 1, n):
            fac = A[r][col] / pv
            for j in range(col, n):
                A[r][j] -= fac * A[col][j]
    return sign * det


def verify_c04_ico_collapse():
    rows = []
    for dA in range(3, 13):
        M4 = [
            [dA, 1, 1, 0],
            [0, 0, dA, 2],
            [0, 0, dA - 2, 4],
            [2 * dA - 2, 4, 2, 0],
        ]
        d = det_exact(M4)
        expected = Fraction(4 * (dA + 1) * (dA + 2))
        assert d == expected and d > 0
        rows.append({"dA": dA, "det": str(d)})
    # Also verify dA = 2 gauge system: [Q1, Q2b_I, Q2b_P, Q3_SWAP] has unique nullspace (1, -1, -1, 1) = 6*A_3
    M_d2 = [
        [4, 2, 4, 2],
        [2, 1, 1, 0],
        [0, 0, 2, 2],
        [2, 4, 2, 4],
    ]
    null_vec = [Fraction(1), Fraction(-1), Fraction(-1), Fraction(1)]
    for row in M_d2:
        assert sum(row[j] * null_vec[j] for j in range(4)) == 0
    # Adding A_3 = 0 constraint [1, -1, -2, 2] gives nonzero 4x4 minor
    M_d2_aug = [M_d2[1], M_d2[2], M_d2[3], [1, -1, -2, 2]]
    det_d2 = det_exact(M_d2_aug)
    assert det_d2 != 0
    return {
        "certificate": "C04",
        "title": "Exact ICO = Sequential = Parallel Architecture Collapse Determinant at n = 2",
        "dA_ge_3_cases": rows,
        "dA_2_augmented_det": str(det_d2),
        "dA_2_null_is_antisymmetrizer": True,
    }


# ==============================================================================
# C05: Exact All-(n, d) State-Preparation Overhead g_n(1, d) & Residue Law (Theorem 1.3)
# ==============================================================================
def partitions(n, max_parts, max_val=None):
    if max_val is None:
        max_val = n
    if n == 0:
        yield ()
        return
    if max_parts == 0:
        return
    for first in range(min(n, max_val), 0, -1):
        for rest in partitions(n - first, max_parts - 1, first):
            yield (first,) + rest


def weyl_dim(lam, d):
    L = list(lam) + [0] * (d - len(lam))
    num = 1
    den = 1
    for i in range(d):
        for j in range(i + 1, d):
            num *= (L[i] - L[j] + j - i)
            den *= (j - i)
    assert num % den == 0
    return num // den


def addable_boxes(mu, d):
    L = list(mu)
    res = []
    for r in range(min(len(L) + 1, d)):
        if r == 0 or (r < len(L) and L[r] < L[r - 1]) or (r == len(L) and len(L) < d):
            nL = L[:]
            if r < len(L):
                nL[r] += 1
                col = nL[r] - 1
            else:
                nL.append(1)
                col = 0
            res.append((tuple(nL), col - r))
    return res


def verify_c05_state_transposition():
    table = []
    ncrit_found = {}
    for d in range(2, 9):
        qbound = (d * d) // 4
        max_n = 12 if d <= 5 else (10 if d <= 6 else 7)
        for n in range(1, max_n + 1):
            pure_g = Fraction(d - 1, n + 1)
            best_g = Fraction(0)
            best_mu = None
            for mu in partitions(n, d):
                du = weyl_dim(mu, d)
                sum_w = Fraction(0)
                sum_cw = Fraction(0)
                neg_sum = Fraction(0)
                for lam, c in addable_boxes(mu, d):
                    w = Fraction(weyl_dim(lam, d), du)
                    sum_w += w
                    sum_cw += c * w
                    if c < 0:
                        neg_sum += (-c) * w
                # Verify exact residue sum rules & sharp floor(d^2/4) bound!
                assert sum_w == d, f"sum_w != d at {(n, d, mu)}"
                assert sum_cw == n, f"sum_cw != n at {(n, d, mu)}"
                assert neg_sum <= qbound, f"Residue bound violated at {(n, d, mu)}"
                g_neg = neg_sum / n
                if g_neg > best_g:
                    best_g = g_neg
                    best_mu = mu
            gn = 1 + 2 * best_g
            assert gn >= 1 + 2 * pure_g
            assert gn <= 1 + Fraction(2 * qbound, n)
            if d in (2, 3):
                assert gn == 1 + Fraction(2 * (d - 1), n + 1)
            if n == 1:
                assert gn == d
            elif n == 2:
                assert gn == Fraction(2 * d + 1, 3)
            elif n == 3:
                assert gn == Fraction(d + 1, 2)
            elif n == 4:
                expected_4 = Fraction(2 * d + 3, 5) if d <= 6 else Fraction(d, 2)
                assert gn == expected_4
            if best_g > pure_g and d not in ncrit_found:
                ncrit_found[d] = {
                    "n_crit": n,
                    "winning_mu": list(best_mu),
                    "g_n": str(gn),
                    "pure_state_lb": str(1 + 2 * pure_g),
                }
            if n <= 6 or (d == 4 and n == 9):
                table.append({
                    "n": n, "d": d,
                    "g_n": str(gn),
                    "winning_mu": list(best_mu),
                    "pure_lb": str(1 + 2 * pure_g),
                    "residue_ub": str(1 + Fraction(2 * qbound, n)),
                })
    assert ncrit_found[4]["n_crit"] == 9
    assert ncrit_found[5]["n_crit"] == 6
    assert ncrit_found[6]["n_crit"] == 5
    assert ncrit_found[7]["n_crit"] == 4
    assert ncrit_found[8]["n_crit"] == 4
        # Verify exact mixed-pure ties one step before strict phase transitions at (d=4, n=8) and (d=6, n=4)
    def S_val(mu, d_val):
        dmu = weyl_dim(mu, d_val)
        return sum(Fraction(-c * weyl_dim(lam, d_val), dmu) for lam, c in addable_boxes(mu, d_val) if c < 0)
    assert S_val((4, 4), 4) == S_val((8,), 4) == Fraction(8, 3)
    assert S_val((2, 2), 6) == S_val((4,), 6) == Fraction(4, 1)
    # Exact d=4 mixed-sector maxima for n=4..8: 2, 32/15, 12/5, 5/2, 8/3
    d4_mixed_max = {}
    expected_d4_mixed = {4: Fraction(2), 5: Fraction(32, 15), 6: Fraction(12, 5), 7: Fraction(5, 2), 8: Fraction(8, 3)}
    for n_val, exp_s in expected_d4_mixed.items():
        mx = max(S_val(mu, 4) for mu in partitions(n_val, 4) if mu != (n_val,))
        assert mx == exp_s, f"d=4 mixed max mismatch at n={n_val}: {mx} != {exp_s}"
        d4_mixed_max[str(n_val)] = str(mx)
    # Verify two-row family mu=(ceil(n/2), floor(n/2)) strictly exceeds pure sector for all d in 4..10, n in n_crit(d)..20
    ncrit_map = {4: 9, 5: 6, 6: 5, 7: 4, 8: 4, 9: 4, 10: 4}
    for d_val, nc in ncrit_map.items():
        for n_val in range(nc, 21):
            mu_2row = ((n_val + 1) // 2, n_val // 2)
            assert S_val(mu_2row, d_val) > S_val((n_val,), d_val)
    return {
        "certificate": "C05",
        "title": "Exact Schur-Weyl State-Transposition Formula, Residue Bound & Mixed-State Phase Transitions",
        "exact_ncrit_by_d": {str(k): v for k, v in sorted(ncrit_found.items())},
        "verified_entries": len(table),
        "samples": table[:30],
    }


# ==============================================================================
# C06: Exact Finite-n Asymptotic Collapse Bound (Theorem 1.1)
# ==============================================================================
def verify_c06_asymptotic_collapse():
    # Exact closed-form upper bound on g_{Nk}^{par}(dA, dB):
    #   a_k = k / (k + D*(D-1))  with D = dA*dB
    #   p_N >= (N - 1) / (N + dA^2 - 1)   for N >= 2
    #   g_{Nk}(1, dB) <= 1 + 2*floor(dB^2 / 4) / (N*k)
    #   UB(N, k) = (2 - a_k)/(p_N * a_k) + ((1 - p_N)/p_N) * (1 + 2*floor(dB^2/4)/(N*k))
    #            = (k + 2*D*(D-1))/k * (N + dA^2 - 1)/(N - 1)
    #              + dA^2/(N - 1) * (1 + 2*floor(dB^2/4)/(N*k))
    samples = []
    for dA, dB in [(2, 2), (2, 3), (3, 2), (3, 3), (4, 4)]:
        D = dA * dB
        g1 = Fraction(dA * (dB - 1) + 1)
        qB = (dB * dB) // 4
        # Evaluate at three scales to prove explicit monotone approach to 1:
        pts = []
        for mult in [1, 10, 100]:
            N = 1 + mult * 2 * dA * dA
            k = mult * 2 * D * (D - 1)
            a_k = Fraction(k, k + D * (D - 1))
            p_N = Fraction(N - 1, N + dA * dA - 1)
            g_state_ub = 1 + Fraction(2 * qB, N * k)
            ub = (2 - a_k) / (p_N * a_k) + ((1 - p_N) / p_N) * g_state_ub
            # Also check closed-form expansion identity
            ub_closed = (
                Fraction(k + 2 * D * (D - 1), k) * Fraction(N + dA * dA - 1, N - 1)
                + Fraction(dA * dA, N - 1) * g_state_ub
            )
            assert ub == ub_closed and ub > 1
            pts.append({"N": N, "k": k, "n": N * k, "ub": str(ub), "below_g1": ub < g1})
        # At mult = 100, ub MUST be strictly below 1 + 1/10!
        assert Fraction(pts[-1]["ub"]) < Fraction(11, 10)
        assert Fraction(pts[0]["ub"]) > Fraction(pts[1]["ub"]) > Fraction(pts[2]["ub"])
        samples.append({"dA": dA, "dB": dB, "g1": str(g1), "points": pts})
    return {
        "certificate": "C06",
        "title": "Exact Finite-n Parallel Comb Convergence to Unity via PBT Linearity + Jucys-Murphy Transposition",
        "samples": samples,
    }



# ==============================================================================
# Pure-stdlib Exact Bivariate Polynomial Ring Q[dA, dB] (Zero Floats, AST=(0,0,0))
# ==============================================================================
class Poly2:
    """Exact polynomial in Q[dA, dB] represented as dict[(ea, eb), Fraction]."""
    __slots__ = ("terms",)

    def __init__(self, terms=None):
        self.terms = {}
        if terms:
            for k, v in terms.items():
                fv = Fraction(v)
                if fv != 0:
                    self.terms[k] = fv

    @staticmethod
    def const(c):
        fc = Fraction(c)
        return Poly2({(0, 0): fc} if fc != 0 else {})

    def __add__(self, other):
        if not isinstance(other, Poly2):
            other = Poly2.const(other)
        res = dict(self.terms)
        for k, v in other.terms.items():
            nv = res.get(k, Fraction(0)) + v
            if nv == 0:
                res.pop(k, None)
            else:
                res[k] = nv
        return Poly2(res)

    def __radd__(self, other):
        return self.__add__(other)

    def __neg__(self):
        return Poly2({k: -v for k, v in self.terms.items()})

    def __sub__(self, other):
        if not isinstance(other, Poly2):
            other = Poly2.const(other)
        return self.__add__(-other)

    def __rsub__(self, other):
        return Poly2.const(other).__sub__(self)

    def __mul__(self, other):
        if not isinstance(other, Poly2):
            other = Poly2.const(other)
        res = {}
        for (a1, b1), v1 in self.terms.items():
            for (a2, b2), v2 in other.terms.items():
                k = (a1 + a2, b1 + b2)
                nv = res.get(k, Fraction(0)) + v1 * v2
                if nv == 0:
                    res.pop(k, None)
                else:
                    res[k] = nv
        return Poly2(res)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __pow__(self, e: int):
        res = Poly2.const(1)
        base = self
        n = e
        while n > 0:
            if n & 1:
                res = res * base
            base = base * base
            n >>= 1
        return res

    def __eq__(self, other):
        if not isinstance(other, Poly2):
            other = Poly2.const(other)
        return self.terms == other.terms

    def eval_at(self, val_a, val_b):
        """Substitute dA=val_a and/or dB=val_b (pass None to keep symbolic)."""
        res = {}
        for (ea, eb), v in self.terms.items():
            c = v
            na, nb = ea, eb
            if val_a is not None:
                c *= Fraction(val_a) ** ea
                na = 0
            if val_b is not None:
                c *= Fraction(val_b) ** eb
                nb = 0
            if c != 0:
                k = (na, nb)
                nv = res.get(k, Fraction(0)) + c
                if nv == 0:
                    res.pop(k, None)
                else:
                    res[k] = nv
        return Poly2(res)


DA = Poly2({(1, 0): Fraction(1)})
DB = Poly2({(0, 1): Fraction(1)})


def build_action_and_causality_poly(basis):
    """Exact symbolic M_act, y_act, tp_vec, C_caus in Q[dA, dB]."""
    sigs = {}
    for p in PERMS:
        for q in PERMS:
            da_p, sig = canonical_diagram(p, q)
            sigs.setdefault(sig, []).append((p, q, da_p))
    _, target_sig = canonical_diagram((1, 0, 2), (1, 0, 2))
    sig_list = sorted(sigs.keys())
    assert len(sig_list) == 13

    M_act = [[Poly2.const(0)] * 18 for _ in range(13)]
    y_act = [Poly2.const(0)] * 13
    for s_idx, sig in enumerate(sig_list):
        if sig == target_sig:
            y_act[s_idx] = Poly2.const(1)
        for p, q, da_p in sigs[sig]:
            ip = PERMS.index(p)
            iq = PERMS.index(q)
            w = DA ** da_p
            for k in range(18):
                b = basis[k][ip][iq]
                if b != 0:
                    M_act[s_idx][k] = M_act[s_idx][k] + w * b

    tr0_I = [DB, Poly2.const(0), Poly2.const(1), Poly2.const(1), Poly2.const(0), Poly2.const(0)]
    tr0_S = [Poly2.const(0), DB, Poly2.const(0), Poly2.const(0), Poly2.const(1), Poly2.const(1)]
    tr12A = [DA ** 2, DA, DA, DA, Poly2.const(1), Poly2.const(1)]

    tp_vec = [Poly2.const(0)] * 18
    C_caus = [[Poly2.const(0)] * 18 for _ in range(4)]
    for k in range(18):
        v0 = [sum((tr0_I[j] * basis[k][i][j] for j in range(6)), Poly2.const(0)) for i in range(6)]
        v1 = [sum((tr0_S[j] * basis[k][i][j] for j in range(6)), Poly2.const(0)) for i in range(6)]
        tp_vec[k] = sum((tr12A[i] * v0[i] for i in range(6)), Poly2.const(0))
        C_caus[0][k] = sum((v1[i] * REPS_Q3[PERMS[i]][0][0] for i in range(6)), Poly2.const(0))
        C_caus[1][k] = sum((v1[i] * REPS_Q3[PERMS[i]][1][0][0][0] for i in range(6)), Poly2.const(0))
        C_caus[2][k] = sum((v1[i] * REPS_Q3[PERMS[i]][1][1][1][0] for i in range(6)), Poly2.const(0))
        C_caus[3][k] = sum((v1[i] * REPS_Q3[PERMS[i]][2][0] for i in range(6)), Poly2.const(0))
    return M_act, y_act, tp_vec, C_caus



def exact_rank_Q(mat):
    """Exact rank of a matrix over Q via Fraction Gaussian elimination."""
    M = [[Fraction(x) for x in row] for row in mat]
    m, n = len(M), len(M[0])
    rk = 0
    for col in range(n):
        piv = None
        for r in range(rk, m):
            if M[r][col] != 0:
                piv = r
                break
        if piv is None:
            continue
        M[rk], M[piv] = M[piv], M[rk]
        pv = M[rk][col]
        M[rk] = [x / pv for x in M[rk]]
        for r in range(m):
            if r != rk and M[r][col] != 0:
                f = M[r][col]
                M[r] = [M[r][j] - f * M[rk][j] for j in range(n)]
        rk += 1
    return rk


def trace_replace_slot_perm(perm, slot: int):
    """Apply normalized partial-trace-and-replacement d * D_r to a permutation in S_3.
    Returns (contracted_perm, power_of_d): if perm fixes slot, power=1 and perm unchanged;
    otherwise splice slot out (power=0) and fix slot in the resulting permutation.
    Specifically: Tr_slot(P_perm) tensor I_slot = d^power * P_{new_perm}.
    """
    if perm[slot] == slot:
        return (perm, 1)
    # Find preimage u with perm[u] == slot; set new_perm[u] = perm[slot], new_perm[slot] = slot
    u = perm.index(slot)
    nxt = list(perm)
    nxt[u] = perm[slot]
    nxt[slot] = slot
    return (tuple(nxt), 0)


def verify_lemma31_abstract_projection_identities():
    """Verify R * P_hat_ch == R and P_hat_ch * R == P_hat_ch identically in Q[dA, dB] on all 36 (p, q)."""
    # Represent linear combinations of (ip, iq) in Q[dA, dB] as dict[(ip, iq), Poly2]
    def add_lc(a, b, scale=None):
        res = dict(a)
        for k, v in b.items():
            vv = v if scale is None else v * scale
            nv = res.get(k, Poly2.const(0)) + vv
            if nv == 0:
                res.pop(k, None)
            else:
                res[k] = nv
        return res

    # On each slot r in {1, 2}, clear denom (dA * dB):
    # dA * dB * Pi_TP_r = dA * dB * I - dA * (dB * D_B,r) + (dA * D_A,r) * (dB * D_B,r)
    # Wait: D_A,r(p) = (1/dA) * dA^{powA} * p'  => dA * D_A,r(p) = dA^{powA} * p'
    #       D_B,r(q) = (1/dB) * dB^{powB} * q'  => dB * D_B,r(q) = dB^{powB} * q'
    def apply_Pi_scaled(lc, slot: int):
        """Applies (dA * dB) * Pi_TP_slot to lc."""
        out = {}
        for (ip, iq), coeff in lc.items():
            p, q = PERMS[ip], PERMS[iq]
            p2, powA = trace_replace_slot_perm(p, slot)
            q2, powB = trace_replace_slot_perm(q, slot)
            ip2, iq2 = PERMS.index(p2), PERMS.index(q2)
            # + dA * dB * (ip, iq)
            out = add_lc(out, {(ip, iq): coeff * DA * DB})
            # - dA * (dB^{powB}) * (ip, iq2)
            out = add_lc(out, {(ip, iq2): -coeff * DA * (DB ** powB)})
            # + (dA^{powA}) * (dB^{powB}) * (ip2, iq2)
            out = add_lc(out, {(ip2, iq2): coeff * (DA ** powA) * (DB ** powB)})
        return out

    def apply_R_scaled(lc, slot: int):
        """Applies dA * R_slot: if q[slot] == slot, applies dA * D_A,slot; else dA * I."""
        out = {}
        for (ip, iq), coeff in lc.items():
            p, q = PERMS[ip], PERMS[iq]
            if q[slot] == slot:
                p2, powA = trace_replace_slot_perm(p, slot)
                ip2 = PERMS.index(p2)
                out = add_lc(out, {(ip2, iq): coeff * (DA ** powA)})
            else:
                out = add_lc(out, {(ip, iq): coeff * DA})
        return out

    # Check both slots r=1,2 and composed R = R1 R2, P = P1 P2 on all 36 basis elements (ip, iq)
    for ip in range(6):
        for iq in range(6):
            e = {(ip, iq): Poly2.const(1)}
            # P_hat_ch scaled by (dA*dB)^2; R scaled by dA^2
            P_e = apply_Pi_scaled(apply_Pi_scaled(e, 1), 2)
            R_e = apply_R_scaled(apply_R_scaled(e, 1), 2)
            # Check R(P(e)) == (dA*dB)^2 * R(e)  (since P is scaled by (dA*dB)^2)
            RP_e = apply_R_scaled(apply_R_scaled(P_e, 1), 2)
            rhs1 = {k: v * (DA ** 2) * (DB ** 2) for k, v in R_e.items()}
            assert RP_e == rhs1, f"R*P != R on ({ip},{iq})"
            # Check P(R(e)) == dA^2 * P(e)  (since R is scaled by dA^2)
            PR_e = apply_Pi_scaled(apply_Pi_scaled(R_e, 1), 2)
            rhs2 = {k: v * (DA ** 2) for k, v in P_e.items()}
            assert PR_e == rhs2, f"P*R != P on ({ip},{iq})"
            # Also check commutation P1 P2 == P2 P1 and R1 R2 == R2 R1
            assert P_e == apply_Pi_scaled(apply_Pi_scaled(e, 2), 1)
            assert R_e == apply_R_scaled(apply_R_scaled(e, 2), 1)
    return True


def verify_universal_polynomial_identities(basis, labels):
    """Certify Table 2 (primal) and all 36 Table 3 (dual slack) identities universally in Q[dA, dB]."""
    M_act, y_act, tp_vec, C_caus = build_action_and_causality_poly(basis)
    # Rows 8 and 9 (zero-based) are identically equal in Q[dA, dB] by transpose symmetry on the 18-dim real symmetric space:
    assert M_act[8] == M_act[9], "Expected duplicate canonical rows 8 and 9 on real symmetric space"

    # --- 1) Universal Primal Identities (clear common denom D_P = 4*(dA+1)*(dA+2)*dB^2*(dB+1)) ---
    D_P = 4 * (DA + 1) * (DA + 2) * (DB ** 2) * (DB + 1)
    scT_P = 4 * (DB ** 2) * (DB + 1)
    scM_P = 4 * (DA + 2) * (DB ** 2) * (DB + 1)
    xpad_P = 12 * (DB ** 2)

    cp = [Poly2.const(0)] * 18
    cm = [Poly2.const(0)] * 18
    cp[0] = 6 * scT_P
    cp[2] = 3 * scT_P + xpad_P
    cm[1] = 3 * scT_P
    cm[2] = xpad_P
    cm[3] = 6 * scT_P

    fac_M = (DA + 2) * (DB + 1)  # scM_P / (4*dB^2)
    cp[5] = 2 * fac_M * (DB - 1) * (DB - 2)
    cp[6] = 3 * fac_M * ((DB + 1) ** 2)
    cp[7] = 3 * fac_M * (DB ** 2 - 1)
    cp[8] = 3 * fac_M * ((DB - 1) ** 2)
    cp[9] = fac_M * (2 * (DB ** 2) + 1)
    cp[10] = fac_M * (2 * (DB ** 2) + 1)
    cp[11] = fac_M * (2 * (DB ** 2) + 1)
    cp[13] = 2 * fac_M * (DB + 1) * (DB + 2)

    cm[4] = 2 * fac_M * (DB - 1) * (DB - 2)
    cm[6] = fac_M * (2 * (DB ** 2) + 1)
    cm[7] = -fac_M * (2 * (DB ** 2) + 1)
    cm[8] = fac_M * (2 * (DB ** 2) + 1)
    cm[9] = 3 * fac_M * ((DB - 1) ** 2)
    cm[10] = -3 * fac_M * (DB ** 2 - 1)
    cm[11] = 3 * fac_M * ((DB + 1) ** 2)
    cm[12] = 2 * fac_M * (DB + 1) * (DB + 2)

    # Check all 13 canonical diagram action equations identically in Q[dA, dB]
    for s in range(13):
        lhs = sum((M_act[s][k] * (cp[k] - cm[k]) for k in range(18)), Poly2.const(0))
        rhs = y_act[s] * D_P
        assert lhs == rhs, f"Universal primal action failed at diagram {s}"

    # Check all 4 parallel causality equations for C_+ and C_- identically in Q[dA, dB]
    for r in range(4):
        assert sum((C_caus[r][k] * cp[k] for k in range(18)), Poly2.const(0)) == 0
        assert sum((C_caus[r][k] * cm[k] for k in range(18)), Poly2.const(0)) == 0

    # Check exact TP normalizations gamma_+ and gamma_- identically in Q[dA, dB]
    gp_lhs = 3 * DB * sum((tp_vec[k] * cp[k] for k in range(18)), Poly2.const(0))
    gp_rhs = (DA * (DB ** 2 - 1) + 2 * DB + 1) * D_P
    assert gp_lhs == gp_rhs
    gm_lhs = 3 * DB * sum((tp_vec[k] * cm[k] for k in range(18)), Poly2.const(0))
    gm_rhs = (DA * (DB ** 2 - 1) - DB + 1) * D_P
    assert gm_lhs == gm_rhs

    # --- 2) Universal Dual Slack Identities (Table 3, clear denom D_D = 18*dB*(dB+2)*(2*dB^2+1)) ---
    D1 = 2 * (DB ** 2) + 1
    D_D = 18 * DB * (DB + 2) * D1
    # Multiply (y, zp, zm) by D_D so every entry is in Q[dA, dB]:
    m_D1 = 18 * DB * (DB + 2)
    m_D3 = 6 * (DB + 2)
    m_D2 = 18 * (DB + 2)

    y0 = (DB ** 2 + 2) * m_D1
    y1 = (9 * DA * (DB ** 2) + 4 * (DB ** 4) - 2 * (DB ** 2) - 2) * m_D3
    y2 = (4 * DA * (DB ** 4) - 2 * DA * (DB ** 2) - 2 * DA + 9 * (DB ** 2)) * m_D3
    y3 = -(
        3 * (DA ** 2) * (DB ** 3) - 12 * (DA ** 2) * (DB ** 2) + 6 * (DA ** 2) * DB
        + 2 * DA * (DB ** 4) - 24 * DA * (DB ** 3) + 17 * DA * (DB ** 2) - 12 * DA * DB + 8 * DA
        + 6 * (DB ** 3) - 24 * (DB ** 2) + 12 * DB
    ) * m_D3
    y4 = (
        3 * (DA ** 2) * (DB ** 2) - 2 * (DA ** 2) * DB
        + 6 * DA * (DB ** 3) - 4 * DA * (DB ** 2) + 3 * DA * DB - 2 * DA
        - 2 * (DB ** 3) + 6 * (DB ** 2) - 2 * DB
    ) * m_D2
    y5 = -(
        2 * (DA ** 2) * (DB ** 4) - 2 * (DA ** 2) * (DB ** 3) + 9 * (DA ** 2) * (DB ** 2) - 4 * (DA ** 2) * DB + 4 * (DA ** 2)
        + 9 * DA * (DB ** 3) - 36 * DA * (DB ** 2) + 18 * DA * DB
        - 22 * (DB ** 3) + 8 * (DB ** 2) - 8 * DB + 4
    ) * m_D3
    y6 = (
        2 * (DA ** 2) * (DB ** 3) - 10 * (DA ** 2) * (DB ** 2) + (DA ** 2) * DB - 2 * (DA ** 2)
        - 6 * DA * (DB ** 3) + 27 * DA * (DB ** 2) - 12 * DA * DB
        + 16 * (DB ** 3) - 2 * (DB ** 2) + 8 * DB - 4
    ) * m_D3
    y7 = (
        11 * (DA ** 2) * (DB ** 3) - 4 * (DA ** 2) * (DB ** 2) + 4 * (DA ** 2) * DB - 2 * (DA ** 2)
        - 9 * DA * (DB ** 3) + 36 * DA * (DB ** 2) - 18 * DA * DB
        - 2 * (DB ** 4) + 13 * (DB ** 3) - 13 * (DB ** 2) + 8 * DB - 6
    ) * m_D3
    y8 = 2 * (
        8 * (DA ** 2) * (DB ** 3) - (DA ** 2) * (DB ** 2) + 4 * (DA ** 2) * DB - 2 * (DA ** 2)
        - 6 * DA * (DB ** 3) + 27 * DA * (DB ** 2) - 12 * DA * DB
        + 10 * (DB ** 3) - 11 * (DB ** 2) + 5 * DB - 4
    ) * m_D3
    y9 = Poly2.const(0)
    y10 = y3
    y11 = -(
        2 * (DA ** 2) * (DB ** 3) - 3 * (DA ** 2) * (DB ** 2)
        - 6 * DA * (DB ** 3) + 4 * DA * (DB ** 2) - 3 * DA * DB + 2 * DA
        - 6 * (DB ** 2) + 4 * DB
    ) * m_D2
    y12 = y4
    y_poly = [y0, y1, y2, y3, y4, y5, y6, y7, y8, y9, y10, y11, y12]

    zp_poly = [
        -(DA + 1) * (DA + 2) * (5 * (DB ** 2) - 2) * m_D3,
        2 * DB * (DA - 1) * (DA + 1) * m_D1,
        -2 * DB * (DA - 1) * (DA + 1) * m_D1,
        Poly2.const(0),
    ]
    zm_poly = [
        Poly2.const(0),
        Poly2.const(0),
        Poly2.const(0),
        -6 * (DA - 2) * (DA - 1) * (DB - 2) * (11 * (DB ** 2) - 4 * DB + 2),
    ]

    # Exact dual objective in Q[dA, dB]
    dual_obj_poly = sum((y_poly[s] * y_act[s] for s in range(13)), Poly2.const(0))
    expected_obj_poly = 6 * (DB + 2) * (2 * DA * (DB ** 2 - 1) * D1 + 9 * (DB ** 2))
    assert dual_obj_poly == expected_obj_poly, "Universal dual objective identity failed"

    # Compute exact polynomial dual slacks D_D * s_+ and D_D * s_-
    sp_poly = [
        tp_vec[k] * D_D
        - sum((M_act[s][k] * y_poly[s] for s in range(13)), Poly2.const(0))
        - sum((C_caus[r][k] * zp_poly[r] for r in range(4)), Poly2.const(0))
        for k in range(18)
    ]
    sm_poly = [
        tp_vec[k] * D_D
        + sum((M_act[s][k] * y_poly[s] for s in range(13)), Poly2.const(0))
        - sum((C_caus[r][k] * zm_poly[r] for r in range(4)), Poly2.const(0))
        for k in range(18)
    ]

    # Compare EVERY SINGLE ONE of the 36 entries identically against Table 3 factored formulas!
    P3 = 2 * (DB ** 3) + 17 * (DB ** 2) - 8 * DB + 4
    P4 = 2 * (DB ** 4) - 7 * (DB ** 3) + 27 * (DB ** 2) - 8 * DB + 4
    da2m1 = (DA - 1) * (DA + 1)
    da_t = (DA + 1) * (DA + 2)
    da_a = (DA - 2) * (DA - 1)

    tab3_sp = [
        Poly2.const(0),
        2 * da_t * (DB - 1) * (DB + 1) * ((DB + 2) ** 2) * (2 * DB - 1),
        Poly2.const(0),
        da_t * ((DB - 2) ** 2) * (DB - 1) * (DB + 2) * (2 * DB + 1),
        2 * DB * da2m1 * (DB - 1) * ((DB + 2) ** 2) * (2 * DB - 1),
        Poly2.const(0),
        2 * da2m1 * ((DB - 1) ** 3) * (DB + 2) * (2 * DB - 1),
        -4 * da2m1 * ((DB - 1) ** 2) * (DB + 1) * (DB + 2) * (2 * DB - 1),
        2 * da2m1 * (DB - 1) * ((DB + 1) ** 2) * (DB + 2) * (2 * DB - 1),
        2 * da2m1 * (DB - 1) * ((DB + 1) ** 2) * (DB + 2) * (2 * DB + 1),
        -4 * da2m1 * (DB - 1) * ((DB + 1) ** 2) * (DB + 2) * (2 * DB + 1),
        2 * da2m1 * (DB - 1) * ((DB + 1) ** 2) * (DB + 2) * (2 * DB + 1),
        2 * DB * da2m1 * (DB - 2) * (DB - 1) * (DB + 2) * (2 * DB - 1),
        Poly2.const(0),
        da_a * (DB - 1) * (DB + 2) * P3,
        2 * da_a * (DB - 2) * ((DB - 1) ** 2) * (DB + 2) * (2 * DB - 1),
        Poly2.const(0),
        Poly2.const(0),
    ]
    tab3_sm = [
        da_t * (DB + 1) * ((DB + 2) ** 3) * (2 * DB - 1),
        Poly2.const(0),
        2 * da_t * (DB - 2) * (DB - 1) * (DB + 1) * (DB + 2) * (2 * DB + 1),
        Poly2.const(0),
        Poly2.const(0),
        2 * DB * da2m1 * (DB + 1) * ((DB + 2) ** 2) * (2 * DB + 1),
        2 * da2m1 * ((DB - 1) ** 2) * (DB + 1) * (DB + 2) * (2 * DB - 1),
        4 * da2m1 * ((DB - 1) ** 2) * (DB + 1) * (DB + 2) * (2 * DB - 1),
        2 * da2m1 * ((DB - 1) ** 2) * (DB + 1) * (DB + 2) * (2 * DB - 1),
        2 * da2m1 * ((DB + 1) ** 3) * (DB + 2) * (2 * DB + 1),
        4 * da2m1 * (DB - 1) * ((DB + 1) ** 2) * (DB + 2) * (2 * DB + 1),
        2 * da2m1 * ((DB - 1) ** 2) * (DB + 1) * (DB + 2) * (2 * DB + 1),
        Poly2.const(0),
        2 * DB * da2m1 * (DB - 2) * (DB + 1) * (DB + 2) * (2 * DB + 1),
        Poly2.const(0),
        24 * DB * D1 * da_a,
        2 * da_a * ((DB - 1) ** 2) * P3,
        da_a * (DB - 2) * P4,
    ]

    for k in range(18):
        assert sp_poly[k] == tab3_sp[k], f"Table 3 s_+ mismatch at k={k} ({labels[k]})"
        assert sm_poly[k] == tab3_sm[k], f"Table 3 s_- mismatch at k={k} ({labels[k]})"

    # --- 3) Small-dimension kernel annihilation: (M_act^T y)[ker(rho_{dA,dB})] == 0 identically! ---
    w_dual_poly = [sum((M_act[s][k] * y_poly[s] for s in range(13)), Poly2.const(0)) for k in range(18)]
    for k, lbl in enumerate(labels):
        a_lbl, b_lbl = lbl.strip("()").split(",")
        if a_lbl != "T0":
            assert w_dual_poly[k].eval_at(1, None) == 0, f"dA=1 kernel annihilation failed at {lbl}"
        if a_lbl == "A0":
            assert w_dual_poly[k].eval_at(2, None) == 0, f"dA=2 kernel annihilation failed at {lbl}"
        if b_lbl == "A0":
            assert w_dual_poly[k].eval_at(None, 2) == 0, f"dB=2 kernel annihilation failed at {lbl}"

    return {
        "primal_action_13_identities_in_Q_dA_dB": True,
        "primal_causality_8_identities_in_Q_dA_dB": True,
        "primal_tp_normalizations_in_Q_dA_dB": True,
        "dual_objective_in_Q_dA_dB": True,
        "dual_table3_36_factored_slacks_in_Q_dA_dB": True,
        "small_dim_kernel_annihilation_dA1_dA2_dB2_symbolic": True,
    }


def main():
    ast_res = run_ast_audit(Path(__file__))
    assert ast_res == (0, 0, 0), f"AST audit failed: {ast_res}"

    basis, labels = build_18_basis_exact()
    M_act_33, _, _, _, _, _ = build_action_and_causality(basis, 3, 3)
    M_act_55, _, _, _, _, _ = build_action_and_causality(basis, 5, 5)
    rk_33 = exact_rank_Q(M_act_33)
    rk_55 = exact_rank_Q(M_act_55)
    assert rk_33 == 12 and rk_55 == 12
    lemma31_ok = verify_lemma31_abstract_projection_identities()
    c01 = {
        "certificate": "C01",
        "title": "18-Dim Real Symmetric Subspace of 20-Dim S_3 x S_3 Commutant & 13 Canonical Diagrams (Generic Rank 12)",
        "basis_dim": len(basis),
        "labels": labels,
        "all_coeffs_strictly_rational": True,
        "canonical_diagrams_count": 13,
        "generic_action_rank_exact_Q_33": rk_33,
        "generic_action_rank_exact_Q_55": rk_55,
        "duplicate_rows_8_eq_9_symbolic_Q_dA_dB": True,
        "lemma31_RP_eq_R_and_PR_eq_P_symbolic_Q_dA_dB": lemma31_ok,
    }
    univ_poly = verify_universal_polynomial_identities(basis, labels)
    c02 = verify_c01_c02(basis)
    c02["universal_symbolic_Q_dA_dB"] = {
        "primal_action_13_identities_in_Q_dA_dB": univ_poly["primal_action_13_identities_in_Q_dA_dB"],
        "primal_causality_8_identities_in_Q_dA_dB": univ_poly["primal_causality_8_identities_in_Q_dA_dB"],
        "primal_tp_normalizations_in_Q_dA_dB": univ_poly["primal_tp_normalizations_in_Q_dA_dB"],
    }
    c03 = verify_c03_dual(basis)
    c03["universal_symbolic_Q_dA_dB"] = {
        "dual_objective_in_Q_dA_dB": univ_poly["dual_objective_in_Q_dA_dB"],
        "dual_table3_36_factored_slacks_in_Q_dA_dB": univ_poly["dual_table3_36_factored_slacks_in_Q_dA_dB"],
        "small_dim_kernel_annihilation_dA1_dA2_dB2_symbolic": univ_poly["small_dim_kernel_annihilation_dA1_dA2_dB2_symbolic"],
    }
    c04 = verify_c04_ico_collapse()
    c05 = verify_c05_state_transposition()
    c06 = verify_c06_asymptotic_collapse()

    certs = [c01, c02, c03, c04, c05, c06]
    manifest = {"ast_audit": list(ast_res), "certificates": {}}
    for c in certs:
        cid = c["certificate"]
        p = CERT_DIR / f"{cid}.json"
        raw = json.dumps(c, indent=2, sort_keys=True) + "\n"
        p.write_text(raw, encoding="utf-8")
        sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        manifest["certificates"][cid] = {"file": f"{cid}.json", "sha256": sha}

    mpath = CERT_DIR / "MANIFEST.json"
    mraw = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    mpath.write_text(mraw, encoding="utf-8")
    print(f"AST_AUDIT={ast_res}")
    print(f"CERTIFICATES_VERIFIED={len(certs)}/6 (C01..C06 + MANIFEST.json)")
    print("ALL_EXACT_RATIONAL_CHECKS_PASS")


if __name__ == "__main__":
    main()
