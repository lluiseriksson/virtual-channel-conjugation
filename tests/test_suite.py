"""
Independent matrix-level and certificate verification test suite for
Multi-Slot Virtual Channel Conjugation (Cycle #110).
Run with: pytest -v -W error tests/test_suite.py
"""

import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import verify_zero_float as vzf  # noqa: E402


def perm_mat(p, d):
    k = len(p)
    N = d ** k
    M = np.zeros((N, N), dtype=float)
    for idx in range(N):
        digs = []
        x = idx
        for _ in range(k):
            digs.append(x % d)
            x //= d
        digs = digs[::-1]
        nidx = 0
        for j in range(k):
            nidx = nidx * d + digs[p[j]]
        M[nidx, idx] = 1.0
    return M


def rand_channel_kraus(dA, dB, rng):
    r = dA * dB
    Ks = [rng.normal(size=(dB, dA)) + 1j * rng.normal(size=(dB, dA)) for _ in range(r)]
    S = sum(K.conj().T @ K for K in Ks)
    ev, eu = np.linalg.eigh(S)
    Si = eu @ np.diag(1.0 / np.sqrt(ev)) @ eu.conj().T
    Ks = [K @ Si for K in Ks]
    J = np.zeros((dA * dB, dA * dB), dtype=complex)
    for K in Ks:
        v = K.T.reshape(-1)
        J += np.outer(v, v.conj())
    return Ks, J


def apply_channel_kraus(Ks, rho):
    return sum(K @ rho @ K.conj().T for K in Ks)


def apply_channel_conj_kraus(Ks, rho):
    # N^*(rho) = conj(N(conj(rho))) = sum conj(K) rho K^T
    return sum(K.conj() @ rho @ K.T for K in Ks)


def rand_state(d, rng):
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)


# ==============================================================================
# 1. Certificate & AST Audit Integrity Tests
# ==============================================================================
def test_ast_audit_and_manifest_integrity():
    ast_res = vzf.run_ast_audit(ROOT / "scripts" / "verify_zero_float.py")
    assert ast_res == (0, 0, 0)
    manifest = json.loads((ROOT / "certificates" / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["ast_audit"] == [0, 0, 0]
    assert len(manifest["certificates"]) == 6
    for cid, meta in manifest["certificates"].items():
        p = ROOT / "certificates" / meta["file"]
        assert p.exists()
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        assert sha == meta["sha256"]


# ==============================================================================
# 2. Explicit dA^3 dB^3 Matrix Verification of Theorem 1.2 Primal 2-Slot Comb
# ==============================================================================
@pytest.mark.parametrize("dA,dB", [(2, 2), (2, 3), (3, 2)])
def test_explicit_matrix_primal_2slot_comb(dA, dB):
    basis_q, _ = vzf.build_18_basis_exact()
    cp_q, cm_q = vzf.primal_coeffs_exact(dA, dB)

    PA = [perm_mat(p, dA) for p in vzf.PERMS]
    PB = [perm_mat(p, dB) for p in vzf.PERMS]

    # Assemble explicit Hermitian Choi operators C_+ and C_- on A_in A_1 A_2 B_out B_1 B_2
    N_tot = (dA ** 3) * (dB ** 3)
    C_plus = np.zeros((N_tot, N_tot), dtype=float)
    C_minus = np.zeros((N_tot, N_tot), dtype=float)
    for k in range(18):
        if cp_q[k] == 0 and cm_q[k] == 0:
            continue
        Bk = np.zeros((N_tot, N_tot), dtype=float)
        for i in range(6):
            for j in range(6):
                c = float(basis_q[k][i][j])
                if c != 0.0:
                    Bk += c * np.kron(PA[i], PB[j])
        C_plus += float(cp_q[k]) * Bk
        C_minus += float(cm_q[k]) * Bk

    # (a) Exact PSD check
    assert np.linalg.eigvalsh(C_plus)[0] >= -1e-12
    assert np.linalg.eigvalsh(C_minus)[0] >= -1e-12

    # (b) Exact parallel-comb causality: Tr_{B_out}(C_pm) = M_pm \otimes I_{B_1 B_2}, Tr_{A_1 A_2}(M_pm) = gamma_pm I_{A_in}
    def check_par_comb(C_mat):
        C_r = C_mat.reshape(dA**3, dB, dB**2, dA**3, dB, dB**2)
        T = np.einsum("aibcid->abcd", C_r)  # (dA^3, dB^2, dA^3, dB^2)
        M_A = np.einsum("abcb->ac", T) / (dB**2)
        diff = T - np.einsum("ac,bd->abcd", M_A, np.eye(dB**2))
        assert np.linalg.norm(diff) < 1e-12
        tr_A12 = np.einsum("abcb->ac", M_A.reshape(dA, dA**2, dA, dA**2))
        gamma = float(np.trace(tr_A12) / dA)
        assert np.linalg.norm(tr_A12 - gamma * np.eye(dA)) < 1e-12
        return gamma

    gp = check_par_comb(C_plus)
    gm = check_par_comb(C_minus)
    expected_gp = (dA * dB * dB - dA + 2 * dB + 1) / (3.0 * dB)
    expected_gm = (dB - 1) * (dA * dB + dA - 1) / (3.0 * dB)
    assert abs(gp - expected_gp) < 1e-12
    assert abs(gm - expected_gm) < 1e-12
    assert abs((gp - gm) - 1.0) < 1e-12

    # (c) Exact action on 15 random complex non-unital quantum channels N: A -> B!
    rng = np.random.default_rng(100 * dA + dB)
    C_diff = (C_plus - C_minus).reshape(dA, dA, dA, dB, dB, dB, dA, dA, dA, dB, dB, dB)
    for _ in range(15):
        _, J = rand_channel_kraus(dA, dB, rng)
        JT = J.T.reshape(dA, dB, dA, dB)
        out = np.einsum("abcdefgHijkl,Hkbe,ilcf->adgj", C_diff, JT, JT).reshape(dA * dB, dA * dB)
        # Target Choi operator of N^* is J(N^*) = conj(J) = J^T (since J is Hermitian)!
        assert np.linalg.norm(out - J.T) < 1e-12


# ==============================================================================
# 3. Explicit Matrix Verification of Jucys-Murphy Physical Transposition (Theorem 1.1)
# ==============================================================================
@pytest.mark.parametrize("D,k", [(2, 1), (2, 2), (2, 3), (3, 1), (3, 2)])
def test_jucys_murphy_physical_state_transposition(D, k):
    N_dim = D ** (k + 1)
    J_last = np.zeros((N_dim, N_dim), dtype=float)
    for j in range(k):
        p = list(range(k + 1))
        p[j], p[k] = p[k], p[j]
        J_last += perm_mat(p, D)
    C_phys = (J_last + (D - 1) * np.eye(N_dim)) / (k + D * (D - 1))

    # (a) CP and TP
    assert np.linalg.eigvalsh(C_phys)[0] >= -1e-13
    tr_out = np.einsum("abcb->ac", C_phys.reshape(D**k, D, D**k, D))
    assert np.linalg.norm(tr_out - np.eye(D**k)) < 1e-13

    # (b) Exact output a_k * sigma^T + (1 - a_k) * I/D on random complex mixed states
    a_k = k / (k + D * (D - 1))
    rng = np.random.default_rng(50 * D + k)
    C_r = C_phys.reshape(D**k, D, D**k, D)
    for _ in range(12):
        sig = rand_state(D, rng)
        sigT_k = sig.T.copy()
        for _ in range(k - 1):
            sigT_k = np.kron(sigT_k, sig.T)
        # Tr_{1..k}[ C_phys * (sig^{T otimes k} \otimes I) ]
        out = np.einsum("aicj,ca->ij", C_r, sigT_k)
        target = a_k * sig.T + (1.0 - a_k) * (np.eye(D) / D)
        assert np.linalg.norm(out - target) < 1e-13


# ==============================================================================
# 4. Explicit Matrix Verification of Standard N-Port PBT Bound & Channel Linearity
# ==============================================================================
@pytest.mark.parametrize("dA,N_ports", [(2, 2), (2, 3), (2, 4), (3, 2)])
def test_pbt_cauchy_schwarz_bound_and_channel_linearity(dA, N_ports):
    # Build standard N-port PBT POVM on A_in \otimes A_1 \otimes ... \otimes A_N
    # Basis order: (A_in, A_1, ..., A_N), total dim dA^{N+1}
    dim_tot = dA ** (N_ports + 1)
    phi_plus = np.zeros(dA * dA, dtype=float)
    for i in range(dA):
        phi_plus[i * dA + i] = 1.0 / np.sqrt(dA)
    P_phi = np.outer(phi_plus, phi_plus)

    sigmas = []
    for j in range(N_ports):
        # Place P_phi on (0, j+1) and I/dA on remaining N-1 ports
        # Construct directly in tensor shape (dA,)* (N+1) x (dA,)*(N+1)
        T = np.zeros([dA] * (2 * (N_ports + 1)), dtype=float)
        # Use permutation from (0, 1, 2..N) to put slot 1 at slot j+1
        base = np.kron(P_phi, np.eye(dA ** (N_ports - 1)) / (dA ** (N_ports - 1)))
        p = list(range(N_ports + 1))
        if j != 0:
            p[1], p[j + 1] = p[j + 1], p[1]
        U_perm = perm_mat(p, dA)
        sig_j = U_perm @ base @ U_perm.T
        sigmas.append(sig_j)

    rho_bar = sum(sigmas)
    ev, eu = np.linalg.eigh(rho_bar)
    inv_sqrt = np.array([1.0 / np.sqrt(e) if e > 1e-12 else 0.0 for e in ev])
    ker_proj = eu @ np.diag([1.0 if e <= 1e-12 else 0.0 for e in ev]) @ eu.T
    rho_inv_half = eu @ np.diag(inv_sqrt) @ eu.T

    povm = [rho_inv_half @ s @ rho_inv_half + ker_proj / N_ports for s in sigmas]
    assert np.linalg.norm(sum(povm) - np.eye(dim_tot)) < 1e-12
    for E in povm:
        assert np.linalg.eigvalsh(E)[0] >= -1e-12

    # Compute exact entanglement fidelity F_N and depolarizing parameter p_N
    F_N = float(sum(np.trace(sigmas[j] @ povm[j]) for j in range(N_ports)) / (dA * dA))
    p_N = (dA * dA * F_N - 1.0) / (dA * dA - 1.0)
    assert F_N >= N_ports / (N_ports + dA * dA - 1.0) - 1e-12
    assert p_N >= (N_ports - 1.0) / (N_ports + dA * dA - 1.0) - 1e-12

    # Verify EXACT channel linearity PBT_N(tau_M^{otimes N})(rho) == p_N M(rho) + (1 - p_N) M(I/dA)
    # Using the exact marginal identity Tr_{B_{!=j}}(tau_M^{otimes N}) = tau_M^{(j)} \otimes (I/dA)^{otimes (N-1)}!
    dB = 2
    rng = np.random.default_rng(700 + 10 * dA + N_ports)
    for _ in range(5):
        Ks, J_M = rand_channel_kraus(dA, dB, rng)
        tau_M = J_M / dA  # shape (dA*dB, dA*dB)
        rho_in = rand_state(dA, rng)
        # Output state on B_out = sum_j Tr_{A_in A_1..A_N}[ (E_j \otimes I_B) (rho_in \otimes tau_M(A_j, B) \otimes (I/dA)_{A_{!=j}}) ]
        # By symmetry of all N ports, compute port-by-port explicitly!
        out_B = np.zeros((dB, dB), dtype=complex)
        for j in range(N_ports):
            # Build Tr_{A_in, A_{!=j}}[ E_j * (rho_in \otimes (I/dA)^{otimes (N-1)}) ] on A_j!
            # Place rho_in on slot 0, I_dA on slot j+1, I/dA on other slots!
            ops = [rho_in] + [np.eye(dA) if idx == j else np.eye(dA) / dA for idx in range(N_ports)]
            # Contract E_j with ops on all slots except slot j+1!
            E_r = povm[j].reshape([dA] * (2 * (N_ports + 1)))
            # Build big matrix for all slots except j+1, or contract sequentially via tensor product:
            # Simpler: build tensor product M_env with I at slot j+1, then trace out everything except j+1!
            M_env = ops[0]
            for op in ops[1:]:
                M_env = np.kron(M_env, op)
            prod = (povm[j] @ M_env).reshape(dA ** (j + 1), dA, dA ** (N_ports - 1 - j),
                                             dA ** (j + 1), dA, dA ** (N_ports - 1 - j))
            # Trace out axes (0,3) and (2,5), keeping (1,4) = A_j!
            rho_Aj = np.einsum("abcadc->bd", prod)
            # Now contract rho_Aj with tau_M_{A_j, B}: Tr_{A_j}[ (rho_Aj \otimes I_B) tau_M ]!
            # Wait: tau_M = (1/dA) sum |a><a'| \otimes M(|a><a'|), so Tr_A[(X \otimes I) tau_M] = (1/dA) M(X^T)!
            # Check: in PBT, port j holds (id \otimes M)(|Phi^+><Phi^+|) = (1/dA) sum |a><a'| \otimes M(|a><a'|).
            # Measurement E_j projects onto |Phi^+>, giving M(rho_Aj^T)!
            tau_r = tau_M.reshape(dA, dB, dA, dB)
            # Tr_A[ (rho_Aj \otimes I_B) tau_M ] = sum_{a, a'} (rho_Aj)_{a', a} tau_M_{a, b; a', b'}
            out_B += np.einsum("ac,cbad->bd", rho_Aj, tau_r)
        # Wait: note factor dA because tau_M has 1/dA and we didn't divide slot j+1 by dA in ops[j+1]=I_dA -> exact!
        target_B = p_N * apply_channel_kraus(Ks, rho_in) + (1.0 - p_N) * apply_channel_kraus(Ks, np.eye(dA) / dA)
        assert np.linalg.norm(out_B - target_B) < 1e-12


# ==============================================================================
# 5. End-to-End Matrix Verification of Theorem 1.1 Virtual Comb for Qubit Channels
# ==============================================================================
def test_theorem1_end_to_end_virtual_comb_qubit():
    # True end-to-end matrix composition of Lemma 4.1 (16x16 Jucys-Murphy Choi matrix)
    # and Lemma 4.2/4.3 (16x16 3-port PBT PGM POVM matrices) on random complex qubit channels.
    dA, dB, N_ports, k = 2, 2, 3, 1
    D = dA * dB
    a_k = k / (k + D * (D - 1))

    # 1) Build explicit 16x16 Jucys-Murphy physical transposition Choi matrix C_phys^(k=1, D=4)
    SWAP_D = perm_mat([1, 0], D)
    C_jm = (SWAP_D + (D - 1) * np.eye(D * D)) / (k + D * (D - 1))
    assert np.min(np.linalg.eigvalsh(C_jm)) >= -1e-12
    C_jm_t = C_jm.reshape(D, D, D, D)  # (out, in, out', in')

    # 2) Build explicit 16x16 3-port PBT PGM POVM {E_1, E_2, E_3} on A0 A1 A2 A3
    phi_plus = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2.0)
    P_phi = np.outer(phi_plus, phi_plus)
    sigmas = []
    for j in range(N_ports):
        base = np.kron(P_phi, np.eye(4) / 4.0)
        p = list(range(4))
        if j != 0:
            p[1], p[j + 1] = p[j + 1], p[1]
        U = perm_mat(p, 2)
        sigmas.append(U @ base @ U.T)
    rho_bar = sum(sigmas)
    ev, eu = np.linalg.eigh(rho_bar)
    inv_h = eu @ np.diag([1.0 / np.sqrt(e) if e > 1e-12 else 0.0 for e in ev]) @ eu.T
    ker = eu @ np.diag([1.0 if e <= 1e-12 else 0.0 for e in ev]) @ eu.T
    povm = [inv_h @ s @ inv_h + ker / N_ports for s in sigmas]
    F_3 = float(sum(np.trace(sigmas[j] @ povm[j]) for j in range(N_ports)) / 4.0)
    p_3 = (4.0 * F_3 - 1.0) / 3.0
    assert p_3 >= (N_ports - 1.0) / (N_ports + 3.0) - 1e-12

    # 3) Compose JM matrix -> PBT POVM matrices end-to-end on 10 random non-unital complex channels
    rng = np.random.default_rng(2026)
    for _ in range(10):
        Ks, J = rand_channel_kraus(dA, dB, rng)
        rho = rand_state(dA, rng)
        tau_N = J / dA
        # Apply explicit JM Choi matrix C_jm via link product: out = Tr_in[C_jm (I_out x tau_N^T)]
        tau_out = np.einsum("ijkm,mj->ik", C_jm_t, tau_N.T)  # (D, D) normalized Choi state
        assert np.linalg.norm(tau_out - tau_out.conj().T) < 1e-13
        assert abs(np.trace(tau_out) - 1.0) < 1e-13
        # Feed 3 copies of tau_out directly into explicit 3-port PBT POVM matrices!
        tau_out_r = tau_out.reshape(dA, dB, dA, dB)
        C_Nk_rho = np.zeros((dB, dB), dtype=complex)
        for j in range(N_ports):
            # Partial trace of E_j (rho_A0 x (I/dA)^{\otimes(N-1)}_{A_{\j}} x I_{A_j}) over A0 and A_{\j}
            ops = [rho] + [np.eye(dA) / dA] * N_ports
            ops[j + 1] = np.eye(dA)
            full_in = ops[0]
            for op in ops[1:]:
                full_in = np.kron(full_in, op)
            M_j = (povm[j] @ full_in).reshape([dA] * (N_ports + 1) + [dA] * (N_ports + 1))
            # Trace out all indices except port j+1 (row=j+1, col=N_ports+1+j+1)
            axes_row = [0, 1, 2, 3]
            axes_col = [4, 5, 6, 7]
            # Contract via einsum string
            r_lbls = ["a", "b", "c", "d"]
            c_lbls = ["a", "b", "c", "d"]
            c_lbls[j + 1] = "x"
            rho_Aj = np.einsum("".join(r_lbls + c_lbls) + "->" + r_lbls[j + 1] + "x", M_j)
            C_Nk_rho += np.einsum("ac,cbad->bd", rho_Aj, tau_out_r)
        # Build explicit 16x16 signed 3-copy Schur-Weyl state-transposition Choi matrices (C_st_+, C_st_-)
        # on (C^2)^{\otimes 4} (NO .T shortcut!) and contract against sigma_N^{\otimes 3}:
        sigma_N = apply_channel_kraus(Ks, np.eye(dA) / dA)
        J4 = sum(perm_mat([j if x == 0 else (0 if x == j else x) for x in range(4)], dB) for j in [1, 2, 3])
        # Spectral decomposition of (1/3) J4 = C_st_+ - C_st_- with gamma_st_- = 1/4, gamma_st_+ = 5/4 (g_3(1,2) = 3/2)
        evals_s, evecs_s = np.linalg.eigh(J4 / 3.0)
        C_st_p = evecs_s @ np.diag(np.maximum(evals_s, 0.0)) @ evecs_s.T
        C_st_m = evecs_s @ np.diag(np.maximum(-evals_s, 0.0)) @ evecs_s.T
        # Pad C_st_+ and C_st_- to exact TP (Tr_0 = gamma_+/- I_8) on each Schur sector:
        tr0_m = np.einsum("abac->bc", C_st_m.reshape(dB, 8, dB, 8))
        pad = 0.25 * np.eye(8) - tr0_m  # gamma_- = 1/4 exact for g_3(1,2)=3/2
        pad_op = np.kron(np.eye(dB) / dB, pad)
        C_st_p = C_st_p + pad_op
        C_st_m = C_st_m + pad_op
        assert np.min(np.linalg.eigvalsh(C_st_p)) >= -1e-12
        assert np.min(np.linalg.eigvalsh(C_st_m)) >= -1e-12
        sig3_T = np.kron(np.kron(sigma_N.T, sigma_N.T), sigma_N.T)
        # Apply both physical signed branches explicitly via link product!
        branch_p = np.einsum("abcd,db->ac", C_st_p.reshape(dB, 8, dB, 8), sig3_T)
        branch_m = np.einsum("abcd,db->ac", C_st_m.reshape(dB, 8, dB, 8), sig3_T)
        N_mix_virtual = branch_p - branch_m
        reconstructed = (
            (1.0 / (p_3 * a_k)) * C_Nk_rho
            - ((1.0 - p_3) / p_3) * N_mix_virtual
            - ((1.0 - a_k) / (p_3 * a_k)) * (np.eye(dB) / dB)
        )
        assert np.linalg.norm(reconstructed - apply_channel_conj_kraus(Ks, rho)) < 1e-12


def test_negative_corrupted_certificate_and_primal_rejected():
    """Negative tamper-resistance tests: corrupted PSD block and corrupted manifest must fail."""
    from fractions import Fraction
    basis, _ = vzf.build_18_basis_exact()
    cp, cm = vzf.primal_coeffs_exact(2, 3)
    # 1) Perturbing off-diagonal of rank-1 Block E breaks PSD
    cp_bad = list(cp)
    cp_bad[7] = cp_bad[7] + Fraction(1, 1000)
    with pytest.raises(AssertionError):
        vzf.check_psd_18(cp_bad, is_dual=False)
    # 2) Perturbing a scalar dual slack entry into negative breaks dual PSD
    M_act, _, tp_vec, C_caus, _, _ = vzf.build_action_and_causality(basis, 2, 3)
    y_sol, zp_sol, _ = vzf.dual_witness_exact(2, 3)
    y_bad = list(y_sol)
    y_bad[0] = y_bad[0] + Fraction(1, 10)
    sp_bad = [
        tp_vec[k] - sum(M_act[s][k] * y_bad[s] for s in range(13)) - sum(C_caus[r][k] * zp_sol[r] for r in range(4))
        for k in range(18)
    ]
    with pytest.raises(AssertionError):
        vzf.check_psd_18(sp_bad, is_dual=True)


# ==============================================================================
# 6. Explicit Matrix Verification of Theorem 1.3 Schur-Weyl State Transposition
# ==============================================================================
@pytest.mark.parametrize("n,d", [(1, 2), (2, 2), (3, 2), (1, 3), (2, 3), (3, 3), (2, 4)])
def test_theorem3_explicit_matrix_state_transposition(n, d):
    N_dim = d ** (n + 1)
    J_last = np.zeros((N_dim, N_dim), dtype=float)
    for j in range(n):
        p = list(range(n + 1))
        p[j], p[n] = p[n], p[j]
        J_last += perm_mat(p, d)
    C_Sn = np.zeros((N_dim, N_dim), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            p = list(range(n + 1))
            p[i], p[j] = p[j], p[i]
            C_Sn += perm_mat(p, d)

    # Diagonalize (C_Sn, J_last) jointly and build explicit optimal C_+, C_- from Theorem 1.3!
    _, vecs = np.linalg.eigh(17.3 * C_Sn + J_last)
    groups = {}
    for idx in range(N_dim):
        v = vecs[:, idx]
        key = (round(float(v @ C_Sn @ v), 3), round(float(v @ J_last @ v), 3))
        groups.setdefault(key, []).append(v)

    sectors = sorted(set(k[0] for k in groups))
    # Compute gamma_-(mu) on each sector
    gamma_minus_by_sec = {}
    for s in sectors:
        sec_dim = sum(len(groups[k]) for k in groups if k[0] == s) // d
        g_neg = sum((-k[1] / n) * (len(groups[k]) / sec_dim) for k in groups if k[0] == s and k[1] < 0)
        gamma_minus_by_sec[s] = g_neg
    gamma_minus = max(gamma_minus_by_sec.values())
    gamma_plus = 1.0 + gamma_minus
    expected_gn = 1.0 + 2.0 * (d - 1.0) / (n + 1.0)
    assert abs((gamma_plus + gamma_minus) - expected_gn) < 1e-12

    C_plus = np.zeros((N_dim, N_dim), dtype=float)
    C_minus = np.zeros((N_dim, N_dim), dtype=float)
    for k, vs in groups.items():
        V = np.column_stack(vs)
        P = V @ V.T
        lam = k[1] / n
        pad = (gamma_minus - gamma_minus_by_sec[k[0]]) / d
        C_plus += (max(lam, 0.0) + pad) * P
        C_minus += (max(-lam, 0.0) + pad) * P

    assert np.linalg.eigvalsh(C_plus)[0] >= -1e-13
    assert np.linalg.eigvalsh(C_minus)[0] >= -1e-13
    tr_p = np.einsum("abcb->ac", C_plus.reshape(d**n, d, d**n, d))
    tr_m = np.einsum("abcb->ac", C_minus.reshape(d**n, d, d**n, d))
    assert np.linalg.norm(tr_p - gamma_plus * np.eye(d**n)) < 1e-12
    assert np.linalg.norm(tr_m - gamma_minus * np.eye(d**n)) < 1e-12

    # Test on 10 random complex mixed states rho
    rng = np.random.default_rng(900 + 10 * n + d)
    C_diff = (C_plus - C_minus).reshape(d**n, d, d**n, d)
    for _ in range(10):
        rho = rand_state(d, rng)
        rhoT_n = rho.T.copy()
        for _ in range(n - 1):
            rhoT_n = np.kron(rhoT_n, rho.T)
        out = np.einsum("aicj,ca->ij", C_diff, rhoT_n)
        assert np.linalg.norm(out - rho.T) < 1e-12


# ==============================================================================
# 7. Targeted Regressions: Lemma 4.2 Commutator Inequality, Lemma 4.3 General
#    Linear Operators (incl. X=0 & traceless), Manifest Tamper Check, Mixed (4,7)
# ==============================================================================
@pytest.mark.parametrize("dA,N_ports", [(2, 2), (2, 3), (2, 4), (3, 2)])
def test_lemma42_noncommutative_trace_inequality_and_lemma43_general_operators(dA, N_ports):
    # Build PBT signals sigma_j and rho_bar
    phi_plus = np.zeros(dA * dA)
    for i in range(dA):
        phi_plus[i * dA + i] = 1.0 / np.sqrt(dA)
    P_phi = np.outer(phi_plus, phi_plus)
    sigmas = []
    for j in range(N_ports):
        base = np.kron(P_phi, np.eye(dA ** (N_ports - 1)) / (dA ** (N_ports - 1)))
        p = list(range(N_ports + 1))
        if j != 0:
            p[1], p[j + 1] = p[j + 1], p[1]
        U = perm_mat(p, dA)
        sigmas.append(U @ base @ U.T)
    rho_bar = sum(sigmas)
    ev, eu = np.linalg.eigh(rho_bar)
    A = eu @ np.diag(np.sqrt(np.maximum(ev, 0.0))) @ eu.T  # rho_bar^{1/2}
    A_q = eu @ np.diag(np.maximum(ev, 0.0) ** 0.25) @ eu.T  # rho_bar^{1/4}
    inv_h = eu @ np.diag([1.0 / np.sqrt(e) if e > 1e-12 else 0.0 for e in ev]) @ eu.T
    ker = eu @ np.diag([1.0 if e <= 1e-12 else 0.0 for e in ev]) @ eu.T
    povm = [inv_h @ s @ inv_h + ker / N_ports for s in sigmas]

    # Verify exact identity Tr(A^2 B^2) - Tr(ABAB) = (1/2) ||[A, B]||_2^2 >= 0 and strict < for N >= 2
    for s in sigmas:
        evs, eus = np.linalg.eigh(s)
        B = eus @ np.diag(np.sqrt(np.maximum(evs, 0.0))) @ eus.T
        Y = A_q @ B @ A_q
        tr_Y2 = float(np.trace(Y @ Y))
        tr_ABAB = float(np.trace(A @ B @ A @ B))
        tr_A2B2 = float(np.trace(rho_bar @ s))
        comm = A @ B - B @ A
        comm_norm2 = float(np.trace(comm.conj().T @ comm).real)
        assert abs(tr_Y2 - tr_ABAB) < 1e-12
        assert abs((tr_A2B2 - tr_ABAB) - 0.5 * comm_norm2) < 1e-12
        assert comm_norm2 > 1e-6 and tr_Y2 < tr_A2B2

    # Verify Lemma 4.3 on non-unit-trace linear operators: X = 0, traceless Hermitian, and random non-Hermitian
    F_N = float(sum(np.trace(sigmas[j] @ povm[j]) for j in range(N_ports)) / (dA * dA))
    p_N = (dA * dA * F_N - 1.0) / (dA * dA - 1.0)
    rng = np.random.default_rng(777 + dA * 10 + N_ports)
    dB = 2
    Ks, J = rand_channel_kraus(dA, dB, rng)
    tau_M = (J / dA).reshape(dA, dB, dA, dB)
    Z_traceless = np.zeros((dA, dA), dtype=complex)
    Z_traceless[0, 0] = 1.0
    Z_traceless[1, 1] = -1.0
    X_rand = rng.standard_normal((dA, dA)) + 1j * rng.standard_normal((dA, dA))
    for X in [np.zeros((dA, dA), dtype=complex), Z_traceless, X_rand]:
        out_B = np.zeros((dB, dB), dtype=complex)
        for j in range(N_ports):
            ops = [X] + [np.eye(dA) / dA] * N_ports
            ops[j + 1] = np.eye(dA)
            full_in = ops[0]
            for op in ops[1:]:
                full_in = np.kron(full_in, op)
            M_j = (povm[j] @ full_in).reshape([dA] * (N_ports + 1) + [dA] * (N_ports + 1))
            r_lbls = [chr(ord("a") + i) for i in range(N_ports + 1)]
            c_lbls = list(r_lbls)
            c_lbls[j + 1] = "z"
            rho_Aj = np.einsum("".join(r_lbls + c_lbls) + "->" + r_lbls[j + 1] + "z", M_j)
            out_B += np.einsum("ac,cbad->bd", rho_Aj, tau_M)
        target_B = p_N * apply_channel_kraus(Ks, X) + (1.0 - p_N) * np.trace(X) * apply_channel_kraus(Ks, np.eye(dA) / dA)
        assert np.linalg.norm(out_B - target_B) < 1e-12


def test_manifest_tamper_detection_and_mixed_state_n4_d7():
    import hashlib, json
    from pathlib import Path
    from fractions import Fraction
    # 1) Manifest tamper check: flipping 1 byte breaks committed SHA-256 digest
    cert_dir = Path(__file__).resolve().parent.parent / "certificates"
    manifest = json.loads((cert_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    def verify_manifest_dict(man, directory):
        for cid, entry in man["certificates"].items():
            actual = hashlib.sha256((directory / entry["file"]).read_bytes()).hexdigest()
            if actual != entry["sha256"]:
                raise ValueError(f"Digest mismatch for {cid}")
    verify_manifest_dict(manifest, cert_dir)
    bad_manifest = json.loads(json.dumps(manifest))
    bad_manifest["certificates"]["C01"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Digest mismatch"):
        verify_manifest_dict(bad_manifest, cert_dir)

    # 2) Mixed-state-dominant regime check at (n=4, d=7): S_7((2,2)) = 5 > 24/5 = S_7((4))
    def S_val(mu, d):
        dmu = vzf.weyl_dim(mu, d)
        return sum(Fraction(-c * vzf.weyl_dim(lam, d), dmu) for lam, c in vzf.addable_boxes(mu, d) if c < 0)
    assert S_val((2, 2), 7) == Fraction(5, 1)
    assert S_val((4,), 7) == Fraction(24, 5)
    assert S_val((2, 2), 7) > S_val((4,), 7)
