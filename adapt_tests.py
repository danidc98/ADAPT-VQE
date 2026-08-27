"""Basic checks and small demonstrations of the two ADAPT-VQE implementations.

Run the whole file to check that the installation works and that the pieces
behave as they are supposed to:

    python adapt_tests.py

Each function can also be imported and called on its own. Everything here
runs on the lightest nuclei, so the whole file takes a couple of minutes.
"""
import itertools
import os
import sys

import numpy as np

NL = chr(10)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from VQE.Nucleus import Nucleus
from VQE.Ansatze import ADAPTAnsatz
from VQE.Methods import ADAPTVQE
from spin_adapt.adapt_full_space import FullSpaceADAPT


# ---------------------------------------------------------------------------
#  1. the restricted space
# ---------------------------------------------------------------------------
def restricted_adapt(nucleus="He6", pool_format="Majorana", max_layers=20,
                     threshold=1e-6):
    """ADAPT-VQE inside the physical sector.

    pool_format is 'Majorana' for the projected quartic Majorana pool or
    'Reduced' for the fermionic double excitations. Returns the number of
    layers, the number of operations and the relative energy error.
    """
    nuc = Nucleus(nucleus)

    # reference state: the determinant with the largest overlap with the
    # exact ground state
    gs = nuc.eig_vec[:, 0]
    ref_idx = int(np.argmax([abs(np.eye(nuc.d_H)[i] @ gs) ** 2
                             for i in range(nuc.d_H)]))
    ref = np.eye(nuc.d_H)[ref_idx]

    ansatz = ADAPTAnsatz(nucleus=nuc, ref_state=ref, pool_format=pool_format)
    vqe = ADAPTVQE(ansatz=ansatz, method="L-BFGS-B",
                   conv_criterion="Gradient", test_threshold=threshold,
                   stop_at_threshold=True, max_layers=max_layers,
                   return_data=False)
    vqe.run()
    return dict(layers=len(ansatz.added_operators),
                n_ops=int(vqe.tot_operations[-1]),
                rel_error=float(vqe.rel_error[-1]),
                pool_size=len(ansatz.operator_pool),
                d_H=int(nuc.d_H),
                # the quartet chosen at every layer, in order.  Comparing this
                # list between the two pools is what the path analysis is
                # built from
                ops_ijkl=[list(o.ijkl) for o in ansatz.added_operators])


# ---------------------------------------------------------------------------
#  2. the full Fock space
# ---------------------------------------------------------------------------
def full_space_adapt(nucleus="He6", mu=0.63, max_layers=20, threshold=1e-6):
    """ADAPT-VQE over the whole Fock space, with the unprojected Majorana
    pool and the penalty mu that holds the state in the physical sector."""
    carpeta = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "nuclei", "%s_data" % nucleus)
    adapt = FullSpaceADAPT(carpeta, mu=mu, max_layers=max_layers,
                           threshold=threshold)
    adapt.run()
    return dict(layers=len(adapt.added), n_ops=int(adapt.n_ops),
                rel_error=float(adapt.rel_error_hist[-1]),
                fcalls=int(adapt.fcalls),
                # the physical sector this run is supposed to stay in
                Np0=int(adapt.Np0), Nn0=int(adapt.Nn0),
                ops_ijkl=[list(o[0]) for o in adapt.added],
                # one entry per layer.  These are the leakage diagnostic: the
                # converged value is an integer, and if it differs from the
                # physical one the ansatz has left the sector
                Np_hist=[float(x) for x in adapt.Np_hist],
                Nn_hist=[float(x) for x in adapt.Nn_hist],
                rel_error_hist=[float(x) for x in adapt.rel_error_hist])


# ---------------------------------------------------------------------------
#  3. checks that do not need a full run
# ---------------------------------------------------------------------------
def check_pool_is_antihermitian(nucleus="He6"):
    """Every generator has to be anti-Hermitian, or the layer is not unitary."""
    for op in Nucleus(nucleus).majorana_quartic_pool():
        assert np.allclose(op.matrix, -op.matrix.conj().T), op.ijkl
    return True


def check_pool_parity(nucleus="He6"):
    """No surviving generator may have an even number of Y in its Pauli string.

    Such an operator is purely imaginary and its gradient vanishes identically
    on a real state, so the gradient criterion could never select it. The pool
    discards them by testing the projected matrix, not by a parity rule, so
    this check is a genuine test of that discard.
    """
    for op in Nucleus(nucleus).majorana_quartic_pool():
        n_Y = sum(1 for k in op.ijkl if k % 2 == 1)
        assert n_Y % 2 == 1, (op.ijkl, n_Y)
    return True


def check_pauli_masks(n_qubits=3):
    """The bit-mask form used in the full space, checked against the explicit
    Kronecker product for every Pauli string of n_qubits.

        P|b> = i^{n_Y} (-1)^{|b AND zmask|} |b XOR xmask>

    where xmask holds the qubits carrying X or Y, zmask those carrying Y or Z,
    and n_Y counts the Y. The sign uses the bits of the SOURCE state b.
    """
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    M = {"I": I, "X": X, "Y": Y, "Z": Z}

    for cadena in itertools.product("IXYZ", repeat=n_qubits):
        exacta = np.array([[1]], dtype=complex)
        for letra in reversed(cadena):          # qubit 0 = least significant
            exacta = np.kron(exacta, M[letra])

        x = z = nY = 0
        for j, letra in enumerate(cadena):
            if letra in "XY":
                x |= 1 << j
            if letra in "YZ":
                z |= 1 << j
            if letra == "Y":
                nY += 1

        d = 1 << n_qubits
        A = np.zeros((d, d), dtype=complex)
        for b in range(d):
            sgn = (-1) ** bin(b & z).count("1")
            A[b ^ x, b] = (1j ** nY) * sgn
        assert np.allclose(exacta, A), "".join(cadena)
    return True


def check_symmetries(nucleus="He6"):
    """The restricted Hamiltonian must commute with N_p and N_n, which is what
    makes the physical sector invariant and the projection meaningful."""
    nuc = Nucleus(nucleus)
    Np = np.diag([sum(1 for j in st if j < 6) for st in nuc.states])
    Nn = np.diag([sum(1 for j in st if j >= 6) for st in nuc.states])
    assert np.allclose(nuc.H @ Np, Np @ nuc.H)
    assert np.allclose(nuc.H @ Nn, Nn @ nuc.H)
    return True


# ---------------------------------------------------------------------------
def main():
    print("=" * 62)
    print("checks that need no run")
    print("=" * 62)
    for f in (check_pauli_masks, check_symmetries,
              check_pool_is_antihermitian, check_pool_parity):
        f()
        print("  ok   %s" % f.__name__)

    print("\n" + "=" * 62)
    print("restricted space, 6He")
    print("=" * 62)
    for pool in ("Majorana", "Reduced"):
        print(NL + "--- restricted, 6He, %s pool ---" % pool)
        r = restricted_adapt("He6", pool_format=pool)
        print("  %-9s d_H=%d pool=%4d  layers=%d  n_ops=%d  err=%.1e"
              % (pool, r["d_H"], r["pool_size"], r["layers"], r["n_ops"],
                 r["rel_error"]))
        print()

    print("\n" + "=" * 62)
    print("full Fock space, 6He")
    print("=" * 62)
    for mu in (0.63, 14.0):
        print(NL + "--- full space, 6He, mu=%g ---" % mu)
        r = full_space_adapt("He6", mu=mu)
        print("  mu=%-5g layers=%d  n_ops=%d  fcalls=%d  err=%.1e"
              % (mu, r["layers"], r["n_ops"], r["fcalls"], r["rel_error"]))
        print()

    # 6He never leaks, at any penalty, so it cannot show what the penalty is
    # for. 6Li can: below its threshold the ansatz walks out of the sector.
    print(chr(10) + "=" * 62)
    print("particle leakage, 6Li  (physical sector: 1 proton, 1 neutron)")
    print("=" * 62)
    for mu in (3.5, 1.0):
        print(NL + "--- full space, 6Li, mu=%g ---" % mu)
        r = full_space_adapt("Li6", mu=mu, max_layers=12)
        fuga = (abs(r["Np_hist"][-1] - r["Np0"]) > 1e-3 or
                abs(r["Nn_hist"][-1] - r["Nn0"]) > 1e-3)
        print("  mu=%-5g <Np>=%5.2f  <Nn>=%5.2f  err=%.1e   %s"
              % (mu, r["Np_hist"][-1], r["Nn_hist"][-1], r["rel_error"],
                 "LEAKS out of the sector" if fuga else "stays in the sector"))
        print("     <Np> per layer: "
              + " ".join("%.2f" % x for x in r["Np_hist"]))
        print("     <Nn> per layer: "
              + " ".join("%.2f" % x for x in r["Nn_hist"]))
        print()
    print("\nall checks passed")


if __name__ == "__main__":
    main()
