"""
Construction of the valence-shell model in the FULL Hilbert space of
2^n_modes states, written as Pauli strings through the Jordan-Wigner
transformation of OpenFermion.

Unlike VQE/Nucleus.py, nothing here is restricted to the basis of allowed
states, be it by particle number, M or parity.  The Hamiltonian and the pool
operators act on the whole Fock space of the n_modes single-particle orbitals.

Contents:
    read_sp / read_h2b      -- reading of the input files
    build_fermionic_H       -- FermionOperator of the nuclear Hamiltonian
    majorana_quartic_terms  -- FermionOperator i*gamma_p gamma_q gamma_r gamma_s
    qubit_hamiltonian       -- QubitOperator, i.e. Pauli strings, of the H
    build_pool_qubit        -- pool of quartic products as QubitOperator
    sparse_from_qubitop     -- sparse 2^n x 2^n matrix of a QubitOperator
"""
import os
from itertools import combinations

import numpy as np
import scipy.sparse as sp

from openfermion.ops import FermionOperator, QubitOperator, MajoranaOperator
from openfermion.transforms import jordan_wigner, get_majorana_operator
from openfermion.linalg import get_sparse_operator


# ----------------------------------------------------------------------
# Reading the input data
# ----------------------------------------------------------------------
def read_sp(folder):
    """Read sp.dat and return the list of single-particle energies eps_i."""
    eps = []
    with open(os.path.join(folder, 'sp.dat')) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith('#'):
                continue
            parts = s.split()
            eps.append(float(parts[-1]))   # last column is eps
    return eps


def read_h2b(folder):
    """Read H2b.dat, where every row is (value, i, j, k, l)."""
    rows = []
    with open(os.path.join(folder, 'H2b.dat')) as f:
        for line in f:
            s = line.split()
            if not s:
                continue
            val = float(s[0])
            i, j, k, l = int(s[1]), int(s[2]), int(s[3]), int(s[4])
            rows.append((val, i, j, k, l))
    return rows


# ----------------------------------------------------------------------
# Fermionic Hamiltonian
# ----------------------------------------------------------------------
def build_fermionic_H(folder):
    """
    Construye el FermionOperator
        H = sum_i eps_i a_i^dag a_i
          + sum_{(val,i,j,k,l)} val * a_i^dag a_j^dag a_k a_l
    with the SAME ordering convention as VQE/Nucleus.excitation_numbers
    (annihilates k and l, creates i and j, with a_l acting first).
    Devuelve (H, n_modes).
    """
    eps = read_sp(folder)
    n_modes = len(eps)

    H = FermionOperator()
    for i, e in enumerate(eps):
        H += FermionOperator(((i, 1), (i, 0)), e)

    # H2b.dat lists the four permutations (i<->j and k<->l) of each term.  The
    # canonical form of the two-body Hamiltonian is
    #     H_2 = sum_{i<j, k<l} V_{ijkl} a_i^dag a_j^dag a_l a_k
    # (annihilation ordered a_l a_k, with a_k acting first).  This choice
    # reproduces EXACTLY the restricted spectrum of VQE/Nucleus.py.

    for (val, i, j, k, l) in read_h2b(folder):
        if i < j and k < l:
            H += FermionOperator(((i, 1), (j, 1), (l, 0), (k, 0)), val)

    return H, n_modes


# ----------------------------------------------------------------------
# Quartic Majorana products, WITHOUT projection
# ----------------------------------------------------------------------
def majorana_quartic_fermionop(p, q, r, s):
    """
    Return the anti-Hermitian FermionOperator  i * gamma_p gamma_q gamma_r gamma_s
    with the OpenFermion convention for the Majorana operators:
        gamma_{2j}   = a_j + a_j^dag
        gamma_{2j+1} = i (a_j^dag - a_j)
    Usamos MajoranaOperator de OpenFermion y lo convertimos a FermionOperator.
    """
    # MajoranaOperator((p,q,r,s)) = gamma_p gamma_q gamma_r gamma_s
    maj = MajoranaOperator((p, q, r, s))
    ferm = maj.to_fermion_operator() if hasattr(maj, 'to_fermion_operator') else None
    if ferm is None:
        # Manual conversion gamma -> a, a^dag
        ferm = _majorana_chain_to_fermion((p, q, r, s))
    return 1j * ferm


def _gamma_fermion(k):
    """gamma_k as a FermionOperator, in the OpenFermion convention."""
    j = k // 2
    if k % 2 == 0:
        return FermionOperator(((j, 0),)) + FermionOperator(((j, 1),))      # a_j + a_j^dag
    else:
        return 1j * (FermionOperator(((j, 1),)) - FermionOperator(((j, 0),)))  # i(a_j^dag - a_j)


def _majorana_chain_to_fermion(indices):
    out = FermionOperator('', 1.0)
    for k in indices:
        out = out * _gamma_fermion(k)
    return out


# ----------------------------------------------------------------------
# Mapping to spins and sparse matrices
# ----------------------------------------------------------------------
def qubit_hamiltonian(folder):
    """Hamiltonian as a QubitOperator, i.e. Pauli strings, via Jordan-Wigner."""
    H_ferm, n_modes = build_fermionic_H(folder)
    return jordan_wigner(H_ferm), n_modes


def build_pool_qubit(n_modes, drop_zero=True, tol=1e-12):
    """
    Pool of quartic Majorana products, as a list of QubitOperator, WITHOUT
    any projection.  It runs over every 0<=p<q<r<s<2*n_modes.
    Devuelve lista de (indices, QubitOperator).
    """
    n_maj = 2 * n_modes
    pool = []
    for (p, q, r, s) in combinations(range(n_maj), 4):
        ferm = majorana_quartic_fermionop(p, q, r, s)
        qop = jordan_wigner(ferm)
        if drop_zero:
            # discard if it is numerically zero
            if len(qop.terms) == 0:
                print('Da nulo, no cadenas de Pauli:', (p, q, r, s), '->', qop)

                continue
            maxc = max(abs(c) for c in qop.terms.values())
            if maxc < tol:
                print('Da nulo, no cadenas de Pauli (despreciables):', (p, q, r, s), '->', qop)
                continue
        pool.append(((p, q, r, s), qop))
    return pool


def sparse_from_qubitop(qop, n_qubits):
    """Sparse 2^n x 2^n matrix (csc) of a QubitOperator."""
    return get_sparse_operator(qop, n_qubits=n_qubits)


# ----------------------------------------------------------------------
# Fock state helpers in the OpenFermion convention
# ----------------------------------------------------------------------
def fock_index(occupied_modes, n_qubits):
    """
    Índice del determinante de Slater con los modos `occupied_modes` ocupados,
    in the OpenFermion convention, where qubit 0 is the most significant bit.
    """
    idx = 0
    for m in occupied_modes:
        idx |= (1 << (n_qubits - 1 - m))
    return idx


def fock_statevector(occupied_modes, n_qubits):
    """Dense state vector of the given Slater determinant."""
    v = np.zeros(2 ** n_qubits, dtype=complex)
    v[fock_index(occupied_modes, n_qubits)] = 1.0
    return v
