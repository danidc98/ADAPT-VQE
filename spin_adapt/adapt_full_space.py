"""
ADAPT-VQE over the FULL Fock space of the valence shell, with the Hamiltonian
and the quartic Majorana products written as Pauli strings through the
Jordan-Wigner transformation of OpenFermion.

Differences with the restricted implementation in VQE/:
  * The state lives in 2^{n_modes} dimensions, not in the physical sector of
    dimension d_H.
  * The pool operators are i*gamma_p gamma_q gamma_r gamma_s WITHOUT any
    projection, so each of them is a single Pauli string.
  * The bare Hamiltonian is attractive, so its global ground state fills every
    orbital.  To aim at the physical state instead, symmetry penalties in N_p,
    N_n and M are added.  With mu=0 the unconstrained behaviour is recovered
    and the ansatz leaks into other particle-number sectors.

Efficient simulation:
  - H_eff, the Hamiltonian plus the penalties, is kept as ONE sparse matrix.
  - Every pool operator is stored as (xmask, zymask, nY, coeff) and applied to
    the state vector with vectorised bitwise operations (numpy 2.x
    np.bitwise_count).  No dense matrices are ever built for the 10^4 quartets.
  - exp(theta*A)|psi> = cosh(theta*a)|psi> + sinh(theta*a) P|psi>, which is
    exact because A = a*P with P a Pauli string, so P^2 = I.
"""
import os
import sys
import time
import argparse
from itertools import combinations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import minimize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from openfermion.ops import FermionOperator
from openfermion.transforms import jordan_wigner
from openfermion.linalg import get_sparse_operator

from full_space_model import (build_fermionic_H, majorana_quartic_fermionop,
                              fock_index)


# ----------------------------------------------------------------------
# Reading of m (angular momentum projection) and species
# ----------------------------------------------------------------------
def read_sp_full(folder):
    """Return the lists eps, m, tz (tz='p'/'n'), one entry per orbital."""
    eps, m, tz = [], [], []
    with open(os.path.join(folder, 'sp.dat')) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith('#'):
                continue
            p = s.split()
            eps.append(float(p[-1]))
            m.append(float(p[4]))
            tz.append(p[5])
    return eps, m, tz


# ----------------------------------------------------------------------
# Effective Hamiltonian with the symmetry penalties
# ----------------------------------------------------------------------
def build_Heff(folder, mu=20.0):
    """
    H_eff = H + mu[(N_p - Np0)^2 + (N_n - Nn0)^2 + M^2]
    where Np0, Nn0 and M0=0 are the values of the reference physical state.
    Devuelve (H_eff_sparse, n_modes, info).  Con mu=0 -> H_eff = H (sin restr.).
    """
    H, n_modes = build_fermionic_H(folder)
    Hs = get_sparse_operator(jordan_wigner(H), n_qubits=n_modes).tocsc()

    eps, mvals, tz = read_sp_full(folder)
    prot = [i for i in range(n_modes) if tz[i] == 'p']
    neut = [i for i in range(n_modes) if tz[i] == 'n']

    info = dict(n_modes=n_modes, prot=prot, neut=neut, m=mvals, eps=eps)
    if mu == 0.0:
        return Hs, n_modes, info

    Np = FermionOperator()
    for i in prot:
        Np += FermionOperator(((i, 1), (i, 0)), 1.0)
    Nn = FermionOperator()
    for i in neut:
        Nn += FermionOperator(((i, 1), (i, 0)), 1.0)
    Mop = FermionOperator()
    for i in range(n_modes):
        Mop += FermionOperator(((i, 1), (i, 0)), mvals[i])

    Nps = get_sparse_operator(jordan_wigner(Np), n_qubits=n_modes).tocsc()
    Nns = get_sparse_operator(jordan_wigner(Nn), n_qubits=n_modes).tocsc()
    Ms = get_sparse_operator(jordan_wigner(Mop), n_qubits=n_modes).tocsc()
    return (Hs, Nps, Nns, Ms), n_modes, info


# ----------------------------------------------------------------------
# Base operators, INDEPENDENT of mu, so they are built ONCE
# ----------------------------------------------------------------------
def build_base_operators(folder):
    """
    Build the sparse operators that do NOT depend on mu:
      * Hs  = Hamiltoniano (Jordan-Wigner)   -> ~7s, el cuello de botella
      * Nps = proton number
      * Nns = neutron number
    These used to be rebuilt at every value of mu inside build_Heff.  Now
    they are computed once and set_mu() only combines Hs + mu*penalty.
    The Majorana pool is cached separately on disk by build_pauli_pool.
    """
    H, n_modes = build_fermionic_H(folder)
    Hs = get_sparse_operator(jordan_wigner(H), n_qubits=n_modes).tocsc()

    eps, mvals, tz = read_sp_full(folder)
    prot = [i for i in range(n_modes) if tz[i] == 'p']
    neut = [i for i in range(n_modes) if tz[i] == 'n']
    info = dict(n_modes=n_modes, prot=prot, neut=neut, m=mvals, eps=eps)

    Np = FermionOperator()
    for i in prot:
        Np += FermionOperator(((i, 1), (i, 0)), 1.0)
    Nn = FermionOperator()
    for i in neut:
        Nn += FermionOperator(((i, 1), (i, 0)), 1.0)
    Nps = get_sparse_operator(jordan_wigner(Np), n_qubits=n_modes).tocsc()
    Nns = get_sparse_operator(jordan_wigner(Nn), n_qubits=n_modes).tocsc()
    return Hs, Nps, Nns, n_modes, info


# ----------------------------------------------------------------------
# Pool of quartic products as Pauli strings (xmask, zymask, nY, coeff)
# ----------------------------------------------------------------------
def _pool_cache_path(n_modes):
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(here, f'pool_cache_n{n_modes}.npz')


def build_pauli_pool(n_modes, use_cache=True):
    """
    For every (p,q,r,s) it builds i*gamma_p..gamma_s, maps it to Pauli form
    through Jordan-Wigner, and extracts its SINGLE Pauli string as the tuple
    (indices, coeff, xmask, zymask, nY).
    The bit of a qubit q is (1 << (n_modes-1-q)), the OpenFermion convention.

    The pool is INDEPENDENT of the nucleus, it only depends on n_modes, so it
    is cached on disk as pool_cache_n{n_modes}.npz and reused.  Building it
    from scratch takes a few seconds, and a scan in mu would otherwise repeat
    that work at every point.  Delete the file to force a rebuild, or pass
    use_cache=False.
    """
    cache = _pool_cache_path(n_modes)
    if use_cache and os.path.isfile(cache):
        data = np.load(cache, allow_pickle=False)
        idx = data['idx']; coeff = data['coeff']
        xm = data['xmask']; zm = data['zymask']; ny = data['nY']
        return [((int(a), int(b), int(c), int(d)), complex(co),
                 int(x), int(z), int(y))
                for (a, b, c, d), co, x, z, y in zip(idx, coeff, xm, zm, ny)
                if int(y) % 2 == 1]

    n_maj = 2 * n_modes
    pool = []
    for (p, q, r, s) in combinations(range(n_maj), 4):
        qop = jordan_wigner(majorana_quartic_fermionop(p, q, r, s))
        terms = list(qop.terms.items())
        if len(terms) == 0:
            continue
        # i*gamma^4 maps onto exactly one Pauli string
        if len(terms) != 1:
            # safeguard: keep the one with the largest |coeff| (should not happen)
            terms.sort(key=lambda t: -abs(t[1]))
        pauli, coeff = terms[0]
        xmask = 0
        zymask = 0
        nY = 0
        # qb is the qubit index and P is X, Y or Z.
        for (qb, P) in pauli:
            bit = 1 << (n_modes - 1 - qb)
            if P in ('X', 'Y'):
                xmask |= bit
            if P in ('Y', 'Z'):
                zymask |= bit
            if P == 'Y':
                nY += 1
        pool.append(((p, q, r, s), complex(coeff), xmask, zymask, nY))

    if use_cache:
        idx = np.array([e[0] for e in pool], dtype=np.int64)
        coeff = np.array([e[1] for e in pool], dtype=complex)
        xm = np.array([e[2] for e in pool], dtype=np.int64)
        zm = np.array([e[3] for e in pool], dtype=np.int64)
        ny = np.array([e[4] for e in pool], dtype=np.int64)
        np.savez(cache, idx=idx, coeff=coeff, xmask=xm, zymask=zm, nY=ny)
    # Only the strings with an ODD number of Y are returned.  An even number
    # gives a purely imaginary A = i*Gamma, whose gradient
    # 2*Re<H psi|A psi> vanishes identically on a real state, and the ansatz
    # state stays real throughout the whole run.
    return [e for e in pool if e[4] % 2 == 1]


# ----------------------------------------------------------------------
# Action of a Pauli string on a state vector
# ----------------------------------------------------------------------
class PauliApplier:
    """Apply P|psi> (without the coeff) given (xmask, zymask, nY)."""
    def __init__(self, dim):
        self.dim = dim
        self.base = np.arange(dim, dtype=np.int64)

# This avoids any matrix product: the Pauli string acts on the state vector
        # directly, through vectorised bitwise operations.
    def apply(self, xmask, zymask, nY, psi):
        # The X mask flips every bit it marks, which is an XOR.
        # The XOR is applied to every basis element (0..2^n_modes-1).
        idx = self.base ^ xmask
        # (-1)^popcount(idx & zymask)
        # The Z mask counts how many of the bits it marks are set, and takes
        # the parity of that count.  An even number gives +1 = 1-2*0 and an
        # odd one gives -1 = 1-2*1.
        sgn = 1 - 2 * (np.bitwise_count(idx & zymask) & 1).astype(np.int64)
        phase = (1j ** nY)
        return phase * sgn * psi[idx]


# ----------------------------------------------------------------------
# ADAPT-VQE in the full Fock space
# ----------------------------------------------------------------------
class FullSpaceADAPT:
    def __init__(self, folder, mu=20.0, max_layers=40, threshold=1e-6,
                 grad_tol=1e-7, verbose=True):
        self.folder = folder
        self.max_layers = max_layers
        self.threshold = threshold
        self.grad_tol = grad_tol
        self.verbose = verbose

        # ---- base operators, independent of mu, built once ----
        # Hs, Nps and Nns.  They used to be rebuilt at every value of mu.
        Hs, Nps, Nns, n_modes, info = build_base_operators(folder)
        self.n_modes = n_modes
        self.dim = 2 ** n_modes
        self.info = info
        self.Hs = Hs.tocsr()
        self.Nps = Nps.tocsc()
        self.Nns = Nns.tocsc()
        self._I = sp.identity(self.dim, format='csc')

        # PauliApplier and the Majorana pool, cached on disk and independent of mu
        self.applier = PauliApplier(self.dim)
        self.pool = build_pauli_pool(n_modes)

        # Reference energies and reference physical state depend only on Hs,
        # the bare Hamiltonian, so they are independent of mu and built once.
        self.E_phys = self._physical_gs()
        self.E_global = None     # computed on demand
        self.ref_modes = self._reference_modes()
        self.ref = np.zeros(self.dim, dtype=complex)
        self.ref[fock_index(self.ref_modes, n_modes)] = 1.0

        # Target Np/Nn of the reference physical state, used by the penalty
        self.Np0 = len(self._ref_occupied_protons())
        self.Nn0 = len(self._ref_occupied_neutrons())

        # Heff depends on mu; also resets the convergence history
        self.set_mu(mu)

    def set_mu(self, mu):
        """Set mu and rebuild ONLY Heff from the base operators already
        cacheados (Hs, Nps, Nns). No reconstruye ni el pool de Majorana ni la
        matriz dispersa de H, por lo que reutilizar el mismo objeto para un
        scan in mu about 7 s cheaper per point.  It also resets the ansatz."""
        self.mu = mu
        if mu == 0.0:
            self.Heff = self.Hs
        else:
            Nps, Nns, I = self.Nps, self.Nns, self._I
            self.Heff = (self.Hs
                         + mu * (Nps - self.Np0 * I) @ (Nps - self.Np0 * I)
                         + mu * (Nns - self.Nn0 * I) @ (Nns - self.Nn0 * I)
                        # + mu * (Ms @ Ms)
                         ).tocsr()
        self._reset_ansatz()

    def _reset_ansatz(self):
        """Empty the ansatz and the histories, so the object can be reused."""
        self.added = []          # operators added (indices, coeff, masks)
        self.params = []
        self.energy_hist = []
        self.rel_error_hist = []
        self.fcalls_hist = []
        self.Np_hist = []        # <Np> per layer, the leakage diagnostic
        self.Nn_hist = []        # <Nn> per layer
        self.fcalls = 0
        self.n_ops_hist = []
        self.n_ops = 0
        self.count_fcalls = False

    # ---- reference states (Li6: 1 proton + 1 neutron, M=0) ----
    # An array of tuples with the occupied mode indices of every physical state.
    def _physical_states(self):
        states = []
        with open(os.path.join(self.folder, 'mb_basis_2.dat')) as f:
            next(f)
            for line in f:
                line = line.strip()
                if not line:
                    continue
                inside = line.split('(', 1)[1].rsplit(')', 1)[0]
                modes = tuple(int(x) for x in inside.replace(',', ' ').split())
                states.append(modes)
        return states

    def _physical_gs(self):
        """Exact ground state in the physical subspace, the reference for the
        relative error.
        It also stores the GS eigenvector, used to pick the reference state."""
        # The physical states, as a list of tuples of single-particle indices
        phys = self._physical_states()
        # Each many-body tuple becomes an index in the full space, 0..2^n_modes-1
        idx = [fock_index(m, self.n_modes) for m in phys]
        Hsub = np.array(self.Hs[np.ix_(idx, idx)].todense())
        ev, evec = np.linalg.eigh((Hsub + Hsub.conj().T) / 2)
        self._gs_vec = evec[:, 0]
        self._phys_modes_cache = phys
        return float(ev[0])

    def _reference_modes(self):
        """Determinant of the physical basis with the largest overlap with the GS."""
        # _physical_gs has already been called in __init__
        # Returns the index of the state with the largest overlap with the physical GS.
        best = int(np.argmax(np.abs(self._gs_vec) ** 2))
        return self._phys_modes_cache[best]

    # 
    def _ref_occupied_protons(self):
        # Target Np, the same for the whole physical basis, read off the first state
        # The single-particle proton indices are stored in self.info['prot'],
        # so this returns the proton modes occupied in the first physical state.
        s0 = self._physical_states()[0]
        return [m for m in s0 if m in self.info['prot']]

    def _ref_occupied_neutrons(self):
        # Same as _ref_occupied_protons, for neutrons
        s0 = self._physical_states()[0]
        return [m for m in s0 if m in self.info['neut']]

    # ---- mechanics of the ansatz ----
    def build_state(self, params):
        psi = self.ref.copy()
        for theta, op in zip(params, self.added):
            _, a, xmask, zymask, nY = op
            Ppsi = self.applier.apply(xmask, zymask, nY, psi)
            psi = np.cosh(theta * a) * psi + np.sinh(theta * a) * Ppsi
        return psi

    def energy(self, params):
        if self.count_fcalls:
            self.fcalls += 1
            # every energy evaluation applies len(self.added) operators to the
            # state vector; the cost is the cumulative count of those operations
            self.n_ops += len(self.added)
        psi = self.build_state(params)
        e = np.vdot(psi, self.Heff @ psi).real
        return e

    def choose_operator(self, psi):
        sigma = self.Heff @ psi
        best_grad = -1.0
        best = None
        for op in self.pool:
            _, a, xmask, zymask, nY = op
            Apsi = a * self.applier.apply(xmask, zymask, nY, psi)
            g = abs(2.0 * np.vdot(sigma, Apsi).real)
            if g > best_grad:
                best_grad = g
                best = op
        return best, best_grad

    def run(self):
        t0 = time.time()
        psi = self.ref.copy()
        e0 = np.vdot(psi, self.Heff @ psi).real
        self.energy_hist.append(e0)
        self.rel_error_hist.append(abs((e0 - self.E_phys) / self.E_phys))
        self.fcalls_hist.append(0)
        self.n_ops_hist.append(0)
        self._track_N(psi)
        if self.verbose:
            print(f"  E0 = {e0:.6f}  (physical GS = {self.E_phys:.6f})")

        next_op, next_grad = self.choose_operator(psi)
        while len(self.added) < self.max_layers and next_grad > self.grad_tol:
            self.added.append(next_op)
            self.params.append(0.0)
            self.count_fcalls = True
            res = minimize(self.energy, self.params, method='L-BFGS-B',
                           options={'ftol': 1e-9, 'gtol': 1e-6})
            self.count_fcalls = False
            self.params = list(res.x)
            psi = self.build_state(self.params)
            e = np.vdot(psi, self.Heff @ psi).real
            rel = abs((e - self.E_phys) / self.E_phys)
            self.energy_hist.append(e)
            self.rel_error_hist.append(rel)
            self.fcalls_hist.append(self.fcalls)
            self.n_ops_hist.append(self.n_ops)
            self._track_N(psi)
            if self.verbose:
                print(f"  layer {len(self.added):2d}: op={next_op[0]} "
                      f"E={e:.6f} rel_err={rel:.3e} grad={next_grad:.3e} "
                      f"fcalls={self.fcalls} n_ops={self.n_ops}")
            if rel < self.threshold:
                break
            next_op, next_grad = self.choose_operator(psi)

        # final <N>, to diagnose particle leakage
        Ntot = sum(np.vdot(psi, self._numop(i) @ psi).real
                   for i in range(self.n_modes))## if self.mu == 0 else None
        self.t_run = time.time() - t0
        return dict(layers=len(self.added),
                    energy=self.energy_hist[-1],
                    rel_error=self.rel_error_hist[-1],
                    fcalls=self.fcalls,
                    n_ops=self.n_ops,
                    E_phys=self.E_phys,
                    t_run=self.t_run,
                    N_final=Ntot,
                    Np_hist=self.Np_hist,
                    Nn_hist=self.Nn_hist,
                    rel_error_layers=list(self.rel_error_hist))

    def _track_N(self, psi):
        """Record <Np> and <Nn> of the current state, one entry per layer."""
        nrm = np.vdot(psi, psi).real
        self.Np_hist.append(float(np.vdot(psi, self.Nps @ psi).real / nrm))
        self.Nn_hist.append(float(np.vdot(psi, self.Nns @ psi).real / nrm))

    def _numop(self, i):
        if not hasattr(self, '_numops'):
            self._numops = {}
        if i not in self._numops:
            op = FermionOperator(((i, 1), (i, 0)), 1.0)
            self._numops[i] = get_sparse_operator(jordan_wigner(op),
                                                  n_qubits=self.n_modes).tocsr()
        return self._numops[i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('nucleus', nargs='?', default='Li6')
    ap.add_argument('--mu', type=float, default=20.0,
                    help='weight of the symmetry penalties (0 = unconstrained)')
    ap.add_argument('--max-layers', type=int, default=40)
    ap.add_argument('--threshold', type=float, default=1e-6)
    args = ap.parse_args()

    folder = os.path.join('nuclei', f'{args.nucleus}_data')
    print(f"=== ADAPT-VQE espacio completo: {args.nucleus}  (mu={args.mu}) ===")
    t0 = time.time()
    adapt = FullSpaceADAPT(folder, mu=args.mu, max_layers=args.max_layers,
                           threshold=args.threshold)
    print(f"  dim espacio = {adapt.dim}, |pool| = {len(adapt.pool)} "
          f"(C(24,4)=10626), preparado en {time.time()-t0:.1f}s")
    res = adapt.run()
    print("\n--- Resultado ---")
    for k, v in res.items():
        print(f"  {k:10s}: {v}")


if __name__ == '__main__':
    main()
