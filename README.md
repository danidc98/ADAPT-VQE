# ADAPT-VQE with a Majorana operator pool for the nuclear shell model

Code behind the Master's Thesis *A Majorana operator pool for ADAPT-VQE in the
nuclear shell model*, by Daniel del Canto de Guzmán, supervised by Arnau Rios
Huguet and co-supervised by Kerman Gallego Lizarribar (Universitat de
Barcelona, Institut de Ciències del Cosmos).

Everything here is a **classical simulation**. Each layer of the ansatz is a
matrix operation on the state vector and the energy is an exact expectation
value. No circuit is run on a quantum device and there is no model of noise,
sampling or gate errors, so the cost figures count the work of the simulation
and not the resources a real machine would need.

---

## The problem

The nuclear shell model describes a nucleus as a set of valence nucleons
moving above an inert core. Here the core is `4He`, the valence space is the
`p` shell, and the interaction is Cohen–Kurath. That leaves 12 single-particle
states, 6 for protons and 6 for neutrons, so after the Jordan–Wigner mapping
the problem lives on **12 qubits**.

Finding the ground state means minimising the energy over that space.
ADAPT-VQE does it by building the trial state one operator at a time:

1. start from a Slater determinant,
2. for every operator `A` in a predefined **pool**, evaluate the energy
   gradient `<psi|[H, A]|psi>`,
3. take the operator with the largest gradient, append `exp(theta A)` to the
   circuit as a new **layer**,
4. re-optimise **all** the parameters with L-BFGS-B,
5. repeat until the energy is converged.

The circuit therefore grows only as much as the particular nucleus requires.
The pool is the design choice that decides everything else.

## What this code compares

| | space | pool | symmetries |
|---|---|---|---|
| **restricted** | physical sector, dimension `d_H` (5 to 84) | fermionic double excitations **or** projected quartic Majorana products | exact, by construction |
| **extended** | full Fock space, `2^12 = 4096` states | quartic Majorana products, unprojected | imposed with a penalty `mu` |

**Fermionic pool.** The usual double excitations
`A_ijkl = a_i^ a_j^ a_l a_k - h.c.`. Under Jordan–Wigner each one becomes a
*sum of eight* Pauli strings, so its exponential needs a long circuit.

**Quartic Majorana pool.** Products `A_pqrs = i g_p g_q g_r g_s` of four
Majorana operators, where `g_2j = a_j + a_j^` and `g_2j+1 = i(a_j^ - a_j)`.
Each one maps onto a **single** Pauli string, which is the whole point: one
standard multiqubit rotation per layer instead of eight. The price is that
these operators **do not conserve the number of particles**, so the ansatz can
wander out of the physical sector.

Two ways out are implemented, and the thesis compares them:

- **Project** each generator onto the physical sector. The symmetries are then
  exact, but the projected operator is no longer a single Pauli string.
- **Penalise** the departure, adding
  `mu [ (N_p - N_p0)^2 + (N_n - N_n0)^2 ]` to the Hamiltonian and working in
  the whole Fock space. The generators stay single Pauli strings, but `mu` has
  to be chosen: too small and the ansatz leaks into sectors with the wrong
  number of nucleons, which have lower energy because the interaction is
  attractive; too large and the optimisation gets harder.

## Two things worth knowing about the pool

**Its size is not known beforehand.** Whether a quartet survives the
projection depends on the determinants of the nucleus, so the code builds all
`C(24,4) = 10626` candidates and discards two groups: those whose projection
is identically zero, and those that come out purely imaginary.

**The second discard is not cosmetic.** A quartet with an *even* number of `Y`
in its Pauli string gives an anti-Hermitian generator that is purely
imaginary, and the gradient `2 Re<H psi|A psi>` of such an operator vanishes
identically on a real state. Since the ansatz stays real, the gradient
criterion can never select them. The code tests the projected matrix rather
than applying a parity rule, and `adapt_tests.py` checks that the two agree.

---

## Layout

```
VQE/                      restricted space
  Nucleus.py                reads the nucleus, builds H, the fermionic pool
                            and the projected quartic Majorana pool
  Ansatze.py                the ansatz and the pool formats
  Methods.py                the ADAPT-VQE and UCC-VQE loops
spin_adapt/               full Fock space
  full_space_model.py       Hamiltonian and Majorana pool via OpenFermion
  adapt_full_space.py       ADAPT-VQE over 4096 states, bitwise Pauli action
nuclei/<X>_data/          input data for the 17 nuclei
  sp.dat                    single-particle states and energies
  H2b.dat                   two-body matrix elements
  mb_basis_2.dat            many-body basis
  <X>.dat                   Hamiltonian in the physical sector
adapt_tests.py            basic checks and small demonstrations
```

This is the minimum needed to run the algorithm in the two forms used in the
thesis and to obtain the metrics. Nothing here draws a figure, and no
campaign over a fixed list of nuclei or penalties is hard-coded, with the sole
exception of `adapt_tests.py`, which fixes concrete parameters so that the
checks can run. The JSON results of the campaigns are not included either;
both entry points return their metrics as a dictionary, so any driver can be
written around them.

## How the full space is simulated

A quartic Majorana monomial is one Pauli string, and a Pauli string acts on a
computational basis state as

```
P|b> = i^{n_Y} (-1)^{|b AND zmask|} |b XOR xmask>
```

with `xmask` the qubits carrying `X` or `Y`, `zmask` those carrying `Y` or
`Z`, and `n_Y` the number of `Y`. The sign uses the bits of the source state.
Each generator is therefore stored as two integers and a phase, and a layer
costs one pass over the 4096 amplitudes with bitwise operations instead of a
matrix product. Since `A^2 = -1`, the exponential is closed:

```
exp(theta A) = cos(theta) + sin(theta) A
```

`adapt_tests.py` verifies the mask formula against the explicit Kronecker
product for every Pauli string of up to three qubits.

---

## Running it

```
pip install -r requirements.txt
python adapt_tests.py
```

Tested with Python 3.12, numpy 2.x, scipy 1.13+, matplotlib and OpenFermion.
`adapt_tests.py` takes a couple of minutes and covers both implementations on
`6He`.

A single nucleus in the restricted space, with either pool:

```python
from adapt_tests import restricted_adapt
restricted_adapt("Li6", pool_format="Majorana")   # or "Reduced"
```

A single nucleus in the full space, at a given penalty:

```python
from adapt_tests import full_space_adapt
full_space_adapt("Li6", mu=3.5)
```

Both return a dictionary with the metrics: the number of layers, the number
of operations, the relative error, the sequence of quartets chosen at every
layer, and in the full space the number of energy evaluations together with
the histories of `N_p` and `N_n`. Sweeping over nuclei or over the penalty is
a loop around them.

## Reproducing the numbers of the thesis

Each command below exercises one of the features the results rest on, on a
nucleus light enough to finish in seconds or a couple of minutes.

**1. Everything at once.** Four checks that need no run, then both
implementations on `6He`.

```
python adapt_tests.py
```

**2. The projected pool and its two discards.** Reproduces the row of
`10Be` in the pool table, and the split by the parity of n_Y.

```
python -c "from VQE.Nucleus import Nucleus; Nucleus('Be10').majorana_quartic_pool()"
```

    Quartic Majorana pool for Be10: 904 of C(24,4)=10626 candidates
      discarded, projection is identically zero :   8752   (n_Y even 4376, n_Y odd 4376)
      discarded, purely imaginary               :    970   (n_Y even 970, n_Y odd 0)
      kept                                      :    904   (n_Y even 0, n_Y odd 904)

**3. Restricted space, both pools on the same nucleus.** The two numbers
quoted for `6Li`: 2888 operations with the projected Majorana pool against
3294 with the fermionic one, nine layers each.

```
python -c "from adapt_tests import restricted_adapt as r; print(r('Li6','Majorana',30)); print(r('Li6','Reduced',30))"
```

**4. Full Fock space, above and below the threshold.** With the penalty of
the thesis `6Li` converges in 17 layers; with a penalty below it the ansatz
leaks to five protons and five neutrons instead of one and one.

```
python -c "from adapt_tests import full_space_adapt as f; print(f('Li6',mu=3.5,max_layers=25))"
python -c "from adapt_tests import full_space_adapt as f; print(f('Li6',mu=1.0,max_layers=12))"
```

**5. The leakage diagnostic, layer by layer.** `Np_hist` and `Nn_hist` are
what the leakage figure of the thesis is drawn from. Here they climb away from
one proton and one neutron.

```
python -c "from adapt_tests import full_space_adapt as f; r=f('Li6',mu=1.0,max_layers=12); print(r['Np_hist']); print(r['Nn_hist'])"
```

**6. The sequence of operators.** The comparison of the paths between the two
pools is built from these lists of indices, one quartet per layer.

```
python -c "from adapt_tests import restricted_adapt as r; print(r('Li6','Majorana',30)['ops_ijkl'])"
```

Anything heavier is the same calls inside a loop over nuclei or over the
penalty. The campaigns of the thesis ran for days on several nodes, and the
budgets differ between them: 200 layers in the restricted basis, 100 in the
scans of the penalty, and up to 200 in the leakage runs.

## The cost metric

Cost is reported as a number of **operations**: the cumulative count of
generator applications to the state vector. Every energy evaluation applies
the whole ansatz, so a call at depth `L` counts `L` operations. Both codes use
the same definition, which is what makes the two spaces and the two pools
comparable.

A per-layer version of this metric was tried and dropped, because it is not
available from the stored data. In the restricted code the history is filled
from the SciPy callback and counts optimiser *iterations*, while in the
extended code the counter records energy *evaluations*. Neither optimiser is
given an analytic jacobian, so an iteration costs one evaluation per parameter
plus one, and the ratio between the two counts grows with the depth of the
ansatz instead of being constant. The two numbers are not comparable, and only
the operation count is quoted.

## Provenance

The restricted-space code in `VQE/` started from the shell-model ADAPT-VQE
implementation of the research group, written by Miquel Carrasco Codina for
his own Master's Thesis, and was extended here with the projected quartic
Majorana pool and the discard of the purely imaginary operators. Everything
under `spin_adapt/` was written for this work.
