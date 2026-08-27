import numpy as np
from numpy import linalg as la
from itertools import combinations
import os

class TwoBodyExcitationOperator():
    """
    Class to define an antihermitian operator corresponding to a two-body excitation. The data of the operator
    is taken from already processed files in the data folder for each nucleus.
    
    Attributes:

    """

    def __init__(self, 
                 label: int,
                 H2b: float, 
                 ijkl: list, 
                 matrix: np.ndarray, 
                 commutator: np.ndarray) -> None:
        """
        Initializes the operator instance, according to its pre-generated data.

        Args:
            label (int): Label of the operator (as it appears on the data files).
            H2b (float): Value of the amplitude of the operator in the hamiltonian.
            ijkl (list): Indices of the two body excitation: (a'_i a'_j a_k a_l).
            matrix (np.ndarray): Matrix representation of the operator.
            commutator (np.ndarray): Commutator of the operator with the Hamiltonian ([H, T]).
        """
        self.label = label
        self.H2b = H2b
        self.ijkl = ijkl
        self.matrix = matrix
        self.commutator = commutator
        

class Nucleus():
    """
    Class to define a nucleus with its Hamiltonian, eigenvalues and eigenvectors, 
    angular momentum and other properties.
        
    Attributes:
        name (str): Name of the nucleus.
        data_folder (str): Path to the folder with the data of the nucleus.
        states (list): List of the basis states of the nucleus.
        H (csc_matrix): Hamiltonian matrix of the nucleus.
        d_H (int): Dimension of the Hamiltonian matrix.
        eig_val (np.ndarray): Eigenvalues of the Hamiltonian.
        eig_vec (np.ndarray): Eigenvectors of the Hamiltonian.
        operators (list): List of all antihermitian operators corresponding to two-body excitations.

    Methods:
        hamiltonian_matrix: Returns the hamiltonian matrix of the nucleus.
        states_list: Returns the list of states of the many-body basis according to the indices of the single-particle states.
        operators_list: Returns the list of ALL antihermitian operators corresponding to two-body excitations.
        excitation_numbers: Returns the new state and parity of the excitation after the action of a two-body excitation operator

    """

    def __init__(self, nuc_name: str) -> None:
        """Initializes the nucleus with its name, angular momentum and magnetic quantum number.
        
        Args:
            nuc_name (str): Name of the nucleus.
        """
        self.name = nuc_name
        self.data_folder = os.path.join(f'nuclei/{self.name}_data')
        self.states = self.states_list()
        self.H = self.hamiltonian_matrix()
        self.d_H = self.H.shape[0]
        self.eig_val, self.eig_vec = la.eigh(self.H)
        self.operators = self.operators_list()
    

    def hamiltonian_matrix(self) -> np.ndarray:
        """
        Returns the hamiltonian matrix of the nucleus.
        
        Returns:
            np.ndarray: Hamiltonian matrix.
        """
        file_path = os.path.join(self.data_folder, f'{self.name}.dat')
        H = np.zeros((self.d_H, self.d_H))
        H_data = np.loadtxt(file_path,delimiter=' ', dtype=float)
        for line in H_data:
            H[int(line[0]), int(line[1])] = line[2]
        return H
    
    def states_list(self) -> list:
        """
        Returns the list of states of the many-body basis according to the indices of the single-particle states.

        Returns:
            list: List of the basis states.
        """
        states = []
        mb_path = os.path.join(self.data_folder, f'mb_basis_2.dat')
        file = open(mb_path, 'r')
        self.d_H = int(file.readline().strip())
        mb_data = np.loadtxt(mb_path, dtype=str, delimiter=' ',skiprows=1)
        for m in mb_data:
            sp_labels = []
            for i in range(1, len(m)):
                label = int(m[i].replace(',','').replace('(','').replace(')',''))
                sp_labels.append(int(label))
            states.append(tuple(sp_labels))
        return states

    
    def operators_list(self) -> list:
        """
        Returns the list of ALL antihermitian operators corresponding to two-body excitations.
        The indices of the avaliable operators are taken from the data files of the nucleus, since it only includes
        those operators that respect the selection rules.

        Returns:
            list[TwoBodyExcitationOperators]: List of antihermitian operators, as TwoBodyExcitationOperator instances.        
        """
        operators = []
        H2b_path = os.path.join(self.data_folder, f'H2b.dat')
        H2b_data = np.loadtxt(H2b_path, dtype=str)
        label = 1
        for h in H2b_data:
            indices = [int(h[1]), int(h[2]), int(h[3]), int(h[4])]
            if indices[0] < indices[1] and indices[2] < indices[3]:
                operator_matrix = np.zeros((self.d_H, self.d_H))
                for state in self.states:
                    new_state, parity = self.excitation_numbers(state, indices)
                    if new_state in self.states:
                        H2b = float(h[0])
                        column = self.states.index(state)
                        row = self.states.index(new_state)
                        this_excitation = np.zeros((self.d_H, self.d_H))
                        this_excitation[row, column] = parity
                        operator_matrix += this_excitation
                        operator_matrix += -this_excitation.T
                        commutator = self.H.dot(operator_matrix) - operator_matrix.dot(self.H)
                if np.allclose(operator_matrix, np.zeros((self.d_H, self.d_H))) == False:
                    operators.append(TwoBodyExcitationOperator(label, H2b, indices, operator_matrix, commutator))
                    label += 1
        return operators

    
    def majorana_quartic_pool(self) -> list:
        """
        Build the pool of anti-Hermitian quartic Majorana operators,
            A_{pqrs} = i * P_N (gamma_p gamma_q gamma_r gamma_s) P_N
        para todos los indices 0 <= p < q < r < s < 2*n_modes, todos distintos.

        Majorana operators:
            gamma_{2j}   = a_j + a_j^dag
            gamma_{2j+1} = i*(a_j^dag - a_j)

        A product of four Majoranas with distinct indices is Hermitian (six
        anticommuting swaps give a +1), so i*gamma_p gamma_q gamma_r gamma_s
        is anti-Hermitian.
        Returns:
            list[TwoBodyExcitationOperator]: the quartic Majorana pool.
        """
        # Number of fermionic modes, read straight from sp.dat, which is more
        # robust than taking the largest occupied index in the basis
        sp_path = os.path.join(self.data_folder, 'sp.dat')
        with open(sp_path, 'r') as f:
            n_modes = sum(1 for line in f if line.strip() and not line.strip().startswith('#'))
        n_majorana = 2 * n_modes
        print("Quartic Majorana pool, n_majorana =", n_majorana)
        # State to Fock integer (bit mask)
        def state_to_int(state):
            result = 0
            for j in state:
                result |= (1 << j)
            return result
  

        mb_ints      = [state_to_int(s) for s in self.states]
        fock_to_mb   = {fi: idx for idx, fi in enumerate(mb_ints)}

        # Jordan-Wigner phase: (-1)^(number of set bits below j)
        def jw_phase(state_int, j):
            lower = state_int & ((1 << j) - 1)
            return (-1) ** bin(lower).count('1')

        # Action of gamma_k on a Fock state
        def apply_gamma(k, state_int):
            j        = k // 2
            is_odd   = (k % 2 == 1)
            phase    = jw_phase(state_int, j)
            occupied = (state_int >> j) & 1
            new_st   = state_int ^ (1 << j)   # bascula el bit j
            if not is_odd:
                # gamma_{2j} = a_j + a_j^dag, real phase
                return new_st, complex(phase)
            else:
                # gamma_{2j+1} = i*(a_j^dag - a_j)
                return new_st, (-1j * phase) if occupied else (1j * phase)

        # Action of i*gamma_p gamma_q gamma_r gamma_s, gamma_s acting first
        def apply_quartic(p, q, r, s, state_int):
            st, a = apply_gamma(s, state_int)
            st, b = apply_gamma(r, st)
            st, c = apply_gamma(q, st)
            st, d = apply_gamma(p, st)
            return st, 1j * a * b * c * d

        operators = []
        label = 1
        # The two discards are counted separately, and each one is split by the
        # parity of n_Y, the number of Y operators in the Pauli string of the
        # quartet.  n_Y is the number of ODD indices among p, q, r, s, because
        # gamma_{2j} carries an X and gamma_{2j+1} carries a Y.
        n_zero = {"even": 0, "odd": 0}   # projection gives identically zero
        n_imag = {"even": 0, "odd": 0}   # survives, but purely imaginary
        n_keep = {"even": 0, "odd": 0}   # kept in the pool
        for (p, q, r, s) in combinations(range(n_majorana), 4):
            parity = "odd" if sum(k % 2 for k in (p, q, r, s)) % 2 else "even"

            # Build the matrix in the many-body basis
            M = np.zeros((self.d_H, self.d_H), dtype=complex)
            for col_idx, fock_col in enumerate(mb_ints):
                final_state, amp = apply_quartic(p, q, r, s, fock_col)
                if final_state in fock_to_mb:
                    row_idx = fock_to_mb[final_state]
                    M[row_idx, col_idx] = amp

            # Anti-Hermitian part, as a numerical safeguard
            A = 0.5 * (M - M.conj().T)

            if np.allclose(A, np.zeros((self.d_H, self.d_H))):
                n_zero[parity] += 1
                continue

            # Discard of the purely imaginary operators.  Their Pauli string
            # has an EVEN number of Y, so A = i*Gamma is imaginary and the
            # gradient 2*Re<H psi|A psi> vanishes identically on real states.
            # Since the ansatz state stays real, only real operators being
            # selected, the gradient criterion can never pick them and they
            # contribute nothing to the pool.
            if np.allclose(A.real, 0.0, atol=1e-12):
                n_imag[parity] += 1
                continue

            commutator = self.H.dot(A) - A.dot(self.H)
            operators.append(TwoBodyExcitationOperator(
                label=label,
                H2b=0.0,
                ijkl=[p, q, r, s],
                matrix=A,
                commutator=commutator
            ))
            label += 1
            n_keep[parity] += 1

        n_cand = sum(1 for _ in combinations(range(n_majorana), 4))
        zero = n_zero["even"] + n_zero["odd"]
        imag = n_imag["even"] + n_imag["odd"]
        assert zero + imag + len(operators) == n_cand
        assert n_imag["odd"] == 0, "an odd n_Y cannot give an imaginary operator"
        assert n_keep["even"] == 0, "an even n_Y cannot survive"

        print(f" Quartic Majorana pool for {self.name}: "
              f"{len(operators)} of C({n_majorana},4)={n_cand} candidates")
        print(f"   discarded, projection is identically zero : {zero:6d}"
              f"   (n_Y even {n_zero['even']}, n_Y odd {n_zero['odd']})")
        print(f"   discarded, purely imaginary               : {imag:6d}"
              f"   (n_Y even {n_imag['even']}, n_Y odd {n_imag['odd']})")
        print(f"   kept                                      : "
              f"{len(operators):6d}   (n_Y even {n_keep['even']}, "
              f"n_Y odd {n_keep['odd']})")
        print(f"   every candidate with n_Y even is discarded: "
              f"{n_zero['even'] + n_imag['even']:6d}")
        return operators


    def excitation_numbers(self, state: tuple, indices: list) -> tuple:
        """
        Returns the new state and parity of the excitation after the action of a two-body excitation operator
        on a state of the basis.

        Args:
            state (tuple): Indices of the single-particle states of a given state of the many-body basis.
            indices (list): Indices of the two-body excitation: (a_i* a_j* a_k a_l).
        Returns:
            tuple: New state after the excitation.  
            int: Parity of the excitation.      
        """
        parity = 1
        if indices[2] in state and indices[3] in state:
            new_state = list(state)
            for i in [indices[3], indices[2]]:
                parity *= (-1)**(new_state.index(i))
                new_state.remove(i)
            for i in [indices[0], indices[1]]:
                new_state.append(i)
                new_state.sort()
                parity *= (-1)**(new_state.index(i))
            return tuple(new_state), parity
        else:
            return tuple(), 0