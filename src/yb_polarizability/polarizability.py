###########################################
######### Alessandro Muzi Falconi #########
#########        21/10/2026       #########
###########################################
"""
Scalar, vector and tensor polarizability of one transition, and total polarizability of a |F, m_F> state.

Formerly polarizability_library.py (the version used by the paper figures). The code is unchanged,
except that the Wigner 6j symbols are remembered instead of being recomputed at every call (_wigner.py).
"""

import numpy as np
from ._wigner import wigner_6j
from sympy import N
import scipy.constants as const

# Universal Constants
c = const.physical_constants["speed of light in vacuum"][0]
h = const.physical_constants["Planck constant"] [0]
hbar = h/(2*np.pi)
eps_0 = const.physical_constants["electric constant"][0]
e = const.physical_constants["elementary charge"][0]
a0 = const.physical_constants["Bohr radius"][0]
au = 1.64877727436* 10**-41   # atomic eletric polarizability C^2 m^2 J^-1

def differential_polarizability(alpha_lower, alpha_upper):
    """
    Compute differential polarizability between two states:
    (alpha_upper - alpha_lower)/alpha_lower

    :param alpha_lower: polarizability of the lower state
    :param alpha_upper: polarizability of the upper state
    :return: differential polarizability
    :rtype: float
    """
    return (alpha_upper - alpha_lower)/alpha_lower

def polarizability_si (alpha):
    """
    Convert polarizability from atomic units to s.i. units: 
    alpha [Hz/(W/cm^2)] = -alpha [a.u.]/(2*eps_0*c)*1e4/h

    :param alpha: polarizability in atomic units
    :return: polarizability in s.i. units: Hz/(W/cm^2)
    :rtype: float
    """
    return -alpha/(2*eps_0*c)*1e4/h 

def polarizability_components_transition(transition, wavelenghts,F, debug = False): 
    """
    Returns the components of the polarizability for a single transition
    :param transition: transition object
    :param wavelenghts: array of wavelenghts in meters
    :param F: F quantum number of the ground state
    :param debug: if True, print debug information
    :return: scalar, vector, tensor components of the polarizability in atomic units
    :rtype: tuple of floats
    """

    if debug: print(f'Transition: {transition.Name}\tWavelenght: {np.round(transition.Lambda*1e9,2)} nm\ttau: {np.round(transition.tau*1e9,2)} ns\tGamma: {np.round(transition.Gamma*transition.beta*1e-6,2)} MHz')

    ## Sanity check:
    ## if F is not in the hyperfine structure of the ground state, return an error
    if F not in transition.GS.F_values:
        raise ValueError(f'F = {F} is not in the hyperfine structure of state {transition.GS.Name} ({transition.GS.F_values})')

    # Definitions
    w = 2*np.pi*c/wavelenghts  # frequency in rad/s of the light
    w0 = transition.Omega      # frequency in rad/s of the considered atomic transition 
    A_t = transition.Gamma     # Einstein A coefficient in rad/s of the considered atomic transition 

    # Quantum numbers of the ground and excited states
    L = transition.GS.L         
    S = transition.GS.S
    J = transition.GS.J
    I = transition.GS.I
    L1 = transition.ES.L
    J1 = transition.ES.J
    excited_state_F_values = transition.ES.F_values # list of F' values for the excited state, i.e. all hyperfine states of the excited state
    # Get omega_tilde (already cubic) for all states
    w_tilde_cube = transition.ES.w_tilde

    # Add isotope shift for fermionic ytterbium isotopes: 
    # reference TO ADD!! for the isotope shift values
    if I == 5/2: # Yb173
        if transition.Name == '1S0 -> 1P1': centroid_isotope_shift = 2*np.pi*291.52*10**6
        elif transition.Name == '1S0 -> 3P1': centroid_isotope_shift = 2*np.pi*555.78*10**6
        elif transition.Name == '1S0 -> 3P0': centroid_isotope_shift = 2*np.pi*551.53839*10**6
        else: centroid_isotope_shift = 0
    elif I == 1/2: # Yb171
        if transition.Name == '1S0 -> 1P1': centroid_isotope_shift = 2*np.pi*939.52*10**6
        elif transition.Name == '1S0 -> 3P1': centroid_isotope_shift = 2*np.pi*1825.72*10**6
        elif transition.Name == '1S0 -> 3P0': centroid_isotope_shift = 2*np.pi*1811.28164*10**6
        else: centroid_isotope_shift = 0
    elif I == 0: # Yb174
        centroid_isotope_shift = 0
    else: raise ValueError(f'Isotope shift not defined for I = {I}. Which isotope are you trying to compute the polarizability for?')
    w0 += centroid_isotope_shift

    # If you are computing the polarizability of state  3P1 or 1P1 you need to consider the transition back from your state to the 1S0 ground state
    # in this case there are no relevant branching ratios or alternative decay channells and w_tilde = w_0
    # The special case of 3P1 -> 1S0 transition back
    if transition.Name == '3P1 -> 1S0' or transition.Name == '1P1 -> 1S0':
        w_tilde_cube = w0**3     
        # I have to swap the spin otherwise the matrix elemet is 0 due to a Wigner 6j 
        S = transition.ES.S
        # Back-transition: the state of interest is the UPPER state of the line.
        # The line strength extracted from Gamma must carry the multiplicity of the
        # upper state; the forward-direction degeneracy ratio loses the factor
        # (2J_upper+1)/(2J_lower+1). Per-line sum rule:
        # alpha_e = -(2J_g+1)/(2J_e+1) * alpha_g.
        back_factor = (2*transition.GS.J + 1) / (2*transition.ES.J + 1)   # = 3 here
    else:
        back_factor = 1

    # Compute |<L|d|L'>|^2 (Eq. B.7 Martin PhD thesis)
    matrix_elem_L = A_t *(3*np.pi*eps_0*hbar*c**3)/w_tilde_cube*((2*L1+1)/(2*L+1))*back_factor
    if debug: print(f'L-matrix element: {np.round(np.sqrt(matrix_elem_L)/(e*a0),2)} a.u.')

    # Compute |<J|d|J'>|^2 (Eq. B.3 Martin PhD thesis)
    matrix_elem_J = matrix_elem_L * (2*J1+1)*(2*L+1)*float(N(wigner_6j(L,L1,1,J1,J,S)))**2
    if debug: print(f'J-matrix element: {np.round(np.sqrt(matrix_elem_J)/(e*a0),2)} a.u.')

    # Initialize vectors for the three polarizability components 
    scalar, vector, tensor = np.zeros(wavelenghts.shape[0]), np.zeros(wavelenghts.shape[0]), np.zeros(wavelenghts.shape[0])

    # Sum over all hyperfine states (F') of the excited states:  
    for F1 in excited_state_F_values:
        # Hyperfine shifts of the fermionic isotopes. Reference: TO ADD!
        # THE 1P1 STATE IS MISSING!
        if I == 5/2 and transition.Name == '1S0 -> 3P1': 
            if F1 == 7/2: delta_hf = - 2*np.pi*2942.48*10**6
            elif F1 == 5/2: delta_hf = + 2*np.pi*1755.63*10**6
            elif F1 == 3/2: delta_hf = + 2*np.pi*(1755.63 + 1475.87)*10**6
        elif I == 1/2 and transition.Name == '1S0 -> 3P1': 
            if F1 == 3/2: delta_hf = + 2*np.pi*1978.89*10**6
            elif F1 == 1/2: delta_hf = - 2*np.pi*3957.78*10**6
        else: 
             delta_hf = 0
        w0_F1 = w0 + delta_hf # frequency of the hyperfine component F': the shift is applied to the centroid, not accumulated over F'
        frequency_dependence_sym = w0_F1/(hbar*((w0_F1**2-w**2)))
        frequency_dependence_antisym = w/(hbar*((w0_F1**2-w**2)))

        matrix_elem_F = matrix_elem_J * (2*J+1)*(2*F1+1) * float(N(wigner_6j(J,J1,1,F1,F,I)))**2
        if debug: print(f'F-matrix element: {np.round(np.sqrt(matrix_elem_F)/(e*a0),2)} a.u.')
        scalar += 2/3*frequency_dependence_sym*matrix_elem_F
        vector += (-1)**(F1+F+1)*np.sqrt(6*F*(2*F+1)/(F+1))* float(N(wigner_6j(1,1,1,F,F,F1)))*frequency_dependence_antisym*matrix_elem_F
        tensor += (-1)**(F1+F)*np.sqrt(40*F*(2*F+1)*(2*F-1)/(3*(F+1)*(2*F+3)))*float(N(wigner_6j(1,1,2,F,F,F1)))*frequency_dependence_sym*matrix_elem_F
        
    # If the transition frequency is negative, i.e. the state under investigation is the excited state of the considered transition, flip the sign of the polarizabilty
    if w0 < 0:
        return -scalar, -vector, -tensor
    else:
        return scalar, vector, tensor
    
def total_polarizability(a_components,F, m_F, chi = 0, theta_k = 90, theta = 0):
    """
    Compute the total polarizability for a given state, given the components of the polarizability, the quantum numbers F and m_F and the angles chi, theta_k and theta.
    :param a_components: components of the polarizability in atomic units 8array). a_components.shape[0] must be 3 (the three polarizability components)
    :param F: F quantum number
    :param m_F: m_F quantum number
    :param chi: light polarization ellipticity parameter in radians (default = 0)
    :param theta_k: angle between the quantization axis and the wave vector direction in degrees (default = 90)
    :param theta: angle between the quantization axis and the light polarization direction in degrees (default = 0)
    :return: total polarizability in atomic units
    :rtype: float
    """
    # Check if the input is in the right shape, if not transpose it
    if a_components.shape[0] != 3:
        raise ValueError("Input a_components should have shape (3, ...). You have to swap axes in the input to correct it.")
    scalar = a_components[0]
    if F!=0 :
        vector = a_components[1]*m_F/F*np.sin(2*chi)*np.cos(np.deg2rad(theta_k))   # Eq. (2) of the paper
        if F != 1/2:
            tensor = a_components[2]*(3*np.cos(np.deg2rad(theta))**2-1)/2 * (3*m_F**2 - F*(F+1))/(F*(2*F-1)) 
        else: tensor = 0
    else: vector, tensor = 0, 0    
    return scalar+vector+tensor