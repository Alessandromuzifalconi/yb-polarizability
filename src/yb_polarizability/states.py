"""
Ytterbium states and E1 transitions used in the sum-over-states polarizability model.

Formerly ytterbium_states_library.py. The physics is unchanged: unused imports were removed, and the
Wigner 6j symbols are remembered instead of being recomputed at every call (_wigner.py).
"""
import numpy as np
from ._wigner import wigner_6j
from sympy import N
import scipy.constants as const

nm = 10**-9
MHz = 10**6

# Loading constants
c = const.physical_constants["speed of light in vacuum"][0]
# h = const.physical_constants["Planck constant"] [0]
amu = const.physical_constants["atomic mass constant"][0]


##############################################################################
## Classes for ytterbium atoms
##############################################################################
class Yb:
    ''' 
    Define some properties of ytterbium atoms
    '''
    def __init__(self, Isotope, m, I):
        self.Isotope = Isotope
        self.m = m*amu
        self.I = I
    
# Here I already define Yb isotopes:      
Yb_171 = Yb(171,170.936323,1/2)
Yb_173 = Yb(173,172.938208,5/2)
Yb_174 = Yb(174,173.938859,0)
               
class State:
    ''' 
    Class of an atomic electronic state
    It contains the relevant quantum numbers in the L-S coupling scheme
    It also defines the hyperfine structure -> but states are considered degenerate i.e. all the hyperfine states have the same energy
    '''    
    def __init__(self, isotope, name, S, L, J, print_state = True, **kwargs):
        # kwargs: 
        # F (float): F quantum number
        # IsHyperfine (bool): True when we are defining an hyperfine state, false for a fine state. Should not be called by user
        # energy in cm^-1
        # parity (int): +1 for even, -1 for odd. Required: used for the E1 selection rule
        self.Name = name
        self.energy = kwargs.get('energy') # Energy is in 1/cm
        parity = kwargs.get('parity')
        if parity not in (1, -1):
            raise ValueError(f'State {name}: parity must be +1 (even) or -1 (odd), got {parity}')
        self.parity = parity

        ## Quantum numbers
        self.S = S
        self.L = L
        self.J = J
        self.mJ = np.linspace(-self.J,self.J,int(2*self.J+1))
        self.I = isotope.I
        F_values = np.arange(np.abs(self.J - self.I), self.J + self.I+1)
        self.F_values = F_values

        # Create hyperfine structure
        HyperfineStructure = []
        IsHyperfine = kwargs.get('IsHyperfine')
        if not IsHyperfine:
            if print_state:
                print(f'New state: {name}\tL: {self.L}\tS: {self.S}\tJ: {self.J}\tparity: {"even" if self.parity == 1 else "odd"}\thyperfine structure: {self.F_values}')
            for f in F_values:
                HyperfineStructure.append(State(isotope,self.Name+' F = %s'%f,self.S,self.L,self.J,F = f, IsHyperfine=True, parity = self.parity))
        else:
            self.F = kwargs.get('F')
            self.mF = np.linspace(-self.F,self.F,int(2*self.F+1))
        self.HyperfineStructure = HyperfineStructure
        self.w_tilde = kwargs.get('w_tilde') 

    def add_omega_tilde(self,w_tilde):
        self.w_tilde = w_tilde

def compute_omega_tilde (considered_es, all_states, verbose = False):
    r"""
    Compute omega tilde for a considered state.
    You need to know all the states to compute that.
    omega tiled = \Sum_{lower energy states} (omega_0)^3 * weight
    weight = (2J'+1)(2L+1) * (6j symbol)^2
    Only E1-allowed decays are counted: the lower state must have opposite parity
    """
    result = 0
    L1 = considered_es.L
    J1 = considered_es.J
    if verbose: 
        print(f'Compute omega tilde for state {considered_es.Name}')
        if considered_es.Name == '1S0': print('No state with lower energy than 1S0: omega tilde = zero')
        elif considered_es.Name == '3P1' or considered_es.Name == '1P1' or considered_es.Name == '3P0' or considered_es.Name == '3P2': print(f'{considered_es.Name} state: enforcing that only 1S0 contributes to omega tilde')
    for state in (all_states):
        if (state.energy < considered_es.energy) and (np.abs(state.J-J1) < 2) and (state.parity != considered_es.parity):
            w0 = 2*np.pi*c*(considered_es.energy-state.energy)*1e2 # in Hz
            weight = 0
            if (considered_es.S == state.S) or (considered_es.Name == '3P1' and state.Name == '1S0'):
                weight = (2*state.J+1)*(2*L1+1)*float(N(wigner_6j(state.L,L1,1,J1,state.J,state.S)))**2 
            if (considered_es.Name == '3P1') and (state.Name == '3P0'):
                weight = 0
            elif (considered_es.Name == '3P2') and (state.Name == '3P1'):
                weight = 0
            if (np.abs(state.L-L1) != 1) and (considered_es.Name not in (['6p2 3P0','6p2 3P1','6p2 3P2'])):
                weight = 0
            if verbose: 
                print(f'{state.Name} has a lower energy than {considered_es.Name}: weight = {np.round(weight,3)}')              
            result+=(w0)**3 * weight
    if verbose: print('\n')
    return result

def compute_beta (ground_state, excited_state):
    """
    Compute beta tilde for a couple of states.
    The omega tilde of the excited state must have been set before (add_omega_tilde)
    """
    if ground_state.parity == excited_state.parity:
        raise ValueError(f'{ground_state.Name} -> {excited_state.Name} is E1-forbidden (same parity)')
    w_tilde = excited_state.w_tilde # omega tilde of excited state
    if w_tilde is None:
        raise ValueError(f'omega tilde of {excited_state.Name} is not set: call add_omega_tilde(compute_omega_tilde(...)) on all states first')
    w0 = 2*np.pi*c*(excited_state.energy - ground_state.energy)*1e2
    beta = w0**3/w_tilde * (2*ground_state.J + 1)*(2*excited_state.L+1) * (N(wigner_6j(ground_state.L,excited_state.L,1,excited_state.J,ground_state.J,ground_state.S)))**2 # Eq. B.8 Martin thesis
    return float(beta)

class Transition:
    ''' 
    Class of an atomic transition between an electronic ground (GS) and excited (ES) state.
    - GS and ES: istances of the State class
    - Lambda:is the transition wavelength in m (not in nm!)
    - Gamma: must be passed as 2pi*gamma -> e.g. 2pi * 30 MHz for 1S0->1P1 transition
    - Is: saturation intensity in mW/cm^2
    '''  
    def __init__(self, GS, ES, Lambda, Gamma, beta = 1,print_trans = True, **kwargs):
        self.Name = GS.Name + ' -> ' + ES.Name
        self.GS = GS
        self.ES = ES
        self.Gamma = Gamma 
        self.tau = 1/self.Gamma
        self.Lambda = Lambda
        self.Frequency = c/Lambda 
        self.Omega = 2*np.pi*self.Frequency
        if kwargs.get('Is'): self.Isat = 10*kwargs.get('Is') # convert mW/cm^2 in W/m^2
        self.RME = kwargs.get('RME')
        self.beta = beta # Branching ratio into other lower lying states
        if print_trans: print(f'New transition: {self.Name}\t\tWavelenght: {np.round(self.Lambda*1e9,1)} nm\ttau = {np.round(self.tau*1e9,2)} ns\tGamma: {np.round(self.Gamma*1e-6*self.beta,2)} MHz\tbeta: {np.round(self.beta,4)}')
        # Sanity check
        freq = c*(ES.energy-GS.energy)*1e2 # Hz?
        if np.abs(c/freq - self.Lambda) > 0.1e-9:
            print('Error!! Energy and frequency do not match for this transition')
            print(f'Computed wavelength: {np.round(c/freq*1e9,2)}, input wavelenght: {np.round(self.Lambda*1e9,2)} nm')


def initialize_Yb_states (isotope, include_clock = True, print_states = True):
    '''
    Define all the states that will be considered in our calculations
    State(isotope, name, S, L, J, energy in cm^-1)
    '''
    all_states = []
    # Ground state
    _1S0 = State(isotope,"1S0",0,0,0,energy = 0,parity = +1, print_state = print_states)
    all_states.append(_1S0)
    # 1P1 excited state
    _1P1 = State(isotope,"1P1",0,1,1,energy = 25068.222,parity = -1, print_state = print_states)
    all_states.append(_1P1)
    # 3P1 excited state
    _3P1 = State(isotope,"3P1",1,1,1,energy = 17992.007,parity = -1, print_state = print_states)
    all_states.append(_3P1)
    if include_clock:
        # 3P0 excited state 
        _3P0 = State(isotope,"3P0",1,1,0,energy = 17288.439,parity = -1, print_state = print_states)
        all_states.append(_3P0)
        _3P2 = State(isotope,"3P2",1,1,2,energy = 1/(507.3e-7),parity = -1, print_state = print_states)
        all_states.append(_3P2)
    
    # Excited states from 1S0: 
    # Core state
    _core = State(isotope,"core state",0,1,1, energy = 1/(346.536e-7),parity = -1, print_state = print_states) # 4f13 5d 6s2: odd
    all_states.append(_core)
    # 6s7p 1P1
    _6s7p_1P1 = State(isotope,"6s7p 1P1",0,1,1,energy = 40563.97,parity = -1, print_state = print_states)
    all_states.append(_6s7p_1P1)
    # 6s8p 1P1
    _6s8p_1P1 = State(isotope,"6s8p 1P1",0,1,1,energy = 44017.60,parity = -1, print_state = print_states)
    all_states.append(_6s8p_1P1)

    ## Excited states from 3P1 and 3P0
    # 6s5d 3D1 
    _6s5d_3D1 = State(isotope,"6s5d 3D1",1,2,1, energy = 24489.102,parity = +1, print_state = print_states)
    all_states.append(_6s5d_3D1)
    # 6s5d 3D2 
    _6s5d_3D2 = State(isotope,"6s5d 3D2",1,2,2, energy = 24751.948,parity = +1, print_state = print_states)
    all_states.append(_6s5d_3D2)
    # 6s7s 3S1
    _6s7s_3S1 = State(isotope,"6s7s 3S1",1,0,1, energy = 32694.692,parity = +1, print_state = print_states)
    all_states.append(_6s7s_3S1)
    # 6s6d 3D1
    _6s6d_3D1 = State(isotope,"6s6d 3D1",1,2,1, energy = 39808.72,parity = +1, print_state = print_states)
    all_states.append(_6s6d_3D1)
    # 6s6d 3D2
    _6s6d_3D2 = State(isotope,"6s6d 3D2",1,2,2, energy = 39838.04,parity = +1, print_state = print_states)
    all_states.append(_6s6d_3D2)
    # 6s8s 3S1
    _6s8s_3S1 = State(isotope,"6s8s 3S1",1,0,1, energy = 41615.04,parity = +1, print_state = print_states) 
    all_states.append(_6s8s_3S1)
    # 6s7d 3D1
    _6s7d_3D1 = State(isotope,"6s7d 3D1",1,2,1, energy = 44311.38,parity = +1, print_state = print_states)
    all_states.append(_6s7d_3D1)
    # 6s7d 3D2
    _6s7d_3D2 = State(isotope,"6s7d 3D2",1,2,2, energy = 44313.05,parity = +1, print_state = print_states)
    all_states.append(_6s7d_3D2)
    # 6p2 3P0
    _6p2_3P0 = State(isotope,"6p2 3P0",1,1,0,energy = 42436.91,parity = +1, print_state = print_states) # Blagoev: 42436.91, Karacoban: 42511.300
    all_states.append(_6p2_3P0)
    # 6p2 3P1
    _6p2_3P1 = State(isotope,"6p2 3P1",1,1,1,energy = 43805.42,parity = +1, print_state = print_states) # Karacoban says 43835.3, Blagoev: 43805.42
    all_states.append(_6p2_3P1)
    # 6p2 3P2
    _6p2_3P2 = State(isotope,"6p2 3P2",1,1,2,energy = 44760.37,parity = +1, print_state = print_states) # Blagoev 44760.37, Karacoban: 44540.599
    all_states.append(_6p2_3P2)
    # 6s9s 3S1
    _6s9s_3S1 = State(isotope,"6s9s 3S1",1,0,1,energy = 45121.37,parity = +1, print_state = print_states)
    all_states.append(_6s9s_3S1)

    ## Excited states from 1P1
    # 6s7s 1S0
    _6s7s_1S0 = State(isotope,"6s7s 1S0",0,0,0,energy = 34350.65,parity = +1, print_state = print_states)
    all_states.append(_6s7s_1S0)
    # 6s8s 1S0
    _6s8s_1S0 = State(isotope,"6s8s 1S0",0,0,0,energy = 41939.90,parity = +1, print_state = print_states)
    all_states.append(_6s8s_1S0)
    # 6s10s 1S0
    _6s10s_1S0 = State(isotope,"6s10s 1S0",0,0,0,energy = 46893.2,parity = +1, print_state = print_states)
    all_states.append(_6s10s_1S0)
    # 6s11s 1S0
    _6s11s_1S0 = State(isotope,"6s11s 1S0",0,0,0,energy = 47808.5,parity = +1, print_state = print_states)
    all_states.append(_6s11s_1S0)
    # 6s12s 1S0
    _6s12s_1S0 = State(isotope,"6s12s 1S0",0,0,0,energy = 48723.5,parity = +1, print_state = print_states)
    all_states.append(_6s12s_1S0)
    # 6s13s 1S0
    _6s13s_1S0 = State(isotope,"6s13s 1S0",0,0,0,energy = 49046.4,parity = +1, print_state = print_states)
    all_states.append(_6s13s_1S0)
    # 6s14s 1S0
    _6s14s_1S0 = State(isotope,"6s14s 1S0",0,0,0,energy = 49302.5,parity = +1, print_state = print_states)
    all_states.append(_6s14s_1S0)
    # 6s15s 1S0
    _6s15s_1S0 = State(isotope,"6s15s 1S0",0,0,0,energy = 49499.2,parity = +1, print_state = print_states)
    all_states.append(_6s15s_1S0)
    # 6s16s 1S0
    _6s16s_1S0 = State(isotope,"6s16s 1S0",0,0,0,energy = 49650.1,parity = +1, print_state = print_states)
    all_states.append(_6s16s_1S0)
    # 6s17s 1S0
    _6s17s_1S0 = State(isotope,"6s17s 1S0",0,0,0,energy = 49767.9,parity = +1, print_state = print_states)
    all_states.append(_6s17s_1S0)

    # 6p2 1S0
    _6p2_1S0 = State(isotope,"6p2 1S0",0,0,0,energy = 48344.4,parity = +1, print_state = print_states)
    all_states.append(_6p2_1S0)
    # 6p2 1D2
    _6p2_1D2 = State(isotope,"6p2 1D2",0,2,2,energy = 47421.0,parity = +1, print_state = print_states)
    all_states.append(_6p2_1D2)
    # 6s6d 1D2
    _6s6d_1D2 = State(isotope,"6s6d 1D2",0,2,2,energy = 40061.51,parity = +1, print_state = print_states)
    all_states.append(_6s6d_1D2)
    # 6s7d 1D2
    _6s7d_1D2 = State(isotope,"6s7d 1D2",0,2,2,energy = 44357.60,parity = +1, print_state = print_states)
    all_states.append(_6s7d_1D2)
    # 6s8d 1D2
    _6s8d_1D2 = State(isotope,"6s8d 1D2",0,2,2,energy = 46405.60,parity = +1, print_state = print_states)
    all_states.append(_6s8d_1D2)
    # 6s9d 1D2
    _6s9d_1D2 = State(isotope,"6s9d 1D2",0,2,2,energy = 47821.70,parity = +1, print_state = print_states)
    all_states.append(_6s9d_1D2)
    # 6s10d 1D2
    _6s10d_1D2 = State(isotope,"6s10d 1D2",0,2,2,energy = 48403.50,parity = +1, print_state = print_states)
    all_states.append(_6s10d_1D2)
    # 6s11d 1D2
    _6s11d_1D2 = State(isotope,"6s11d 1D2",0,2,2,energy = 48883.10,parity = +1, print_state = print_states)
    all_states.append(_6s11d_1D2)
    # 6s12d 1D2
    _6s12d_1D2 = State(isotope,"6s12d 1D2",0,2,2,energy = 49176.00,parity = +1, print_state = print_states)
    all_states.append(_6s12d_1D2)
    # 6s13d 1D2
    _6s13d_1D2 = State(isotope,"6s13d 1D2",0,2,2,energy = 49408.6,parity = +1, print_state = print_states)
    all_states.append(_6s13d_1D2)
    # 6s14d 1D2
    _6s14d_1D2 = State(isotope,"6s14d 1D2",0,2,2,energy = 49583.3,parity = +1, print_state = print_states)
    all_states.append(_6s14d_1D2)
    # 6s15d 1D2
    _6s15d_1D2 = State(isotope,"6s15d 1D2",0,2,2,energy = 49717.2,parity = +1, print_state = print_states)
    all_states.append(_6s15d_1D2)
    return all_states

def initialize_gs_transitions(gs,excited_states,print_trans = True ):
    """
    Transitions(gs,excited state,wavelenght,1/tau,I_sat)
    The betas are computed with compute_beta: the omega tilde of all states must be set before
    """
    transitions = []
    transitions.append(Transition(gs,excited_states[0],398.911*nm,2*np.pi*29.13*MHz,Is = 59.97, beta = compute_beta(gs,excited_states[0]),print_trans = print_trans))    # 1S0 -> 1P1
    transitions.append(Transition(gs,excited_states[1],555.802*nm,1000/866.1*MHz, Is = 0.139, beta = compute_beta(gs,excited_states[1]),print_trans = print_trans))  # 1S0 -> 3P1
    # From Riegger and Hoehn PhD thesis (taken from Blagoev1994): Gamma = 69.44 MHz
    transitions.append(Transition(gs,excited_states[2],346.536*nm,1000/14.4*MHz, beta = compute_beta(gs,excited_states[2]),print_trans = print_trans))                  # 1S0 -> core
    # 6s7p 1P1, lifetime options: 8.9(3) or 9.8(6) or 10.4(1.5) all in [Blagoev1994]
    transitions.append(Transition(gs,excited_states[3],246.524*nm,1000/8.9*MHz, beta = compute_beta(gs,excited_states[3]),print_trans = print_trans))                  # 1S0 -> 6s7p 1P1. /5 to get the good RME, I need to reduce the linewidth
    # 6s8p 1P1, lifetime options: 39.1(3.5) [Blagoev1994], 50(20) [Bowers1995]
    transitions.append(Transition(gs,excited_states[4],227.182*nm,1000/39.1*MHz, beta = compute_beta(gs,excited_states[4]),print_trans = print_trans))                  # 1S0 -> 6s8p 1P1 to get the good RME, I need to reduce the linewidth
    return transitions

def initialize_3P1_transitions(green_state,ground_state,excited_states,tune_transitions = False, lifetimes = np.array([329.3, 460, 15.9, 22.7, 24.2, 34.3, 38.4, 66.5,  4.15, 3.34, 3.39]), print_trans = True):
    """
    Tranistions(gs,excited state,wavelenght,Gamma,I_sat)
    Here I am using Gammma = 1/tau.
    tau comes from Riegger Appendiex. The betas are hard-coded, computed once with compute_beta
    lifetimes is a dictionary containing the name of the excited state, the wavelength of the transition, the lifetime and the bounds
    """

    if print_trans: print('\n3P1 transitions')
    literature_lifetimes =  np.array([329.3, 460, 15.9, 22.7, 24.2, 34.3, 38.4, 66.5,  4.15, 3.34, 3.39])
    # if tune_transitions:
    #     # initial_lifetimes =  np.array([329.3, 460, 15.9, 22.7, 24.2, 34.3, 38.4, 66.5,  4.15, 3.34, 3.39])
    #     # initial_lifetimes =  np.array([329.3, 430, 14.897, 22., 23, 34.3, 38.4, 66.5,  2.725, 1.943, 2.699])
    #     initial_lifetimes = np.copy(literature_lifetimes)
    #     # initial_lifetimes[2], initial_lifetimes[8], initial_lifetimes[10]  = 17.0133, 3.88668, 1.719355

    # else: 
    #     initial_lifetimes = literature_lifetimes
    used_lifetimes = np.copy(literature_lifetimes)
    if tune_transitions:
        excited_states_names = [state.Name for state in excited_states]
        for name, data in lifetimes.items():
            index = excited_states_names.index(name)
            used_lifetimes[index] = data["lifetime"]
            if print_trans: print(f'Transition: {name}; literature lifetime: {np.round(literature_lifetimes[index],1)} ns, new lifetime: {np.round(used_lifetimes[index],1)} ns')

    transitions = []
    transitions.append(Transition(green_state,ground_state,-555.802*nm,1000/866.1*MHz, Is = 0.139, print_trans=print_trans))     # 3P1 -> 1S0
    # Betas from compute_beta with the E1 parity rule, Yb174, include_clock = True (old values: 0.3519, 0.8785, 0.3950, 0.3969, 0.7929, 0.3703, 0.3955, 0.7762, 0.68475, 0.17354, 0.24373)
    transitions.append(Transition(green_state,excited_states[0],1539.149*nm,1000/used_lifetimes[0]*MHz, beta = 0.35192, print_trans=print_trans)) # 3P1 -> 6s5d 3D1
    transitions.append(Transition(green_state,excited_states[1],1479.303*nm,1000/used_lifetimes[1]*MHz, beta = 0.87864, print_trans=print_trans))   # 3P1 -> 6s5d 3D2
    transitions.append(Transition(green_state,excited_states[2],680.148*nm,1000/used_lifetimes[2]*MHz, beta = 0.39511, print_trans=print_trans))   # 3P1 -> 6s7s 3S1
    transitions.append(Transition(green_state,excited_states[3],458.364*nm,1000/used_lifetimes[3]*MHz, beta = 0.39704, print_trans=print_trans))   # 3P1 -> 6s6d 3D1
    transitions.append(Transition(green_state,excited_states[4],457.749*nm,1000/used_lifetimes[4]*MHz, beta = 0.79325, print_trans=print_trans))   # 3P1 -> 6s6d 3D2
    transitions.append(Transition(green_state,excited_states[5],423.316*nm,1000/used_lifetimes[5]*MHz, beta = 0.37141, print_trans=print_trans))   # 3P1 -> 6s8s 3S1
    transitions.append(Transition(green_state,excited_states[6],379.948*nm,1000/used_lifetimes[6]*MHz, beta = 0.40039, print_trans=print_trans))   # 3P1 -> 6s7d 3D1
    transitions.append(Transition(green_state,excited_states[7],379.924*nm,1000/used_lifetimes[7]*MHz, beta = 0.78607, print_trans=print_trans))   # 3P1 -> 6s7d 3D2
    transitions.append(Transition(green_state,excited_states[8],409.08*nm,1000/used_lifetimes[8]*MHz, beta = 1.0, print_trans=print_trans))    # 3P1 -> 6p2 3P0. (409.1)
    transitions.append(Transition(green_state,excited_states[9],387.395*nm,1000/used_lifetimes[9]*MHz, beta = 0.26312, print_trans=print_trans))    # 3P1 -> 6p2 3P1 (387.4 nm)
    transitions.append(Transition(green_state,excited_states[10],373.575*nm,1000/used_lifetimes[10]*MHz, beta = 0.28918, print_trans=print_trans))   # 3P1 -> 6p2 3P2 (373.6)
    # transitions.append(Transition(green_state,excited_states[11],368.604*nm,1000/used_lifetimes[10]*MHz, print_trans=print_trans))         # 3P1 -> 6s9s 3S1 this lifetime is guessed. I was usually using 50
#     # These transitions are form NIST database and Porsev for the linewidth
#     # ES_Transitions.append(Transition(_3P1,_6s7s_1S0,611.28*nm,2*np.pi*0.1824*MHz)) # was Gamma_from_RME(0.22,610*nm,0,0)
#     # ES_Transitions.append(Transition(_3P1,_5d6s_1D2,1032*nm,Gamma_from_RME(0.54,1032*nm,2,0))
    return transitions

def initialize_clock_transitions(clock_state,excited_states):
    """
    Tranistions(gs,excited state,wavelenght,Gamma,I_sat)
    Here I am using Gammma = 1/tau.
    tau comes from Riegger Appendiex. The betas are hard-coded, computed once with compute_beta with the E1 parity rule, Yb174, include_clock = True
    (old values: 0.6388, 0.1515, 0.5820, 0.1348, 0.5707, 0.3764, and 1 for 6s9s 3S1)
    """
    transitions = []
    # For this transition Fra states /380 in Mathematica. Riegger says 329.3
    transitions.append(Transition(clock_state,excited_states[0],1388.761*nm,1000/329.3*MHz, beta = 0.63876)) # 3P0 -> 6s5d 3D1
    # For this transition Fra states /13 in Mathematica. Riegger says /15.9
    transitions.append(Transition(clock_state,excited_states[1],649.087*nm,1000/15.9*MHz, beta = 0.15153))   # 3P0 -> 6s7s 3S1
    # For this transition Fra states /22 in Mathematica. Riegger says /22.7
    transitions.append(Transition(clock_state,excited_states[2],444.044*nm,1000/22.7*MHz, beta = 0.58227))   # 3P0 -> 6s6d 3D1
    # For this transition Fra states /34 in Mathematica. Riegger says 34.3
    transitions.append(Transition(clock_state,excited_states[3],411.073*nm,1000/34.3*MHz, beta = 0.13520))   # 3P0 -> 6s8s 3S1
    # For this transition Fra states /38 in Mathematica. Riegger says /38.4
    transitions.append(Transition(clock_state,excited_states[4],370.056*nm,1000/38.4*MHz, beta = 0.57782))   # 3P0 -> 6s7d 3D1
    # Karacoban says: 376.69 nm, 3.13 or 3.64 or 3.34 ns depending on the configuration
    # Riegger (Baumann) says: 377.17 nm, 15 ns
    transitions.append(Transition(clock_state,excited_states[5],376.69*nm,1000/3.13*MHz, beta = 0.38030))   # 3P0 -> 6p2 3P1
    # This lifetime is guessed. I was usually using 50
    transitions.append(Transition(clock_state,excited_states[6],359.287*nm,1000/35*MHz, beta = 0.13188))   # 3P0 -> 6s9s 3S1
    return transitions

def initialize_1P1_transitions(blue_state,ground_state,excited_states,tune_transitions = False, 
                               lifetimes = np.array([45.8, 37.9, 377, 15.6, 33.6, 53.1, 115, 190.9, 243.8, 377, 25.3, 21.8, 35.2, 49.8, 466, 16.1, 57.4, 49.4, 153, 260.6, 363, 533]), print_trans = True):
    
    """
    Tranistions(gs,excited state,wavelenght,Gamma,I_sat)
    Here I am using Gammma = 1/tau.
    tau comes from Riegger Appendiex and I am also saving the betas
    """
    if print_trans: print('\n1P1 transitions')
    literature_lifetimes = np.array([45.8, 37.9, 377, 15.6, 33.6, 53.1, 115, 190.9, 243.8, 377, 25.3, 21.8, 35.2, 49.8, 466, 16.1, 57.4, 49.4, 153, 260.6, 363, 533])
    if tune_transitions:
        # initial_lifetimes = np.array([44.8, 33.7, 377, 1e5, 1e5, 1e5, 1e5, 1e5, 1e5, 1e5, 22.3, 27.156, 34.2, 51.8, 1e5, 16.1, 1e5, 1e5, 1e5, 1e5, 1e5, 1e5])
        initial_lifetimes = np.copy(literature_lifetimes)
    else: 
        initial_lifetimes = literature_lifetimes
    used_lifetimes = np.copy(initial_lifetimes)
    if tune_transitions:
        excited_states_names = [state.Name for state in excited_states]
        for name, data in lifetimes.items():
            index = excited_states_names.index(name)
            used_lifetimes[index] = data["lifetime"]
            if print_trans: print(f'Transition: {name}; literature lifetime {np.round(literature_lifetimes[index],1)} ns, old lifetime: {np.round(initial_lifetimes[index],1)} ns, new lifetime: {np.round(used_lifetimes[index],1)} ns') 

    transitions = []
    transitions.append(Transition(blue_state,ground_state,-398.911*nm,2*np.pi*29.13*MHz, Is = 59.97, beta = 1, print_trans=print_trans))                   # 1P1 -> 1S0
    transitions.append(Transition(blue_state,excited_states[0],1077.3*nm,1000/used_lifetimes[0]*MHz,beta = compute_beta(blue_state,excited_states[0]),print_trans=print_trans))                   # 1P1 -> 6s7s 1S0
    transitions.append(Transition(blue_state,excited_states[1],592.709*nm,1000/used_lifetimes[1]*MHz,beta = compute_beta(blue_state,excited_states[1]),print_trans=print_trans))                  # 1P1 -> 6s8s 1S0
    transitions.append(Transition(blue_state,excited_states[2],458.191*nm,1000/used_lifetimes[2]*MHz,beta = compute_beta(blue_state,excited_states[2]),print_trans=print_trans))                  # 1P1 -> 6s10s 1S0
    # All transitions are always included: tune_transitions only decides whether the lifetimes dictionary is used
    transitions.append(Transition(blue_state,excited_states[3],439.748*nm,1000/used_lifetimes[3]*MHz,beta = compute_beta(blue_state,excited_states[3]),print_trans=print_trans))                  # 1P1 -> 6s11s 1S0
    transitions.append(Transition(blue_state,excited_states[4],422.739*nm,1000/used_lifetimes[4]*MHz,beta = compute_beta(blue_state,excited_states[4]),print_trans=print_trans))                  # 1P1 -> 6s12s 1S0
    transitions.append(Transition(blue_state,excited_states[5],417.046*nm,1000/used_lifetimes[5]*MHz,beta = compute_beta(blue_state,excited_states[5]),print_trans=print_trans))                  # 1P1 -> 6s13s 1S0
    transitions.append(Transition(blue_state,excited_states[6],412.639*nm,1000/used_lifetimes[6]*MHz,beta = compute_beta(blue_state,excited_states[6]),print_trans=print_trans))                  # 1P1 -> 6s14s 1S0
    transitions.append(Transition(blue_state,excited_states[7],409.316*nm,1000/used_lifetimes[7]*MHz,beta = compute_beta(blue_state,excited_states[7]),print_trans=print_trans))                  # 1P1 -> 6s15s 1S0
    transitions.append(Transition(blue_state,excited_states[8],406.804*nm,1000/used_lifetimes[8]*MHz,beta = compute_beta(blue_state,excited_states[8]),print_trans=print_trans))                  # 1P1 -> 6s16s 1S0
    transitions.append(Transition(blue_state,excited_states[9],404.864*nm,1000/used_lifetimes[9]*MHz,beta = compute_beta(blue_state,excited_states[9]),print_trans=print_trans))                  # 1P1 -> 6s17s 1S0
    transitions.append(Transition(blue_state,excited_states[10],429.624*nm,1000/used_lifetimes[10]*MHz,beta = compute_beta(blue_state,excited_states[10]),print_trans=print_trans))                # 1P1 -> 6p2 1S0
    transitions.append(Transition(blue_state,excited_states[11],447.372*nm,1000/used_lifetimes[11]*MHz,beta = compute_beta(blue_state,excited_states[11]),print_trans=print_trans))                # 1P1 -> 6p2 1D2
    transitions.append(Transition(blue_state,excited_states[12],666.965*nm,1000/used_lifetimes[12]*MHz,beta = compute_beta(blue_state,excited_states[12]),print_trans=print_trans))                # 1P1 -> 6s6d 1D2
    transitions.append(Transition(blue_state,excited_states[13],518.42*nm,1000/used_lifetimes[13]*MHz,beta = compute_beta(blue_state,excited_states[13]),print_trans=print_trans))                 # 1P1 -> 6s7d 1D2
    transitions.append(Transition(blue_state,excited_states[14],468.661*nm,1000/used_lifetimes[14]*MHz,beta = compute_beta(blue_state,excited_states[14]),print_trans=print_trans))                # 1P1 -> 6s8d 1D2
    transitions.append(Transition(blue_state,excited_states[15],439.493*nm,1000/used_lifetimes[15]*MHz,beta = compute_beta(blue_state,excited_states[15]),print_trans=print_trans))                # 1P1 -> 6s9d 1D2
    transitions.append(Transition(blue_state,excited_states[16],428.536*nm,1000/used_lifetimes[16]*MHz,beta = compute_beta(blue_state,excited_states[16]),print_trans=print_trans))                # 1P1 -> 6s10d 1D2
    transitions.append(Transition(blue_state,excited_states[17],419.906*nm,1000/used_lifetimes[17]*MHz,beta = compute_beta(blue_state,excited_states[17]),print_trans=print_trans))                # 1P1 -> 6s11d 1D2
    transitions.append(Transition(blue_state,excited_states[18],414.804*nm,1000/used_lifetimes[18]*MHz,beta = compute_beta(blue_state,excited_states[18]),print_trans=print_trans))                # 1P1 -> 6s12d 1D2
    transitions.append(Transition(blue_state,excited_states[19],410.84*nm,1000/used_lifetimes[19]*MHz,beta = compute_beta(blue_state,excited_states[19]),print_trans=print_trans))                 # 1P1 -> 6s13d 1D2
    transitions.append(Transition(blue_state,excited_states[20],407.912*nm,1000/used_lifetimes[20]*MHz,beta = compute_beta(blue_state,excited_states[20]),print_trans=print_trans))                # 1P1 -> 6s14d 1D2
    transitions.append(Transition(blue_state,excited_states[21],405.696*nm,1000/used_lifetimes[21]*MHz,beta = compute_beta(blue_state,excited_states[21]),print_trans=print_trans))                # 1P1 -> 6s15d 1D2
    return transitions

