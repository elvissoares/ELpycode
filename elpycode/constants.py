"""Physical and astronomical constants in CGS units.

Same values as ``cpp_constants_CGS.hpp`` of the original C++ ELcode
(NIST values checked on 10/28/15).
"""
import math

# pi related
pi = math.pi
two_pi = 2.0 * pi
four_pi = 4.0 * pi
four_pi_o3 = four_pi / 3.0
pi_over_2 = pi / 2.0

# conversions
MeV2g = 1.78358209e-27
MeV2erg = 1.60217653e-6
keV2erg = MeV2erg * 1.0e-3

# universal constants
c = 2.99792458e10          # speed of light (cm/s)
G = 6.67408e-8             # gravitational constant (cm^3 g^-1 s^-2)
h = 6.626070040e-27        # Planck constant (erg s)
hbar = h / two_pi
k_B = 1.380658e-16         # Boltzmann constant (erg/K)
N_A = 6.0221367e23         # Avogadro number (1/mol)
e_c = 4.80320425e-10       # electron charge (statC)
alpha_f = 7.29735308e-3    # fine-structure constant
a = 7.5646e-15             # radiation constant (erg cm^-3 K^-4)
amu = 1.660538921e-24      # atomic mass unit (g)

# particles
M_e = 9.10938356e-28       # electron mass (g)
M_p = 1.6726231e-24        # proton mass (g)
M_n = 1.6749286e-24        # neutron mass (g)

# time
hr = 3600.0
day = 24.0 * hr
yr = 3.15581450e7

# astronomy
AU = 1.4959787066e13
pc = 206264.806 * AU
M_Sun = 1.98855e33
R_Sun = 6.95508e10
L_Sun = 3.9e33

# iso7 network: 4He, 12C, 16O, 20Ne, 24Mg, 28Si, 56Ni
ISOTOPES = ("he4", "c12", "o16", "ne20", "mg24", "si28", "ni56")
A_ISO = (4.0, 12.0, 16.0, 20.0, 24.0, 28.0, 56.0)
Z_ISO = (2.0, 6.0, 8.0, 10.0, 12.0, 14.0, 28.0)
# binding energies (keV)
B_ISO = (28295.673, 92161.753, 127619.336, 160644.852,
         198256.887, 236536.884, 483987.827)
