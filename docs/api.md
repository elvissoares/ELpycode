# API reference

All classes act on batches of shells: scalars per shell are 1-D `float64`
tensors of length N, compositions are `[N, 7]` tensors of mass fractions in the
order ⁴He, ¹²C, ¹⁶O, ²⁰Ne, ²⁴Mg, ²⁸Si, ⁵⁶Ni.

## Star and shells

::: elpycode.star.Star
    options:
      members:
        - update_interior
        - calculate_artificial_viscosity
        - calculate_luminosity
        - gravitational_energy
        - internal_energy
        - kinetic_energy
        - nuclear_energy
        - t_matrix
        - q_matrix
        - f_vector
        - dRdotdt
        - thermal_conduction_equation
        - dQddt
        - nuclear_reactions
        - time_integration
        - time_step
        - equilibrium_energy
        - hydrostatic_equilibrium
        - read_initial_condition
        - write_initial_condition

::: elpycode.star.Shells

## Equation of state

::: elpycode.eos.EoS

::: elpycode.eos.EoSResult

::: elpycode.eos.Ions

::: elpycode.eos.Photons

::: elpycode.eos.fermions.InterpolatedFermions

::: elpycode.eos.fermions.Fermions

::: elpycode.eos.fermions.generate_pairs_table

::: elpycode.eos.fermi.fermi_dirac

## Coulomb interactions and screening

::: elpycode.coulomb

## Opacities and conduction

::: elpycode.conductivity.ThermalConductivity

::: elpycode.conductivity.expint_e1_scaled

## Nuclear network

::: elpycode.thermonuclear.NuclearNetwork

## Shell geometry

::: elpycode.structure
    options:
      show_root_heading: true
      members_order: source

## Input and output

::: elpycode.io
    options:
      show_root_heading: true

## Utilities

::: elpycode.utils.tridiagonal_solve

::: elpycode.utils.set_device
