# Opacities, conduction and luminosity

*Thesis §3.2 and §4.4. Code: [`elpycode.conductivity`](../api.md#opacities-and-conduction),
`Star.calculate_luminosity`.*

In the stellar plasma the internal energy can be transported independently of
the flow of the medium. Under the conditions of white dwarf cores, transport by
photons (radiative) and by electrons (conductive) are the dominant mechanisms.

## Radiative and conductive fluxes

In the radiative diffusion approximation ([Hansen, Kawaler & Trimble 2004](../references.md#hansen1994)),
the radiative flux at each frequency obeys Fick's law

$$
\mathbf j_\nu = -\frac{1}{3}\frac{c}{\kappa_\nu\rho}\nabla u_\nu ,
\tag{3.21}
$$

with $u_\nu = 4\pi B_\nu(T)/c$ given by the Planck distribution, since photons
are in LTE at the material temperature. Integrating over frequency and
introducing the Rosseland mean opacity — the average of $1/\kappa_\nu$
weighted by $dB_\nu/dT$,

$$
\frac{1}{\kappa_{\rm rad}} = \frac{\pi}{acT^3}\int_0^\infty \frac{1}{\kappa_\nu}\frac{dB_\nu}{dT}\,d\nu ,
\tag{3.24}
$$

the radiative flux becomes

$$
\mathbf q_{\rm rad} = -\frac{4acT^3}{3\kappa_{\rm rad}\rho}\nabla T .
\tag{3.25}
$$

Heat carried by electrons follows Fourier's law $\mathbf q_{\rm cond} = -\lambda_e\nabla T$,
with $\lambda_e$ the electron thermal conductivity. Defining the conductive
opacity

$$
\kappa_{\rm cond} = \frac{4acT^3}{3\lambda_e\rho},
\tag{3.27}
$$

conduction takes the same form as radiative diffusion. The two processes act in
parallel, and most energy is carried by the one meeting the smaller resistance,
so the total opacity is ([Marshak 1940](../references.md#marshak1940))

$$
\frac{1}{\kappa_{\rm tot}} = \frac{1}{\kappa_{\rm rad}} + \frac{1}{\kappa_{\rm cond}},
\qquad
\mathbf q = -\frac{4acT^3}{3\kappa_{\rm tot}\rho}\nabla T .
\tag{3.29–3.30}
$$

![Opacities](../figures/thesis/fig3_3.png)

*Thesis Fig. 3.3: total (solid), radiative and conductive (dashed) opacities
for pure carbon at T = 10⁸ K, computed with `ThermalConductivity.opacity`
(notebook `examples/ch3_2_opacities.ipynb`). Radiation dominates the heat
transport at low density, electron conduction at high density.*

## Radiative opacity

For stellar densities and temperatures the main radiative processes are
Thomson/Compton scattering on free electrons and absorption by free and bound
electrons (inverse bremsstrahlung, photoelectric and line absorption). At low
density the fully ionized gas is dominated by Thomson scattering,

$$
\kappa_{\rm es} = \frac{n_e\sigma_e}{\rho} = \frac{N_A\sigma_e}{\mu_e} = \frac{0.4}{\mu_e}\ {\rm cm^2\,g^{-1}},
\qquad \sigma_e = \frac{8\pi}{3}\left(\frac{e^2}{m_ec^2}\right)^2 ,
\tag{3.31–3.33}
$$

and free–free absorption is approximated by Kramers' formula
$\kappa_{\rm ff} \approx 10^{23}\,(\bar Z^2/\mu_e\mu)\,\rho T^{-7/2}$ (3.34).
Both contribute incoherently, $\kappa_{\rm rad} = \kappa_{\rm es} + \kappa_{\rm ff}$
(3.35). In the code

$$
\kappa_{\rm rad} = 10^{23}\rho T^{-3.5} + 0.2\ {\rm cm^2\,g^{-1}} .
\tag{4.40}
$$

## Conductive opacity

At high density and low temperature, as in degenerate white dwarf cores, the
radiative opacity becomes very high and electron conduction is a much more
efficient heat carrier. In the kinetic approach of [Ziman (1960)](../references.md#ziman1960),
with an effective scattering rate $\nu$ independent of the electron velocity,

$$
\lambda_e = \frac{\pi^2 n_e k_B^2 T}{3 m_e^*\nu},
\qquad m_e^* = m_e\sqrt{1 + (p_F/m_ec)^2},
\tag{3.36}
$$

and in a fully ionized plasma the electron–ion and electron–electron collision
frequencies add (Matthiessen rule), $\nu = \nu_{ei} + \nu_{ee}$
([Hubbard & Lampe 1969](../references.md#hubbard1969)).

Elpycode uses the `condall06` table of [Cassisi et al. (2007)](../references.md#cassisi2007),
which updates [Hubbard & Lampe (1969)](../references.md#hubbard1969), the work of
Itoh and coworkers ([1983](../references.md#itoh1983), [1984](../references.md#itoh1984),
[1993](../references.md#itoh1993)) and of Yakovlev and coworkers
([Potekhin et al. 1999](../references.md#potekhin1999a); [Shternin & Yakovlev 2006](../references.md#shternin2006)).
It improves the electron–electron scattering and the electron–ion scattering in
strongly coupled and relativistic plasmas, and extends to partial degeneracy
($T > T_F$) and weak ion coupling. The table covers $\log\rho \in [-6, 9]$,
$\log T \in [3, 9]$ and ion charges $Z = 1$–60; Elpycode interpolates bicubically
in $(\log\rho, \log T)$ and linearly in $Z$.

Outside the table, analytical fits are used:

* non-degenerate electrons: the fit of [Iben (1975)](../references.md#iben1975)
  to the [Hubbard & Lampe (1969)](../references.md#hubbard1969) conduction opacity;
* degenerate electrons: Cassisi's procedure for the electron–electron
  contribution ([Shternin & Yakovlev 2006](../references.md#shternin2006)) and
  the fitting formula of [Potekhin et al. (1999)](../references.md#potekhin1999a)
  for the electron–ion contribution.

The transition between both regimes is simplified as

$$
\log T_{\rm deg} = 0.36\log(\rho/\mu_e) + 7.34 ,
\tag{4.41}
$$

with a linear blend in $\log\lambda_e$ for $0.9\,T_{\rm deg} < T < 1.1\,T_{\rm deg}$.

![Conductivity](../figures/thesis/fig3_4.png)

*Thesis Fig. 3.4: electron thermal conductivity of pure carbon. Above
log ρ = 9.75 (the edge of the condall06 table) the analytical degenerate fit
replaces the table
(notebook `examples/ch3_2_opacities.ipynb`).*

## Luminosity of a shell

The thermal evolution uses the integral form of the heat-flux law between
neighbouring shells. The thesis writes the luminosity of shell $i$ as the flux
coming from the inner shell minus the flux leaving it,

$$
L_i = 4\pi R_{i-1}^2\frac{4ac}{3}\frac{T_{i-1}^3}{\kappa_{i-1}\rho_{i-1}}\left(\frac{T_i - T_{i-1}}{R_i - R_{i-1}}\right)
- 4\pi R_i^2\frac{4ac}{3}\frac{T_i^3}{\kappa_i\rho_i}\left(\frac{T_{i+1} - T_i}{R_{i+1} - R_i}\right),
\tag{4.37}
$$

so that the sum telescopes and only the surface term survives,

$$
L_{\rm total} = \sum_{i=1}^N L_i = L_N ,
\tag{4.38}
$$

which keeps the energy balance of the star exact. In the code, the flux through
the outer surface of shell $i$ is

$$
F_i = 4\pi R_i^2\frac{4ac}{3}\frac{T_i^3}{\kappa_i\rho_i}\frac{T_{i+1} - T_i}{R_i - R_{i-1}},
\qquad T_{N+1} = 0,
$$

and `shell.L[i]` $= F_i - F_{i-1}$ is the *net heat gained* by shell $i$
(it enters the energy equation with a plus sign); `star.Luminosity` $= -F_N$ is
the surface luminosity. See [Implementation notes](../implementation-notes.md)
for the differences with Eq. (4.37).
