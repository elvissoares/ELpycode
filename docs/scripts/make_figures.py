"""Regenerate the figures of the documentation with ELcode itself.

    python docs/scripts/make_figures.py          # writes docs/figures/*.png

The figures follow the thesis (Soares 2017): Fig. 6.1 and A.1/A.8-A.10,
recomputed with the PyTorch implementation.  The figures of Chapter 3 and of
Section 4.7 are produced by the notebooks in ``examples/``.
"""
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from elpycode import EoS, NuclearNetwork, Star, ThermalConductivity  # noqa: E402
from elpycode import constants as cst  # noqa: E402

OUT = os.path.join(ROOT, "docs", "figures")
os.makedirs(OUT, exist_ok=True)
torch.set_default_dtype(torch.float64)

# reference palette (validated): categorical order and one-hue ordinal ramps
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
RAMP = {3: ["#84b9f3", "#2370cd", "#0e3d7e"],
        4: ["#84b9f3", "#519ced", "#2370cd", "#0e3d7e"],
        5: ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
ISO = ["$^4$He", "$^{12}$C", "$^{16}$O", "$^{20}$Ne", "$^{24}$Mg", "[$^{28}$Si]", "[$^{56}$Ni]"]

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "font.size": 10,
    "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2.0,
    "legend.frameon": False, "legend.labelcolor": TEXT, "axes.titlesize": 10, "axes.titlecolor": TEXT,
})
T = lambda x: torch.as_tensor(x, dtype=torch.float64)


def label_end(ax, x, y, text, dx=4, dy=0):
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points",
                color=TEXT, fontsize=8.5, va="center")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), facecolor="white")
    plt.close(fig)
    print("wrote", name)


CARBON = T([0, 1, 0, 0, 0, 0, 0])

# ---------------------------------------------------------------------------
# Appendix A: pressure of a pure 12C plasma, and thermodynamic consistency
# ---------------------------------------------------------------------------
def fig_eos():
    eos = EoS(2)
    rho = 10 ** torch.linspace(-4, 10, 400)
    temps = [1e4, 1e6, 1e8, 1e9, 1e10]
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for c, Tk in zip(RAMP[5], temps):
        r = eos.evaluate(rho, torch.full_like(rho, Tk), CARBON.expand(len(rho), 7))
        ax.loglog(rho, r.P, color=c)
        label_end(ax, float(rho[0]), float(r.P[0]), f"$T=10^{{{int(math.log10(Tk))}}}$ K", dx=4, dy=7)
    ax.set_xlabel(r"density $\rho$ (g cm$^{-3}$)")
    ax.set_ylabel(r"pressure $p$ (erg cm$^{-3}$)")
    ax.set_title("Pressure of a pure $^{12}$C plasma (ions + photons + pairs)")
    save(fig, "eos_pressure.png")

    # consistency relations (A.55)-(A.57): a table of the maximum deviation
    rho = 10 ** torch.linspace(-4, 10, 300)
    rows = ["| T (K) | max rel. dev. (A.55) | max rel. dev. (A.56) | max rel. dev. (A.57) |",
            "|---|---|---|---|"]
    for Tk in (1e4, 1e6, 1e8, 1e9, 1e10, 1e11):
        Tt = torch.full_like(rho, Tk)
        r = eos.evaluate(rho, Tt, CARBON.expand(len(rho), 7))
        d1 = ((r.P - rho ** 2 * r.dudrho - Tt * r.dPdT).abs() / r.P).max()
        d2 = ((r.dudT - Tt * r.dsdT).abs() / r.dudT).max()
        d3 = ((r.dsdrho + r.dPdT / rho ** 2).abs() / r.dsdrho.abs()).max()
        rows.append(f"| $10^{{{int(math.log10(Tk))}}}$ | {float(d1):.1e} | {float(d2):.1e} | {float(d3):.1e} |")
    with open(os.path.join(OUT, "eos_consistency.md"), "w") as fh:
        fh.write("\n".join(rows) + "\n")
    print("\n".join(rows))


# ---------------------------------------------------------------------------
# Chapter 6: delayed thermalization kernel and initial model
# ---------------------------------------------------------------------------
def fig_delay():
    t = torch.linspace(0, 1, 4001)
    Q = torch.exp(-0.5 * ((t - 0.4) / 0.03) ** 2)
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for c, tau in zip(RAMP[3], (0.0, 0.1, 0.2)):
        if tau == 0:
            q = Q
        else:  # d[Q]/dt = (Q - [Q]) / tau, exact exponential update
            q = torch.zeros_like(Q)
            dt = float(t[1] - t[0])
            a = math.exp(-dt / tau)
            for i in range(1, len(t)):
                q[i] = a * q[i - 1] + (1 - a) * 0.5 * (Q[i] + Q[i - 1])
        ax.plot(t, q, color=c)
        j = int(q.argmax()) if tau < 0.15 else int(torch.searchsorted(t, T(0.75)))
        label_end(ax, float(t[j]), float(q[j]), rf"$\tau={int(tau * 1000)}$ ms", dx=6, dy=8)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("generated heat (arb.)")
    ax.set_ylim(-0.03, 1.15)
    ax.set_title(r"Delayed heat $[\dot Q]$ for a Gaussian source (cf. thesis Fig. 6.1)")
    save(fig, "delayed_kernel.png")


def fig_initial_model():
    star = Star(initial_condition=os.path.join(ROOT, "input", "CaseA-N116-onepeak.dat"))
    s = star.shell
    Mr = torch.cumsum(s.M, 0) / cst.M_Sun
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), sharex=True)
    axs[0].semilogy(Mr, s.T, color=CAT[0])
    axs[0].set_ylabel("T (K)")
    axs[1].semilogy(Mr, s.P, color=CAT[0])
    axs[1].set_ylabel(r"p (erg cm$^{-3}$)")
    axs[2].plot(Mr, s.X[:, 0], color=CAT[0])
    axs[2].plot(Mr, s.X[:, 1], color=CAT[1])
    axs[2].set_ylabel("mass fraction")
    axs[2].text(0.3, 0.55, r"$^{12}$C = $^{16}$O = 0.5", color=TEXT, fontsize=8.5)
    axs[2].text(0.75, 0.93, r"$^4$He envelope", color=TEXT, fontsize=8.5)
    axs[2].text(0.3, 0.05, r"$^4$He = 0 in the core", color=TEXT, fontsize=8.5)
    for ax in axs:
        ax.set_xlabel(r"$M_r$ ($M_\odot$)")
    fig.suptitle(r"Initial model CaseA-N116 (1.08 $M_\odot$ CO + 0.08 $M_\odot$ He, 116 shells)",
                 color=TEXT, fontsize=10)
    save(fig, "initial_model.png")


if __name__ == "__main__":
    which = sys.argv[1:] or ["eos", "delay", "initial_model"]
    for w in which:
        globals()["fig_" + w]()
