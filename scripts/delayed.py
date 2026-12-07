"""Python version of ``delayed.cpp``: evolve an initial model (by default the
116-shell Case A model of thesis Chapter 6) with a delayed thermalization
time tau (ms).

    python scripts/delayed.py 0 --nse --econs            # tau = 0, recommended scheme
    python scripts/delayed.py 2 --tend 1.0 --output output/tau2ms/
    python scripts/delayed.py 0 --ic input/CaseA-N232-onepeak.dat
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from elpycode import OutDynamics, Star  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tau", type=float, help="time delay in ms")
    ap.add_argument("--ic", default=os.path.join(os.path.dirname(__file__), "..", "input",
                                                 "CaseA-N116-onepeak.dat"),
                    help="initial-condition file (M R Rdot T X_1..X_7 per shell)")
    ap.add_argument("--output", default=None, help="output directory (default output/tau<tau>ms/)")
    ap.add_argument("--tend", type=float, default=2.5)
    ap.add_argument("--dt", type=float, default=1e-4)
    ap.add_argument("--rtol", type=float, default=1e-4)
    ap.add_argument("--atol", type=float, default=1e-6)
    ap.add_argument("--every", type=float, default=1e-3, help="output interval (s)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--nse", action="store_true",
                    help="energy-conserving NSE in shells with tau_NSE <= dt (not in the C++ code)")
    ap.add_argument("--econs", action="store_true",
                    help="add the composition term -M du/dX dX/dt to the energy equation (not in the C++ code)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    if args.threads:
        import torch
        torch.set_num_threads(args.threads)

    # physics of the thesis runs (the former input/star.cfg): complete EoS,
    # gravity, luminosity, reactions and artificial viscosity
    star = Star(initial_condition=args.ic, id_eos=2, gravity=True, luminosity=True,
                reactions=True, art_viscosity=True, tau=args.tau / 1e3,
                use_nse=args.nse, composition_energy=args.econs, verbose=args.verbose)
    path = args.output or os.path.join("output", f"tau{args.tau:g}ms/")
    os.makedirs(path, exist_ok=True)

    t, dt, tlast = 0.0, args.dt, 0.0
    begin = time.time()
    with OutDynamics(star, path) as out:
        out.all_variables(0.0)
        while t < args.tend:
            t, dt = star.time_integration(t, dt, args.rtol, args.atol, 3)
            if t - tlast > args.every:
                tlast = t
                out.all_variables(t)
                print(f"t = {t:.6g} s   dt = {dt:.3g}   T_max = {float(star.shell.T.max()):.4g} K",
                      file=sys.stderr)
    print(f"done. Time elapsed: {time.time() - begin:.1f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
