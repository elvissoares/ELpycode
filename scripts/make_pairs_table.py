"""Regenerate ``input/free_energy-pairs.dat`` (test1 of the C++ testbench)
with exact autograd derivatives of the electron-positron free energy.

    python scripts/make_pairs_table.py input/free_energy-pairs.dat
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from elpycode.eos.fermions import generate_pairs_table  # noqa: E402

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "free_energy-pairs.dat"
    generate_pairs_table(out)
    print("written", out)
