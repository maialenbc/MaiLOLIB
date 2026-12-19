#!/usr/bin/env python3
"""Generate LOP instances with controlled structure.

  python generate.py np     --n 50 --N 100 --beta 0.3 0.4 --w 0.5 0.6     [--distribution normal] [--seed 1]
  python generate.py cycles --n 50 --N 100 --beta 0.3 0.4 --alpha 0.2 0.2 [--distribution normal] [--seed 1]

Each parameter is given as LOWER UPPER, with LOWER <= UPPER:
  - if LOWER < UPPER, every instance draws its own value uniformly at random in the
    interval [LOWER, UPPER), as in the cells of MaiLOLIB;
  - if LOWER = UPPER, all the instances use that fixed value (e.g. --w 1 1 or
    --alpha 1 1 for exactly 1).

  n      size of the instances, n >= 3
  N      number of instances, N >= 1
  beta   tie probability of the base matrix, beta < 1 (UPPER may be 1, which is excluded)
  w      weight of the NP-hard component (np), range within [0, 1]
  alpha  flip probability (cycles), range within [0, 1]. alpha and 1 - alpha give
         instances with the same structure; cycles are maximal at alpha = 0.5, and MaiLOLIB uses [0, 0.5)

Writes the folder <name>/ with one instance file per instance (plain text),
<name>_i0000.txt ... , and <name>_indicators.csv with n, the parameter values used
and the indicators of each instance.
"""
import argparse
import os

import numpy as np
import pandas as pd

import lop


def sample(rng, lower, upper):
    """A value drawn uniformly in [lower, upper) if lower < upper, or lower itself if
    lower = upper."""
    if lower == upper:
        return lower
    value = rng.uniform(lower, upper)
    return value if value < upper else lower      # rounding can give upper itself


def generate(family, n, N, beta_range, param_range, distribution="normal", seed=None):
    """N instances of `family` ('np' or 'cycles').

    beta_range and param_range are (lower, upper) pairs; param is w (np) or alpha (cycles).
    Returns a list of (instance, beta, param), with the parameter values used.
    """
    rng = np.random.default_rng(seed)
    instances = []
    for _ in range(N):
        beta = sample(rng, *beta_range)
        param = sample(rng, *param_range)
        a = lop.base_matrix(n, beta, distribution, rng)
        while not a.any():                       # all pairs tied: draw again
            a = lop.base_matrix(n, beta, distribution, rng)
        if family == "np":
            m = lop.np_instance(a, param)
        else:
            m = lop.cycles_instance(a, param, rng)
        instances.append((m, beta, param))
    return instances


def range_name(lower, upper):
    """'0.3' for a fixed value, '0.3-0.4' for a range."""
    return f"{lower:g}" if lower == upper else f"{lower:g}-{upper:g}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("family", choices=["np", "cycles"],
                        help="np: NP-controlled instances, cycles: cycle-controlled instances")
    parser.add_argument("--n", type=int, required=True, metavar="SIZE", help="size of the instances, n >= 3")
    parser.add_argument("--N", type=int, required=True, metavar="COUNT", help="number of instances, N >= 1")
    parser.add_argument("--beta", type=float, nargs=2, required=True, metavar=("LOWER", "UPPER"),
                        help="range of the tie probability of the base matrix, beta < 1 (UPPER may be 1, excluded)")
    parser.add_argument("--w", type=float, nargs=2, metavar=("LOWER", "UPPER"),
                        help="range of the weight of the NP-hard component (np), within [0, 1]")
    parser.add_argument("--alpha", type=float, nargs=2, metavar=("LOWER", "UPPER"),
                        help="range of the flip probability (cycles), within [0, 1]")
    parser.add_argument("--distribution", default="normal", choices=lop.DISTRIBUTIONS,
                        help="distribution of the entries of the base matrix (default: normal)")
    parser.add_argument("--seed", type=int, help="random seed")
    parser.add_argument("--out", default=".", help="folder where <name>/ is created")
    args = parser.parse_args()

    if args.family == "np":
        name, param_range, unused = "w", args.w, args.alpha
    else:
        name, param_range, unused = "alpha", args.alpha, args.w
    if param_range is None:
        parser.error(f"{args.family} needs --{name} LOWER UPPER")
    if unused is not None:
        parser.error("--w is only for np and --alpha only for cycles")
    if args.n < 3:
        parser.error("--n must be at least 3")
    if args.N < 1:
        parser.error("--N must be at least 1")
    for p, (lower, upper) in (("beta", args.beta), (name, param_range)):
        if not 0 <= lower <= upper <= 1:
            parser.error(f"--{p} needs 0 <= LOWER <= UPPER <= 1")
    if args.beta[0] == 1:
        parser.error("--beta = 1 ties all the pairs: the instance would be empty")

    folder_name = (f"{args.family}_{args.distribution}_n{args.n}"
                   f"_b{range_name(*args.beta)}_{name[0]}{range_name(*param_range)}")   # b, w or a
    folder = os.path.join(args.out, folder_name)
    os.makedirs(folder, exist_ok=True)

    rows = []
    instances = generate(args.family, args.n, args.N, args.beta, param_range, args.distribution, args.seed)
    for k, (m, beta, param) in enumerate(instances):
        instance_id = f"{folder_name}_i{k:04d}"
        lop.write_instance(os.path.join(folder, instance_id + ".txt"), m)
        rows.append({"instance_id": instance_id, "n": args.n, "beta": beta, name: param, **lop.indicators(m)})
    pd.DataFrame(rows).to_csv(os.path.join(folder, folder_name + "_indicators.csv"), index=False)
    print(f"{args.N} instances in {folder}")


if __name__ == "__main__":
    main()
