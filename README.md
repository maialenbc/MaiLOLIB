# MaiLOLIB — structurally diverse instances of the linear ordering problem

**MaiLOLIB** is a benchmark for the linear ordering problem (LOP). It contains 35,000
instances of size n = 50, built with two generators, cycle-controlled and NP-controlled,
which control three structural indicators of the instances: the density of 3-cycles, the
weight of the NP-hard Fourier component and the proportion of ties. Every instance comes
with its structural indicators, the results of an exact method and of a local search, and
the best known solution found by either method. For comparison, the indicators are also
given for two reference sets that are not part of MaiLOLIB: the instances of LOLIB (including
xLOLIB and xLOLIB2) and 100 random matrices with entries drawn from U(0,1). The benchmark is
described in an accompanying paper (in preparation). This repository contains the results
and the code of the generators and of the indicators; the instance files are on Zenodo: 
https://doi.org/10.5281/zenodo.25304420

```
lop.py                    generators, indicators, read/write of instance files
generate.py               generate new instances
compute_indicators.py     indicators of any instance
instances/                the instances, one .txt per instance (from Zenodo)
results/                  indicators and results of every instance (.csv)
```

Requirements: Python ≥ 3.9, numpy and pandas (`pip install -r requirements.txt`).

**Getting the instances.** Zenodo has one zip per set (`np_normal_n50.zip`,
`np_uniform_n50.zip`, `np_laplace_n50.zip`, `cycles_normal_n50.zip`, `uniform_n50.zip`),
plus `results.zip` (a copy of `results/`) and `SHA256SUMS`. Download the zips you need
into the root of this repository, check them and unzip them into `instances/`:

```bash
shasum -a 256 -c SHA256SUMS --ignore-missing     # Linux: sha256sum -c ...
unzip np_normal_n50.zip -d instances/            # -> instances/np_normal_n50/...
```

## Instances

| Set | Generator | Parameters | Instances |
|---|---|---|---|
| `np_normal_n50` | NP-controlled, base entries N(0, 1) | β ∈ [0, 1) × w ∈ [0, 1), 10 × 10 cells | 10,000 |
| `np_uniform_n50` | NP-controlled, base entries U(−1, 1) | β ∈ [0, 1) × w ∈ [0, 1), 10 × 10 cells | 10,000 |
| `np_laplace_n50` | NP-controlled, base entries Laplace(0, 1) | β ∈ [0, 1) × w ∈ [0, 1), 10 × 10 cells | 10,000 |
| `cycles_normal_n50` | cycle-controlled, base entries N(0, 1) | β ∈ [0, 1) × α ∈ [0, 0.5), 10 × 5 cells | 5,000 |
| `uniform_n50` | reference set, not part of MaiLOLIB (see below) | – | 100 |

All instances have size n = 50. In the generated sets, the entries of the base matrix are
drawn from a standard normal distribution N(0, 1) in `np_normal_n50` and
`cycles_normal_n50`, from a uniform distribution U(−1, 1) in `np_uniform_n50`, and from a
Laplace distribution Laplace(0, 1) in `np_laplace_n50`. Each cell has 100 instances, and
each instance draws its parameters uniformly in its cell: `np_normal_n50_b03_w05_i0042` is
instance 42 of the cell β ∈ [0.3, 0.4), w ∈ [0.5, 0.6), and
`cycles_normal_n50_b03_a02_i0042` of the cell β ∈ [0.3, 0.4), α ∈ [0.2, 0.3). Files are
stored as `instances/<set>/<cell>/<instance>.txt`.

**Reference set `uniform_n50`.** These 100 instances are not generated with our generators
and are not part of MaiLOLIB; they are included because the paper uses them as a reference
in the comparison with LOLIB. They are random matrices of size 50 whose off-diagonal
entries are drawn independently from U(0, 1), with zero diagonal; as in LOLIB, they are
not antisymmetric. Their indicators are in `results/uniform_n50_indicators.csv` (no exact
or local search results). Files are stored as `instances/uniform_n50/<instance>.txt`,
without cells.

**Format** (as in LOLIB): one instance per file where the first line is n, followed by the
n rows of the matrix. The values are written without rounding, so a file gives exactly the
matrix used in the experiments, and the objective values in `results/` can be reproduced
exactly. The objective of a permutation σ is f(σ) = Σ_{i<j} a_{σ(i), σ(j)}, to be
maximized, where σ(k) denotes the row/column of A located in the k-th position. Rows,
columns and positions are 0-indexed (0, …, n − 1), as are the permutations in
`results/<set>_solutions.csv`.

```python
import lop
A = lop.read_instance("instances/np_normal_n50/np_normal_n50_b03_w05/np_normal_n50_b03_w05_i0042.txt")
```

## Generating instances

```bash
python generate.py np     --n 50 --N 100 --beta 0.3 0.4 --w 0.5 0.6
python generate.py cycles --n 50 --N 100 --beta 0.3 0.3 --alpha 0.2 0.2 --distribution laplace --seed 1
```

Each parameter is given as `LOWER UPPER`, with LOWER ≤ UPPER. If LOWER < UPPER, every
instance draws its own value uniformly at random in [LOWER, UPPER). **If LOWER = UPPER,
the parameter is fixed**: all the instances use that value (e.g. `--w 1 1` for exactly
w = 1). The first example generates 100 instances like those of the MaiLOLIB cell
β ∈ [0.3, 0.4), w ∈ [0.5, 0.6) (the same kind of instances, not the same files, which are
on Zenodo); the second, 100 cycle-controlled instances with β = 0.3, α = 0.2 and base
entries drawn from Laplace(0, 1), reproducible with seed 1.

| Option | Meaning |
|---|---|
| `np` / `cycles` | NP-controlled or cycle-controlled instances |
| `--n`, `--N` | size of the instances (at least 3) and number of instances |
| `--beta LOWER UPPER` | tie probability of the base matrix, β < 1 (β = 1 would tie all the pairs). UPPER may be 1, which is excluded: `--beta 0.9 1` draws β in [0.9, 1) |
| `--w LOWER UPPER` | weight of the NP-hard component (np), within [0, 1] |
| `--alpha LOWER UPPER` | flip probability (cycles), within [0, 1]. α and 1 − α give instances with the same structure (α = 1 reverses a consistent matrix, which stays consistent); cycles are maximal at α = 0.5, and MaiLOLIB uses [0, 0.5) |
| `--distribution` | entries of the base matrix: `normal` N(0, 1) (default), `uniform` U(−1, 1) or `laplace` Laplace(0, 1) |
| `--seed` | random seed, for reproducible instances |
| `--out` | folder where the output folder is created (default: the current folder) |

The script writes a folder named after the parameters, with `b`, `w` and `a` for β, w and
α and each range as `lower-upper` (a single value if it is fixed), e.g.
`np_normal_n50_b0.3-0.4_w0.5-0.6/` or `cycles_laplace_n50_b0.3_a0.2/`, with one .txt per
instance and a CSV with, for each instance, its `instance_id`, `n`, the values of β and w
(or α) used, and its indicators.

How the generators work (functions in `lop.py`):

1. **Base matrix** (`base_matrix`): a_ij drawn from the distribution for i < j,
   a_ji = −a_ij, and each pair tied (a_ij = a_ji = 0) with probability β.
2. **Cycle-controlled** (`cycles_instance`): the magnitudes |a_ij| are oriented as a
   random permutation, which gives no cycles, and each pair is then flipped with
   probability α.
3. **NP-controlled** (`np_instance`): A is split into its P and NP-hard components,
   A = P + H (Benavides et al., 2025), and M = √(1 − w) P / sd(f_P) + √w H / sd(f_H),
   whose NP-hard component has weight exactly w.

## Computing indicators

```bash
python compute_indicators.py instance.txt
python compute_indicators.py path/to/lolib --out lolib.csv
```

It works for any instance file in the format described above (the format of the LOLIB
library files). Matrices that are not antisymmetric are handled through their reduced form
(A − Aᵀ)/2, which has the same indicators. From Python: `lop.indicators(A)`.

The paths can be files or folders; folders are searched recursively, and every file in
them except `.csv` is read (LOLIB files have no extension). Files that are not valid
instance files with n ≥ 3 are skipped with a warning. The table has the columns
`instance_id` (the file name without `.txt`), `n` and the indicators below.

| Indicator | Meaning |
|---|---|
| `tie_prop` | proportion of tied pairs (a_ij = a_ji) |
| `density_3cycles` | number of 3-cycles of the preference digraph (i → j if a_ij > a_ji), divided by C(n, 3) |
| `np_weight` | W, weight of the NP-hard component: Var(f_H) / Var(f) (Benavides et al., 2026) |
| `reversed_prop` | proportion of edges oriented against the P component (empty if P orients no non-tied pair, e.g. when W = 1) |
| `reversed_ratio` | mean \|a_ij − a_ji\| of the reversed edges / that of the others (empty if there are no reversed or no non-reversed edges) |

## Results

`results/<set>.csv` (`np_normal_n50`, `np_uniform_n50`, `np_laplace_n50`,
`cycles_normal_n50`) has one row per instance:

| Columns | Meaning |
|---|---|
| `instance_id` | name of the instance file |
| `n` | size of the instance (50) |
| `beta`, `w` / `beta`, `alpha` | parameter values used to generate it (as in the CSV of `generate.py`) |
| `beta_cell`, `w_cell` / `beta_cell`, `alpha_cell` | cell of the instance: lower end of each parameter's interval of width 0.1 |
| `tie_prop_base` | proportion of tied pairs of the base matrix |
| `tie_prop`, `density_3cycles`, `np_weight`, `reversed_prop`, `reversed_ratio` | structural indicators of the instance (see *Computing indicators*) |
| `exact_obj`, `exact_bound`, `exact_gap` | exact method: best value, upper bound, relative gap \|bound − obj\| / \|obj\| (0 for proven optima) |
| `exact_status`, `exact_time`, `exact_t_best` | `optimal` or `feasible_timelimit`; time to prove optimality; time to find the best solution |
| `ls_best`, `ls_t_best`, `ls_start_best` | local search: best value, time and start in which it was found |
| `ls_starts_total`, `ls_stopped` | number of starts; `optimum` (reached the proven optimum) or `timelimit` |
| `bks`, `bks_source` | best known value of the 1 h runs, max(`exact_obj`, `ls_best`), and the method that found it (`exact`, `ls` or `both`) |

Both methods were run with 1 thread and a time limit of 3600 s per instance, on the
Hyperion cluster of the Donostia International Physics Center (DIPC). Times are in seconds.

**Runs of 10 h.** The 3,163 instances of `np_normal_n50` not solved to optimality in 1 h
were run again with the exact method, under the same conditions but with a time limit
of 36,000 s (10 h). `results/np_normal_n50_exact_10h.csv` has one row per instance of
this run, with the columns `instance_id` and `exact_*` of the table above. The other sets
were only run for 1 h.

`results/<set>_solutions.csv` has the best known solution of every instance over all the
runs:

| Columns | Meaning |
|---|---|
| `instance_id` | name of the instance file |
| `value` | objective value of the solution |
| `found_by` | method that found it in the 1 h runs (`exact`, `ls` or `both`), or `exact_10h` if the 10 h run found a better one (by more than 10⁻⁵) |
| `proven_optimal`, `proven_by` | whether the solution is a proven optimum, and the run that proved it (`exact_1h`, `exact_10h`, or empty if not proven) |
| `permutation` | the best known solution (BKS), 0-indexed and space-separated |

**Reference sets.** `results/lolib_indicators.csv` and
`results/uniform_n50_indicators.csv` have the indicators of the LOLIB instances
(Martí et al., 2012; not redistributed here, see https://www.uv.es/rmarti/paper/lop.html)
and of the uniform reference instances, with the same columns as the output of
`compute_indicators.py` (`instance_id`, `n` and the indicators); `lolib_indicators.csv`
also has the LOLIB `family`.

**Numerical tolerances.**
- Indicators: before deciding whether a pair is tied and how it is oriented, the
  differences a_ij − a_ji are rounded to 10 decimals (`DECIMALS` in `lop.py`), so that
  floating-point noise is neither a tie nor an orientation. In the MaiLOLIB instances this
  changes nothing: ties are exact zeros and the smallest non-zero difference is above
  10⁻⁸; it matters for components computed in floating point, such as P when W = 1.
- All objective values (`exact_obj`, `ls_best`, `bks`, `value`) are recomputed using the
  returned permutation (float64), so values of both methods are directly comparable.
- The exact method (CPLEX 22.1.1) runs with relative and absolute MIP gap 0. A proven
  optimum (`exact_status = optimal`) is exact only up to CPLEX's internal numerical
  tolerances: in a few instances the local search found a solution up to 2.2·10⁻⁶ better.
  For proven optima, `exact_gap` is set to 0 (the residual difference between bound and
  value, below 10⁻¹³, is floating-point rounding).
- Values of the two methods are compared with an absolute tolerance of 10⁻⁵: two values
  within 10⁻⁵ are considered equal (`bks_source` / `found_by` = `both`), and the local
  search counts as having reached a proven optimum, and stops (`ls_stopped = optimum`),
  when its value is at least the optimum minus 10⁻⁵. This is about 10⁻⁶ relative to the
  objective values of the NP-controlled sets (around 10); in `cycles_normal_n50` (values
  around 300), the values of both methods differ either by less than 10⁻¹² or by more than
  10⁻³.

## Citation

If you use the instances or the code, please cite them. Until the accompanying paper is
published, please cite the Zenodo record (see also `CITATION.cff`):

> M. Beristain-Cortés, L. Hernando, J. A. Lozano (2026). MaiLOLIB: a benchmark of
> structurally diverse instances of the linear ordering problem. Zenodo.
> https://doi.org/10.5281/zenodo.25304420

```bibtex
@misc{mailolib,
  author    = {Beristain-Cort{\'e}s, Maialen and Hernando, Leticia and Lozano, Jose A.},
  title     = {{MaiLOLIB}: a benchmark of structurally diverse instances of the linear
               ordering problem},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25304420},
  url       = {https://doi.org/10.5281/zenodo.25304420}
}
```

A reference to the paper will be added here once it is available.

## License

Code: GNU General Public License v3.0 or later (`LICENSE`). Instances and results:
CC BY-SA 4.0 (`LICENSE-DATA`).

## References

- X. Benavides, L. Hernando, J. Ceberio, J. A. Lozano (2025). P-NP instance decomposition
  based on the Fourier transform for solving the Linear Ordering Problem. *Evolutionary
  Computation* 33(3), 395–423. https://doi.org/10.1162/evco_a_00368
- X. Benavides, L. Hernando, J. Ceberio, J. A. Lozano (2026). Fourier transform-based
  instance decomposition for k-adic assignment problems. *IEEE Transactions on
  Evolutionary Computation*. https://doi.org/10.1109/TEVC.2026.3674527
- X. Benavides (2026). *Fourier transforms in combinatorial optimization. A perspective on
  instances and rankings of solutions.* PhD thesis, University of the Basque Country
  (EHU).
- R. Martí, G. Reinelt, A. Duarte (2012). A benchmark library and a comparison of
  heuristic methods for the linear ordering problem. *Computational Optimization and
  Applications* 51, 1297–1317.
