# AURORA meta-GGA: core-level binding energies of azines

Code and data for the paper *Core-Level Binding Energies of Azines from the AURORA Meta-GGA*
by Pallab Nandi, Deep Bhattacharjee and Ushashi Bhattacharya.

The paper is on alphaXiv: [doi.org/10.83249/f3r7-3n42](https://doi.org/10.83249/f3r7-3n42).

## What is here

| Path | Contents |
|---|---|
| `aurora/functional.py` | AURORA exchange-correlation functional for PySCF: spin-polarised, analytic first derivatives (v_rho, v_sigma, v_tau) |
| `aurora/deltascf.py` | Delta-SCF core-hole machinery: Pipek-Mezey localised 1s hole, IMOM, initial-state energies |
| `tests/test_functional.py` | Exchange identity, comparison with Libxc PBE exchange, uniform-gas limit, finite-difference derivatives, closed-shell consistency |
| `scripts/hydrogen_atom.py` | Exchange and correlation energies of the exact hydrogen-atom density |
| `scripts/check_forces_water.py` | Analytic forces against finite differences |
| `scripts/optimize_geometries.py` | AURORA/cc-pVTZ structure optimisation of the five azines |
| `scripts/run_deltascf_mixed.py` | Binding energies (cc-pCVTZ on the ionised atom) for AURORA, PBE and SCAN, with or without X2C |
| `scripts/run_deltascf.py` | The same with one basis on all atoms (used for the basis check) |
| `scripts/check_grid_basis.py`, `scripts/check_ammonia.py` | Grid, basis and functional checks on ammonia |
| `scripts/check_scf_cycles.py` | SCF convergence of AURORA against PBE |
| `scripts/make_si.py` | Supporting Information tables from the result files |
| `scripts/analyse.py`, `scripts/fig_*.py` | Tables, values and figures of the paper |
| `scripts/reference_data.py` | Reference energies with their sources: gas-phase photoelectron data (used in all statistics), energy-loss values for pyridazine and triazine (shown only), and relativistic Hartree-Fock values of Bagus and coworkers |
| `geometries/` | Optimised structures (xyz, Angstrom) |
| `results/` | One JSON file per binding energy, with total energies, hole checks and timings |

## The functional

```
E_xc = ∫ n e_x^unif(n) F_x(s, α) + ∫ n e_c^PBE(n, s) G_c(s, α)
F_x  = [1 - f(α)] F_x^(0)(s) + f(α) F_x^(1)(s),     f(α) = α^4 / (1 + α^4)
G_c  = 1 + β s^2 / (1 + γ α)
κ = 0.804, μ = 0.21951, β = 0.066725, γ = 0.1
```

The two limits `F_x^(0)` and `F_x^(1)` are the same function, so AURORA exchange equals PBE exchange;
all α dependence is in `G_c`. `tests/test_functional.py` checks this to machine precision.

Use it in PySCF:

```python
from pyscf import gto, dft
from aurora import use_aurora
mol = gto.M(atom='geometries/pyridine.xyz', basis='cc-pvtz')
mf = use_aurora(dft.RKS(mol))      # or dft.UKS for open shells
mf.kernel()
```

## Reproducing the paper

```
pip install pyscf matplotlib pyberny
python tests/test_functional.py
python scripts/optimize_geometries.py
for xc in AURORA PBE SCAN; do python scripts/run_deltascf_mixed.py $xc; done
python scripts/run_deltascf_mixed.py AURORA pyridine --x2c --sites N1,C4
python scripts/run_deltascf.py AURORA pyridine --sites N1,C4          # basis check
python scripts/run_deltascf_mixed.py SCAN pyridine --sites N1 --grid 5 --tag SCAN_grid5
python scripts/analyse.py mixed <paper_dir>
python scripts/fig_results.py mixed <paper_dir>/figures
python scripts/make_si.py <si_dir> <paper_dir>/gen/summary.json
```

Tested with PySCF 2.15.1, NumPy 2, Python 3.13.

## Licence

See `LICENSE`.
