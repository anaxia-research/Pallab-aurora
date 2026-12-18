"""
Delta-SCF 1s binding energies with a site-specific basis: cc-pCVTZ on the
ionised atom and a smaller basis on all other atoms (default cc-pVDZ).  The
neutral molecule is recomputed in the same basis for every site, so the two
energies in each binding energy always share basis and grid.

usage: python run_deltascf_mixed.py XC [molecule ...] [--x2c] [--rest cc-pvdz]
"""
import sys, os, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import numpy as np
from pyscf import gto, lib
from aurora.deltascf import SITES, HARTREE_EV, neutral, core_hole, initial_state_energy

ap = argparse.ArgumentParser()
ap.add_argument('xc')
ap.add_argument('molecules', nargs='*')
ap.add_argument('--x2c', action='store_true')
ap.add_argument('--core', default='cc-pcvtz')
ap.add_argument('--rest', default='cc-pvdz')
ap.add_argument('--resth', default=None)
ap.add_argument('--sites', default='')
ap.add_argument('--grid', type=int, default=3)
ap.add_argument('--tag', default='')
ap.add_argument('--threads', type=int, default=int(os.environ.get('NTHREADS', '2')))
a = ap.parse_args()
lib.num_threads(a.threads)

tag = a.tag or (a.xc.upper() + ('_x2c' if a.x2c else ''))
outdir = os.path.join(HERE, '..', 'results', 'mixed', tag)
os.makedirs(outdir, exist_ok=True)
mols = a.molecules or list(SITES)
only = set(a.sites.split(',')) if a.sites else None


def read_xyz(path):
    lines = open(path).read().splitlines()[2:]
    return [(l.split()[0], tuple(float(x) for x in l.split()[1:4])) for l in lines if l.strip()]


for name in mols:
    ring, sites = SITES[name]
    atoms = read_xyz(os.path.join(HERE, '..', 'geometries', name + '.xyz'))
    heavy = [i for i, (el, _) in enumerate(atoms) if el != 'H']
    for s, k in sites.items():
        if only and s not in only:
            continue
        fn = os.path.join(outdir, f'{name}_{s}.json')
        if os.path.exists(fn):
            continue
        idx = heavy[k]
        el = atoms[idx][0]
        assert el == ring[k]
        lab = el + '9'
        atom_spec = [((lab if i == idx else e), xyz) for i, (e, xyz) in enumerate(atoms)]
        basis = {lab: a.core, 'C': a.rest, 'N': a.rest, 'H': a.resth or a.rest}
        mol = gto.M(atom=atom_spec, basis=basis, verbose=0, unit='Angstrom')
        t = time.time()
        mf0, e0 = neutral(mol, a.xc, grid_level=a.grid, x2c=a.x2c)
        mf1, e1, info = core_hole(mol, mf0, idx, a.xc, grid_level=a.grid, x2c=a.x2c)
        be = (e1 - e0) * HARTREE_EV
        eps = initial_state_energy(mol, mf0, idx) * HARTREE_EV
        rec = dict(molecule=name, site=s, atom_index=idx, xc=a.xc, x2c=a.x2c,
                   core_basis=a.core, rest_basis=a.rest, grid=a.grid, nao=mol.nao,
                   E_neutral=e0, E_ion=e1, BE_eV=be, minus_eps_eV=eps,
                   relaxation_eV=eps - be, **info, seconds=time.time() - t)
        json.dump(rec, open(fn, 'w'), indent=1)
        print(f'{tag} {name} {s}: BE = {be:.3f} eV (-eps {eps:.2f}; nao {mol.nao}; '
              f'spin on atom {info["spin_on_atom"]:.3f}; {time.time()-t:.0f}s)', flush=True)
