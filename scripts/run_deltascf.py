"""
Run Delta-SCF 1s binding energies for the azines with one functional.

usage: python run_deltascf.py XC [molecule ...] [--x2c] [--basis TAG]
Results go to results/<XC>[ _x2c][_TAG]/<molecule>_<site>.json
"""
import sys, os, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from pyscf import gto, lib
from aurora.deltascf import SITES, HARTREE_EV, neutral, core_hole, initial_state_energy

BASES = {
    'cvtz': {'C': 'cc-pcvtz', 'N': 'cc-pcvtz', 'H': 'cc-pvtz'},
    'cvdz': {'C': 'cc-pcvdz', 'N': 'cc-pcvdz', 'H': 'cc-pvdz'},
}

ap = argparse.ArgumentParser()
ap.add_argument('xc')
ap.add_argument('molecules', nargs='*')
ap.add_argument('--x2c', action='store_true')
ap.add_argument('--basis', default='cvtz')
ap.add_argument('--sites', default='')
ap.add_argument('--grid', type=int, default=3)
ap.add_argument('--threads', type=int, default=int(os.environ.get('NTHREADS', '2')))
a = ap.parse_args()
lib.num_threads(a.threads)

tag = a.xc.upper() + ('_x2c' if a.x2c else '') + ('' if a.basis == 'cvtz' else '_' + a.basis)
outdir = os.path.join(HERE, '..', 'results', tag)
os.makedirs(outdir, exist_ok=True)
mols = a.molecules or list(SITES)
only = set(a.sites.split(',')) if a.sites else None

for name in mols:
    ring, sites = SITES[name]
    xyz = os.path.join(HERE, '..', 'geometries', name + '.xyz')
    mol = gto.M(atom=xyz, basis=BASES[a.basis], verbose=0)
    heavy = [i for i in range(mol.natm) if mol.atom_symbol(i) != 'H']
    todo = {s: k for s, k in sites.items() if (only is None or s in only)
            and not os.path.exists(os.path.join(outdir, f'{name}_{s}.json'))}
    if not todo:
        continue
    t0 = time.time()
    mf0, e0 = neutral(mol, a.xc, grid_level=a.grid, x2c=a.x2c)
    print(f'{tag} {name} neutral E = {e0:.8f} ({time.time()-t0:.0f}s)', flush=True)
    for s, k in todo.items():
        atom = heavy[k]
        assert mol.atom_symbol(atom) == ring[k], (name, s)
        t = time.time()
        mf1, e1, info = core_hole(mol, mf0, atom, a.xc, grid_level=a.grid, x2c=a.x2c)
        be = (e1 - e0) * HARTREE_EV
        eps = initial_state_energy(mol, mf0, atom) * HARTREE_EV
        rec = dict(molecule=name, site=s, atom_index=atom, xc=a.xc, x2c=a.x2c,
                   basis=a.basis, grid=a.grid, E_neutral=e0, E_ion=e1, BE_eV=be,
                   minus_eps_eV=eps, relaxation_eV=eps - be, **info,
                   seconds=time.time() - t)
        with open(os.path.join(outdir, f'{name}_{s}.json'), 'w') as f:
            json.dump(rec, f, indent=1)
        print(f'{tag} {name} {s}: BE = {be:.3f} eV  (-eps {eps:.2f}, spin on atom {info["spin_on_atom"]:.3f}, '
              f'{time.time()-t:.0f}s)', flush=True)
