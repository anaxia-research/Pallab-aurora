"""Grid and basis sensitivity of the pyridine N 1s and C4 1s binding energies."""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from pyscf import gto, lib
from aurora.deltascf import neutral, core_hole, HARTREE_EV
lib.num_threads(int(os.environ.get('NTHREADS', '2')))
xyz = os.path.join(HERE, '..', 'geometries', 'pyridine.xyz')
cases = [(b, g) for b, g in [('cvdz', 3), ('cvdz', 4), ('cvdz', 5), ('cvdz-hdz', 3)]]
basis = {'cvdz': {'C': 'cc-pcvdz', 'N': 'cc-pcvdz', 'H': 'cc-pvdz'},
         'cvdz-hdz': {'C': 'cc-pcvdz', 'N': 'cc-pcvdz', 'H': 'sto-3g'}}
xc = sys.argv[1] if len(sys.argv) > 1 else 'AURORA'
out = {}
for b, g in cases:
    mol = gto.M(atom=xyz, basis=basis[b], verbose=0)
    t = time.time()
    mf0, e0 = neutral(mol, xc, grid_level=g)
    res = {}
    for lab, atom in [('N1', 0), ('C4', 5)]:
        mf1, e1, info = core_hole(mol, mf0, atom, xc, grid_level=g)
        res[lab] = (e1 - e0) * HARTREE_EV
    out[f'{b}_grid{g}'] = res
    print(xc, b, 'grid', g, {k: round(v, 4) for k, v in res.items()}, f'{time.time()-t:.0f}s', flush=True)
json.dump(out, open(os.path.join(HERE, '..', 'results', f'grid_basis_{xc}.json'), 'w'), indent=1)
