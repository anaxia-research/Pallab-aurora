"""Optimise the azine structures with AURORA/cc-pVTZ (density fitting for speed)."""
import sys, os, time, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from pyscf import gto, dft, lib
from pyscf.geomopt.berny_solver import optimize
from aurora import use_aurora

lib.num_threads(int(os.environ.get('NTHREADS', '4')))
names = sys.argv[1:] or ['pyridine', 'pyrimidine', 'pyrazine', 'pyridazine', 'triazine']
for name in names:
    t = time.time()
    mol = gto.M(atom=os.path.join(HERE, '..', 'geometries', 'start', name + '.xyz'),
                basis='cc-pvtz', verbose=0)
    mf = use_aurora(dft.RKS(mol)).density_fit()
    mf.grids.level = 4
    mf.conv_tol = 1e-10
    mol_eq = optimize(mf, maxsteps=50)
    mf2 = use_aurora(dft.RKS(mol_eq)).density_fit(); mf2.grids.level = 4
    e = mf2.kernel()
    xyz = mol_eq.atom_coords(unit='Angstrom')
    with open(os.path.join(HERE, '..', 'geometries', name + '.xyz'), 'w') as f:
        f.write(f'{mol_eq.natm}\n{name}: AURORA/cc-pVTZ optimised, E = {e:.10f} Eh\n')
        for i in range(mol_eq.natm):
            x, y, z = xyz[i]
            f.write(f'{mol_eq.atom_symbol(i):2s} {x:14.8f} {y:14.8f} {z:14.8f}\n')
    print(name, 'done', f'{time.time()-t:.0f}s', e, flush=True)
