import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from pyscf import gto, dft, lib
lib.num_threads(1)
from aurora import use_aurora
mol = gto.M(atom=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'geometries', 'pyridine.xyz'), basis='cc-pvdz', verbose=0)
res = {}
for name in ['AURORA', 'PBE']:
    mf = dft.RKS(mol).density_fit()
    if name == 'AURORA':
        mf = use_aurora(mf)
    else:
        mf.xc = 'PBE'
    mf.grids.level = 3; mf.conv_tol = 1e-8
    n = [0]
    mf.callback = lambda env: n.__setitem__(0, n[0] + 1)
    e = mf.kernel()
    res[name] = (n[0], e, mf.converged)
    print(name, 'cycles', n[0], 'E', e, 'converged', mf.converged, flush=True)
