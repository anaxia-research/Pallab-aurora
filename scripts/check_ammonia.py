import sys
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from pyscf import gto, lib
import aurora.deltascf as D
lib.num_threads(4)
geo='N 0 0 0.1173; H 0 0.9377 -0.2738; H 0.8121 -0.4689 -0.2738; H -0.8121 -0.4689 -0.2738'
mol = gto.M(atom=geo, basis={'N':'cc-pcvtz','H':'cc-pvtz'}, verbose=0)
for xc in ['SCAN','TPSS','B3LYP','AURORA','PBE']:
    mf0,e0 = D.neutral(mol,xc, grid_level=4)
    mf1,e1,info = D.core_hole(mol,mf0,0,xc, grid_level=4)
    print(xc, round((e1-e0)*D.HARTREE_EV,3), flush=True)
mol = gto.M(atom=geo, basis={'N':'cc-pcvtz','H':'cc-pvtz'}, verbose=0)
mf0,e0 = D.neutral(mol,'PBE', grid_level=4, x2c=True)
mf1,e1,info = D.core_hole(mol,mf0,0,'PBE', grid_level=4, x2c=True)
print('PBE x2c', round((e1-e0)*D.HARTREE_EV,3), flush=True)
