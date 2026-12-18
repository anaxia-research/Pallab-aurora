import sys, time
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from pyscf import gto, dft, lib
from aurora import use_aurora
lib.num_threads(4)
mol = gto.M(atom='O 0 0 0.1; H 0 0.76 -0.45; H 0 -0.76 -0.45', basis='cc-pvdz', verbose=0)
mf = use_aurora(dft.RKS(mol)); mf.grids.level=4
e0=mf.kernel(); g = mf.nuc_grad_method().kernel()
print('E',e0); print('grad',g)
# finite difference check on O z
d=1e-4
def en(dz):
    m = gto.M(atom=f'O 0 0 {0.1+dz}; H 0 0.76 -0.45; H 0 -0.76 -0.45', basis='cc-pvdz', verbose=0)
    f = use_aurora(dft.RKS(m)); f.grids.level=4; return f.kernel()
fd=(en(d)-en(-d))/(2*d/0.52917721092)
print('FD dE/dz(O) =',fd,' analytic =',g[0,2])
# UKS check
mol2 = gto.M(atom='O 0 0 0.1; H 0 0.76 -0.45; H 0 -0.76 -0.45', basis='cc-pvdz', charge=1, spin=1, verbose=0)
mu = use_aurora(dft.UKS(mol2)); mu.grids.level=4
print('UKS cation', mu.kernel(), mu.converged)
