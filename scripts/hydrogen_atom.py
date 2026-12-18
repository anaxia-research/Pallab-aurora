"""Exchange and correlation energies of the exact hydrogen-atom density with AURORA."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import numpy as np
from aurora import functional as F
from pyscf.dft import libxc

r = np.logspace(-6, 2.0, 200001)
w = 4 * np.pi * r ** 2 * np.gradient(r)
n = np.exp(-2 * r) / np.pi
dn = -2 * n
tau = dn ** 2 / (8 * n)            # one orbital: tau = tau_W
zero = np.zeros_like(n)
rho = np.zeros((2, 5, r.size))
rho[0, 0] = n; rho[0, 1] = dn; rho[0, 4] = tau
rho[1, 0] = 1e-30
ex = F.aurora_eval_xc(None, rho, spin=1, correlation=False)[0]
ec = F.aurora_eval_xc(None, rho, spin=1, exchange=False)[0]
Ex = np.sum(w * n * ex); Ec = np.sum(w * n * ec)
rho_g = rho[:, :4].copy()
ec_pbe = libxc.eval_xc('GGA_C_PBE', rho_g, spin=1)[0]
Ec_pbe = np.sum(w * n * ec_pbe)
print(f'norm = {np.sum(w*n):.6f}')
print(f'E_x(AURORA) = {Ex:.5f} Eh   exact -0.31250 Eh   error {100*(Ex+0.3125)/0.3125:+.2f} %')
print(f'E_c(AURORA) = {Ec:.5f} Eh   E_c(PBE) = {Ec_pbe:.5f} Eh   exact 0')
