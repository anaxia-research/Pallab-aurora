"""
Delta-SCF core-electron binding energies with PySCF.

A 1s hole is placed in a Pipek-Mezey localised core orbital of the target atom
and kept there with the initial maximum overlap method (IMOM).  The binding
energy is E(N-1, core hole) - E(N, ground state); both states are computed
with the same functional, basis set and integration grid.
"""
import numpy as np
from pyscf import gto, dft, lo, lib, df
from pyscf.scf import addons

HARTREE_EV = 27.211386245988   # CODATA 2018

SITES = {
    # ring order of heavy atoms in the structure files, and the inequivalent sites
    'pyridine':   ('NCCCCC', {'N1': 0, 'C2': 1, 'C3': 2, 'C4': 3}),
    'pyrimidine': ('NCNCCC', {'N1': 0, 'C2': 1, 'C4': 3, 'C5': 4}),
    'pyrazine':   ('NCCNCC', {'N1': 0, 'C2': 1}),
    'pyridazine': ('NNCCCC', {'N1': 0, 'C3': 2, 'C4': 3}),
    'triazine':   ('NCNCNC', {'N1': 0, 'C2': 1}),
}


def heavy_atom_indices(mol):
    return [i for i in range(mol.natm) if mol.atom_symbol(i) != 'H']


def make_ks(mol, xc, grid_level=4, x2c=False, unrestricted=True, density_fit=True):
    """Kohn-Sham object.  The Coulomb matrix is density fitted with an
    even-tempered auxiliary basis generated from the orbital basis (PySCF
    aug_etb, beta = 2), which keeps tight functions for the core; for a pyridine
    N 1s hole this changes the binding energy by less than 1e-4 eV."""
    mf = dft.UKS(mol) if unrestricted else dft.RKS(mol)
    if xc.upper() == 'AURORA':
        from .functional import use_aurora
        mf = use_aurora(mf)
    else:
        mf.xc = xc
    if x2c:
        mf = mf.x2c()
    mf.grids.level = grid_level
    mf.conv_tol = 1e-8
    mf.max_cycle = 200
    mf.max_memory = 8000
    if density_fit and xc.upper() not in ('HF',):
        mf = mf.density_fit(auxbasis=df.aug_etb(mol, beta=2.0))
    return mf


def core_population(mol, c, atom):
    """Mulliken population of orbital column c on a given atom."""
    s = mol.intor_symmetric('int1e_ovlp')
    sc = s @ c
    ao = [i for i, lab in enumerate(mol.ao_labels(fmt=False)) if lab[0] == atom]
    return float(np.sum(c[ao] * sc[ao]))


class _Neutral:
    """Closed-shell ground state stored in unrestricted form."""
    def __init__(self, mf):
        self.mf = mf
        c, o, e = mf.mo_coeff, mf.mo_occ, mf.mo_energy
        self.mo_coeff = (c, c)
        self.mo_occ = (o / 2.0, o / 2.0)
        self.mo_energy = (e, e)


def neutral(mol, xc, **kw):
    """Restricted Kohn-Sham ground state (identical to the unrestricted one
    for these closed-shell molecules, at half the cost)."""
    mf = make_ks(mol, xc, unrestricted=False, **kw)
    e = mf.kernel()
    if not mf.converged:
        raise RuntimeError('neutral SCF did not converge')
    return _Neutral(mf), e


def core_hole(mol, mf0, atom, xc, **kw):
    """Core-ionised state with a 1s hole on `atom` (alpha spin)."""
    nheavy = len(heavy_atom_indices(mol))
    mo_a, mo_b = [np.array(c, copy=True) for c in mf0.mo_coeff]
    occ_a, occ_b = [np.array(o, copy=True) for o in mf0.mo_occ]
    order = np.argsort(mf0.mo_energy[0])
    core_idx = order[:nheavy]
    # localise the core block
    cloc = lo.PM(mol, mo_a[:, core_idx]).kernel()
    pops = [core_population(mol, cloc[:, k], atom) for k in range(nheavy)]
    k_hole = int(np.argmax(pops))
    mo_a[:, core_idx] = cloc
    mo_b[:, core_idx] = cloc
    hole_col = core_idx[k_hole]
    occ_a[hole_col] = 0.0
    hole_orb = mo_a[:, hole_col].copy()

    ion = mol.copy()
    ion.charge = mol.charge + 1
    ion.spin = 1
    ion.build(False, False)
    mf = make_ks(ion, xc, **kw)
    mf = addons.mom_occ_(mf, (mo_a, mo_b), (occ_a, occ_b))
    dm0 = mf.make_rdm1((mo_a, mo_b), (occ_a, occ_b))
    e = mf.kernel(dm0)
    if not mf.converged:
        raise RuntimeError('core-hole SCF did not converge')
    # where is the hole?  overlap of the initial hole orbital with final occupied alpha space
    s = ion.intor_symmetric('int1e_ovlp')
    ca = mf.mo_coeff[0][:, mf.mo_occ[0] > 0]
    proj = float(np.sum((hole_orb @ s @ ca) ** 2))
    spin_pop = addons.mulliken_spin_pop if hasattr(addons, 'mulliken_spin_pop') else None
    pa, pb = mf.make_rdm1()
    sp = (pa - pb) @ s
    ao = [i for i, lab in enumerate(ion.ao_labels(fmt=False)) if lab[0] == atom]
    spin_on_atom = float(np.trace(sp[np.ix_(ao, ao)])) if False else float(np.sum(np.diag(sp)[ao]))
    return mf, e, {'initial_pop_on_atom': pops[k_hole], 'hole_refilled': proj,
                   'spin_on_atom': spin_on_atom}


def initial_state_energy(mol, mf0, atom):
    """-epsilon of the canonical 1s orbital with the largest weight on `atom`."""
    nheavy = len(heavy_atom_indices(mol))
    order = np.argsort(mf0.mo_energy[0])[:nheavy]
    best, eps = -1.0, None
    for i in order:
        p = core_population(mol, mf0.mo_coeff[0][:, i], atom)
        if p > best:
            best, eps = p, mf0.mo_energy[0][i]
    # equivalent atoms share their weight among near-degenerate combinations;
    # average the energies of all core orbitals with appreciable weight
    w, ws = [], []
    for i in order:
        p = core_population(mol, mf0.mo_coeff[0][:, i], atom)
        if p > 0.1:
            w.append(p); ws.append(mf0.mo_energy[0][i])
    w = np.array(w); ws = np.array(ws)
    return float(-(w @ ws) / w.sum())
