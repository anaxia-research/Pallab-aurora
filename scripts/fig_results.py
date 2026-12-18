"""Result figures: 3D molecules coloured by binding-energy shift, N 1s ladder,
3D waterfall of simulated C 1s spectra, and initial versus final state."""
import sys, os, json, glob
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm, colors
from matplotlib.collections import PolyCollection
from reference_data import EXP, EXP_EELS, BAGUS_DHF, FILM_GAUSSIAN_FWHM
from aurora.deltascf import SITES

res_root = os.path.join(HERE, '..', 'results', sys.argv[1] if len(sys.argv) > 1 else 'mixed')
figs = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, '..', 'paper_out', 'figures')
os.makedirs(figs, exist_ok=True)
summ = json.load(open(os.path.join(os.path.dirname(figs), 'gen', 'summary.json')))
REL = summ['rel']
MOLS = list(SITES)
NICE = {'pyridine': 'pyridine', 'pyrimidine': 'pyrimidine', 'pyrazine': 'pyrazine',
        'pyridazine': 'pyridazine', 'triazine': '1,3,5-triazine'}
FUNCS = [f for f in ['AURORA', 'PBE', 'SCAN'] if os.path.isdir(os.path.join(res_root, f))]
COL = {'AURORA': '#d62728', 'PBE': '#1f77b4', 'SCAN': '#2ca02c', 'Exp.': 'k'}


def load(sub):
    out = {}
    for f in glob.glob(os.path.join(res_root, sub, '*.json')):
        r = json.load(open(f)); out[(r['molecule'], r['site'])] = r
    return out


data = {f: load(f) for f in FUNCS}


def be(f, m, s):
    r = data[f].get((m, s))
    return None if r is None else r['BE_eV'] + REL.get(s[0], 0.0)


def read_xyz(m):
    L = open(os.path.join(HERE, '..', 'geometries', m + '.xyz')).read().splitlines()[2:]
    return [(l.split()[0], np.array([float(x) for x in l.split()[1:4]])) for l in L if l.strip()]


def site_of_atom(m):
    ring, sites = SITES[m]
    atoms = read_xyz(m)
    heavy = [i for i, (e, _) in enumerate(atoms) if e != 'H']
    # map each heavy atom to its symmetry-unique site by ring position
    pos2site = {}
    for k in range(6):
        el = ring[k]
        # find the listed site with the same element whose ring neighbours match
        def sig(j):
            return (ring[j], ''.join(sorted(ring[(j - 1) % 6] + ring[(j + 1) % 6])),
                    ''.join(sorted(ring[(j - 2) % 6] + ring[(j + 2) % 6])), ring[(j + 3) % 6])
        for s, kk in sites.items():
            if sig(kk) == sig(k):
                pos2site[heavy[k]] = s
                break
    return atoms, pos2site


# ---------------- 3D molecules coloured by AURORA shift
fig = plt.figure(figsize=(13, 4.3))
norms = {'C': colors.Normalize(-0.2, 2.2), 'N': colors.Normalize(-0.2, 1.4)}
cmaps = {'C': cm.viridis, 'N': cm.plasma}
refC = be('AURORA', 'pyridine', 'C3'); refN = be('AURORA', 'pyridine', 'N1')
for p, m in enumerate(MOLS):
    ax = fig.add_subplot(1, 5, p + 1, projection='3d')
    atoms, site = site_of_atom(m)
    X = np.array([x for _, x in atoms])
    for i, (e, x) in enumerate(atoms):
        for j, (e2, y) in enumerate(atoms):
            if j > i and np.linalg.norm(x - y) < (1.2 if 'H' in (e, e2) else 1.6):
                ax.plot(*zip(x, y), color='0.35', lw=3, zorder=1)
    for i, (e, x) in enumerate(atoms):
        if e == 'H':
            ax.scatter(*x, s=90, color='0.92', edgecolor='0.5', depthshade=True)
            continue
        s = site.get(i)
        v = be('AURORA', m, s) if s else None
        ref = refC if e == 'C' else refN
        c = cmaps[e](norms[e](v - ref)) if v is not None else '0.6'
        ax.scatter(*x, s=420 if e == 'N' else 330, color=c, edgecolor='k',
                   marker='o' if e == 'C' else 'D', depthshade=False)
        if v is not None:
            c0 = X[[k for k, (ee, _) in enumerate(atoms) if ee != 'H']].mean(axis=0)
            r = x - c0; r[2] = 0; r /= np.linalg.norm(r)
            th = np.radians(-38)
            rr = np.array([r[0] * np.cos(th) - r[1] * np.sin(th), r[0] * np.sin(th) + r[1] * np.cos(th), 0])
            ax.text(*(x + 0.95 * rr), f'{v:.2f}', fontsize=7.2, ha='center', va='center',
                    bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.75))
    ax.view_init(elev=58, azim=-62)
    ax.set_box_aspect((1, 1, 0.35)); ax.set_axis_off()
    ax.set_xlim(-2.5, 2.5); ax.set_ylim(-2.5, 2.5); ax.set_zlim(-1, 1)
    ax.set_title(NICE[m], fontsize=11, y=0.93)
for k, el in enumerate('CN'):
    cax = fig.add_axes([0.25 + 0.3 * k, 0.13, 0.22, 0.035])
    cb = fig.colorbar(cm.ScalarMappable(norm=norms[el], cmap=cmaps[el]), cax=cax, orientation='horizontal')
    cb.set_label(f'{el} 1s shift from pyridine {"C3" if el=="C" else "N1"} (eV)', fontsize=9)
fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.2, wspace=-0.05)
fig.savefig(os.path.join(figs, 'fig_molecules_3d.png'), dpi=200)
plt.close(fig)

# ---------------- N 1s ladder
fig, ax = plt.subplots(figsize=(7.2, 4.2))
x = np.arange(len(MOLS))
for k, f in enumerate(FUNCS):
    y = [be(f, m, 'N1') for m in MOLS]
    ax.plot(x + (k - 1) * 0.08, y, 'o-', color=COL[f], label=f, ms=7, lw=1.6)
ye = [EXP.get((m, 'N1')) for m in MOLS]
xe = [i for i, v in enumerate(ye) if v is not None]
ax.errorbar(xe, [ye[i] for i in xe], yerr=0.2, fmt='s', color='k', ms=7, capsize=4, label='gas-phase XPS')
yl = [EXP_EELS.get((m, 'N1')) for m in MOLS]
xl = [i for i, v in enumerate(yl) if v is not None]
ax.plot(xl, [yl[i] for i in xl], 's', mfc='white', mec='0.45', mew=1.5, ms=8, label='energy-loss value')
yd = [BAGUS_DHF.get((m, 'N1')) for m in MOLS]
xd = [i for i, v in enumerate(yd) if v is not None]
ax.plot(xd, [yd[i] for i in xd], 'D', color='#9467bd', ms=7, label='DHF (Bagus et al.)')
ax.set_xticks(x); ax.set_xticklabels([f'{NICE[m]}\n({"1N" if m=="pyridine" else "3N" if m=="triazine" else "2N"})' for m in MOLS], fontsize=9)
ax.set_ylabel('N 1s binding energy (eV)')
ax.grid(alpha=0.3); ax.legend(fontsize=9, ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(figs, 'fig_n1s.png'), dpi=220); plt.close(fig)

# ---------------- 3D waterfall of simulated C 1s and N 1s spectra (AURORA)
def pv(E, E0, fwhm=FILM_GAUSSIAN_FWHM, eta=0.05):
    g = np.exp(-4 * np.log(2) * (E - E0) ** 2 / fwhm ** 2)
    l = 1 / (1 + 4 * (E - E0) ** 2 / fwhm ** 2)
    return eta * l + (1 - eta) * g

mult = {}
for m in MOLS:
    atoms, site = site_of_atom(m)
    for i, s in site.items():
        mult[(m, s)] = mult.get((m, s), 0) + 1
fig = plt.figure(figsize=(12.5, 5.4))
for panel, (el, lo, hi) in enumerate([('C', 288.0, 294.2), ('N', 402.0, 406.8)]):
    ax = fig.add_subplot(1, 2, panel + 1, projection='3d')
    E = np.linspace(lo, hi, 700)
    for k, m in enumerate(MOLS):
        tot = np.zeros_like(E)
        sites = [s for s in SITES[m][1] if s[0] == el]
        pal = cm.turbo(np.linspace(0.1, 0.9, max(len(sites), 1)))
        for c, s in zip(pal, sites):
            v = be('AURORA', m, s)
            if v is None:
                continue
            comp = mult[(m, s)] * pv(E, v)
            tot += comp
            ax.plot(E, np.full_like(E, k), comp, color=c, lw=1.0, alpha=0.9)
        ax.plot(E, np.full_like(E, k), tot, color='k', lw=1.6)
        verts = [(E[0], 0.0)] + list(zip(E, tot)) + [(E[-1], 0.0)]
        ax.add_collection3d(PolyCollection([verts], facecolors=[cm.cool(k / 4)], alpha=0.25), zs=k, zdir='y')
    ax.set_yticks(range(len(MOLS))); ax.set_yticklabels([NICE[m] for m in MOLS], fontsize=8)
    ax.set_xticks(np.arange(np.ceil(lo), hi, 1.0))
    ax.tick_params(axis='x', labelsize=8, pad=0); ax.tick_params(axis='z', labelsize=8)
    ax.set_xlabel(f'{el} 1s binding energy (eV)', fontsize=9, labelpad=6); ax.set_zlabel('intensity', fontsize=9)
    ax.view_init(elev=28, azim=-60)
    ax.set_title(f'({"a" if el=="C" else "b"}) simulated {el} 1s spectra, AURORA', fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(figs, 'fig_spectra_3d.png'), dpi=200); plt.close(fig)

# ---------------- initial versus final state shifts (AURORA)
fig, axs = plt.subplots(1, 2, figsize=(9.5, 4.2))
for ax, el in zip(axs, 'CN'):
    ref = data['AURORA'].get(('pyridine', 'C3' if el == 'C' else 'N1'))
    if ref is None:
        continue
    for m in MOLS:
        for s in SITES[m][1]:
            r = data['AURORA'].get((m, s))
            if r is None or s[0] != el:
                continue
            dx = r['minus_eps_eV'] - ref['minus_eps_eV']; dy = r['BE_eV'] - ref['BE_eV']
            ax.scatter(dx, dy, s=70, color=cm.tab10(MOLS.index(m)), edgecolor='k',
                       label=NICE[m] if s == [q for q in SITES[m][1] if q[0] == el][0] else None)
            ax.annotate(s, (dx, dy), fontsize=7, xytext=(3, 3), textcoords='offset points')
    lim = ax.get_xlim(); ax.plot(lim, lim, 'k--', lw=0.8)
    ax.set_xlabel(r'initial-state shift $-\Delta\varepsilon_{1s}$ (eV)'); ax.set_ylabel(r'$\Delta$SCF shift (eV)')
    ax.set_title(f'{el} 1s', fontsize=11); ax.grid(alpha=0.3)
axs[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(figs, 'fig_initial_final.png'), dpi=220); plt.close(fig)
print('figures written')
