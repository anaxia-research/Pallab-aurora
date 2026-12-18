"""
Collect Delta-SCF results, apply the relativistic correction, compare with
experiment, write LaTeX tables, values and the figures used in the paper.

usage: python analyse.py RESULTS_SUBDIR PAPER_DIR
"""
import sys, os, json, glob
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
import numpy as np
from reference_data import (EXP, EXP_EELS, BAGUS_DHF, VALLLLOSERA_DKS_N,
                            FILM_PYRIDINE_N_MINUS_C, FILM_GAUSSIAN_FWHM)
from aurora.deltascf import SITES

res_root = os.path.join(HERE, '..', 'results', sys.argv[1] if len(sys.argv) > 1 else 'mixed')
paper = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, '..', 'paper_out')
gen = os.path.join(paper, 'gen'); figs = os.path.join(paper, 'figures')
os.makedirs(gen, exist_ok=True); os.makedirs(figs, exist_ok=True)
FUNCS = [f for f in ['AURORA', 'PBE', 'SCAN'] if os.path.isdir(os.path.join(res_root, f))]
MOLS = list(SITES)
NICE = {'pyridine': 'Pyridine', 'pyrimidine': 'Pyrimidine', 'pyrazine': 'Pyrazine',
        'pyridazine': 'Pyridazine', 'triazine': '1,3,5-Triazine'}
FAMILY = {'pyridine': 'Azine-1N', 'pyrimidine': 'Azine-2N', 'pyrazine': 'Azine-2N',
          'pyridazine': 'Azine-2N', 'triazine': 'Azine-3N'}


def load(sub):
    out = {}
    for f in glob.glob(os.path.join(res_root, sub, '*.json')):
        r = json.load(open(f))
        out[(r['molecule'], r['site'])] = r
    return out


data = {f: load(f) for f in FUNCS}
# relativistic corrections per element from the X2C runs of AURORA
rel = {}
x2c = load('AURORA_x2c')
for (m, s), r in x2c.items():
    nr = data['AURORA'].get((m, s))
    if nr:
        rel.setdefault(s[0], []).append(r['BE_eV'] - nr['BE_eV'])
REL = {el: float(np.mean(v)) for el, v in rel.items()}
print('relativistic corrections', {k: [round(x, 4) for x in v] for k, v in rel.items()})

vals = {}
for el in 'NC':
    vals[f'rel{el}'] = f'{REL.get(el, float("nan")):.2f}'


def sg(x):
    """signed number with a typographic minus for LaTeX tables"""
    return ('$-$' if x < 0 else '$+$') + f'{abs(x):.2f}'


def be(f, m, s):
    if f == 'DHF':
        return BAGUS_DHF.get((m, s))
    r = data[f].get((m, s))
    return None if r is None else r['BE_eV'] + REL.get(s[0], 0.0)


rows = []
for m in MOLS:
    for s in SITES[m][1]:
        rows.append((m, s))

# ---------- main table
lines = [r'\begin{table}[t]', r'\centering\small',
         r'\caption{Vertical 1s binding energies (eV) with the scalar relativistic correction included, '
         r'relativistic Hartree--Fock $\Delta$SCF values (DHF) of Bagus and coworkers '
         r'\cite{Bagus2025pyr,Bagus2026azines}, and gas-phase photoelectron data (Exp.); the pyridine carbon '
         r'values are 0--0 lines. Values in parentheses come from energy-loss studies and are not used in '
         r'any statistics. Sites are numbered in the usual way, with N1 a ring nitrogen.}',
         r'\label{tab:be}',
         r'\begin{tabular}{llc' + 'c' * len(FUNCS) + 'cc}', r'\toprule',
         r'Family & Molecule & Site & ' + ' & '.join(FUNCS) + r' & DHF & Exp.\\', r'\midrule']
last = None
for m, s in rows:
    fam = FAMILY[m] if m != last else ''
    mol = NICE[m] if m != last else ''
    cells = []
    for f in FUNCS:
        v = be(f, m, s)
        cells.append('--' if v is None else f'{v:.2f}')
    d = BAGUS_DHF.get((m, s))
    cells.append('--' if d is None else f'{d:.2f}')
    e = EXP.get((m, s))
    if e is not None:
        cells.append(f'{e:.2f}')
    elif (m, s) in EXP_EELS:
        cells.append(f'({EXP_EELS[(m, s)]:.2f})')
    else:
        cells.append('--')
    if last is not None and m != last:
        lines.append(r'\addlinespace')
    lines.append(f'{fam} & {mol} & {s} & ' + ' & '.join(cells) + r'\\')
    last = m
lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
open(os.path.join(gen, 'tab_be.tex'), 'w').write('\n'.join(lines) + '\n')

# ---------- statistics
stats = {}
for f in FUNCS + ['DHF']:
    for el in 'NC':
        err = [be(f, m, s) - EXP[(m, s)] for (m, s) in rows
               if s[0] == el and (m, s) in EXP and be(f, m, s) is not None]
        if err:
            err = np.array(err)
            stats[(f, el)] = (np.mean(err), np.mean(np.abs(err)), np.max(np.abs(err)), len(err))
            vals[f'{f}_{el}_me'] = f'{np.mean(err):+.2f}'
            vals[f'{f}_{el}_mae'] = f'{np.mean(np.abs(err)):.2f}'
            vals[f'{f}_{el}_max'] = f'{np.max(np.abs(err)):.2f}'
            vals[f'{f}_{el}_n'] = str(len(err))
    # shifts within a molecule (C sites relative to the lowest C site of the same molecule)
    sh_err = []
    for m in MOLS:
        cs = [s for s in SITES[m][1] if s[0] == 'C' and (m, s) in EXP]
        if len(cs) < 2:
            continue
        ref = min(cs, key=lambda s: EXP[(m, s)])
        for s in cs:
            if s == ref or be(f, m, s) is None or be(f, m, ref) is None:
                continue
            sh_err.append((be(f, m, s) - be(f, m, ref)) - (EXP[(m, s)] - EXP[(m, ref)]))
    if sh_err:
        vals[f'{f}_Cshift_mae'] = f'{np.mean(np.abs(sh_err)):.2f}'
        vals[f'{f}_Cshift_n'] = str(len(sh_err))
    # N1s shifts relative to pyridine
    nsh = []
    for m in ['pyrimidine', 'pyrazine']:
        if be(f, m, 'N1') is not None and be(f, 'pyridine', 'N1') is not None:
            nsh.append((be(f, m, 'N1') - be(f, 'pyridine', 'N1')) - (EXP[(m, 'N1')] - EXP[('pyridine', 'N1')]))
    if nsh:
        vals[f'{f}_Nshift_mae'] = f'{np.mean(np.abs(nsh)):.2f}'

lines = [r'\begin{table}[t]', r'\centering\small',
         r'\caption{Errors against the gas-phase data (eV): mean signed error (ME), mean absolute error (MAE) '
         r'and largest absolute error (Max) for absolute binding energies, and MAE of the carbon site '
         r'splittings within each molecule and of the N\,1s shifts from pyridine to pyrimidine and pyrazine. '
         r'Only photoelectron data enter (Section~\ref{sec:method}); DHF is the relativistic Hartree--Fock '
         r'$\Delta$SCF of Refs.~\cite{Bagus2025pyr,Bagus2026azines}.}',
         r'\label{tab:stats}',
         r'\begin{tabular}{lcccccccc}', r'\toprule',
         r' & \multicolumn{3}{c}{N\,1s} & \multicolumn{3}{c}{C\,1s} & C splittings & N shifts\\',
         r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',
         r'Functional & ME & MAE & Max & ME & MAE & Max & MAE & MAE\\', r'\midrule']
for f in FUNCS + ['DHF']:
    c = []
    for el in 'NC':
        if (f, el) in stats:
            me, mae, mx, n = stats[(f, el)]
            c += [sg(me), f'{mae:.2f}', f'{mx:.2f}']
        else:
            c += ['--'] * 3
    c.append(vals.get(f'{f}_Cshift_mae', '--'))
    c.append(vals.get(f'{f}_Nshift_mae', '--'))
    lines.append(('DHF' if f == 'DHF' else f) + ' & ' + ' & '.join(c) + r'\\')
lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
open(os.path.join(gen, 'tab_stats.tex'), 'w').write('\n'.join(lines) + '\n')

# ---------- initial-state / final-state split of the shifts (AURORA)
lines = [r'\begin{table}[t]', r'\centering\small',
         r'\caption{AURORA shifts (eV) of the binding energies relative to pyridine N1 (nitrogen) and '
         r'pyridine C3 (carbon), split as in \eqref{eq:split} into the initial-state part '
         r'$-\Delta\varepsilon_{1s}$ and the final-state part $-\Delta R$.}',
         r'\label{tab:relax}', r'\begin{tabular}{llccc}', r'\toprule',
         r'Molecule & Site & $\Delta\mathrm{BE}$ & $-\Delta\varepsilon_{1s}$ & $-\Delta R$\\', r'\midrule']
last = None
refs = {'N': data['AURORA'].get(('pyridine', 'N1')), 'C': data['AURORA'].get(('pyridine', 'C3'))}
fs_parts = []
for m, s in rows:
    r = data['AURORA'].get((m, s)); ref = refs[s[0]]
    if r is None or ref is None:
        continue
    dbe = r['BE_eV'] - ref['BE_eV']; deps = r['minus_eps_eV'] - ref['minus_eps_eV']
    fs = dbe - deps
    fs_parts.append((m, s, dbe, deps, fs))
    lines.append(f'{NICE[m] if m != last else ""} & {s} & {sg(dbe)} & {sg(deps)} & {sg(fs)}' + r'\\')
    last = m
lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
open(os.path.join(gen, 'tab_relax.tex'), 'w').write('\n'.join(lines) + '\n')
if fs_parts:
    fsN = [abs(x[4]) for x in fs_parts if x[1][0] == 'N' and x[0] != 'pyridine']
    fsC = [abs(x[4]) for x in fs_parts if x[1][0] == 'C' and not (x[0] == 'pyridine' and x[1] == 'C3')]
    if fsN: vals['fsN_max'] = f'{max(fsN):.2f}'
    if fsC: vals['fsC_max'] = f'{max(fsC):.2f}'

# pyridine comparison with Bagus DHF and the film
for f in FUNCS:
    for s in ['C2', 'C3', 'C4', 'N1']:
        v = be(f, 'pyridine', s)
        if v is not None:
            vals[f'{f}_pyr_{s}'] = f'{v:.2f}'
    if be(f, 'pyridine', 'C3') is not None:
        vals[f'{f}_pyr_C4mC3'] = f'{be(f,"pyridine","C4")-be(f,"pyridine","C3"):.2f}'
        vals[f'{f}_pyr_C2mC3'] = f'{be(f,"pyridine","C2")-be(f,"pyridine","C3"):.2f}'
for m in MOLS:
    for f in FUNCS:
        v = be(f, m, 'N1')
        if v is not None:
            vals[f'{f}_{m}_N1'] = f'{v:.2f}'
        cs = [be(f, m, s) for s in SITES[m][1] if s[0] == 'C' and be(f, m, s) is not None]
        if len(cs) > 1:
            vals[f'{f}_{m}_Cspread'] = f'{max(cs)-min(cs):.2f}'

# N 1s shifts from pyridine (AURORA) and pyridine N-C separation from simulated envelopes
for m in MOLS:
    a, b = be('AURORA', m, 'N1'), be('AURORA', 'pyridine', 'N1')
    if a is not None and b is not None and m != 'pyridine':
        vals[f'dN_{m}'] = f'{a-b:+.2f}'


def envelope_max(energies, weights, fwhm=FILM_GAUSSIAN_FWHM, eta=0.05):
    E = np.linspace(min(energies) - 2, max(energies) + 2, 8001)
    tot = np.zeros_like(E)
    for e0, w in zip(energies, weights):
        g = np.exp(-4 * np.log(2) * (E - e0) ** 2 / fwhm ** 2)
        l = 1 / (1 + 4 * (E - e0) ** 2 / fwhm ** 2)
        tot += w * (eta * l + (1 - eta) * g)
    return E[np.argmax(tot)]


pyr_w = {'C2': 2, 'C3': 2, 'C4': 1}
if all(be('AURORA', 'pyridine', s) is not None for s in ['N1', 'C2', 'C3', 'C4']):
    cmax = envelope_max([be('AURORA', 'pyridine', s) for s in pyr_w], list(pyr_w.values()))
    vals['AURORA_pyr_NC'] = f'{be("AURORA", "pyridine", "N1") - cmax:.2f}'
    cexp = envelope_max([EXP[('pyridine', s)] for s in pyr_w], list(pyr_w.values()))
    vals['exp_pyr_NC'] = f'{EXP[("pyridine", "N1")] - cexp:.2f}'
for f in FUNCS:
    if all(be(f, 'pyridine', s) is not None for s in ['N1', 'C2', 'C3', 'C4']):
        cmax = envelope_max([be(f, 'pyridine', s) for s in pyr_w], list(pyr_w.values()))
        vals[f'{f}_pyr_NC'] = f'{be(f, "pyridine", "N1") - cmax:.2f}'

# pyridazine and triazine: predictions from the computed shift added to the measured pyridine value
for f in FUNCS:
    for m in ['pyridazine', 'triazine']:
        a, b = be(f, m, 'N1'), be(f, 'pyridine', 'N1')
        if a is not None and b is not None:
            vals[f'{f}_dN_{m}'] = f'{a-b:+.2f}'
            vals[f'{f}_pred_{m}_N1'] = f'{EXP[("pyridine","N1")] + a - b:.1f}'
    for m, sites in [('pyridazine', ('C3', 'C4'))]:
        if all(be(f, m, s) is not None for s in sites):
            vals[f'{f}_{m}_C3mC4'] = f'{be(f,m,"C3")-be(f,m,"C4"):.2f}'
vals['eels_pyridazine_C3mC4'] = f'{EXP_EELS[("pyridazine","C3")]-EXP_EELS[("pyridazine","C4")]:.1f}'
vals['dks_dN_pyridazine'] = f'{VALLLLOSERA_DKS_N["pyridazine"]-VALLLLOSERA_DKS_N["pyridine"]:+.2f}'
vals['dks_dN_triazine'] = f'{VALLLLOSERA_DKS_N["triazine"]-VALLLLOSERA_DKS_N["pyridine"]:+.2f}'
vals['dhf_dN_pyrimidine'] = f'{BAGUS_DHF[("pyrimidine","N1")]-BAGUS_DHF[("pyridine","N1")]:+.2f}'
vals['dhf_dN_pyrazine'] = f'{BAGUS_DHF[("pyrazine","N1")]-BAGUS_DHF[("pyridine","N1")]:+.2f}'
vals['film_fwhm'] = f'{FILM_GAUSSIAN_FWHM:.1f}'
# pyrimidine C 1s band: does it show a shoulder at the Gaussian width used for the pyrimidine film (1.4 eV)?
def band_features(energies, weights, fwhm, eta=0.05):
    E = np.linspace(min(energies) - 4, max(energies) + 4, 12001)
    I = np.zeros_like(E)
    for e0, w in zip(energies, weights):
        g = np.exp(-4 * np.log(2) * (E - e0) ** 2 / fwhm ** 2)
        l = 1 / (1 + 4 * (E - e0) ** 2 / fwhm ** 2)
        I += w * (eta * l + (1 - eta) * g)
    ad = np.abs(np.gradient(I, E))
    imax = int(np.argmax(I))
    sh = [i for i in range(1, len(E) - 1) if ad[i] < ad[i - 1] and ad[i] < ad[i + 1] and i != imax
          and abs(E[i] - E[imax]) > 0.05]
    return E[imax], [(E[i], I[i] / I[imax]) for i in sh]


pym_w = {'C2': 1, 'C4': 2, 'C5': 1}
for f in FUNCS + ['DHF', 'EXP']:
    if f == 'EXP':
        en = [EXP.get(('pyrimidine', s)) for s in pym_w]
    else:
        en = [be(f, 'pyrimidine', s) for s in pym_w]
    if any(v is None for v in en):
        continue
    emax, sh = band_features(en, list(pym_w.values()), 1.4)
    vals[f'{f}_pym_shoulder'] = 'none' if not sh else '; '.join(f'{emax-e:.1f}\\,eV below the maximum, at {r:.2f} of its height' for e, r in sh)

# additive model for C 1s: BE = a + b_o n_ortho + b_m n_meta + b_p n_para (numbers of ring N)
def n_count(m, s):
    ring, sites = SITES[m]; k = sites[s]
    o = sum(ring[(k + d) % 6] == 'N' for d in (1, -1))
    mm = sum(ring[(k + d) % 6] == 'N' for d in (2, -2))
    p = int(ring[(k + 3) % 6] == 'N')
    return o, mm, p


additive = {}
for f in FUNCS:
    X, y = [], []
    for m, s in rows:
        if s[0] == 'C' and be(f, m, s) is not None:
            X.append((1,) + n_count(m, s)); y.append(be(f, m, s))
    if len(y) >= 6:
        X = np.array(X, float); y = np.array(y)
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ coef
        additive[f] = (coef, float(np.max(np.abs(res))), len(y))
        vals[f'{f}_add_o'] = f'{coef[1]:.2f}'; vals[f'{f}_add_m'] = f'{coef[2]:.2f}'
        vals[f'{f}_add_p'] = f'{coef[3]:.2f}'; vals[f'{f}_add_res'] = f'{np.max(np.abs(res)):.2f}'
        vals[f'{f}_add_n'] = str(len(y))
X, y = [], []
for (m, s), v in EXP.items():
    if s[0] == 'C':
        X.append((1,) + n_count(m, s)); y.append(v)
coef, *_ = np.linalg.lstsq(np.array(X, float), np.array(y), rcond=None)
vals['EXP_add_o'] = f'{coef[1]:.2f}'; vals['EXP_add_m'] = f'{coef[2]:.2f}'; vals['EXP_add_p'] = f'{coef[3]:.2f}'
vals['EXP_add_n'] = str(len(y))
json_add = {f: {'coef': list(map(float, v[0])), 'maxres': v[1], 'n': v[2]} for f, v in additive.items()}

# numerical checks: uniform basis and finer grid against the production settings
def _ld(path):
    return json.load(open(path)) if os.path.exists(path) else None
for s in ['N1', 'C4']:
    u = _ld(os.path.join(HERE, '..', 'results', 'AURORA', f'pyridine_{s}.json'))
    mx = data['AURORA'].get(('pyridine', s)) if 'AURORA' in data else None
    if u and mx:
        vals[f'mix_{s}_diff'] = f'{u["BE_eV"] - mx["BE_eV"]:+.3f}'
g5 = _ld(os.path.join(res_root, 'SCAN_grid5', 'pyridine_N1.json'))
if g5 and ('pyridine', 'N1') in data.get('SCAN', {}):
    vals['scan_grid_diff'] = f'{g5["BE_eV"] - data["SCAN"][("pyridine", "N1")]["BE_eV"]:+.3f}'
# spread of the computed N 1s shifts of pyridazine and triazine over the functionals
spreads = []
for m in ['pyridazine', 'triazine']:
    sh = [be(f, m, 'N1') - be(f, 'pyridine', 'N1') for f in FUNCS
          if be(f, m, 'N1') is not None and be(f, 'pyridine', 'N1') is not None]
    if len(sh) > 1:
        spreads.append(max(sh) - min(sh))
if spreads:
    vals['dN_spread_max'] = f'{max(spreads):.2f}'

# hole diagnostics over all runs
diag = [r for f in FUNCS for r in data[f].values()]
if diag:
    hmax = max(r["hole_refilled"] for r in diag)
    vals['hole_refill_max'] = f'{hmax:.0e}'.replace('e-0', 'e-')
    vals['hole_refill_max_tex'] = '$10^{%d}$' % int(np.ceil(np.log10(hmax)))
    vals['spin_min'] = f'{min(abs(r["spin_on_atom"]) for r in diag):.2f}'
    vals['spin_max'] = f'{max(abs(r["spin_on_atom"]) for r in diag):.2f}'
    vals['n_runs'] = str(len(diag))

with open(os.path.join(gen, 'values.txt'), 'w') as fh:
    for k, v in sorted(vals.items()):
        fh.write(f'{k}={v}\n')
json.dump({'rel': REL, 'stats': {f'{k[0]}_{k[1]}': v for k, v in stats.items()}, 'additive': json_add},
          open(os.path.join(gen, 'summary.json'), 'w'), indent=1)
print(open(os.path.join(gen, 'values.txt')).read())

# ---------- structures: ring bond lengths
def read_xyz(m):
    L = open(os.path.join(HERE, '..', 'geometries', m + '.xyz')).read().splitlines()[2:]
    return [(l.split()[0], np.array([float(x) for x in l.split()[1:4]])) for l in L if l.strip()]

lines = [r'\begin{table}[h]', r'\centering\small',
         r'\caption{Ring bond lengths (\AA) of the AURORA/cc-pVTZ structures. Bonds are labelled by the '
         r'atoms they join, with ring positions as in Table~\ref{tab:be}; C--H bonds are 1.09--1.10\,\AA.}',
         r'\label{tab:geom}', r'\begin{tabular}{ll}', r'\toprule', r'Molecule & Ring bonds\\', r'\midrule']
for m in MOLS:
    if not os.path.exists(os.path.join(HERE, '..', 'geometries', m + '.xyz')):
        continue
    atoms = read_xyz(m)
    heavy = [i for i, (e, _) in enumerate(atoms) if e != 'H']
    ring = SITES[m][0]
    seen = {}
    for k in range(6):
        a, b = heavy[k], heavy[(k + 1) % 6]
        d = np.linalg.norm(atoms[a][1] - atoms[b][1])
        lab = f'{ring[k]}{k+1}--{ring[(k+1)%6]}{(k+1)%6+1}'
        key = round(d, 3)
        if key not in seen:
            seen[key] = lab
    lines.append(f'{NICE[m]} & ' + ', '.join(f'{lab} {d:.3f}' for d, lab in sorted(seen.items(), key=lambda t: t[1])) + r'\\')
lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
open(os.path.join(gen, 'tab_geom.tex'), 'w').write('\n'.join(lines) + '\n')
