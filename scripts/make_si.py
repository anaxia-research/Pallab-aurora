"""Write the Supporting Information (LaTeX) from the result files."""
import sys, os, json, glob
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
import numpy as np
import textwrap
from reference_data import EXP
from aurora.deltascf import SITES

res_root = os.path.join(HERE, '..', 'results', 'mixed')
outdir = sys.argv[1]
os.makedirs(outdir, exist_ok=True)
summ = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else {'rel': {}}
REL = summ['rel']
FUNCS = [f for f in ['AURORA', 'PBE', 'SCAN'] if os.path.isdir(os.path.join(res_root, f))]
MOLS = list(SITES)
NICE = {'pyridine': 'Pyridine', 'pyrimidine': 'Pyrimidine', 'pyrazine': 'Pyrazine',
        'pyridazine': 'Pyridazine', 'triazine': '1,3,5-Triazine'}


def verb(text, width=92):
    lines = []
    for l in text.rstrip('\n').split('\n'):
        lines += textwrap.wrap(l, width, subsequent_indent='    ') or ['']
    return r'{\footnotesize\begin{verbatim}' + '\n'.join(lines) + '\n' + r'\end{verbatim}}'


def load(sub):
    out = {}
    for f in glob.glob(os.path.join(res_root, sub, '*.json')):
        r = json.load(open(f)); out[(r['molecule'], r['site'])] = r
    return out


data = {f: load(f) for f in FUNCS}
x2c = load('AURORA_x2c')
rows = [(m, s) for m in MOLS for s in SITES[m][1]]

T = []
T.append(r'''\documentclass[11pt]{article}
\usepackage[a4paper,margin=2.3cm]{geometry}
\usepackage[T1]{fontenc}\usepackage{lmodern,amsmath,booktabs,longtable}
\usepackage[colorlinks=true,urlcolor=blue]{hyperref}
\setlength{\parindent}{0pt}\setlength{\parskip}{5pt}
\begin{document}
\begin{center}
{\Large\bfseries Supporting Information}\\[3mm]
{\large Core-Level Binding Energies of Azines from the AURORA Meta-GGA}\\[3mm]
Pallab Nandi, Deep Bhattacharjee and Ushashi Bhattacharya\\[1mm]
Corresponding author: Pallab Nandi, \texttt{pallabnandi995@gmail.com}
\end{center}

All numbers below are read from the result files in \url{https://github.com/anaxia-research/Pallab-aurora}
(one JSON file per binding energy). Energies in eV unless stated otherwise.
''')

# S1 non-relativistic BEs all functionals
T.append(r'''\section*{Table S1: Non-relativistic $\Delta$SCF binding energies}
Table S1 lists the vertical 1s binding energies before the scalar relativistic correction, for the three
functionals, computed with cc-pCVTZ on the ionised atom, cc-pVDZ on all other atoms, PySCF grid level 3,
and the hole localised by Pipek--Mezey and held by IMOM.''')
T.append(r'\begin{longtable}{ll' + 'c' * len(FUNCS) + r'}\toprule Molecule & Site & ' + ' & '.join(FUNCS) + r'\\\midrule')
for m, s in rows:
    T.append(f'{NICE[m]} & {s} & ' + ' & '.join(f'{data[f][(m,s)]["BE_eV"]:.3f}' if (m, s) in data[f] else '--' for f in FUNCS) + r'\\')
T.append(r'\bottomrule\end{longtable}')

# S2 relativistic corrections
T.append(r'''\section*{Table S2: Scalar relativistic corrections}
Table S2 gives the change of the AURORA binding energy when the one-electron Hamiltonian is replaced by the
spin-free exact two-component (X2C) one, for the sites where both calculations were done. The mean value
for each element is added to all binding energies of that element in the paper.''')
T.append(r'\begin{tabular}{llccc}\toprule Molecule & Site & non-rel. & X2C & correction\\\midrule')
for (m, s), r in sorted(x2c.items()):
    nr = data['AURORA'].get((m, s))
    if nr:
        T.append(f'{NICE[m]} & {s} & {nr["BE_eV"]:.3f} & {r["BE_eV"]:.3f} & {r["BE_eV"]-nr["BE_eV"]:+.3f}' + r'\\')
T.append(r'\bottomrule\end{tabular}')
T.append('\n\nMean corrections: ' + ', '.join(f'{el} 1s {v:+.3f} eV' for el, v in sorted(REL.items())) + '.')

# S3 total energies AURORA
for f in FUNCS:
    T.append(r'\section*{Table S3%s: Total energies, %s}' % ({'AURORA': 'a', 'PBE': 'b', 'SCAN': 'c'}[f], f))
    T.append(f'Total energies (hartree) of the neutral molecule and the core-ionised state for every site, {f}, '
             'in the site-specific basis; the neutral is recomputed in the basis of each site.')
    T.append(r'\begin{longtable}{llrrr}\toprule Molecule & Site & $E(N)$ & $E(N-1)$ & AO\\\midrule')
    for m, s in rows:
        r = data[f].get((m, s))
        if r:
            T.append(f'{NICE[m]} & {s} & {r["E_neutral"]:.8f} & {r["E_ion"]:.8f} & {r["nao"]}' + r'\\')
    T.append(r'\bottomrule\end{longtable}')

# S4 initial state & relaxation
T.append(r'''\section*{Table S4: Initial-state energies and relaxation}
$-\varepsilon_{1s}$ is the canonical 1s eigenvalue of the neutral molecule on the site (averaged with weights
over near-degenerate combinations for equivalent atoms), BE the non-relativistic $\Delta$SCF value, and
$R=-\varepsilon_{1s}-\mathrm{BE}$.''')
T.append(r'{\small\setlength{\tabcolsep}{3.5pt}\begin{longtable}{ll' + 'ccc' * len(FUNCS) + r'}\toprule')
T.append(' & & ' + ' & '.join(r'\multicolumn{3}{c}{%s}' % f for f in FUNCS) + r'\\')
T.append('Molecule & Site & ' + ' & '.join([r'$-\varepsilon$ & BE & $R$'] * len(FUNCS)) + r'\\\midrule')
for m, s in rows:
    cells = []
    for f in FUNCS:
        r = data[f].get((m, s))
        cells += [f'{r["minus_eps_eV"]:.2f}', f'{r["BE_eV"]:.2f}', f'{r["relaxation_eV"]:.2f}'] if r else ['--'] * 3
    T.append(f'{NICE[m]} & {s} & ' + ' & '.join(cells) + r'\\')
T.append(r'\bottomrule\end{longtable}}')

# S5 hole diagnostics
T.append(r'''\section*{Table S5: Hole diagnostics}
For each core-ionised state: the Mulliken population of the emptied localised orbital on the target atom
before the SCF, the squared projection of that orbital on the final occupied space (zero means the hole
stayed empty), and the Mulliken spin population on the target atom after convergence (AURORA).''')
T.append(r'\begin{longtable}{llccc}\toprule Molecule & Site & population & refilling & spin on atom\\\midrule')
for m, s in rows:
    r = data['AURORA'].get((m, s))
    if r:
        T.append(f'{NICE[m]} & {s} & {r["initial_pop_on_atom"]:.4f} & {r["hole_refilled"]:.1e} & {r["spin_on_atom"]:.3f}' + r'\\')
T.append(r'\bottomrule\end{longtable}')

# S6 coordinates
T.append(r'\section*{Table S6: Cartesian coordinates (\AA), AURORA/cc-pVTZ}')
for m in MOLS:
    p = os.path.join(HERE, '..', 'geometries', m + '.xyz')
    if not os.path.exists(p):
        continue
    L = open(p).read().splitlines()
    T.append(r'\textbf{%s} (%s)\\[-2mm]' % (NICE[m], L[1].split(',')[-1].strip().replace('E =', '$E=$').replace('Eh', 'hartree')))
    T.append(r'\begin{verbatim}' + '\n'.join(L[2:]) + '\n' + r'\end{verbatim}')

# S7 checks
chk = open(os.path.join(HERE, '..', 'results', 'nh3_functional_check.txt')).read()
T.append(r'\section*{S7: Ammonia: functionals, basis, grid and fitting}')
T.append(verb(chk))
# S8: settings checks on pyridine
L = []
for s in ['N1', 'C4']:
    pu = os.path.join(HERE, '..', 'results', 'AURORA', f'pyridine_{s}.json')
    if os.path.exists(pu) and ('pyridine', s) in data.get('AURORA', {}):
        u = json.load(open(pu)); mx = data['AURORA'][('pyridine', s)]
        L.append(f'AURORA pyridine {s}: production basis {mx["BE_eV"]:.3f} eV; '
                 f'cc-pCVTZ on C,N and cc-pVTZ on H {u["BE_eV"]:.3f} eV; '
                 f'difference {u["BE_eV"]-mx["BE_eV"]:+.3f} eV')
pg = os.path.join(res_root, 'SCAN_grid5', 'pyridine_N1.json')
if os.path.exists(pg) and ('pyridine', 'N1') in data.get('SCAN', {}):
    g = json.load(open(pg)); g3 = data['SCAN'][('pyridine', 'N1')]
    L.append(f'SCAN pyridine N1: grid level 3 {g3["BE_eV"]:.3f} eV; grid level 5 {g["BE_eV"]:.3f} eV; '
             f'difference {g["BE_eV"]-g3["BE_eV"]:+.3f} eV')
if L:
    T.append(r'\section*{S8: Basis and grid checks on pyridine}')
    T.append(verb('\n'.join(L)))
for fn in sorted(glob.glob(os.path.join(HERE, '..', 'results', 'checks', '*.txt'))):
    title = {'scf_cycles': 'S9: SCF cycles on pyridine'}.get(os.path.basename(fn)[:-4],
                                                              os.path.basename(fn)[:-4].replace('_', ' '))
    T.append(r'\section*{%s}' % title)
    T.append(verb(open(fn).read()))
T.append(r'\end{document}')
open(os.path.join(outdir, 'Supporting_Information.tex'), 'w').write('\n'.join(T) + '\n')
print('SI written')
