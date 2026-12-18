"""Starting structures (planar hexagons) for the azines; refined later by optimisation."""
import numpy as np, os
R, RH = 1.39, 1.08
mols = {
    'pyridine':     'NCCCCC',
    'pyrimidine':   'NCNCCC',
    'pyrazine':     'NCCNCC',
    'pyridazine':   'NNCCCC',
    'triazine':     'NCNCNC',
}
out = os.path.join(os.path.dirname(__file__), '..', 'geometries', 'start')
os.makedirs(out, exist_ok=True)
for name, ring in mols.items():
    lines = []
    for k, el in enumerate(ring):
        th = np.pi / 2 + 2 * np.pi * k / 6
        x, y = R * np.cos(th), R * np.sin(th)
        lines.append(f'{el} {x:12.6f} {y:12.6f} 0.000000')
        if el == 'C':
            lines.append(f'H {(R+RH)*np.cos(th):12.6f} {(R+RH)*np.sin(th):12.6f} 0.000000')
    with open(os.path.join(out, name + '.xyz'), 'w') as f:
        f.write(f'{len(lines)}\n{name} start\n' + '\n'.join(lines) + '\n')
print('written')
