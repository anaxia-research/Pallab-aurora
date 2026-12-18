"""3D surfaces of the AURORA enhancement factors F_x(s, alpha) and G_c(s, alpha)."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from aurora import functional as F

out = os.path.join(HERE, '..', 'figures')
s = np.linspace(0, 3, 121)
a = np.linspace(0, 4, 121)
S, A = np.meshgrid(s, a)
FX = F.exchange_enhancement(S ** 2, A)[0]
GC = 1 + F.BETA * S ** 2 / (1 + F.GAMMA * A)

fig = plt.figure(figsize=(11, 4.6))
ax = fig.add_subplot(1, 2, 1, projection='3d')
ax.plot_surface(S, A, FX, cmap='viridis', rstride=3, cstride=3, linewidth=0.2,
                edgecolor='k', alpha=0.95)
ax.set_xlabel(r'$s$'); ax.set_ylabel(r'$\alpha$'); ax.set_zlabel(r'$F_x$')
ax.set_title(r'(a) exchange enhancement $F_x(s,\alpha)$', fontsize=11)
ax.view_init(elev=24, azim=-128)
ax.set_zlim(1.0, 1.85)
ax.plot(s, 4.0 * np.ones_like(s), 1.804 * np.ones_like(s), 'r--', lw=1.4)
ax.text2D(0.03, 0.90, 'red dashes: bound 1.804', color='r', fontsize=8.5,
          transform=ax.transAxes)

ax = fig.add_subplot(1, 2, 2, projection='3d')
ax.plot_surface(S, A, GC, cmap='plasma', rstride=3, cstride=3, linewidth=0.2,
                edgecolor='k', alpha=0.95)
ax.set_xlabel(r'$s$'); ax.set_ylabel(r'$\alpha$'); ax.set_zlabel(r'$G_c$')
ax.set_title(r'(b) correlation factor $G_c(s,\alpha)$', fontsize=11)
ax.view_init(elev=24, azim=-128)
fig.tight_layout()
fig.savefig(os.path.join(out, 'fig_enhancement_3d.png'), dpi=220)
print('saved')
