"""Checks of the AURORA implementation: identities, limits, derivatives."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from pyscf.dft import libxc
from aurora import functional as F

rng = np.random.default_rng(7)


def random_points(m=4000):
    nu = 10 ** rng.uniform(-4, 2, m)
    nd = nu * rng.uniform(0.0, 1.0, m)
    # gradients: random vectors with |grad| ~ s * 2 kF n
    def grad(ns):
        kf = (6 * np.pi ** 2 * ns) ** (1 / 3)
        s = rng.uniform(0, 3, ns.size)
        v = rng.normal(size=(3, ns.size)); v /= np.linalg.norm(v, axis=0)
        return v * s * 2 * kf * ns
    gu, gd = grad(nu), grad(nd)
    tw_u = (gu ** 2).sum(0) / (8 * nu); tw_d = (gd ** 2).sum(0) / (8 * nd)
    tu = tw_u + F.CTAU * (2 * nu) ** (5 / 3) / 2 * rng.uniform(0, 3, nu.size)
    td = tw_d + F.CTAU * (2 * nd) ** (5 / 3) / 2 * rng.uniform(0, 3, nd.size)
    return nu, nd, gu, gd, tu, td


def test_limits_identical():
    s2 = np.linspace(0, 50, 2001)
    d = np.abs(F.fx0(s2) - F.fx1(s2)).max()
    print('max |F0 - F1| on s^2 in [0,50]:', d)
    assert d < 1e-14


def test_exchange_equals_pbe():
    nu, nd, gu, gd, tu, td = random_points()
    rho = np.zeros((2, 5, nu.size))
    rho[0, 0], rho[1, 0] = nu, nd
    rho[0, 1:4], rho[1, 1:4] = gu, gd
    rho[0, 4], rho[1, 4] = tu, td
    exa = F.aurora_eval_xc(None, rho, spin=1, correlation=False)[0]
    expbe = libxc.eval_xc('GGA_X_PBE', rho[:, :4], spin=1, deriv=1)[0]
    rel = np.abs(exa - expbe).max() / np.abs(expbe).max()
    print('AURORA exchange vs Libxc PBE exchange, max rel diff:', rel)
    # Libxc uses mu = 0.2195149727645171; AURORA quotes mu = 0.21951.
    # The residual difference is the rounding of mu and nothing else.
    assert rel < 1e-5
    mu_save = F.MU
    try:
        F.MU = 0.2195149727645171
        F.fx0.__defaults__ = (F.KAPPA, F.MU); F.fx1.__defaults__ = (F.KAPPA, F.MU)
        F.fx0_deriv.__defaults__ = (F.KAPPA, F.MU); F.fx1_deriv.__defaults__ = (F.KAPPA, F.MU)
        exa2 = F.aurora_eval_xc(None, rho, spin=1, correlation=False)[0]
        rel2 = np.abs(exa2 - expbe).max() / np.abs(expbe).max()
        print('same check with the Libxc value of mu:', rel2)
        assert rel2 < 1e-12
    finally:
        F.MU = mu_save
        F.fx0.__defaults__ = (F.KAPPA, F.MU); F.fx1.__defaults__ = (F.KAPPA, F.MU)
        F.fx0_deriv.__defaults__ = (F.KAPPA, F.MU); F.fx1_deriv.__defaults__ = (F.KAPPA, F.MU)


def test_ueg_limit():
    n = np.array([1e-3, 1e-2, 0.1, 1.0, 10.0])
    tau = F.CTAU * n ** (5 / 3)
    rho = np.zeros((5, n.size)); rho[0] = n; rho[4] = tau
    exc = F.aurora_eval_xc(None, rho, spin=0)[0]
    ref = libxc.eval_xc('LDA_X,LDA_C_PW_MOD', rho[0], spin=0)[0]
    print('UEG limit, max |AURORA - LDA(PW)|:', np.abs(exc - ref).max())
    assert np.abs(exc - ref).max() < 1e-12


def test_derivatives_fd():
    nu, nd, gu, gd, tu, td = random_points(400)
    guu = (gu ** 2).sum(0); gdd = (gd ** 2).sum(0); gud = (gu * gd).sum(0)
    args = [nu, nd, guu, gud, gdd, tu, td]
    e, vr, vs, vt = F.aurora_polarized(*args)
    analytic = [vr[:, 0], vr[:, 1], vs[:, 0], vs[:, 1], vs[:, 2], vt[:, 0], vt[:, 1]]
    worst = 0.0
    for k in range(7):
        h = 1e-6 * np.abs(args[k]) + 1e-12
        ap = [a.copy() for a in args]; am = [a.copy() for a in args]
        ap[k] = ap[k] + h; am[k] = am[k] - h
        fd = (F.aurora_polarized(*ap)[0] - F.aurora_polarized(*am)[0]) / (2 * h)
        scale = np.abs(fd) + np.abs(analytic[k]) + 1e-8
        err = np.median(np.abs(fd - analytic[k]) / scale)
        worst = max(worst, err)
        print('variable', k, 'median rel. error', err)
    assert worst < 1e-5


def test_spin_scaling_closed_shell():
    nu, nd, gu, gd, tu, td = random_points(500)
    rho0 = np.zeros((5, nu.size))
    rho0[0] = 2 * nu; rho0[1:4] = 2 * gu; rho0[4] = 2 * tu
    rho1 = np.zeros((2, 5, nu.size))
    rho1[0, 0] = rho1[1, 0] = nu; rho1[0, 1:4] = rho1[1, 1:4] = gu; rho1[0, 4] = rho1[1, 4] = tu
    e0 = F.aurora_eval_xc(None, rho0, spin=0)[0]
    e1 = F.aurora_eval_xc(None, rho1, spin=1)[0]
    print('closed shell: spin=0 vs spin=1 max diff', np.abs(e0 - e1).max())
    assert np.abs(e0 - e1).max() < 1e-12


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
    print('all checks passed')
