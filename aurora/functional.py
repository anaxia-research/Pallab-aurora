"""
AURORA meta-GGA exchange-correlation functional.

Definition (Nandi and Bhattacharjee, 2026):

    E_xc = int n eps_x^UEG(n) F_x(s, alpha) + int n eps_c^PBE(n, s) G_c(s, alpha)

    F_x(s, alpha) = [1 - f(alpha)] F_x^(0)(s) + f(alpha) F_x^(1)(s)
    F_x^(0)(s)    = 1 + kappa (1 - kappa / (kappa + mu s^2))
    F_x^(1)(s)    = 1 + kappa - kappa / (1 + mu s^2 / kappa)
    f(alpha)      = alpha^4 / (1 + alpha^4)
    G_c(s, alpha) = 1 + beta s^2 / (1 + gamma alpha)

with kappa = 0.804, mu = 0.21951, beta = 0.066725, gamma = 0.1.

Spin polarisation:
  * exchange obeys the exact spin-scaling relation
        E_x[n_up, n_dn] = (E_x[2 n_up] + E_x[2 n_dn]) / 2 ;
  * correlation uses the spin-polarised PBE correlation energy per particle
    (taken from Libxc through PySCF) multiplied by G_c, where s is built from
    the total density and alpha from the total kinetic energy density with the
    spin factor d_s(zeta) = [(1+zeta)^(5/3) + (1-zeta)^(5/3)] / 2.

All first derivatives (v_rho, v_sigma, v_tau) are analytic, so the functional
can be used in self-consistent restricted and unrestricted Kohn-Sham
calculations. tau is the positive kinetic energy density 1/2 sum |grad phi|^2,
the PySCF and Libxc convention.
"""
import numpy as np
from pyscf.dft import libxc

KAPPA = 0.804
MU = 0.21951
BETA = 0.066725
GAMMA = 0.10
N_SW = 4

CX = 0.75 * (3.0 / np.pi) ** (1.0 / 3.0)          # e_x^UEG = -CX n^{4/3}
CS2 = 4.0 * (3.0 * np.pi ** 2) ** (2.0 / 3.0)       # s^2 = sigma / (CS2 n^{8/3})
CTAU = 0.3 * (3.0 * np.pi ** 2) ** (2.0 / 3.0)      # tau_unif = CTAU n^{5/3}

RHO_MIN = 1e-14


def switching(alpha):
    a4 = alpha ** N_SW
    return a4 / (1.0 + a4)


def switching_deriv(alpha):
    a3 = alpha ** (N_SW - 1)
    return N_SW * a3 / (1.0 + alpha ** N_SW) ** 2


def fx0(s2, kappa=KAPPA, mu=MU):
    """Single-orbital (alpha = 0) limit, Eq. (7.8) of the AURORA paper."""
    return 1.0 + kappa * (1.0 - kappa / (kappa + mu * s2))


def fx0_deriv(s2, kappa=KAPPA, mu=MU):
    return kappa ** 2 * mu / (kappa + mu * s2) ** 2


def fx1(s2, kappa=KAPPA, mu=MU):
    """Slowly varying (alpha = 1) limit, Eq. (7.9): the PBE form."""
    return 1.0 + kappa - kappa / (1.0 + mu * s2 / kappa)


def fx1_deriv(s2, kappa=KAPPA, mu=MU):
    return mu / (1.0 + mu * s2 / kappa) ** 2


def exchange_enhancement(s2, alpha):
    """Return F_x, dF_x/ds^2, dF_x/dalpha."""
    f = switching(alpha)
    a0, a1 = fx0(s2), fx1(s2)
    fx = (1.0 - f) * a0 + f * a1
    dfx_ds2 = (1.0 - f) * fx0_deriv(s2) + f * fx1_deriv(s2)
    dfx_da = switching_deriv(alpha) * (a1 - a0)
    return fx, dfx_ds2, dfx_da


def exchange_unpolarized(n, sigma, tau):
    """
    Spin-unpolarised AURORA exchange energy density e_x(n, sigma, tau)
    (energy per volume) and its partial derivatives.
    """
    n = np.maximum(n, RHO_MIN)
    n13 = n ** (1.0 / 3.0)
    n43 = n * n13
    n53 = n ** (5.0 / 3.0)
    n83 = n ** (8.0 / 3.0)
    s2 = sigma / (CS2 * n83)
    tunif = CTAU * n53
    alpha_raw = (tau - sigma / (8.0 * n)) / tunif
    mask = alpha_raw > 0.0
    alpha = np.where(mask, alpha_raw, 0.0)

    fx, dfx_ds2, dfx_da = exchange_enhancement(s2, alpha)
    dfx_da = np.where(mask, dfx_da, 0.0)
    eueg = -CX * n43
    ex = eueg * fx

    ds2_dn = -8.0 / 3.0 * s2 / n
    ds2_dsig = 1.0 / (CS2 * n83)
    da_dn = (sigma / (8.0 * n * n)) / tunif - 5.0 / 3.0 * alpha_raw / n
    da_dsig = -1.0 / (8.0 * n * tunif)
    da_dtau = 1.0 / tunif

    dex_dn = -4.0 / 3.0 * CX * n13 * fx + eueg * (dfx_ds2 * ds2_dn + dfx_da * da_dn)
    dex_dsig = eueg * (dfx_ds2 * ds2_dsig + dfx_da * da_dsig)
    dex_dtau = eueg * dfx_da * da_dtau
    return ex, dex_dn, dex_dsig, dex_dtau


def _pbe_correlation(nu, nd, guu, gud, gdd):
    """Spin-polarised PBE correlation from Libxc: energy density and derivatives."""
    ng = nu.size
    rho = np.zeros((2, 4, ng))
    # Libxc only needs rho and sigma; build gradients that reproduce the sigmas.
    # We pass sigma directly through eval_xc's spin-polarised GGA interface by
    # constructing gradient vectors: grad_u = (a, 0, 0), grad_d = (b, c, 0)
    a = np.sqrt(np.maximum(guu, 0.0))
    b = np.where(a > 1e-300, gud / np.where(a > 1e-300, a, 1.0), 0.0)
    c = np.sqrt(np.maximum(gdd - b * b, 0.0))
    rho[0, 0] = nu
    rho[1, 0] = nd
    rho[0, 1] = a
    rho[1, 1] = b
    rho[1, 2] = c
    exc, vxc = libxc.eval_xc('GGA_C_PBE', rho, spin=1, deriv=1)[:2]
    vrho, vsigma = vxc[0], vxc[1]
    return exc, vrho, vsigma


def correlation_polarized(nu, nd, guu, gud, gdd, tu, td):
    """
    AURORA correlation e_c = n eps_c^PBE G_c(s, alpha) and its derivatives
    with respect to (n_u, n_d), (sigma_uu, sigma_ud, sigma_dd), (tau_u, tau_d).
    """
    nu = np.maximum(nu, RHO_MIN * 0.5)
    nd = np.maximum(nd, RHO_MIN * 0.5)
    n = nu + nd
    sig = guu + 2.0 * gud + gdd
    tau = tu + td

    eps, vrho_pbe, vsig_pbe = _pbe_correlation(nu, nd, guu, gud, gdd)
    epbe = n * eps

    n83 = n ** (8.0 / 3.0)
    s2 = sig / (CS2 * n83)
    dnorm = CTAU * 2.0 ** (2.0 / 3.0) * (nu ** (5.0 / 3.0) + nd ** (5.0 / 3.0))
    alpha_raw = (tau - sig / (8.0 * n)) / dnorm
    mask = alpha_raw > 0.0
    alpha = np.where(mask, alpha_raw, 0.0)

    g = 1.0 / (1.0 + GAMMA * alpha)
    gc = 1.0 + BETA * s2 * g
    dgc_ds2 = BETA * g
    dgc_da = np.where(mask, -BETA * s2 * GAMMA * g * g, 0.0)

    ds2_dn = -8.0 / 3.0 * s2 / n
    ds2_dsig = 1.0 / (CS2 * n83)
    ddn_u = CTAU * 2.0 ** (2.0 / 3.0) * 5.0 / 3.0 * nu ** (2.0 / 3.0)
    ddn_d = CTAU * 2.0 ** (2.0 / 3.0) * 5.0 / 3.0 * nd ** (2.0 / 3.0)
    da_dn_common = (sig / (8.0 * n * n)) / dnorm
    da_dnu = da_dn_common - alpha_raw * ddn_u / dnorm
    da_dnd = da_dn_common - alpha_raw * ddn_d / dnorm
    da_dsig = -1.0 / (8.0 * n * dnorm)
    da_dtau = 1.0 / dnorm

    dgc_dnu = dgc_ds2 * ds2_dn + dgc_da * da_dnu
    dgc_dnd = dgc_ds2 * ds2_dn + dgc_da * da_dnd
    dgc_dsig = dgc_ds2 * ds2_dsig + dgc_da * da_dsig
    dgc_dtau = dgc_da * da_dtau

    ec = epbe * gc
    vrho = np.empty((n.size, 2))
    vrho[:, 0] = vrho_pbe[:, 0] * gc + epbe * dgc_dnu
    vrho[:, 1] = vrho_pbe[:, 1] * gc + epbe * dgc_dnd
    vsig = np.empty((n.size, 3))
    vsig[:, 0] = vsig_pbe[:, 0] * gc + epbe * dgc_dsig
    vsig[:, 1] = vsig_pbe[:, 1] * gc + epbe * dgc_dsig * 2.0
    vsig[:, 2] = vsig_pbe[:, 2] * gc + epbe * dgc_dsig
    vtau = np.empty((n.size, 2))
    vtau[:, 0] = epbe * dgc_dtau
    vtau[:, 1] = epbe * dgc_dtau
    return ec, vrho, vsig, vtau


def aurora_polarized(nu, nd, guu, gud, gdd, tu, td, exchange=True, correlation=True):
    """Total AURORA energy density (per volume) and first derivatives, spin-polarised."""
    ng = nu.size
    e = np.zeros(ng)
    vrho = np.zeros((ng, 2))
    vsig = np.zeros((ng, 3))
    vtau = np.zeros((ng, 2))
    if exchange:
        for k, (ns, gs, ts) in enumerate(((nu, guu, tu), (nd, gdd, td))):
            live = ns > RHO_MIN
            ex, dn, dsg, dt = exchange_unpolarized(2.0 * ns, 4.0 * gs, 2.0 * ts)
            e += np.where(live, 0.5 * ex, 0.0)
            vrho[:, k] += np.where(live, dn, 0.0)
            vsig[:, 2 * k] += np.where(live, 2.0 * dsg, 0.0)
            vtau[:, k] += np.where(live, dt, 0.0)
    if correlation:
        live = (nu + nd) > RHO_MIN
        ec, vr, vs, vt = correlation_polarized(nu, nd, guu, gud, gdd, tu, td)
        e += np.where(live, ec, 0.0)
        vrho += np.where(live[:, None], vr, 0.0)
        vsig += np.where(live[:, None], vs, 0.0)
        vtau += np.where(live[:, None], vt, 0.0)
    return e, vrho, vsig, vtau


def aurora_eval_xc(xc_code, rho, spin=0, relativity=0, deriv=1, omega=None,
                   verbose=None, exchange=True, correlation=True):
    """PySCF-compatible eval_xc for AURORA (MGGA, no Laplacian)."""
    if deriv > 1:
        raise NotImplementedError('AURORA: only first derivatives are implemented')
    rho = np.asarray(rho)
    if spin == 0:
        n = rho[0]
        gx, gy, gz = rho[1], rho[2], rho[3]
        tau = rho[-1]
        sig = gx * gx + gy * gy + gz * gz
        e, vr, vs, vt = aurora_polarized(0.5 * n, 0.5 * n, 0.25 * sig, 0.25 * sig,
                                         0.25 * sig, 0.5 * tau, 0.5 * tau,
                                         exchange, correlation)
        ntot = np.maximum(n, RHO_MIN)
        exc = np.where(n > RHO_MIN, e / ntot, 0.0)
        vrho = 0.5 * (vr[:, 0] + vr[:, 1])
        vsigma = 0.25 * (vs[:, 0] + vs[:, 1] + vs[:, 2])
        vtau = 0.5 * (vt[:, 0] + vt[:, 1])
        return exc, (vrho, vsigma, None, vtau), None, None
    ra, rb = rho[0], rho[1]
    nu, nd = ra[0], rb[0]
    guu = ra[1] ** 2 + ra[2] ** 2 + ra[3] ** 2
    gdd = rb[1] ** 2 + rb[2] ** 2 + rb[3] ** 2
    gud = ra[1] * rb[1] + ra[2] * rb[2] + ra[3] * rb[3]
    tu, td = ra[-1], rb[-1]
    e, vr, vs, vt = aurora_polarized(nu, nd, guu, gud, gdd, tu, td, exchange, correlation)
    ntot = nu + nd
    exc = np.where(ntot > RHO_MIN, e / np.maximum(ntot, RHO_MIN), 0.0)
    return exc, (vr, vs, None, vt), None, None


def use_aurora(mf, exchange=True, correlation=True):
    """Attach AURORA to a PySCF RKS/UKS object (returns the object)."""
    def _eval(xc_code, rho, spin=0, relativity=0, deriv=1, omega=None, verbose=None):
        return aurora_eval_xc(xc_code, rho, spin, relativity, deriv, omega, verbose,
                              exchange=exchange, correlation=correlation)
    mf.xc = 'PBE'  # placeholder name; the evaluator below replaces it
    mf = mf.define_xc_(_eval, 'MGGA')
    return mf
