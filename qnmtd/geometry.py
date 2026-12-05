"""Symbolic background geometry for static, spherically symmetric metrics."""

import sympy as sp


def effective_stress_energy(f, g, h, r, Lambda=0):
    """Return (rho, p_r, p_t) for ds² = -f dt² + dr²/g + h dOmega².

    The convention is G^mu_nu + Lambda delta^mu_nu = 8*pi T^mu_nu,
    with G=c=1. The expressions apply on a smooth static patch where
    f, g, h > 0. A supplied Lambda is excluded from the inferred matter.
    If g is None, use g=f; if h is None, use h=r**2.
    This infers an effective source, not an independent matter-model test.
    """
    if not isinstance(r, sp.Symbol):
        raise TypeError("r must be a SymPy Symbol.")

    f = sp.sympify(f)
    g = f if g is None else sp.sympify(g)
    h = r**2 if h is None else sp.sympify(h)
    Lambda = sp.sympify(Lambda)
    if Lambda.has(r):
        raise ValueError("Lambda must be independent of r.")
    if any(x.is_zero is True for x in (f, g, h)):
        raise ValueError("Metric functions cannot vanish identically.")

    fp, fpp = sp.diff(f, r), sp.diff(f, r, 2)
    gp = sp.diff(g, r)
    hp, hpp = sp.diff(h, r), sp.diff(h, r, 2)

    rho8 = (1/h - g*hpp/h + g*hp**2/(4*h**2)
            - gp*hp/(2*h) - Lambda)
    pr8 = (-1/h + g*hp**2/(4*h**2)
           + g*fp*hp/(2*f*h) + Lambda)
    pt8 = (g*fpp/(2*f) - g*fp**2/(4*f**2) + gp*fp/(4*f)
           + g*hpp/(2*h) - g*hp**2/(4*h**2)
           + gp*hp/(4*h) + g*fp*hp/(4*f*h) + Lambda)

    return tuple(sp.simplify(x/(8*sp.pi)) for x in (rho8, pr8, pt8))
