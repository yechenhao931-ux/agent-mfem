"""Independent symmetric Robin eigenfunction reference for a cooling cuboid.

No Agent DSL or renderer imports. All coordinates and properties are SI.
"""
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq

LENGTHS = (.06,.04,.02)
HALF = np.array(LENGTHS)/2
H = np.array([100.,50.,200.])
K, RHO_CP = 5.,2500.*800.
ALPHA = K/RHO_CP
BI = H*HALF/K
INITIAL, AMBIENT = 100.,20.


@lru_cache(maxsize=None)
def modes(axis, terms=64):
    if axis not in (0,1,2) or not isinstance(terms,int) or terms<1:
        raise ValueError('axis 0/1/2 and positive integer terms required')
    roots = np.array([brentq(lambda mu: mu*np.tan(mu)-BI[axis],
                            n*np.pi+1e-12,(n+.5)*np.pi-1e-12,xtol=1e-13)
                      for n in range(terms)])
    coefficients = 4*np.sin(roots)/(2*roots+np.sin(2*roots))
    roots.setflags(write=False)
    coefficients.setflags(write=False)
    return roots,coefficients


def factor(coords,axis,t,terms=64):
    roots,coefficients = modes(axis,terms)
    eta = (np.asarray(coords)-HALF[axis])/HALF[axis]
    weights = coefficients*np.exp(-ALPHA*(roots/HALF[axis])**2*t)
    return np.sum(weights[:,None]*np.cos(roots[:,None]*eta[None,:]),axis=0)


def temperatures(points,t=120.,terms=64):
    points = np.asarray(points,dtype=float)
    if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():
        raise ValueError('finite Nx3 points required')
    if not np.isfinite(t) or t<0:
        raise ValueError('nonnegative finite time required')
    if t==0:
        return np.full(len(points),INITIAL)
    theta = np.ones(len(points))
    for axis in range(3):
        theta *= factor(points[:,axis],axis,t,terms)
    return AMBIENT+(INITIAL-AMBIENT)*theta


def stored_energy(t=120.,terms=64):
    """Volume integral of rho*cp*(T-T_inf), in J."""
    integrals = []
    for axis in range(3):
        roots,c = modes(axis,terms)
        integrals.append(LENGTHS[axis]*np.sum(c*np.sin(roots)/roots
                                             *np.exp(-ALPHA*(roots/HALF[axis])**2*t)))
    return float(RHO_CP*(INITIAL-AMBIENT)*np.prod(integrals))


def outward_power(t=120.,terms=64):
    """Exact integral of h*(T-T_inf) over all six faces, in W."""
    integrals,face = [],[]
    for axis in range(3):
        roots,c = modes(axis,terms)
        w = c*np.exp(-ALPHA*(roots/HALF[axis])**2*t)
        integrals.append(LENGTHS[axis]*np.sum(w*np.sin(roots)/roots))
        face.append(np.sum(w*np.cos(roots)))
    return float((INITIAL-AMBIENT)*sum(2*H[a]*face[a]*np.prod([integrals[b] for b in range(3) if b!=a])
                                     for a in range(3)))
