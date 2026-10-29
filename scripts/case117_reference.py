"""Independent finite-domain heat-kernel reference for partial face heating.

No Agent DSL/renderer imports. Reflect the x kernel at both Neumann faces;
reflect the rectangular initial patch evenly at 0 and oddly at b in y/z.
Integrate q/(rho*c) G_NN(x,0,s) F_ND(y,s) F_ND(z,s) ds from 0 to t.
The substitution s=u^2 removes the x=0 square-root singularity.
"""
from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import erf

LENGTHS = (.01, .04, .04)
PATCH = (.004, .006)
K, RHO_CP, FLUX = 10., 7800.*500., 100000.
ALPHA = K/RHO_CP
POWER = FLUX*PATCH[0]*PATCH[1]


def quadrature(t, order):
    if not np.isfinite(t) or t <= 0 or order < 2:
        raise ValueError("positive finite time and quadrature order >= 2 required")
    nodes, weights = leggauss(order)
    return (nodes+1)*np.sqrt(t)/2, weights*np.sqrt(t)/2


def kernels(x, y, z, u, images=3):
    """Arrays indexed [quadrature node, coordinate]; x factor omits 1/u."""
    if images < 1:
        raise ValueError("at least one image on each side required")
    scale = 2*np.sqrt(ALPHA)*u[:, None]
    gx = np.zeros((len(u), len(x)))
    fy = np.zeros((len(u), len(y)))
    fz = np.zeros((len(u), len(z)))
    for m in range(-images, images+1):
        gx += np.exp(-((np.asarray(x)[None, :]-2*m*LENGTHS[0])/scale)**2)
        for coord, a, b, result in ((y, PATCH[0], LENGTHS[1], fy), (z, PATCH[1], LENGTHS[2], fz)):
            coord = np.asarray(coord)[None, :]
            result += .5*(-1.)**m*(erf((a+2*m*b-coord)/scale)-erf((-a+2*m*b-coord)/scale))
    return gx, fy, fz


def temperatures(points, t=10., order=256, images=3):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("finite Nx3 points required")
    if t == 0:
        return np.full(len(points), 20.)
    u, weights = quadrature(t, order)
    output = []
    factor = 2*FLUX/(RHO_CP*np.sqrt(np.pi*ALPHA))
    for start in range(0, len(points), 512):
        chunk = points[start:start+512]
        gx, fy, fz = kernels(*chunk.T, u, images)
        output.append(20+factor*np.sum(weights[:, None]*gx*fy*fz, axis=0))
    return np.concatenate(output) if output else np.empty(0)


def tensor_temperatures(x, y, z, t=10., order=256, images=3):
    """Efficient tensor export; same independently derived analytic kernel."""
    u, weights = quadrature(t, order)
    gx, fy, fz = kernels(x, y, z, u, images)
    factor = 2*FLUX/(RHO_CP*np.sqrt(np.pi*ALPHA))
    return 20+factor*np.einsum('q,qi,qj,qk->ijk', weights, gx, fy, fz, optimize=False)
