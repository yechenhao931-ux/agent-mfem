"""Independent real sine-series/lift oracle for NAFEMS T3 (no time stepping)."""
import numpy as np

LENGTHS = (.1,.01,.01)
ALPHA = 35/(7200*440.5)
OMEGA = np.pi/40


def temperatures(points,t=32.,terms=2048):
    points = np.asarray(points,dtype=float)
    if (points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all()
            or np.any(points < -1e-12) or np.any(points > np.array(LENGTHS)+1e-12)):
        raise ValueError('finite Nx3 points inside the bar required')
    if not np.isfinite(t) or t<0 or type(terms) is not int or terms<1:
        raise ValueError('nonnegative finite time and positive integer terms required')
    if t==0:
        return np.zeros(len(points))
    x = points[:,0]
    n = np.arange(1,terms+1,dtype=float)
    a = ALPHA*(n*np.pi/LENGTHS[0])**2
    coefficients = -200*OMEGA*(-1.)**(n+1)/(n*np.pi)
    coefficients *= (a*np.cos(OMEGA*t)+OMEGA*np.sin(OMEGA*t)-a*np.exp(-a*t))/(a*a+OMEGA*OMEGA)
    return 100*x/LENGTHS[0]*np.sin(OMEGA*t)+np.sum(
        coefficients[:,None]*np.sin(n[:,None]*np.pi*x[None,:]/LENGTHS[0]),axis=0)
