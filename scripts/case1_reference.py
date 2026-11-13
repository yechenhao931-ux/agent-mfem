"""Independent analytical temperature oracle for the case1 steady plate.

The uniform source and insulated horizontal faces give a y-independent solution
of -k*T'' = q with T(0)=100 degC and T(0.1)=20 degC. No Agent DSL, renderer,
reference grid function or additional finite-element solve is used.
"""
import math

LENGTH = .1
CONDUCTIVITY = 50.
SOURCE = 4.e6
LEFT_TEMPERATURE, RIGHT_TEMPERATURE = 100., 20.


def temperatures(points):
    """Return analytical temperatures in degC at finite two-dimensional SI points."""
    values = []
    for point in points:
        if len(point) != 2 or not all(math.isfinite(v) for v in point):
            raise ValueError('finite Nx2 points required')
        x = point[0]
        values.append(LEFT_TEMPERATURE + (RIGHT_TEMPERATURE-LEFT_TEMPERATURE)*x/LENGTH
                      + SOURCE/(2*CONDUCTIVITY)*x*(LENGTH-x))
    return values
