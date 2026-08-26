// case5: two conforming material layers separated at x=0.08 m.
// Domain attributes: left_layer=1, right_layer=2.
// Boundary attributes: left=1, right=2, bottom=3, top=4.

lc = 0.004;

Point(1) = {0.00, 0.00, 0.0, lc};
Point(2) = {0.08, 0.00, 0.0, lc};
Point(3) = {0.20, 0.00, 0.0, lc};
Point(4) = {0.20, 0.10, 0.0, lc};
Point(5) = {0.08, 0.10, 0.0, lc};
Point(6) = {0.00, 0.10, 0.0, lc};

Line(1) = {1, 2};
Line(2) = {2, 3};
Line(3) = {3, 4};
Line(4) = {4, 5};
Line(5) = {5, 6};
Line(6) = {6, 1};
Line(7) = {2, 5};

Curve Loop(1) = {1, 7, 5, 6};
Curve Loop(2) = {2, 3, 4, -7};
Plane Surface(1) = {1};
Plane Surface(2) = {2};

Physical Surface("left_layer", 1) = {1};
Physical Surface("right_layer", 2) = {2};
Physical Curve("left", 1) = {6};
Physical Curve("right", 2) = {3};
Physical Curve("bottom", 3) = {1, 2};
Physical Curve("top", 4) = {4, 5};
