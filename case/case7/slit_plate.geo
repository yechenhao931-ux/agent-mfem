// Independent structured mesh for case7: 3D thin plate, 100 x 60 x 2 hexes.
Lx = 0.1;
Ly = 0.06;
Lz = 0.002;

Point(1) = {0,  0,  0};
Point(2) = {Lx, 0,  0};
Point(3) = {Lx, Ly, 0};
Point(4) = {0,  Ly, 0};
Point(5) = {0,  0,  Lz};
Point(6) = {Lx, 0,  Lz};
Point(7) = {Lx, Ly, Lz};
Point(8) = {0,  Ly, Lz};

Line(1) = {1,2};  Line(2) = {2,3};  Line(3) = {3,4};  Line(4) = {4,1};
Line(5) = {5,6};  Line(6) = {6,7};  Line(7) = {7,8};  Line(8) = {8,5};
Line(9) = {1,5};  Line(10) = {2,6}; Line(11) = {3,7}; Line(12) = {4,8};

Curve Loop(1) = {1,2,3,4};       Plane Surface(1) = {1}; // bottom
Curve Loop(2) = {5,6,7,8};       Plane Surface(2) = {2}; // top
Curve Loop(3) = {1,10,-5,-9};    Plane Surface(3) = {3}; // front
Curve Loop(4) = {2,11,-6,-10};   Plane Surface(4) = {4}; // right
Curve Loop(5) = {3,12,-7,-11};   Plane Surface(5) = {5}; // back
Curve Loop(6) = {4,9,-8,-12};    Plane Surface(6) = {6}; // left

Surface Loop(1) = {-1,2,3,4,5,6};
Volume(1) = {1};

Transfinite Curve {1,3,5,7} = 101;
Transfinite Curve {2,4,6,8} = 61;
Transfinite Curve {9,10,11,12} = 3;
Transfinite Surface {1,2,3,4,5,6};
Recombine Surface {1,2,3,4,5,6};
Transfinite Volume {1};

Physical Volume("plate", 1) = {1};
Physical Surface("bottom", 1) = {1};
Physical Surface("front", 2) = {3};
Physical Surface("right", 3) = {4};
Physical Surface("back", 4) = {5};
Physical Surface("left", 5) = {6};
Physical Surface("top", 6) = {2};
