// Independent case8 geometry: a rectangular z-through hole, built-in BRep.
// No DSL generator or OpenCASCADE boolean operation is used for this reference.
// Top/bottom are perforated surfaces, joined by four outer and four hole walls.
SetFactory("Built-in");
lc = 0.005;

// Outer shell: [0,0,0] to [0.2,0.1,0.02].
Point(1) = {0,0,0,lc};          Point(2) = {0.2,0,0,lc};
Point(3) = {0.2,0.1,0,lc};      Point(4) = {0,0.1,0,lc};
Point(5) = {0,0,0.02,lc};       Point(6) = {0.2,0,0.02,lc};
Point(7) = {0.2,0.1,0.02,lc};   Point(8) = {0,0.1,0.02,lc};
Line(1) = {1,2}; Line(2) = {2,3}; Line(3) = {3,4}; Line(4) = {4,1};
Line(5) = {5,6}; Line(6) = {6,7}; Line(7) = {7,8}; Line(8) = {8,5};
Line(9) = {1,5}; Line(10) = {2,6}; Line(11) = {3,7}; Line(12) = {4,8};
Curve Loop(1) = {1,2,3,4};
Curve Loop(2) = {5,6,7,8};
Curve Loop(3) = {1,10,-5,-9};   Plane Surface(3) = {3};
Curve Loop(4) = {2,11,-6,-10};  Plane Surface(4) = {4};
Curve Loop(5) = {3,12,-7,-11};  Plane Surface(5) = {5};
Curve Loop(6) = {4,9,-8,-12};   Plane Surface(6) = {6};

// Through hole: [0.08,0.03,0] to [0.12,0.07,0.02]. No z-normal caps.
Point(9) = {0.08,0.03,0,lc};     Point(10) = {0.12,0.03,0,lc};
Point(11) = {0.12,0.07,0,lc};    Point(12) = {0.08,0.07,0,lc};
Point(13) = {0.08,0.03,0.02,lc}; Point(14) = {0.12,0.03,0.02,lc};
Point(15) = {0.12,0.07,0.02,lc}; Point(16) = {0.08,0.07,0.02,lc};
Line(13) = {9,10}; Line(14) = {10,11}; Line(15) = {11,12}; Line(16) = {12,9};
Line(17) = {13,14}; Line(18) = {14,15}; Line(19) = {15,16}; Line(20) = {16,13};
Line(21) = {9,13}; Line(22) = {10,14}; Line(23) = {11,15}; Line(24) = {12,16};
Curve Loop(7) = {13,14,15,16};
Curve Loop(8) = {17,18,19,20};
Plane Surface(1) = {1,7};
Plane Surface(2) = {2,8};
Curve Loop(9) = {13,22,-17,-21};   Plane Surface(9) = {9};
Curve Loop(10) = {14,23,-18,-22};  Plane Surface(10) = {10};
Curve Loop(11) = {15,24,-19,-23};  Plane Surface(11) = {11};
Curve Loop(12) = {16,21,-20,-24};  Plane Surface(12) = {12};
Surface Loop(1) = {-1,2,3,4,5,6,-9,-10,-11,-12};
Volume(1) = {1};

// Same physical boundary convention as the solver interface, assigned manually.
Physical Volume("solid", 1) = {1};
Physical Surface("bottom", 1) = {1};
Physical Surface("front", 2) = {3};
Physical Surface("right", 3) = {4};
Physical Surface("back", 4) = {5};
Physical Surface("left", 5) = {6};
Physical Surface("top", 6) = {2};
Physical Surface("cavity1", 7) = {9,10,11,12};
Mesh.MeshSizeMin = lc;
Mesh.MeshSizeMax = lc;
Mesh.ElementOrder = 1;
Mesh.MshFileVersion = 2.2;
Mesh.Binary = 0;
