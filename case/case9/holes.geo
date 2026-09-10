// Independent case9 BRep: three z-through rectangular holes in a thin plate.
// Built-in kernel, explicitly perforated top/bottom; no DSL/OCC generator.
SetFactory("Built-in");
lc = 0.005;
Point(1) = {0,0,0,lc};        Point(2) = {0.2,0,0,lc};
Point(3) = {0.2,0.1,0,lc};    Point(4) = {0,0.1,0,lc};
Point(5) = {0,0,0.02,lc};     Point(6) = {0.2,0,0.02,lc};
Point(7) = {0.2,0.1,0.02,lc}; Point(8) = {0,0.1,0.02,lc};
Line(1) = {1,2}; Line(2) = {2,3}; Line(3) = {3,4}; Line(4) = {4,1};
Line(5) = {5,6}; Line(6) = {6,7}; Line(7) = {7,8}; Line(8) = {8,5};
Line(9) = {1,5}; Line(10) = {2,6}; Line(11) = {3,7}; Line(12) = {4,8};
Curve Loop(1) = {1,2,3,4};
Curve Loop(2) = {5,6,7,8};
Curve Loop(3) = {1,10,-5,-9};   Plane Surface(3) = {3};
Curve Loop(4) = {2,11,-6,-10};  Plane Surface(4) = {4};
Curve Loop(5) = {3,12,-7,-11};  Plane Surface(5) = {5};
Curve Loop(6) = {4,9,-8,-12};   Plane Surface(6) = {6};

// Each hole has eight vertices, twelve edges and four sidewall surfaces.
x0[] = {0.04,0.09,0.14}; x1[] = {0.06,0.11,0.16};
y0[] = {0.02,0.055,0.025}; y1[] = {0.05,0.085,0.055};
For h In {0:2}
  p = 9 + 8*h; l = 13 + 12*h; c = 7 + 6*h;
  Point(p)   = {x0[h],y0[h],0,lc};    Point(p+1) = {x1[h],y0[h],0,lc};
  Point(p+2) = {x1[h],y1[h],0,lc};    Point(p+3) = {x0[h],y1[h],0,lc};
  Point(p+4) = {x0[h],y0[h],0.02,lc}; Point(p+5) = {x1[h],y0[h],0.02,lc};
  Point(p+6) = {x1[h],y1[h],0.02,lc}; Point(p+7) = {x0[h],y1[h],0.02,lc};
  Line(l) = {p,p+1};       Line(l+1) = {p+1,p+2};
  Line(l+2) = {p+2,p+3};   Line(l+3) = {p+3,p};
  Line(l+4) = {p+4,p+5};   Line(l+5) = {p+5,p+6};
  Line(l+6) = {p+6,p+7};   Line(l+7) = {p+7,p+4};
  Line(l+8) = {p,p+4};     Line(l+9) = {p+1,p+5};
  Line(l+10) = {p+2,p+6};  Line(l+11) = {p+3,p+7};
  Curve Loop(c) = {l,l+1,l+2,l+3};
  Curve Loop(c+1) = {l+4,l+5,l+6,l+7};
  Curve Loop(c+2) = {l,l+9,-(l+4),-(l+8)};      Plane Surface(c+2) = {c+2};
  Curve Loop(c+3) = {l+1,l+10,-(l+5),-(l+9)};   Plane Surface(c+3) = {c+3};
  Curve Loop(c+4) = {l+2,l+11,-(l+6),-(l+10)};  Plane Surface(c+4) = {c+4};
  Curve Loop(c+5) = {l+3,l+8,-(l+7),-(l+11)};   Plane Surface(c+5) = {c+5};
EndFor
Plane Surface(1) = {1,7,13,19};
Plane Surface(2) = {2,8,14,20};
Surface Loop(1) = {-1,2,3,4,5,6,-9,-10,-11,-12,-15,-16,-17,-18,-21,-22,-23,-24};
Volume(1) = {1};
Physical Volume("solid", 1) = {1};
Physical Surface("bottom", 1) = {1};
Physical Surface("front", 2) = {3};
Physical Surface("right", 3) = {4};
Physical Surface("back", 4) = {5};
Physical Surface("left", 5) = {6};
Physical Surface("top", 6) = {2};
Physical Surface("hole1", 7) = {9,10,11,12};
Physical Surface("hole2", 8) = {15,16,17,18};
Physical Surface("hole3", 9) = {21,22,23,24};
Mesh.MeshSizeMin = lc;
Mesh.MeshSizeMax = lc;
Mesh.ElementOrder = 1;
Mesh.MshFileVersion = 2.2;
Mesh.Binary = 0;
