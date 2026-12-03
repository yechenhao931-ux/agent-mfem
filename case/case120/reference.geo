// Hand-built boundary representation of the solid; lengths are in metres.
SetFactory("Built-in");
DefineConstant[ lc = {0.004, Name "Mesh/Target edge length"} ];

// Each rectangle is traced counterclockwise as viewed from above.
// Frame 0 is the box. Frames 1 and 2 delimit the through hole and the cavity.
xlo[] = {0,     0.018, 0.078};  xhi[] = {0.120, 0.034, 0.094};
ylo[] = {0,     0.020, 0.044};  yhi[] = {0.080, 0.032, 0.056};
zlo[] = {0,     0,     0.004};  zhi[] = {0.020, 0.020, 0.016};
For frame In {0:2}
  b = 100*frame;
  Point(b+1) = {xlo[frame],ylo[frame],zlo[frame],lc};
  Point(b+2) = {xhi[frame],ylo[frame],zlo[frame],lc};
  Point(b+3) = {xhi[frame],yhi[frame],zlo[frame],lc};
  Point(b+4) = {xlo[frame],yhi[frame],zlo[frame],lc};
  Point(b+5) = {xlo[frame],ylo[frame],zhi[frame],lc};
  Point(b+6) = {xhi[frame],ylo[frame],zhi[frame],lc};
  Point(b+7) = {xhi[frame],yhi[frame],zhi[frame],lc};
  Point(b+8) = {xlo[frame],yhi[frame],zhi[frame],lc};
  For i In {0:3}
    j = (i+1)%4;
    Line(b+1+i) = {b+1+i,b+1+j};  // lower ring
    Line(b+5+i) = {b+5+i,b+5+j};  // upper ring
    Line(b+9+i) = {b+1+i,b+5+i};  // vertical
  EndFor
  Curve Loop(b+1) = {b+1,b+2,b+3,b+4};
  Curve Loop(b+2) = {b+5,b+6,b+7,b+8};
  For i In {0:3}
    j = (i+1)%4;
    Curve Loop(b+3+i) = {b+1+i,b+9+j,-(b+5+i),-(b+9+i)};
    Plane Surface(b+3+i) = {b+3+i};
  EndFor
EndFor

// A opens at both ends. Its two rings cut openings in the plate's outer skin.
Plane Surface(1) = {1,101};
Plane Surface(2) = {2,102};
Surface Loop(1) = {-1,2,3,4,5,6,-103,-104,-105,-106};
// B is an internal shell with six walls, including both caps.
Plane Surface(201) = {201};
Plane Surface(202) = {202};
Surface Loop(2) = {-201,202,203,204,205,206};
Volume(1) = {1,2};

Physical Volume("plate",1) = {1};
Physical Surface("bottom",1) = {1};
Physical Surface("front",2) = {3};
Physical Surface("right",3) = {4};
Physical Surface("back",4) = {5};
Physical Surface("left",5) = {6};
Physical Surface("top",6) = {2};
Physical Surface("hole_A",7) = {103,104,105,106};
Physical Surface("cavity_B",8) = {201,202,203,204,205,206};
Mesh.MeshSizeMax = lc;
Mesh.ElementOrder = 1;
Mesh.MshFileVersion = 2.2;
Mesh.Binary = 0;
