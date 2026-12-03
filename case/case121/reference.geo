// Hand-built boundary representation of the solid; lengths are in metres.
SetFactory("Built-in");
DefineConstant[ lc = {0.004, Name "Mesh/Target edge length"} ];

// Each rectangle is traced counterclockwise as viewed from above.
// Coordinates in the assembly frame. A/B are openings, C..F are enclosed.
xlo[] = {-.030,-.014,.062,.002,.008,.038,.032}; xhi[] = {.090,-.002,.074,.022,.028,.058,.052};
ylo[] = { .012, .028,.068,.052,.055,.040,.037}; yhi[] = {.092, .036,.076,.064,.067,.052,.049};
zlo[] = {-.006,-.006,-.006,-.003,.005,.009,-.001}; zhi[] = {.018,.018,.018,.003,.013,.015,.007};
For frame In {0:6}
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

// Perforated outer shell, including the two four-wall tunnels.
Plane Surface(1) = {1,101,201};
Plane Surface(2) = {2,102,202};
Surface Loop(1) = {-1,2,3,4,5,6,-103,-104,-105,-106,-203,-204,-205,-206};
For frame In {3:6}
  b = 100*frame;
  Plane Surface(b+1) = {b+1};
  Plane Surface(b+2) = {b+2};
  Surface Loop(frame) = {-(b+1),b+2,b+3,b+4,b+5,b+6};
  Physical Surface(6+frame) = {b+1,b+2,b+3,b+4,b+5,b+6};
EndFor
Volume(1) = {1,3,4,5,6};
Physical Volume("plate",1) = {1};
Physical Surface("bottom",1) = {1};
Physical Surface("front",2) = {3};
Physical Surface("right",3) = {4};
Physical Surface("back",4) = {5};
Physical Surface("left",5) = {6};
Physical Surface("top",6) = {2};
Physical Surface("through_A",7) = {103,104,105,106};
Physical Surface("through_B",8) = {203,204,205,206};
Mesh.MeshSizeMax = lc;
Mesh.ElementOrder = 1;
Mesh.MshFileVersion = 2.2;
Mesh.Binary = 0;
