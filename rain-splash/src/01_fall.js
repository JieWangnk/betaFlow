/* STAGE 1. How fast a drop falls. Needs: 00_constants.
   vTerm: full falling speed (Atlas et al. 1973). fallStep / fallFrom: speed of a drop released from rest. */
  function vTerm(D){return Math.max(0.5,9.65-10.3*Math.exp(-0.6*D));}
  /* One step of a drop falling from rest: air drag is the larger of sphere drag, Cd = 24/Re (1 + 0.158 Re^(2/3)), and the
     quadratic drag that gives the right full falling speed vt; the speed is capped at vt. v, vt in m/s, D in mm, dt in s. */
  function fallStep(v,vt,D,dt){ const n=Math.max(1,Math.ceil(dt/0.001)), h=dt/n, d=D*1e-3;
    for(let k=0;k<n;k++){ const Re=RHO_A*v*d/MU+1e-9, Cd=24/Re*(1+0.158*Math.pow(Re,2/3)), as=0.75*Cd*RHO_A*v*v/(RHO_W*d), aq=G*(v/vt)*(v/vt);
      v+=(G-(as>aq?as:aq))*h; if(v>vt){v=vt;break;} }
    return v; }
  /* speed after falling H metres from rest */
  function fallFrom(D,H){ const vt=vTerm(D), h=0.0005; let v=0,y=0; while(y<H){ v=fallStep(v,vt,D,h); y+=v*h; } return v; }
