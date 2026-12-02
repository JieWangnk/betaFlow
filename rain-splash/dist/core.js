(function(root){
/* Physical constants, grid sizes, surface roles and a seeded random number generator. Needs: nothing.
   Units everywhere: lengths in metres, drop diameters in mm, volumes in mm3 (= microlitres), speeds in m/s. */
  const G=9.81, RHO_A=1.2, MU=1.8e-5, RHO_W=1000, SIG=0.072, TOP=1.0;
  const NX=40, NY=28, CS=0.025;
  const LEAF=0, COLLECT=1, SHED=2, WALL=3, PLATE=4;
  const YT=0.15; /* height of the test plate or test leaf above the floor */
  const LEAF_DRIP=4, ROOF_DRIP=5;
  function rng(seed){let a=seed>>>0;return function(){a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;};}
  const vol=D=>Math.PI/6*D*D*D;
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
/* STAGES 2-4. What an impact throws: how many droplets, how big, how fast, at what angle, and the effect of surface finish and water film.
   Needs: 00_constants. These are plain formulas with no simulation state, so each can be checked by hand. */
    /*SPLASH-PARAMS*/
  /* Splash inputs, with the equation numbers of the papers they come from.
     Stow & Stainer 1977 (J. Meteorol. Soc. Japan 55:518), rigid dry rough flat target:
       count N = (26 V^2 - 63) (R/2)^3  (R drop radius mm, V impact speed m/s). The bracket is their Eq. 3, fitted to 4 mm drops;
       scaling the whole of it with drop volume, rather than only the first term as in their Eq. 8, reproduces their Table 4 for smaller drops.
       No droplets below 1.5 mm diameter (their abstract: drops under 0.75 mm radius do not splash at full falling speed).
       droplet diameter log-normal, ln d[um] ~ Normal(mu, sigma), mu = 5.3 - 0.05 V (Eq. 9), sigma = 0.3 V^0.22 (Eq. 10)
     Qian, Zhu & Xu 2022 (Exp. Therm. Fluid Sci. 131:110518), water drops on a wetted plate:
       launch speed log-normal, width 0.4 (Eq. 18), median Us/Up = uScale * uA * (We/Re^0.5)^uB, We and Re on drop diameter.
       Qian's own fit is uA = 1.7, uB = -0.25. Two constants are refitted here and are NOT independent of the data named:
         uScale*uA is set so the farthest droplets of a 4 mm drop at 4 m/s reach about 70 cm (Stow & Stainer's maximum range);
         uB = +0.1 is set so the median and 84% landing distances match the average of Gregory, Guthrie & Bunce 1959, Table 9
         (21 conditions). With Qian's -0.25 the landing distance did not grow with impact speed, which Gregory's data contradict.
       launch angle above the surface: quartiles 14 and 47 degrees, maximum about 70 (Fig. 11)
     On a tilted surface V is the component of impact velocity normal to the surface (Mundo et al. 1995 criterion),
     and droplets keep the drop's along-surface velocity (tang = 1, an assumption). */
  const SPL={nV:26, nB:63, dCut:1.5, uScale:0.7, nSim:40, muA:5.3, muB:0.05, sgA:0.3, sgB:0.22, dMin:0.03, dMax:1.5, volFrac:0.5, uA:0.859, uB:0.1, uW:0.4, elMax:70, elPow:1.5, tang:1, leafN:1, leafV:1, weLeaf:50};
  const MU_W=1.0e-3;
  /* Surface finish and water film, all from Stow & Stainer 1977 for a 4 mm drop (these numbers SET the model):
       dry plate at 4.6 m/s: 7 droplets on a smooth plate, 552 medium-rough, 793 rough  -> count factors 0.013, 1, 1.44
       water film on the medium-rough plate at 4 m/s (Table 6): N = 205, 656, 615, 465, 384 at t = 0.03, 0.06, 0.11, 0.22, 0.45 mm
         against 332 dry -> FILM_N; mean droplet diameter 140, 182, 268, 241, 240 um against 195 dry -> FILM_D
       under a film the finish matters little: smooth 351 (Table 8) and rough about 0.78 of medium-rough (Table 7) -> FINISH_WET
       beyond 0.45 mm the count is taken to fall to half its 0.1 mm value at 1 mm, the ratio in Gregory et al. 1959, Table 5.
     Assumption: the same factors apply at every impact speed and drop size. finish: 0 smooth, 1 medium-rough, 2 rough. film in mm. */
  const FINISH_DRY=[0.013,1,1.44], FINISH_WET=[0.91,1,0.78];
  const FILM_N=[[0,1],[0.03,0.62],[0.06,1.98],[0.11,1.85],[0.22,1.40],[0.45,1.16],[1.0,0.93]];
  const FILM_D=[[0,1],[0.03,0.72],[0.06,0.93],[0.11,1.37],[0.22,1.24],[0.45,1.23],[1.0,1.23]];
  function lerpTab(T,x){ if(x<=T[0][0])return T[0][1]; for(let i=1;i<T.length;i++)if(x<=T[i][0]){const t=(x-T[i-1][0])/(T[i][0]-T[i-1][0]);return T[i-1][1]+t*(T[i][1]-T[i-1][1]);} return T[T.length-1][1]; }
  function surfaceCount(finish,film){ const b=Math.min(1,film/0.05); return (FINISH_DRY[finish]*(1-b)+FINISH_WET[finish]*b)*lerpTab(FILM_N,film); }
  /* mean number of splash droplets for a drop of diameter D (mm) hitting at normal speed vn (m/s) */
  function splashCount(D,vn,finish,film){ if(D<SPL.dCut)return 0; const R=D/2; return Math.max(0,(SPL.nV*vn*vn-SPL.nB)*R*R*R/8*surfaceCount(finish,film)); }
  /* log-normal droplet size: ln d[um] ~ Normal(mu, sg) */
  function splashSize(vn,film){ return {mu:SPL.muA-SPL.muB*vn+Math.log(lerpTab(FILM_D,film)), sg:SPL.sgA*Math.pow(vn,SPL.sgB)}; }
  /* median launch speed of the droplets, m/s */
  function launchSpeed(D,vn){ const We=RHO_W*vn*vn*D*1e-3/SIG, Re=RHO_W*vn*D*1e-3/MU_W; return SPL.uScale*SPL.uA*Math.pow(We/Math.sqrt(Re),SPL.uB)*vn; }
  /* launch angle above the surface, radians, for a uniform random u in 0..1 */
  function launchAngle(u){ return SPL.elMax*(1-Math.pow(1-u,1/SPL.elPow))*Math.PI/180; }
  /*END-SPLASH-PARAMS*/
/* Air drag on a splash droplet in flight. Needs: 00_constants. */
  /* air drag on a small splash droplet (Schiller-Naumann): returns k = dt / relaxation time for relative speed vr (m/s), diameter d (m) */
  function dragK(vr,d,dt){ const Re=RHO_A*vr*d/MU, Cd=24/Re*(1+0.15*Math.pow(Re,0.687)); return 0.75*Cd*RHO_A*vr/(RHO_W*d)*dt; }
/* The simulation: scenes (floor, plate, leaf, wheat plants), samplers, collision with triangle meshes, run-off, and the time step.
   Needs: 00 to 03. All physics formulas are called from the files above; none are repeated here. */
  function createSim(){
    /* scene: 'none' (bare floor), 'plate' (rigid plate, tilt), 'leaf' (one leaf, tilt), 'plants' (nPlants wheat plants; 0 = whole plot in rows)
       source: 'rain' (natural size spectrum over the plot) or 'drops' (one drop size released above the target) */
    const P={scene:'plants',nPlants:0,tilt:0,source:'rain',rain:20,wind:0,dropD:3,dropH:1,dropTerm:false,dropV:0,dropRate:20,dropSpread:0.01,leaves:5,density:200,splashN:1,splashV:1,finish:1,film:0};
    const rand=rng(20261202);
    let spare=null;
    function gauss(){ if(spare!==null){const s=spare;spare=null;return s;}
      let u=0,v=0; while(u===0)u=rand(); v=rand(); const m=Math.sqrt(-2*Math.log(u)); spare=m*Math.sin(2*Math.PI*v); return m*Math.cos(2*Math.PI*v); }
    function poisson(mean){ if(mean<=0)return 0; if(mean>20)return Math.max(0,Math.round(mean+Math.sqrt(mean)*gauss()));
      const L=Math.exp(-mean); let k=0,p=1; do{k++;p*=rand();}while(p>L); return k-1; }

    const RMAX=14000, SMAX=150000;
    const R={n:0,x:new Float32Array(RMAX),y:new Float32Array(RMAX),z:new Float32Array(RMAX),v:new Float32Array(RMAX),vt:new Float32Array(RMAX),d:new Float32Array(RMAX),k:new Uint8Array(RMAX)};
    const S={n:0,x:new Float32Array(SMAX),y:new Float32Array(SMAX),z:new Float32Array(SMAX),vx:new Float32Array(SMAX),vy:new Float32Array(SMAX),vz:new Float32Array(SMAX),d:new Float32Array(SMAX),w:new Float32Array(SMAX),tx:new Float32Array(SMAX),tz:new Float32Array(SMAX),oy:new Float32Array(SMAX),ym:new Float32Array(SMAX),g:new Uint8Array(SMAX)};
    const devices=[];
    let patches=[], canopyTop=0, gridTop=0.3, lai=0, wrap=true;
    const HB=60; /* histogram bins: 2 cm of travel, 1 cm of rise */
    let T={n:0}, cellStart=new Int32Array(NX*NX*NY+1), cellItems=new Int32Array(0);
    const dsd={cdf:new Float64Array(400),meanVol:1,rate:0,d50:1};
    let acc=0;
    const st={};
    function devStats(){return {rainCol:0,rainColN:0,dripCol:0,shed:0,wall:0,spCupN:0,spCupVol:0,spRoofN:0,spRoofVol:0,spLostN:0,spBounce:0,drips:0,spBigN:0,podN:[0,0,0,0],podV:[0,0,0,0]};}
    function resetStats(){ Object.assign(st,{t:0,rainVol:0,rainN:0,rainGround:0,rainLeaf:0,rainDev:0,leafHits:0,spN:0,spVol:0,spGround:0,spLeaf:0,spCaught:0,spCaughtVol:0,spDevLost:0,dropped:0,stemflow:0,leafDrips:0,dripGround:0,dripLeaf:0,dripDev:0,impN:0,impV:0,downVol:0,upVol:0,maxTravel:0,splImp:0,spD:0,hDist:new Float64Array(HB),hDist0:new Float64Array(HB),hDistV:new Float64Array(HB),hRise:new Float64Array(HB)});
      for(const d of devices)d.st=devStats(); }
    function reset(){ R.n=0; S.n=0; acc=0; resetStats(); for(const q of patches)q.pool=0; for(const d of devices)d.pool=0; }

    function buildDSD(){
      const n=400,d0=0.5,d1=6,L=4.1*Math.pow(P.rain,-0.21); let s=0,sv=0; const w=new Float64Array(n),wv=new Float64Array(n);
      for(let i=0;i<n;i++){const D=d0+(i+.5)*(d1-d0)/n; w[i]=Math.exp(-L*D)*vTerm(D); wv[i]=w[i]*vol(D); s+=w[i]; sv+=wv[i]; dsd.cdf[i]=s;}
      for(let i=0;i<n;i++)dsd.cdf[i]/=s;
      dsd.meanVol=sv/s; dsd.rate=P.rain*1e6/3600/dsd.meanVol;
      let c=0; dsd.d50=d1; for(let i=0;i<n;i++){c+=wv[i]; if(c>=sv/2){dsd.d50=d0+(i+.5)*(d1-d0)/n;break;}}
    }
    function sampleD(){ const u=rand(); let lo=0,hi=399; while(lo<hi){const m=(lo+hi)>>1; if(dsd.cdf[m]<u)lo=m+1; else hi=m;} return 0.5+(lo+rand())*(5.5/400); }

    /*PLANT-FN*/
    /* Winter wheat, cv. Soissons main-stem leaves 1-7 (ADEL-Wheat dimension table dimTSoissons.csv): blade length, blade width, sheath length, cm.
       Each blade is two flat segments: a steep lower half and an outer half that either rises (water runs to the stem) or droops (water drips from the tip).
       The blade angles are an assumption; the dimensions are not. Only the four youngest leaves of a shoot are kept. */
    const LEN=[5.0,7.2,8.4,11.0,12.1,12.9,16.8], WID=[0.30,0.28,0.32,0.55,0.49,0.63,0.85], SHE=[2.6,2.8,2.3,3.0,4.5,5.6,8.9], TILLER_AT=[2.5,3.2,4.3];
    function shoot(px,pz,r,nL,scale){
      const az0=r()*2*Math.PI;
      for(let k=Math.max(0,nL-4);k<nL;k++){ const az=az0+k*Math.PI+(r()-.5)*0.8, L=LEN[k]*0.01*scale, hw=WID[k]*0.005*scale;
        let sx=px,sy=SHE[k]*0.01*scale,sz=pz; const incs=[(68+14*r())*Math.PI/180,(-25+70*r())*Math.PI/180];
        for(let s=0;s<2;s++){ const th=incs[s], len=L/2, ux=Math.cos(th)*Math.cos(az),uy=Math.sin(th),uz=Math.cos(th)*Math.sin(az);
          const ex=sx+ux*len, ey=sy+uy*len, ez=sz+uz*len;
          patches.push({cx:(sx+ex)/2,cy:(sy+ey)/2,cz:(sz+ez)/2,ux,uy,uz,wx:-Math.sin(az),wy:0,wz:Math.cos(az),
            nx:-Math.sin(th)*Math.cos(az),ny:Math.cos(th),nz:-Math.sin(th)*Math.sin(az),a:len/2,b:hw,on:true,pool:0,
            tip:(s===1&&th<0&&ey>0.01)?[ex,ey,ez]:null});
          sx=ex; sy=ey; sz=ez; } }
    }
    function plant(px,pz,r){
      const nL=Math.max(1,Math.min(7,Math.round(P.leaves)));
      shoot(px,pz,r,nL,1);
      for(const e of TILLER_AT){ const nt=Math.round(nL-e); if(nt<1)continue; const a=r()*2*Math.PI; shoot(px+0.012*Math.cos(a),pz+0.012*Math.sin(a),r,Math.min(nL,nt+1),0.85); }
    }
    const ROWS=6; /* 16.7 cm rows across the 1 m plot; published conventional spacing is 17.5 cm */
    /*END-PLANT-FN*/
    function buildCanopy(){
      const r=rng(777); patches=[]; wrap=false;
      if(P.scene==='leaf'){ const th=P.tilt*Math.PI/180, a=0.075, ux=Math.cos(th), uy=Math.sin(th);
        patches.push({cx:0,cy:YT,cz:0,ux,uy,uz:0,wx:0,wy:0,wz:1,nx:-uy,ny:ux,nz:0,a,b:0.006,on:true,pool:0,tip:P.tilt>0?[-a*ux,YT-a*uy,0]:null}); }
      else if(P.scene==='plants'){
        const rows=ROWS, perRow=Math.max(1,Math.round(P.density/rows)), sp=1/perRow;
        if(P.nPlants>0){ /* a compact group: up to five plants per row, rows 12.5 cm apart, centred on the plot */
          const nr=Math.ceil(P.nPlants/5); let left=P.nPlants;
          for(let i=0;i<nr;i++){ const m=Math.min(5,left); left-=m; for(let j=0;j<m;j++)plant((i-(nr-1)/2)/ROWS,(j-(m-1)/2)*sp,r); } }
        else { wrap=true; for(let i=0;i<rows;i++){ const rx=-0.5+(i+.5)/rows; for(let j=0;j<perRow;j++)plant(rx+(r()-.5)*0.02,-0.5+(j+r())/perRow,r); } }
      }
      rebuild();
    }

    function deviceTris(d,di,add){
      if(d.kind==='pod'){ d.dripPts=[]; const M=root.POD_MESH; if(!M)return; const yw=(d.yaw||0)*Math.PI/180, cs=Math.cos(yw), sn=Math.sin(yw), y0=Math.max(0.05,d.h);
        const tf=(x,y,z)=>[d.x+cs*x+sn*z, y0+y, d.z-sn*x+cs*z], V=M.v, F=M.f, vv=k=>tf(V[3*k]*1e-4,V[3*k+1]*1e-4,V[3*k+2]*1e-4);
        for(let k=0;k<M.p.length;k++){ const a=vv(F[3*k]),b=vv(F[3*k+1]),cc=vv(F[3*k+2]), pr=M.p[k], role=pr===0?WALL:COLLECT; add(a,b,cc,[0,1,0],role,role,di,10+pr); }
        const s0=tf(-0.03825,0.011,0.0252), s1=tf(0.03825,0.011,0.0252), s2=tf(0.03825,0.105,-0.0103), s3=tf(-0.03825,0.105,-0.0103);
        add(s0,s1,s2,[0,1,0],COLLECT,COLLECT,di,12); add(s0,s2,s3,[0,1,0],COLLECT,COLLECT,di,12); }
      const pod=d.kind==='pod', N=24, top0=pod?Math.max(0.05,d.h)+0.105+d.gap:d.h+(d.roofR>0?d.gap:0);
      if(d.cupR>0){ const r=d.cupR, rb=r*0.85, yt=d.h, yb=Math.max(0.004,d.h-0.08);
        for(let j=0;j<N;j++){ const a0=2*Math.PI*j/N,a1=2*Math.PI*(j+1)/N, am=(a0+a1)/2, want=[Math.cos(am),0,Math.sin(am)];
          const T0=[d.x+r*Math.cos(a0),yt,d.z+r*Math.sin(a0)],T1=[d.x+r*Math.cos(a1),yt,d.z+r*Math.sin(a1)],B0=[d.x+rb*Math.cos(a0),yb,d.z+rb*Math.sin(a0)],B1=[d.x+rb*Math.cos(a1),yb,d.z+rb*Math.sin(a1)];
          add(T0,B0,B1,want,WALL,COLLECT,di,0); add(T0,B1,T1,want,WALL,COLLECT,di,0);
          add([d.x,yb,d.z],B0,B1,[0,1,0],COLLECT,WALL,di,0); } }
      if(d.roofR>0){ const Rr=d.roofR, K=5, pt=(k,a)=>{const f=k/K; return [d.x+Rr*f*Math.cos(a), top0+0.3*Rr*(1-f*f), d.z+Rr*f*Math.sin(a)];};
        for(let j=0;j<N;j++){ const a0=2*Math.PI*j/N,a1=2*Math.PI*(j+1)/N;
          add(pt(0,0),pt(1,a0),pt(1,a1),[0,1,0],SHED,COLLECT,di,1);
          for(let k=1;k<K;k++){ add(pt(k,a0),pt(k+1,a0),pt(k+1,a1),[0,1,0],SHED,COLLECT,di,1); add(pt(k,a0),pt(k+1,a1),pt(k,a1),[0,1,0],SHED,COLLECT,di,1); } }
        d.dripPts=[]; for(let j=0;j<N;j++)d.dripPts.push(pt(K,2*Math.PI*j/N));
      } else d.dripPts=[];
    }

    function rebuild(){
      const A=[],E1=[],E2=[],Nn=[],front=[],back=[],owner=[],part=[];
      function add(a,b,c,want,f,bk,own,prt){
        let e1=[b[0]-a[0],b[1]-a[1],b[2]-a[2]], e2=[c[0]-a[0],c[1]-a[1],c[2]-a[2]];
        let n=[e1[1]*e2[2]-e1[2]*e2[1], e1[2]*e2[0]-e1[0]*e2[2], e1[0]*e2[1]-e1[1]*e2[0]];
        if(n[0]*want[0]+n[1]*want[1]+n[2]*want[2]<0){ const t=e1; e1=e2; e2=t; n=[-n[0],-n[1],-n[2]]; }
        const l=Math.hypot(n[0],n[1],n[2]); if(l<1e-14)return;
        A.push(a[0],a[1],a[2]); E1.push(e1[0],e1[1],e1[2]); E2.push(e2[0],e2[1],e2[2]); Nn.push(n[0]/l,n[1]/l,n[2]/l); front.push(f); back.push(bk); owner.push(own); part.push(prt);
      }
      canopyTop=0; lai=0; let devTop=0;
      for(const d of devices) devTop=Math.max(devTop,d.kind==='pod'?Math.max(0.05,d.h)+0.11+(d.roofR>0?d.gap+0.3*d.roofR:0):d.h+(d.roofR>0?d.gap+0.3*d.roofR:0));
      for(let p=0;p<patches.length;p++){ const q=patches[p]; q.on=true;
        if(P.scene==='plants')for(const d of devices){ const fr=(d.kind==='pod'?Math.max(0.105,d.roofR):Math.max(d.cupR,d.roofR))+0.01, dx=q.cx-d.x, dz=q.cz-d.z; if(dx*dx+dz*dz<fr*fr){q.on=false;break;} }
        if(!q.on)continue;
        lai+=4*q.a*q.b; canopyTop=Math.max(canopyTop,q.cy+Math.abs(q.uy)*q.a);
        const c=(su,sw)=>[q.cx+su*q.a*q.ux+sw*q.b*q.wx, q.cy+su*q.a*q.uy+sw*q.b*q.wy, q.cz+su*q.a*q.uz+sw*q.b*q.wz];
        const want=[q.nx,q.ny,q.nz];
        add(c(-1,-1),c(1,-1),c(1,1),want,LEAF,LEAF,p,0); add(c(-1,-1),c(1,1),c(-1,1),want,LEAF,LEAF,p,0);
      }
      const leafTris=front.length;
      if(P.scene==='plate'){ const th=P.tilt*Math.PI/180, h=0.2, ux=h*Math.cos(th), uy=h*Math.sin(th), want=[-Math.sin(th),Math.cos(th),0];
        const c=(su,sw)=>[su*ux,YT+su*uy,sw*h]; devTop=Math.max(devTop,YT+Math.abs(uy));
        add(c(-1,-1),c(1,-1),c(1,1),want,PLATE,PLATE,-1,0); add(c(-1,-1),c(1,1),c(-1,1),want,PLATE,PLATE,-1,0); }
      devices.forEach((d,i)=>{ d.tri0=front.length; deviceTris(d,i,add); d.tri1=front.length; });
      T={n:front.length,leafTris,a:new Float32Array(A),e1:new Float32Array(E1),e2:new Float32Array(E2),nn:new Float32Array(Nn),front:new Uint8Array(front),back:new Uint8Array(back),owner:new Int32Array(owner),part:new Uint8Array(part)};
      gridTop=Math.min(NY*CS,Math.max(canopyTop,devTop)+0.01);
      /* uniform grid, compressed rows: count, prefix-sum, fill */
      const cx=v=>{const i=Math.floor((v+0.5)/CS);return i<0?0:i>=NX?NX-1:i;}, cy=v=>{const i=Math.floor(v/CS);return i<0?0:i>=NY?NY-1:i;};
      const box=new Int32Array(T.n*6); cellStart=new Int32Array(NX*NX*NY+1);
      for(let t=0;t<T.n;t++){ const o=t*3, xs=[T.a[o],T.a[o]+T.e1[o],T.a[o]+T.e2[o]], ys=[T.a[o+1],T.a[o+1]+T.e1[o+1],T.a[o+1]+T.e2[o+1]], zs=[T.a[o+2],T.a[o+2]+T.e1[o+2],T.a[o+2]+T.e2[o+2]];
        const b=t*6; box[b]=cx(Math.min(...xs)-0.001); box[b+1]=cx(Math.max(...xs)+0.001); box[b+2]=cy(Math.min(...ys)-0.001); box[b+3]=cy(Math.max(...ys)+0.001); box[b+4]=cx(Math.min(...zs)-0.001); box[b+5]=cx(Math.max(...zs)+0.001);
        for(let i=box[b];i<=box[b+1];i++)for(let k=box[b+4];k<=box[b+5];k++)for(let j=box[b+2];j<=box[b+3];j++)cellStart[(i*NX+k)*NY+j+1]++; }
      for(let c=0;c<NX*NX*NY;c++)cellStart[c+1]+=cellStart[c];
      cellItems=new Int32Array(cellStart[NX*NX*NY]); const fill=cellStart.slice(0,NX*NX*NY);
      for(let t=0;t<T.n;t++){ const b=t*6; for(let i=box[b];i<=box[b+1];i++)for(let k=box[b+4];k<=box[b+5];k++)for(let j=box[b+2];j<=box[b+3];j++)cellItems[fill[(i*NX+k)*NY+j]++]=t; }
    }

    /* nearest triangle crossed by the segment p0→p1; sets hx,hy,hz and fnx,fny,fnz (unit normal on the side that was hit), hitFront */
    let hx=0,hy=0,hz=0,fnx=0,fny=1,fnz=0,hitFront=true;
    function cast(x0,y0,z0,x1,y1,z1){
      const ylo=y0<y1?y0:y1; if(ylo>=gridTop)return -1;
      const dx=x1-x0, dy=y1-y0, dz=z1-z0;
      let i0=Math.floor(((dx<0?x1:x0)+0.5)/CS), i1=Math.floor(((dx<0?x0:x1)+0.5)/CS), j0=Math.floor(ylo/CS), j1=Math.floor((y0<y1?y1:y0)/CS), k0=Math.floor(((dz<0?z1:z0)+0.5)/CS), k1=Math.floor(((dz<0?z0:z1)+0.5)/CS);
      if(i0<0)i0=0; if(i1>=NX)i1=NX-1; if(j0<0)j0=0; if(j1>=NY)j1=NY-1; if(k0<0)k0=0; if(k1>=NX)k1=NX-1;
      const a=T.a,e1=T.e1,e2=T.e2; let best=-1, bt=2;
      for(let i=i0;i<=i1;i++)for(let k=k0;k<=k1;k++)for(let j=j0;j<=j1;j++){ const c=(i*NX+k)*NY+j;
        for(let m=cellStart[c],me=cellStart[c+1];m<me;m++){ const t=cellItems[m]; if(t===best)continue; const o=t*3;
          const e1x=e1[o],e1y=e1[o+1],e1z=e1[o+2], e2x=e2[o],e2y=e2[o+1],e2z=e2[o+2];
          const px=dy*e2z-dz*e2y, py=dz*e2x-dx*e2z, pz=dx*e2y-dy*e2x, det=e1x*px+e1y*py+e1z*pz;
          if(det>-1e-14&&det<1e-14)continue; const f=1/det;
          const sx=x0-a[o], sy=y0-a[o+1], sz=z0-a[o+2], u=f*(sx*px+sy*py+sz*pz); if(u<0||u>1)continue;
          const qx=sy*e1z-sz*e1y, qy=sz*e1x-sx*e1z, qz=sx*e1y-sy*e1x, v=f*(dx*qx+dy*qy+dz*qz); if(v<0||u+v>1)continue;
          const tt=f*(e2x*qx+e2y*qy+e2z*qz); if(tt<0||tt>1||tt>=bt)continue; bt=tt; best=t; } }
      if(best>=0){ const o=best*3; hx=x0+bt*dx; hy=y0+bt*dy; hz=z0+bt*dz; fnx=T.nn[o]; fny=T.nn[o+1]; fnz=T.nn[o+2];
        hitFront=(dx*fnx+dy*fny+dz*fnz)<0; if(!hitFront){fnx=-fnx;fny=-fny;fnz=-fnz;} }
      return best;
    }

    /*SPLASH-FN*/
    /* Throws secondary droplets from an impact at (px,py,pz) on a surface with outward normal (nx,ny,nz); (ix,iy,iz) is the drop's velocity.
       Returns the volume thrown, mm³. When an impact throws more than nSim droplets, nSim are simulated and each stands for several real ones (weight w). */
    function splash(px,py,pz,nx,ny,nz,D,ix,iy,iz,surf){
      st.splImp++;
      const dn=ix*nx+iy*ny+iz*nz, vn=Math.abs(dn), gx=(ix-dn*nx)*SPL.tang, gy=(iy-dn*ny)*SPL.tang, gz=(iz-dn*nz)*SPL.tang;
      const leaf=surf===LEAF, mean=splashCount(D,vn,P.finish,P.film)*(leaf?SPL.leafN:1)*P.splashN; if(mean<=0)return 0;
      let k,w=1; if(mean>SPL.nSim){k=SPL.nSim;w=mean/SPL.nSim;} else k=poisson(mean);
      const sz=splashSize(vn,P.film), mu=sz.mu, sg=sz.sg, uMed=launchSpeed(D,vn)*(leaf?SPL.leafV:1)*P.splashV;
      let budget=SPL.volFrac*vol(D), thrown=0;
      let t1x,t1y,t1z; if(Math.abs(ny)<0.9){t1x=nz;t1y=0;t1z=-nx;} else {t1x=0;t1y=-nz;t1z=ny;}
      const tl=Math.hypot(t1x,t1y,t1z); t1x/=tl;t1y/=tl;t1z/=tl; const t2x=ny*t1z-nz*t1y, t2y=nz*t1x-nx*t1z, t2z=nx*t1y-ny*t1x;
      while(k-->0){
        const d=Math.min(SPL.dMax,Math.max(SPL.dMin,Math.exp(mu+sg*gauss())/1000)), v=vol(d)*w;
        if(v>budget)break; budget-=v; thrown+=v;
        if(S.n>=SMAX){st.dropped+=w;continue;}
        let sp=Math.min(3*vn,uMed*Math.exp(SPL.uW*gauss())); if(leaf)sp=Math.min(sp,Math.sqrt(SPL.weLeaf*SIG/(RHO_W*d*0.5e-3)));
        const el=launchAngle(rand()), az=2*Math.PI*rand();
        const ct=sp*Math.cos(el), ca=Math.cos(az), sa=Math.sin(az), sn=sp*Math.sin(el);
        const i=S.n++; S.x[i]=px+nx*0.001; S.y[i]=py+ny*0.001; S.z[i]=pz+nz*0.001;
        S.vx[i]=ct*(t1x*ca+t2x*sa)+sn*nx+gx; S.vy[i]=ct*(t1y*ca+t2y*sa)+sn*ny+gy; S.vz[i]=ct*(t1z*ca+t2z*sa)+sn*nz+gz; S.d[i]=d; S.w[i]=w; S.tx[i]=0; S.tz[i]=0; S.oy[i]=py; S.ym[i]=py; S.g[i]=0;
        st.spN+=w; st.spVol+=v; st.spD+=w*d;
      }
      return thrown;
    }
    /*END-SPLASH-FN*/

    /* A drop speeding up from rest. Air drag is the larger of (a) drag on a sphere, Cd = 24/Re (1 + 0.158 Re^(2/3)) (Fuchs, as used by Ji et al. 2023),
       and (b) quadratic drag scaled so the drop settles at its measured full speed vt. (a) governs while the drop is slow and round, (b) once it flattens. */
    function spawnDrip(x,y,z,D){ if(R.n>=RMAX){st.dropped++;return;} const i=R.n++; R.x[i]=x;R.y[i]=y;R.z[i]=z;R.v[i]=0;R.vt[i]=vTerm(D);R.d[i]=D;R.k[i]=1; }
    function shedTo(d,V){ d.pool+=V; const vd=vol(ROOF_DRIP); while(d.pool>=vd&&d.dripPts.length){ d.pool-=vd; d.st.drips++; const p=d.dripPts[(rand()*d.dripPts.length)|0]; spawnDrip(p[0],p[1]-0.002,p[2],ROOF_DRIP); } }
    function leafTake(q,V){ if(!q.tip){st.stemflow+=V;return;} q.pool+=V; const vd=vol(LEAF_DRIP); while(q.pool>=vd){ q.pool-=vd; st.leafDrips++; spawnDrip(q.tip[0],q.tip[1]-0.002,q.tip[2],LEAF_DRIP); } }
    /* record how far a droplet travelled and how high it rose above its launch point */
    function rec(i){ const b=Math.min(HB-1,Math.floor(Math.hypot(S.tx[i],S.tz[i])/0.02)), h=Math.min(HB-1,Math.floor(Math.max(0,S.ym[i]-S.oy[i])/0.01)); const m=S.w[i]*vol(S.d[i]); st.hDist[b]+=S.w[i]; st.hDistV[b]+=m; st.hRise[h]+=S.w[i]; if(S.tx[i]<0)st.downVol+=m; else st.upVol+=m; const r=Math.hypot(S.tx[i],S.tz[i]); if(r>st.maxTravel)st.maxTravel=r; }
    function killR(i){const l=--R.n; R.x[i]=R.x[l];R.y[i]=R.y[l];R.z[i]=R.z[l];R.v[i]=R.v[l];R.vt[i]=R.vt[l];R.d[i]=R.d[l];R.k[i]=R.k[l];}
    function killS(i){const l=--S.n; S.x[i]=S.x[l];S.y[i]=S.y[l];S.z[i]=S.z[l];S.vx[i]=S.vx[l];S.vy[i]=S.vy[l];S.vz[i]=S.vz[l];S.d[i]=S.d[l];S.w[i]=S.w[l];S.tx[i]=S.tx[l];S.tz[i]=S.tz[l];S.oy[i]=S.oy[l];S.ym[i]=S.ym[l];S.g[i]=S.g[l];}

    function step(dt){
      st.t+=dt;
      if(P.source==='rain'){ acc+=dsd.rate*dt;
        while(acc>=1){ acc-=1; if(R.n>=RMAX){st.dropped++;continue;}
          const D=sampleD(), v=vTerm(D), i=R.n++; R.x[i]=rand()-.5; R.z[i]=rand()-.5; R.y[i]=TOP-rand()*v*dt; R.v[i]=v; R.vt[i]=v; R.d[i]=D; R.k[i]=0; st.rainVol+=vol(D); st.rainN++; } }
      else { acc+=P.dropRate*dt; const yT=(P.scene==='plate'||P.scene==='leaf')?YT:0;
        while(acc>=1){ acc-=1; if(R.n>=RMAX){st.dropped++;continue;}
          const D=P.dropD, vt=vTerm(D), i=R.n++, rr=P.dropSpread*Math.sqrt(rand()), aa=2*Math.PI*rand();
          R.x[i]=rr*Math.cos(aa); R.z[i]=rr*Math.sin(aa); R.y[i]=yT+(P.dropV>0?0.005:P.dropTerm?0.5:P.dropH); R.v[i]=P.dropV>0?P.dropV:P.dropTerm?vt:0; R.vt[i]=P.dropV>0?Math.max(vt,P.dropV):vt; R.d[i]=D; R.k[i]=2; st.rainVol+=vol(D); st.rainN++; } }
      const w=P.wind;
      for(let i=R.n-1;i>=0;i--){
        const kk=R.k[i], drip=kk===1, x0=R.x[i],y0=R.y[i],z0=R.z[i];
        /* quadratic air drag scaled so the drop settles at its terminal speed: dv/dt = g (1 - (v/vt)^2), solved exactly over the step */
        let v=R.v[i]; const vt=R.vt[i]; if(v<vt){ const v2=fallStep(v,vt,R.d[i],dt); v=0.5*(v+v2); R.v[i]=v2; }
        const x1=kk===0?x0+w*dt:x0, y1=y0-v*dt;
        const t=cast(x0,y0,z0,x1,y1,z0);
        if(t>=0){ const D=R.d[i], V=vol(D), role=hitFront?T.front[t]:T.back[t];
          if(role===LEAF){ const q=patches[T.owner[t]]; if(drip)st.dripLeaf+=V; else {st.rainLeaf+=V; st.leafHits++;}
            st.impN++; st.impV+=R.v[i];
            leafTake(q,V-splash(hx,hy,hz,fnx,fny,fnz,D,kk===0?w:0,-R.v[i],0,LEAF)); }
          else if(role===PLATE){ st.impN++; st.impV+=R.v[i]; st.rainLeaf+=V; splash(hx,hy,hz,fnx,fny,fnz,D,kk===0?w:0,-R.v[i],0,PLATE); }
          else { const d=devices[T.owner[t]]; if(drip)st.dripDev+=V; else st.rainDev+=V;
            if(role===COLLECT){ if(drip)d.st.dripCol+=V; else {d.st.rainCol+=V;d.st.rainColN++;} }
            else if(role===SHED){ d.st.shed+=V; shedTo(d,V); }
            else d.st.wall+=V; }
          killR(i); continue; }
        if(y1<=0){ if(drip)st.dripGround+=vol(R.d[i]); else {st.rainGround+=vol(R.d[i]); if(P.scene==='none'){st.impN++;st.impV+=R.v[i];}} killR(i); continue; }
        R.x[i]=wrap?(x1>0.5?x1-1:(x1<-0.5?x1+1:x1)):x1; R.y[i]=y1;
      }
      const H=Math.max(0.02,canopyTop);
      for(let i=S.n-1;i>=0;i--){
        const x0=S.x[i],y0=S.y[i],z0=S.z[i], d=S.d[i]*1e-3;
        const ua=w*Math.min(1,Math.max(0.1,y0/H));
        let vx=S.vx[i],vy=S.vy[i],vz=S.vz[i];
        const rx=vx-ua, vr=Math.sqrt(rx*rx+vy*vy+vz*vz)+1e-9;
        const kd=dragK(vr,d,dt), f=1/(1+kd);
        vx=(vx+kd*ua)*f; vy=(vy-G*dt)*f; vz=vz*f;
        let x1=x0+vx*dt, y1=y0+vy*dt, z1=z0+vz*dt;
        const t=cast(x0,y0,z0,x1,y1,z1);
        if(t>=0){ const role=hitFront?T.front[t]:T.back[t];
          const W=S.w[i];
          if(role===LEAF||role===PLATE){ st.spLeaf+=W; if(!S.g[i]){ S.g[i]=1; st.hDist0[Math.min(HB-1,Math.floor(Math.hypot(S.tx[i]+hx-x0,S.tz[i]+hz-z0)/0.02))]+=W; } rec(i); killS(i); continue; }
          const dv=devices[T.owner[t]], V=vol(S.d[i])*W;
          if(role===COLLECT&&T.part[t]===12&&rand()>Math.min(1,(0.6+S.d[i])/2)){ /* passes between the 0.6 mm strings, which sit 2 mm apart */ }
          else if(role===COLLECT){
            if(dv.stick>=1||rand()<dv.stick){ if(T.part[t]>=10){dv.st.podN[T.part[t]-10]+=W;dv.st.podV[T.part[t]-10]+=V;} if(T.part[t]===1){dv.st.spRoofN+=W;dv.st.spRoofVol+=V;} else {dv.st.spCupN+=W;dv.st.spCupVol+=V;} if(S.d[i]>=0.2)dv.st.spBigN+=W; st.spCaught+=W; st.spCaughtVol+=V; killS(i); continue; }
            const dn=vx*fnx+vy*fny+vz*fnz; vx=(vx-2*dn*fnx)*0.4; vy=(vy-2*dn*fny)*0.4; vz=(vz-2*dn*fnz)*0.4; dv.st.spBounce+=W;
            x1=hx+fnx*0.001; y1=hy+fny*0.001; z1=hz+fnz*0.001;
          } else { if(role===SHED)shedTo(dv,V); dv.st.spLostN+=W; st.spDevLost+=W; killS(i); continue; }
        }
        S.tx[i]+=x1-x0; S.tz[i]+=z1-z0; if(y1>S.ym[i])S.ym[i]=y1;
        if(!S.g[i]&&vy<0&&y1<=S.oy[i]){ S.g[i]=1; st.hDist0[Math.min(HB-1,Math.floor(Math.hypot(S.tx[i],S.tz[i])/0.02))]+=S.w[i]; } /* distance when the droplet is back at the height it left from */
        if(y1<=0){ st.spGround+=S.w[i]; rec(i); killS(i); continue; }
        if(wrap){ S.x[i]=x1>0.5?x1-1:(x1<-0.5?x1+1:x1); S.z[i]=z1>0.5?z1-1:(z1<-0.5?z1+1:z1); } else { S.x[i]=x1; S.z[i]=z1; } S.y[i]=y1;
        S.vx[i]=vx; S.vy[i]=vy; S.vz[i]=vz;
      }
    }
    function addDevice(o){ const d=Object.assign({x:0,z:0,h:0.1,cupR:0.03,roofR:0,gap:0.04,stick:1,pool:0,dripPts:[]},o); d.st=devStats(); devices.push(d); return d; }
    buildDSD(); resetStats();
    return {P,R,S,st,dsd,devices,TOP,SPL,YT,HB,fallStep,step,reset,resetStats,buildDSD,buildCanopy,applyDevices:rebuild,addDevice,vTerm,
      get T(){return T;}, get patches(){return patches;}, get lai(){return lai;}, get canopyTop(){return canopyTop;}};
  }
/* Published measurements used by the checks and plots. Needs: nothing. No model code in this file.
   Each table says where it comes from and how it was obtained (typed from a table, or read off a figure). */
  /* Ji et al. 2023 (arXiv 2304.01477), Fig. 3: speed (m/s) of drops of diameter JI_D (mm) after falling JI_H (m) from rest.
     Read off the figure, about +-0.02 m/s. JI[row = height][column = diameter]. */
  const JI_D=[0.70,0.93,1.08,1.50,2.30,2.74,3.40,4.00], JI_H=[0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0],
    JI=[[1.20,1.26,1.28,1.40,1.37,1.36,1.40,1.38],[1.73,1.80,1.85,1.88,1.93,1.91,1.98,1.97],[2.00,2.07,2.17,2.20,2.33,2.35,2.41,2.41],[2.19,2.35,2.42,2.53,2.66,2.72,2.76,2.76],[2.29,2.53,2.63,2.80,2.96,3.03,3.06,3.06],[2.37,2.70,2.82,3.03,3.20,3.29,3.33,3.37],[2.55,2.94,3.11,3.40,3.67,3.74,3.79,3.83],[2.63,3.10,3.32,3.69,4.00,4.10,4.18,4.18]];
  const JIS='Ji et al. 2023, Fig. 3 (read off the figure, ± 0.02 m/s)', MI='Mihara, J. Agric. Meteorol. 5(1), Table 1',
    MIH=[[4.94,11.5,8.78],[4.88,11.5,8.86],[4.16,11.5,8.56],[3.50,11.5,8.16],[3.00,7.5,7.27],[2.70,7.5,7.05],[2.66,7.5,6.93]];
  /* Stow & Stainer 1977, Table 6: 4 mm drop at 4.0 m/s on the medium-rough plate under a water film.
     [film depth mm, droplets per impact, mean droplet diameter um]. Table 7: droplets per impact on the rough plate, same depths. */
  const T6=[[0.03,205,140],[0.06,656,182],[0.11,615,268],[0.22,465,241],[0.45,384,240]], T7=[385,538,465,372,300];
  /* Gunn & Kinzer 1949 full falling speeds, [diameter mm, m/s], as quoted in secondary sources (the paper itself was not read). */
  const GK_V=[[0.5,2.06],[1,4.03],[3,8.06],[4,8.83]];
  /* Gregory, Guthrie & Bunce 1959, Table 5: droplets per impact on glass under water films 0.1, 0.5, 1.0 mm deep.
     [drop diameter mm, impact speed m/s (their Table 3), height of fall m, [counts]]. null = unreadable in the scanned copy. */
  const GREG_N=[[2.0,5.8,2.9,[309,172,175]],[2.9,6.2,2.9,[828,563,487]],[3.8,6.4,2.9,[1470,993,817]],[4.9,6.8,2.9,[4110,null,1760]],[3.0,7.7,7.4,[1180,1020,1030]],[4.0,8.4,7.4,[4830,3020,2040]],[5.0,8.7,7.4,[5260,3580,2160]]];
/* Checks against published measurements. Each entry runs its own short simulation with fixed settings. Needs: 00 to 04.
   role: set = this measurement was used to set a model constant; test = independent of the constants; ref = a different situation, comparison only. */
  /* ---------- checks against published work: each runs its own short simulation with fixed settings ---------- */
  function runCase(o,nDrops){ const s=createSim(); Object.assign(s.P,{source:'drops',dropRate:100},o); s.buildDSD(); s.buildCanopy();
    let g=0; while(s.st.rainN<nDrops&&g++<2e5)s.step(0.002); s.P.dropRate=0; g=0; while((s.R.n||s.S.n)&&g++<5000)s.step(0.002); return s; }
  function runRain(o,secs){ const s=createSim(); Object.assign(s.P,{scene:'plants',source:'rain',nPlants:0},o); s.buildDSD(); s.buildCanopy(); const n=Math.round(secs/0.004); for(let i=0;i<n;i++)s.step(0.004); return s; }
  function pctl(h,wid,q){ let tot=0; for(let i=0;i<h.length;i++)tot+=h[i]; if(!tot)return 0; let c=0; for(let i=0;i<h.length;i++){ if(c+h[i]>=q*tot)return (i+(q*tot-c)/h[i])*wid; c+=h[i]; } return h.length*wid; }
  const near=(m,r,tol)=>Math.abs(m-r)<=tol*r, f=(v,n)=>v.toFixed(n);
  const plate=(D,V,tilt)=>runCase({scene:'plate',tilt:tilt||0,dropD:D,dropV:V,dropSpread:0.005},150);
  const SS='Stow & Stainer 1977', checks=[];
  /* speed after falling H metres from rest, using the same fall law the simulation steps with */
  const frac=(h,wid,r)=>{ let tot=0,c=0; for(let i=0;i<h.length;i++){tot+=h[i]; if((i+1)*wid<=r+1e-9)c+=h[i];} return tot?c/tot:0; };
  /* role: 'set' = this measurement was used to set a model constant; 'test' = independent of the model's constants; 'ref' = a different situation, shown for comparison only */
  checks.push({role:'test',stage:'1 Falling drop',name:'Full falling speed of 0.5, 1, 3 and 4 mm drops',published:'2.06, 4.03, 8.06, 8.83 m/s',source:'Gunn & Kinzer 1949, as quoted in secondary sources (not read directly)',
    run(){ const D=GK_V.map(r=>r[0]), G=GK_V.map(r=>r[1]), m=D.map(vTerm); return {model:m.map(v=>f(v,2)).join(', ')+' m/s',pass:m.every((v,i)=>near(v,G[i],0.03))}; }});
  [[3.42,4.36],[1.77,3.79],[1.12,3.29],[0.85,2.72]].forEach(([D,V])=>checks.push({role:'test',stage:'1 Falling drop',name:'Speed of a '+D+' mm drop after falling 1.2 m from rest',published:f(V,2)+' m/s measured',source:'Baire et al. 2022, Tables 3–4',
    run(){ const s=runCase({scene:'none',dropD:D,dropH:1.2},60), v=s.st.impV/s.st.impN; return {model:f(v,2)+' m/s',pass:near(v,V,0.1)}; }}));
  [[0,3],[3,6],[6,8]].forEach(([a,b])=>checks.push({role:'test',stage:'1 Falling drop',name:'Speed after falling 0.2 to 1.0 m from rest, '+JI_D[a]+' to '+JI_D[b-1]+' mm drops ('+(b-a)*7+' points)',published:'1.7 to 4.2 m/s measured',source:JIS+'. The air-drag formula in the model is the one this paper recommends',
    run(){ let w=0; for(let i=1;i<8;i++)for(let j=a;j<b;j++)w=Math.max(w,Math.abs(fallFrom(JI_D[j],JI_H[i])-JI[i][j])/JI[i][j]); return {model:'largest difference '+f(100*w,1)+' %',pass:w<=0.1}; }}));
  checks.push({role:'test',stage:'1 Falling drop',name:'Speed of 2.7 to 4.9 mm drops after falling 7 to 12 m in a stairwell (7 drops)',published:'6.9 to 8.9 m/s measured',source:MI,
    run(){ let w=0; MIH.forEach(([D,H,V])=>{w=Math.max(w,Math.abs(fallFrom(D,H)-V)/V);}); return {model:'largest difference '+f(100*w,1)+' %',pass:w<=0.1}; }});
  [[2.5,10,7.7,'Steiner et al. 2022 (± 6%)'],[5.22,19.4,9.39,'Parmentier et al. 2019 (one drop in a cave)']].forEach(([D,H,V,src])=>checks.push({role:'test',stage:'1 Falling drop',name:'Speed of a '+D+' mm drop after falling '+H+' m',published:f(V,2)+' m/s measured',source:src,
    run(){ const v=fallFrom(D,H); return {model:f(v,2)+' m/s',pass:near(v,V,0.1)}; }}));
  checks.push({role:'test',stage:'1 Falling drop',name:'Rain depth delivered in 10 s at 20 mm/h',published:'0.056 mm (20 mm/h × 10 s)',source:'Mass balance',
    run(){ const s=runRain({scene:'none',rain:20},10), d=s.st.rainVol/1e6; return {model:f(d,3)+' mm',pass:near(d,20*s.st.t/3600,0.05)}; }});
  [[2.8,147],[4.0,332],[5.8,768],[8.4,1999]].forEach(([V,N])=>checks.push({role:'set',stage:'2 Flat surface',name:'Droplets per impact, 4 mm drop at '+V+' m/s',published:String(N),source:SS+', Table 3',
    run(){ const s=plate(4,V), n=s.st.spN/s.st.splImp; return {model:f(n,0),pass:near(n,N,0.35)}; }}));
  [[2.2,4.0,68,SS+', Table 4'],[3.0,4.0,136,SS+', Table 4'],[2.5,4.8,110,'Levin & Hobbs 1971, as quoted by '+SS]].forEach(([D,V,N,src])=>checks.push({role:'test',stage:'2 Flat surface',name:'Droplets per impact, '+D+' mm drop at '+f(V,1)+' m/s',published:String(N),source:src,
    run(){ const s=plate(D,V), n=s.st.spN/s.st.splImp; return {model:f(n,0),pass:near(n,N,0.35)}; }}));
  checks.push({role:'test',stage:'2 Flat surface',name:'Droplets per impact, 4 mm drop at 2.0 m/s (close to the speed where splashing starts)',published:'27',source:SS+', as tabulated by Stow & Hadfield 1980, Table 5',
    run(){ const s=plate(4,2).st, n=s.spN/s.splImp; return {model:f(n,0),pass:near(n,27,0.35)}; }});
  const wet=(D,V,finish,film,n)=>runCase({scene:'plate',dropD:D,dropV:V,dropSpread:0.005,finish,film},n||100).st, per=s=>s.spN/s.splImp;
  checks.push({role:'set',stage:'2 Flat surface',name:'Surface finish: droplets per impact, 4 mm drop at 4.6 m/s on dry metal (smooth, medium-rough, rough plate)',published:'about 7, 552, 793',source:SS+', quoted by Stow & Hadfield 1980. The two finish factors are these ratios',
    run(){ const m=[0,1,2].map(k=>per(wet(4,4.6,k,0))); return {model:m.map(v=>f(v,0)).join(', '),pass:near(m[1],552,0.35)&&near(m[2],793,0.35)&&m[0]<20}; }});
  checks.push({role:'set',stage:'2 Flat surface',name:'Water film on the medium-rough plate: droplets per impact, 4 mm drop at 4.0 m/s, film 0.03 to 0.45 mm deep',published:T6.map(r=>r[1]).join(', ')+' (332 dry)',source:SS+', Table 6. The film table in the model is these ratios',
    run(){ const m=T6.map(r=>per(wet(4,4,1,r[0]))); return {model:m.map(v=>f(v,0)).join(', '),pass:m.every((v,i)=>near(v,T6[i][1],0.2))}; }});
  checks.push({role:'set',stage:'2 Flat surface',name:'Water film on the medium-rough plate: mean droplet diameter, same impacts',published:T6.map(r=>r[2]).join(', ')+' µm (195 dry)',source:SS+', Table 6',
    run(){ const m=T6.map(r=>{const s=wet(4,4,1,r[0]);return 1000*s.spD/s.spN;}); return {model:m.map(v=>f(v,0)).join(', ')+' µm',pass:m.every((v,i)=>near(v,T6[i][2],0.2))}; }});
  checks.push({role:'set',stage:'2 Flat surface',name:'Water film on the rough plate: droplets per impact, 4 mm drop at 4.0 m/s, film 0.03 to 0.45 mm deep',published:T7.join(', '),source:SS+', Table 7. One wet-rough factor was set on the average of these five',
    run(){ const m=T6.map(r=>per(wet(4,4,2,r[0]))); return {model:m.map(v=>f(v,0)).join(', '),pass:m.every((v,i)=>near(v,T7[i],0.35))}; }});
  checks.push({role:'set',stage:'2 Flat surface',name:'Water film on the smooth plate: droplets per impact, 4 mm drop at 4.0 m/s, film 0.45 mm deep',published:'351',source:SS+', Table 8',
    run(){ const m=per(wet(4,4,0,0.45)); return {model:f(m,0),pass:near(m,351,0.2)}; }});
  [[4.0,195],[7.2,151]].forEach(([V,M])=>checks.push({role:'set',stage:'2 Flat surface',name:'Mean droplet diameter, 4 mm drop at '+V+' m/s',published:M+' µm',source:SS+', Table 3',
    run(){ const s=plate(4,V), m=1000*s.st.spD/s.st.spN; return {model:f(m,0)+' µm',pass:near(m,M,0.2)}; }}));
  checks.push({role:'set',stage:'2 Flat surface',name:'Farthest droplets, 4 mm drop at 4.0 m/s (999 in 1,000 land within)',published:'about 70 cm maximum range',source:SS+', range figures',
    run(){ const s=runCase({scene:'plate',dropD:4,dropV:4,dropSpread:0.005},300), r=pctl(s.st.hDist,0.02,0.999); return {model:f(r*100,0)+' cm',pass:near(r,0.7,0.3)}; }});
  const GR='Gregory, Guthrie & Bunce 1959', gcache={}, greg=(D,V)=>gcache[D+'_'+V]||(gcache[D+'_'+V]=runCase({scene:'plate',dropD:D,dropV:V,dropSpread:0.003},150).st);
  [[2.9,6.2,[4,9,20],'2.9 m'],[3.8,6.4,[4,9,20],'2.9 m'],[4.0,8.4,[5,12,36],'7.4 m'],[5.0,8.7,[5,10,35],'7.4 m']].forEach(([D,V,T,H])=>checks.push({role:'set',stage:'2 Flat surface',name:'Distance within which 16%, 50% and 84% of droplets land, '+D+' mm drop falling '+H+' ('+V+' m/s), model on its dry-plate setting',published:T.join(', ')+' cm (all droplets, glass under a 0.1 mm water film)',source:GR+', Table 9. The way launch speed grows with impact speed was chosen to follow this table',
    run(){ const h=greg(D,V).hDist0, m=[0.16,0.5,0.84].map(q=>100*pctl(h,0.02,q)); return {model:m.map(v=>f(v,0)).join(', ')+' cm',pass:near(m[1],T[1],0.25)&&near(m[2],T[2],0.25)}; }}));
  checks.push({role:'ref',stage:'2 Flat surface',name:'Same distances with the model set to smooth glass under a 0.1 mm film, 4 mm drop falling 7.4 m (8.4 m/s)',published:'5, 12, 36 cm for all droplets (median size 62 µm); 9, 30, 48 cm for the droplets that carried spores (median size 210 µm)',source:GR+', Tables 7 and 9. The model makes no droplets under 30 µm, so its droplets are closer to the spore-carrying ones',
    run(){ const s=wet(4,8.4,0,0.1,150), m=[0.16,0.5,0.84].map(q=>100*pctl(s.hDist0,0.02,q)); return {model:m.map(v=>f(v,0)).join(', ')+' cm (mean droplet size '+f(1000*s.spD/s.spN,0)+' µm)',pass:null}; }});
  GREG_N.forEach(([D,V,H,N])=>checks.push({role:'test',stage:'2 Flat surface',name:'Droplets per impact on glass under water films 0.1, 0.5 and 1.0 mm deep, '+D+' mm drop falling '+H+' m ('+V+' m/s)',published:N.map(v=>v===null?'(unreadable in the scan)':v).join(', '),source:GR+', Table 5. Model set to a smooth surface with the same film; none of these numbers were used to set it',
    run(){ const m=[0.1,0.5,1].map(t=>per(wet(D,V,0,t,60))); let r=0,k=0; m.forEach((v,i)=>{if(N[i]){r+=v/N[i];k++;}}); r/=k; return {model:m.map(v=>f(v,0)).join(', ')+' (on average '+f(100*(r-1),0)+' %)',pass:Math.abs(r-1)<=0.35}; }}));
  checks.push({role:'ref',stage:'2 Flat surface',name:'Share of drop volume thrown, 4 mm drop at 4.0 m/s',published:'8.5% derived from Stow & Stainer; 16% on a wetted plate',source:SS+'; Qian et al. 2022, Eq. 12',
    run(){ const s=plate(4,4); return {model:f(100*s.st.spVol/s.st.rainLeaf,1)+' %',pass:null}; }});
  checks.push({role:'ref',stage:'2 Flat surface',name:'Droplets landing within 10 cm and within 20 cm, 5 mm drop at full speed',published:'76% and 90% (splash off citrus fruit)',source:'Perryman et al. 2014',
    run(){ const s=runCase({scene:'plate',dropD:5,dropTerm:true,dropSpread:0.005},150).st; return {model:f(100*frac(s.hDist,0.02,0.1),0)+' % and '+f(100*frac(s.hDist,0.02,0.2),0)+' %',pass:null}; }});
  [[15,'60–75% on soil'],[30,'89–100% on soil']].forEach(([t,p])=>checks.push({role:'ref',stage:'3 Tilted surface',name:'Splash volume thrown downslope at '+t+'° tilt (4.2 mm drop, 5 m/s)',published:p,source:'Beczek et al. 2022 (soil, not a rigid plate)',
    run(){ const s=plate(4.2,5,t), d=s.st.downVol/(s.st.downVol+s.st.upVol); return {model:f(100*d,0)+' %',pass:null}; }}));
  checks.push({role:'test',stage:'3 Tilted surface',name:'Droplets per impact fall as tilt rises (0° to 60°)',published:'splash weakens with the normal impact speed',source:'Mundo et al. 1995 criterion, as quoted by Dorr et al. 2015',
    run(){ const a=plate(4,5,0).st, b=plate(4,5,60).st, n0=a.spN/a.splImp, n1=b.spN/b.splImp; return {model:f(n0,0)+' → '+f(n1,0),pass:n1<n0}; }});
  checks.push({role:'test',stage:'4 One leaf',name:'Upward reach of droplets, 4.8 mm drop at 6.0 m/s (99 in 100 stay below)',published:'10–20 cm',source:'Gilet & Bourouiba 2015 (other leaf species)',
    run(){ const s=runCase({scene:'leaf',tilt:0,dropD:4.8,dropV:6.04,dropSpread:0.003},300), r=pctl(s.st.hRise,0.01,0.99); return {model:f(r*100,0)+' cm',pass:r>=0.08&&r<=0.24}; }});
  let plot=null; const getPlot=()=>plot||(plot=runRain({leaves:7,density:200,rain:20},8));
  checks.push({role:'ref',stage:'5 Wheat plants',name:'Share of rain landing on leaves, whole plot with 7 leaves',published:'1 − exp(−0.65 × leaf area index)',source:'OpenAlea alep model (a model convention, not a measurement)',
    run(){ const s=getPlot(), st=s.st, m=st.rainLeaf/(st.rainGround+st.rainLeaf+st.rainDev), r=1-Math.exp(-0.65*s.lai); return {model:f(100*m,0)+' % (formula gives '+f(100*r,0)+' %)',pass:null}; }});
  checks.push({role:'test',stage:'5 Wheat plants',name:'Share of rain thrown back as splash, whole plot at 20 mm/h',published:'0.6–6.3% (strawberry plots)',source:'Madden, Yang & Wilson 1996 (abstract)',
    run(){ const st=getPlot().st, m=100*st.spVol/st.rainVol; return {model:f(m,1)+' %',pass:m>=0.6&&m<=6.3}; }});
  checks.push({role:'test',stage:'5 Wheat plants',name:'Droplets rising more than 30 cm above where they were thrown',published:'hardly any spores caught above 30 cm',source:'Vidal et al. 2017, Fig. 4',
    run(){ const h=getPlot().st.hRise, m=1-frac(h,0.01,0.3); return {model:f(100*m,2)+' %',pass:m<0.01}; }});
  [[0.5,0.23],[0.9,0.52]].forEach(([q,r])=>checks.push({role:'test',stage:'5 Wheat plants',name:(q===0.5?'Half':'Nine tenths')+' of splash volume lands within',published:f(r*100,0)+' cm (disease spread measured in a wheat field)',source:'Karisto et al. 2023, Table 2',
    run(){ const st=getPlot().st, m=pctl(st.hDistV,0.02,q), n=pctl(st.hDist,0.02,q); return {model:f(m*100,0)+' cm by volume ('+f(n*100,0)+' cm by droplet count)',pass:near(m,r,0.5)}; }}));
/* Virtual experiments: sweeps that the model runs for the plots on the page, with the published points drawn on them. Needs: 00 to 05. */
  /* ---------- virtual experiments: one sweep per plot, run by the model, drawn against published points or formulas ---------- */
  const experiments=[];
  const cum=(h,wid,rmax)=>{ let tot=0,c=0; for(let i=0;i<h.length;i++)tot+=h[i]; const out=[[0,0]]; for(let i=0;i<h.length&&(i+1)*wid<=rmax+1e-9;i++){c+=h[i];out.push([(i+1)*wid*100,tot?100*c/tot:0]);} return out; };
  const seq=(a,b,s)=>{const o=[];for(let x=a;x<=b+1e-9;x+=s)o.push(+x.toFixed(4));return o;};
  const GK='Gunn & Kinzer 1949 (quoted in secondary sources)', BA='Baire et al. 2022';
  experiments.push({stage:'fall',title:'Full falling speed against drop size',x:'Drop diameter (mm)',y:'Full falling speed (m/s)',
    about:'Each drop size is released and allowed to reach its steady speed. The four published speeds were not used to build the model.',
    series:[{label:'Model',jobs:[()=>seq(0.5,6,0.25).map(D=>[D,vTerm(D)])]}],
    points:[[0.5,2.06],[1,4.03],[3,8.06],[4,8.83]].map(([x,y])=>({x,y,s:0,role:'test',label:GK}))});
  experiments.push({stage:'fall',title:'Arrival speed against release height, short falls',x:'Release height (m)',y:'Speed at the floor (m/s)',
    about:'Drops are released from rest, as in a bench test. The 24 measured points are high-speed camera readings. The model takes its air-drag formula from the same paper, so this is a weaker test than a fully separate source. The dashed line is a drop with no air drag.',
    series:[7,3,0].map(j=>({label:JI_D[j]+' mm drop',jobs:[()=>seq(0.05,1.2,0.05).map(H=>[H,fallFrom(JI_D[j],H)])]})),
    curves:[{label:'No air drag',pts:seq(0.02,1.2,0.02).map(H=>[H,Math.sqrt(2*9.81*H)])}],
    points:[7,3,0].flatMap((j,s)=>JI_H.map((H,i)=>({x:H,y:JI[i][j],s,role:'test',label:JIS})))});
  experiments.push({stage:'fall',title:'Arrival speed after a 1.2 m fall, second source',x:'Drop diameter (mm)',y:'Speed after 1.2 m (m/s)',yMin:0,
    about:'A separate set of measurements at one height. The model agrees for the large drop and runs fast for the small ones. This source and the one above disagree with each other for drops near 1 mm.',
    series:[{label:'Model',jobs:[()=>seq(0.6,4,0.1).map(D=>[D,fallFrom(D,1.2)])]}],
    points:[[3.42,4.36],[1.77,3.79],[1.12,3.29],[0.85,2.72]].map(([x,y])=>({x,y,s:0,role:'test',label:BA+', Tables 3–4'}))});
  experiments.push({stage:'fall',title:'Arrival speed after long falls',x:'Drop diameter (mm)',y:'Speed at the floor (m/s)',
    about:'Drops released in a stairwell and timed on film. Fall distances were given as 7 to 8 m and 11 to 12 m; the model uses the middle of each.',
    series:[{label:'Model, 11.5 m fall',jobs:[()=>seq(3.3,5,0.1).map(D=>[D,fallFrom(D,11.5)])]},{label:'Model, 7.5 m fall',jobs:[()=>seq(2.5,3.2,0.1).map(D=>[D,fallFrom(D,7.5)])]}],
    points:MIH.map(([x,H,y])=>({x,y,s:H>10?0:1,role:'test',label:MI}))});
  experiments.push({stage:'flat',title:'Splash droplets per impact against impact speed',x:'Impact speed (m/s)',y:'Droplets per impact',yLog:true,
    about:'Single drops hit a level rigid plate at a set speed. The lines and the round points are for one surface: a dry, medium-rough metal plate. The hollow points were used to set the model, so agreement there proves nothing; the filled points are independent. The two hollow points away from the lines are the same 4 mm drop on a smooth and on a rough dry plate; the surface-finish setting reproduces them because its two factors were set on them.',
    series:[[4,[2,2.8,3.5,4,5,5.8,7,8.4]],[3,[2,3,4,5,6]],[2.2,[2,3,4,5,6]]].map(([D,Vs])=>({label:D+' mm drop',jobs:Vs.map(V=>()=>{const s=plate(D,V).st;return s.splImp&&s.spN?[[V,s.spN/s.splImp]]:[];})})),
    points:[[2.8,147],[4.0,332],[5.8,768],[8.4,1999]].map(([x,y])=>({x,y,s:0,role:'set',label:SS+', Table 3'})).concat([{x:2,y:27,s:0,role:'test',label:SS+', in Stow & Hadfield 1980, Table 5'},{x:4.6,y:7,s:-1,role:'set',label:'Smooth dry plate, '+SS,mrun:()=>per(wet(4,4.6,0,0))},{x:4.6,y:793,s:-1,role:'set',label:'Rough dry plate, '+SS,mrun:()=>per(wet(4,4.6,2,0))},{x:4,y:136,s:1,role:'test',label:SS+', Table 4'},{x:4,y:68,s:2,role:'test',label:SS+', Table 4'},{x:4.8,y:110,s:-1,role:'test',label:'2.5 mm drop, Levin & Hobbs 1971 (quoted by '+SS+')',mrun:()=>{const s=plate(2.5,4.8).st;return s.spN/s.splImp;}}])});
  const T6x=[0.03,0.06,0.11,0.22,0.45], filmJob=k=>[0,0.03,0.06,0.11,0.22,0.45].map(t=>()=>{const s=wet(4,4,k,t);return [[t,per(s)]];});
  experiments.push({stage:'flat',title:'Splash droplets per impact against water film depth',x:'Depth of water film on the plate (mm)',y:'Droplets per impact',yMin:0,
    about:'A 4 mm drop hits at 4.0 m/s a plate carrying a water film. A film a few hundredths of a millimetre deep cuts the splash; one about 0.06 mm deep doubles it. Every point here was used to set the film table in the model, so this plot shows the table was entered correctly, not that it is right.',
    series:[{label:'Medium-rough plate',jobs:filmJob(1)},{label:'Rough plate',jobs:filmJob(2)}],
    points:[205,656,615,465,384].map((y,i)=>({x:T6x[i],y,s:0,role:'set',label:SS+', Table 6'})).concat([385,538,465,372,300].map((y,i)=>({x:T6x[i],y,s:1,role:'set',label:SS+', Table 7'})),[{x:0,y:332,s:0,role:'set',label:SS+', Table 3 (dry)'}])});
  const GC=[[2.0,5.8,309],[2.9,6.2,828],[3.8,6.4,1470],[4.9,6.8,4110]], GC2=[[3.0,7.7,1180],[4.0,8.4,4830],[5.0,8.7,5260]];
  experiments.push({stage:'flat',title:'Wet glass: droplets per impact against drop size',x:'Drop diameter (mm)',y:'Droplets per impact',yLog:true,
    about:'An independent test of the surface settings. Drops fall 2.9 m or 7.4 m onto glass under a 0.1 mm water film (Gregory and others, 1959). The model is set to a smooth surface with a 0.1 mm film; its constants come from a different laboratory, a metal plate and a slower impact. It lands within a factor of two, mostly on the low side. Gregory counted droplets down to about 15 µm, finer than the model makes.',
    series:[{label:'Falling 2.9 m',jobs:GC.map(([D,V])=>()=>[[D,per(wet(D,V,0,0.1,60))]])},{label:'Falling 7.4 m',jobs:GC2.map(([D,V])=>()=>[[D,per(wet(D,V,0,0.1,60))]])}],
    points:GC.map(([x,,y])=>({x,y,s:0,role:'test',label:GR+', Table 5'})).concat(GC2.map(([x,,y])=>({x,y,s:1,role:'test',label:GR+', Table 5'})))});
  experiments.push({stage:'flat',title:'How far the droplets land',x:'Distance from the impact point (cm)',y:'Share of droplets landing within this distance (%)',
    about:'150 drops hit the dry plate and every droplet is followed until it comes back down to plate level. The measurements are for drops falling 2.9 m and 7.4 m onto glass under a thin water film. They are hollow because the rule for how launch speed grows with impact speed was chosen to follow this table, so the agreement is not an independent test. With the model switched to wet glass its droplets are larger and travel about half as far again; see the comparison table at the foot of the page.',
    series:[{label:'3.8 mm drop at 6.4 m/s',jobs:[()=>cum(greg(3.8,6.4).hDist0,0.02,0.8)]},{label:'4 mm drop at 8.4 m/s',jobs:[()=>cum(greg(4,8.4).hDist0,0.02,0.8)]}],
    points:[[4,16],[9,50],[20,84]].map(([x,y])=>({x,y,s:0,role:'set',label:GR+', Table 9'})).concat([[5,16],[12,50],[36,84]].map(([x,y])=>({x,y,s:1,role:'set',label:GR+', Table 9'})))});
  const TL=[0,10,15,20,30,40,50,60];
  experiments.push({stage:'tilt',title:'Share of splash thrown downslope against tilt',x:'Tilt from level (degrees)',y:'Splash volume going downslope (%)',yMin:0,yMax:100,
    about:'A 4.2 mm drop hits the plate at 5 m/s at each tilt. No measurements on a rigid tilted plate could be read, so the bars are for bare soil and are a comparison only.',
    series:[{label:'Model, rigid plate',jobs:TL.map(t=>()=>{const s=plate(4.2,5,t).st;return [[t,100*s.downVol/(s.downVol+s.upVol)]];})}],
    bands:[{x:15,y0:60,y1:75,s:-1,role:'ref',label:'Soil, Beczek et al. 2022'},{x:30,y0:89,y1:100,s:-1,role:'ref',label:'Soil, Beczek et al. 2022'}]});
  experiments.push({stage:'tilt',title:'Splash droplets per impact against tilt',x:'Tilt from level (degrees)',y:'Droplets per impact',yMin:0,
    about:'A 4 mm drop hits the plate at 5 m/s. The dashed line is the count formula worked by hand with the speed at right angles to the plate. This checks the code, not the physics: no tilted-plate counts were available.',
    series:[{label:'Model run',jobs:TL.map(t=>()=>{const s=plate(4,5,t).st;return [[t,s.splImp?s.spN/s.splImp:0]];})}],
    curves:[{label:'Count formula by hand',pts:seq(0,60,2).map(t=>[t,Math.max(0,SPL.nV*Math.pow(5*Math.cos(t*Math.PI/180),2)-SPL.nB)])}]});
  experiments.push({stage:'leaf',title:'How high droplets rise against impact speed',x:'Impact speed (m/s)',y:'Height that 99 in 100 droplets stay below (cm)',yMin:0,
    about:'A 4.8 mm drop hits a level leaf. The bar is the range seen on leaves of other species; nothing comparable was found for wheat.',
    series:[{label:'Model, one leaf',jobs:[3,4,5,6.04,7,8].map(V=>()=>[[V,100*pctl(runCase({scene:'leaf',tilt:0,dropD:4.8,dropV:V,dropSpread:0.003},200).st.hRise,0.01,0.99)]])}],
    bands:[{x:6.04,y0:10,y1:20,s:-1,role:'test',label:'Other leaf species, Gilet & Bourouiba 2015'}]});
  experiments.push({stage:'leaf',title:'Splash droplets per hit against release height',x:'Release height (m)',y:'Droplets per hit',yMin:0,
    about:'These are the conditions of the planned bench test on a level leaf. There are no published wheat-leaf counts to plot: the bench test is what fills this plot in.',
    series:[4,2.5].map(D=>({label:D+' mm drop',jobs:[0.5,1,1.5,2].map(H=>()=>{const s=runCase({scene:'leaf',tilt:0,dropD:D,dropH:H,dropSpread:0.003},200).st;return [[H,s.splImp?s.spN/s.splImp:0]];})}))});
  experiments.push({stage:'wheat',title:'How far splash travels in a full plot',x:'Distance from where the droplet was thrown (cm)',y:'Share of splash volume landing within this distance (%)',
    about:'A full plot with seven leaves per stem under 20 mm/h rain. The points are the spread of disease measured in a wheat field, which includes more than one rain event.',
    series:[{label:'Model, whole plot',jobs:[()=>cum(getPlot().st.hDistV,0.02,0.8)]}],
    points:[{x:23,y:50,s:0,role:'test',label:'Karisto et al. 2023, Table 2'},{x:52,y:90,s:0,role:'test',label:'Karisto et al. 2023, Table 2'}]});
  experiments.push({stage:'wheat',title:'Rain caught by leaves against leaf area',x:'Leaf area index',y:'Rain landing on leaves (%)',yMin:0,
    about:'Whole plots from three to seven leaves per stem. The dashed line is a rule used in another crop model, not a measurement.',
    series:[{label:'Model, whole plot',jobs:[3,4,5,6,7].map(L=>()=>{const s=runRain({leaves:L,density:200,rain:20},4),st=s.st;return [[s.lai,100*st.rainLeaf/(st.rainGround+st.rainLeaf+st.rainDev)]];})}],
    curves:[{label:'1 − exp(−0.65 × leaf area index)',pts:seq(0,3,0.1).map(l=>[l,100*(1-Math.exp(-0.65*l))])}]});
  root.SplashCore={createSim,checks,experiments};
})(typeof window!=='undefined'?window:globalThis);
