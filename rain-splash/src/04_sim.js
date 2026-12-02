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
