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
