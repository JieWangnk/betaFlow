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
