/* STAGE 2 formulas on their own: loads only constants, the splash law and the published tables. No simulation runs,
   so every number below can be reproduced with a calculator from the formula printed above it.
   Run: node verify/2_splash_law.js */
const {load,table,pct}=require('./load.js');
const M=load(['00_constants','02_splash_law','05_published_data']), S=M.SPL;
console.log('Droplets per impact  N = ('+S.nV+' V^2 - '+S.nB+') (R/2)^3 x finish x film      R = drop radius mm, V = impact speed m/s; none below '+S.dCut+' mm');
table('Dry medium-rough plate, 4 mm drop (Stow & Stainer 1977 Table 3). USED TO SET the two numbers in the bracket.',['V m/s','published','formula','difference'],
  [[2.8,147],[4.0,332],[5.8,768],[8.4,1999]].map(([V,N])=>[V,N,M.splashCount(4,V,1,0).toFixed(0),pct(M.splashCount(4,V,1,0),N)]));
table('Other drop sizes and one slow impact, same plate. INDEPENDENT of the constants.',['drop mm','V m/s','published','formula','difference','source'],
  [[2.2,4.0,68,'Stow & Stainer Table 4'],[3.0,4.0,136,'Stow & Stainer Table 4'],[2.5,4.8,110,'Levin & Hobbs 1971'],[4.0,2.0,27,'Stow & Hadfield 1980 Table 5']].map(([D,V,N,s])=>[D,V,N,M.splashCount(D,V,1,0).toFixed(0),pct(M.splashCount(D,V,1,0),N),s]));
table('Surface finish, dry, 4 mm at 4.6 m/s. USED TO SET the finish factors '+JSON.stringify(M.FINISH_DRY)+'.',['plate','published','formula'],
  ['smooth','medium-rough','rough'].map((n,k)=>[n,[7,552,793][k],M.splashCount(4,4.6,k,0).toFixed(0)]));
table('Water film on the medium-rough plate, 4 mm at 4.0 m/s (Table 6). USED TO SET the film table.',['film mm','published N','formula N','published mean size um','size factor x 195'],
  M.T6.map(([t,N,d])=>[t,N,M.splashCount(4,4,1,t).toFixed(0),d,(195*Math.exp(M.splashSize(4,t).mu-M.splashSize(4,0).mu)).toFixed(0)]));
table('Water film on the rough plate (Table 7). One factor ('+M.FINISH_WET[2]+') set on the average of the five.',['film mm','published N','formula N','difference'],
  M.T6.map(([t],i)=>[t,M.T7[i],M.splashCount(4,4,2,t).toFixed(0),pct(M.splashCount(4,4,2,t),M.T7[i])]));
const rows=[]; let lo=9,hi=0,n=0,in10=0,in35=0;
M.GREG_N.forEach(([D,V,H,N])=>[0.1,0.5,1].forEach((t,i)=>{ if(N[i]===null)return; const m=M.splashCount(D,V,0,t), r=m/N[i]; lo=Math.min(lo,r);hi=Math.max(hi,r);n++; if(Math.abs(r-1)<=0.1)in10++; if(Math.abs(r-1)<=0.35)in35++; rows.push([D,V,H,t,N[i],m.toFixed(0),pct(m,N[i])]); }));
table('Wet glass (Gregory, Guthrie & Bunce 1959 Table 5). INDEPENDENT: different laboratory, surface and speeds. Formula before the volume cap the simulation applies.',['drop mm','V m/s','fall m','film mm','published','formula','difference'],rows);
console.log('\n'+n+' conditions: model/published from '+lo.toFixed(2)+' to '+hi.toFixed(2)+'; '+in10+' within 10 %, '+in35+' within 35 %. Target 10 %: NOT MET.');
console.log('\nMedian droplet diameter  exp('+S.muA+' - '+S.muB+' V) um  -> at 4.0 m/s: '+Math.exp(M.splashSize(4,0).mu).toFixed(0)+' um median; published mean 195 um (mean of a log-normal is above its median)');
console.log('Launch speed  '+(S.uScale*S.uA).toFixed(2)+' (We/sqrt(Re))^'+S.uB+' x V  -> 4 mm at 4 m/s: '+M.launchSpeed(4,4).toFixed(2)+' m/s; at 8.4 m/s: '+M.launchSpeed(4,8.4).toFixed(2)+' m/s. Both numbers REFITTED here (see README).');
