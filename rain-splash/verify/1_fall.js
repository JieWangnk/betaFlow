/* STAGE 1 on its own: loads only constants, the fall law and the published tables. No simulation, no splash code.
   Run: node verify/1_fall.js */
const {load,table,pct,verdict}=require('./load.js');
const M=load(['00_constants','01_fall','05_published_data']);
let worst=0; const d=(m,p)=>{worst=Math.max(worst,Math.abs(m-p)/p*100);return pct(m,p);};
table('Full falling speed (model: Atlas 1973 formula; data: Gunn & Kinzer 1949, independent)',['drop mm','published m/s','model m/s','difference'],
  M.GK_V.map(([D,V])=>[D,V.toFixed(2),M.vTerm(D).toFixed(2),d(M.vTerm(D),V)]));
const rows=[]; for(let i=1;i<8;i++)for(let j=0;j<8;j++){const m=M.fallFrom(M.JI_D[j],M.JI_H[i]);rows.push([M.JI_D[j],M.JI_H[i],M.JI[i][j].toFixed(2),m.toFixed(2),d(m,M.JI[i][j])]);}
table('Speed after a short fall from rest (data: Ji et al. 2023, Fig. 3, read off the figure; the drag formula is the one that paper recommends, so a weaker test)',['drop mm','fall m','measured m/s','model m/s','difference'],rows);
table('Speed after a long fall (data: Mihara, stairwell, typed from Table 1; independent)',['drop mm','fall m','measured m/s','model m/s','difference'],
  M.MIH.map(([D,H,V])=>{const m=M.fallFrom(D,H);return [D,H,V.toFixed(2),m.toFixed(2),d(m,V)];}));
table('Single published drops (independent)',['source','drop mm','fall m','measured m/s','model m/s','difference'],
  [['Steiner 2022',2.5,10,7.7],['Parmentier 2019',5.22,19.4,9.39]].map(([s,D,H,V])=>{const m=M.fallFrom(D,H);return [s,D,H,V.toFixed(2),m.toFixed(2),d(m,V)];}));
verdict(worst,10);
let w2=0; table('Known miss, kept visible (Baire et al. 2022, 1.2 m fall). Their 0.85 mm point disagrees with Ji et al. at the same size.',['drop mm','measured m/s','model m/s','difference'],
  [[3.42,4.36],[1.77,3.79],[1.12,3.29],[0.85,2.72]].map(([D,V])=>{const m=M.fallFrom(D,1.2);w2=Math.max(w2,Math.abs(m-V)/V*100);return [D,V.toFixed(2),m.toFixed(2),pct(m,V)];}));
console.log('Largest difference in this table '+w2.toFixed(1)+' %');
