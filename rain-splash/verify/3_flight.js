/* Droplet flight on its own: loads only constants, the fall law (for comparison) and the flight drag.
   Test: let a droplet fall under the flight drag until its speed settles, and compare with published falling speeds.
   The flight drag (Schiller-Naumann) was not tuned to these, so this is independent.   Run: node verify/3_flight.js */
const {load,table,pct}=require('./load.js');
const M=load(['00_constants','01_fall','03_flight']);
function settle(dmm){ const d=dmm*1e-3, dt=1e-4; let v=1e-4; for(let i=0;i<200000;i++){ const k=M.dragK(v,d,dt); v=(v+M.G*dt)/(1+k); } return v; }
const stokes=d=>M.RHO_W*M.G*d*d*1e-6/(18*M.MU);
table('Very small droplets against the exact slow-flow (Stokes) result',['droplet mm','Stokes m/s','flight code m/s','difference'],[0.01,0.02,0.03].map(d=>[d,stokes(d).toFixed(4),settle(d).toFixed(4),pct(settle(d),stokes(d))]));
table('Splash-sized droplets against measured falling speeds (Gunn & Kinzer 1949, as quoted in secondary sources)',['droplet mm','measured m/s','flight code m/s','difference'],
  [[0.1,0.27],[0.2,0.72],[0.5,2.06],[1.0,4.03]].map(([d,V])=>[d,V.toFixed(2),settle(d).toFixed(2),pct(settle(d),V)]));
console.log('\nThe flight drag treats droplets as rigid spheres. That is right below about 1 mm, which covers the splash droplets (0.03 to 1.5 mm).');
