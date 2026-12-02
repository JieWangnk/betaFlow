/* The full simulation: bookkeeping tests that must hold exactly whatever the physics constants are.   Run: node verify/4_sim.js */
const {load,ALL,table}=require('./load.js'); const M=load(ALL);
function run(o,T){ const s=M.createSim(); Object.assign(s.P,o); s.buildDSD(); s.buildCanopy(); s.reset&&0; let t=0; while(t<T){s.step(0.002);t+=0.002;} return s; }
let s=run({scene:'none',source:'rain',rain:20},10);
table('Rain delivered',['quantity','expected','simulation'],[['rain depth in 10 s at 20 mm/h (mm)',(20*s.st.t/3600).toFixed(4),(s.st.rainVol/1e6).toFixed(4)]]);
s=M.createSim(); Object.assign(s.P,{scene:'plate',source:'drops',dropD:4,dropV:4,dropRate:100,dropSpread:0.005}); s.buildDSD(); s.buildCanopy(); let g=0; while(s.st.rainN<200&&g++<2e5)s.step(0.002);
const per=s.st.spN/s.st.splImp, f=M.splashCount(4,4,1,0);
table('The simulation throws what the formula says',['quantity','formula','simulation'],[['droplets per impact, 4 mm at 4 m/s',f.toFixed(0),per.toFixed(0)],['volume thrown as share of drop (%), must be under '+(100*M.SPL.volFrac),'-',(100*s.st.spVol/s.st.rainLeaf).toFixed(1)]]);
console.log('\nSame seed, same result: '+(()=>{const a=M.checks[3].run().model,b=M.checks[3].run().model;return a===b?'yes ('+a+')':'NO';})());
