/* Loads only the source files asked for, so each script can be checked on its own.
   load(['00_constants','01_fall']) fails with a ReferenceError if 01_fall secretly needed anything else. */
const fs=require('fs'), path=require('path');
const NAMES=['G','RHO_A','MU','RHO_W','SIG','vol','rng','vTerm','fallStep','fallFrom','dragK','SPL','FINISH_DRY','FINISH_WET','FILM_N','FILM_D','surfaceCount','splashCount','splashSize','launchSpeed','launchAngle','createSim','checks','experiments','JI_D','JI_H','JI','MIH','T6','T7','GK_V','GREG_N'];
exports.load=function(files,root){
  const src=files.map(f=>fs.readFileSync(path.join(__dirname,'..','src',f+'.js'),'utf8')).join('\n');
  const ret='return {'+NAMES.map(n=>n+':typeof '+n+"!=='undefined'?"+n+':undefined').join(',')+'};';
  return new Function('root',src+'\n'+ret)(root||{});
};
exports.ALL=['00_constants','01_fall','02_splash_law','03_flight','04_sim','05_published_data','06_checks','07_experiments'];
exports.table=function(title,head,rows){ console.log('\n'+title); const w=head.map((h,i)=>Math.max(h.length,...rows.map(r=>String(r[i]).length)));
  const line=r=>r.map((c,i)=>String(c).padEnd(w[i])).join('  '); console.log(line(head)); console.log(w.map(n=>'-'.repeat(n)).join('  ')); rows.forEach(r=>console.log(line(r))); };
exports.pct=(m,p)=>((m-p)/p*100>=0?'+':'')+((m-p)/p*100).toFixed(1)+' %';
exports.verdict=(worst,tol)=>console.log('\nLargest difference '+worst.toFixed(1)+' %. Target '+tol+' %: '+(worst<=tol?'MET':'NOT MET'));
