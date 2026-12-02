/* Every check on the page, run from the command line.   Run: node verify/all_checks.js [stage number]
   set = used to set a constant (agreement proves only that it was entered correctly); test = independent; ref = different situation. */
const {load,ALL}=require('./load.js'); const M=load(ALL), only=process.argv[2], t={};
M.checks.forEach(c=>{ if(only&&c.stage[0]!==only)return; const r=c.run(), v=r.pass===null?'compare':r.pass?'ok':'DIFFERS'; const k=c.role+' '+v; t[k]=(t[k]||0)+1;
  console.log('['+c.role.padEnd(4)+' '+v.padEnd(7)+'] '+c.stage+' | '+c.name+'\n      published: '+c.published+'\n      model:     '+r.model+'\n      source:    '+c.source); });
console.log(t);
