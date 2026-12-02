"""Assemble the single-file page from the source scripts.  Usage: python3 build.py"""
import os,glob
here=os.path.dirname(os.path.abspath(__file__))
src="".join(open(f).read() for f in sorted(glob.glob(os.path.join(here,"src","*.js"))))
core="(function(root){\n"+src+"  root.SplashCore={createSim,checks,experiments};\n})(typeof window!=='undefined'?window:globalThis);\n"
t=open(os.path.join(here,"page","template.html")).read()
for k in ("/*POD*/","/*PODVIEW*/","/*CORE*/","<!--NOTES-->"): assert t.count(k)==1,k
out=t.replace("/*POD*/",open(os.path.join(here,"page","pod_mesh.json")).read()).replace("/*PODVIEW*/",open(os.path.join(here,"page","pod_view.json")).read()).replace("/*CORE*/",core).replace("<!--NOTES-->",open(os.path.join(here,"page","notes.html")).read())
os.makedirs(os.path.join(here,"dist"),exist_ok=True)
open(os.path.join(here,"dist","rain-splash-plot.html"),"w").write(out); open(os.path.join(here,"dist","core.js"),"w").write(core)
print("built",len(out),"bytes")
