/* Physical constants, grid sizes, surface roles and a seeded random number generator. Needs: nothing.
   Units everywhere: lengths in metres, drop diameters in mm, volumes in mm3 (= microlitres), speeds in m/s. */
  const G=9.81, RHO_A=1.2, MU=1.8e-5, RHO_W=1000, SIG=0.072, TOP=1.0;
  const NX=40, NY=28, CS=0.025;
  const LEAF=0, COLLECT=1, SHED=2, WALL=3, PLATE=4;
  const YT=0.15; /* height of the test plate or test leaf above the floor */
  const LEAF_DRIP=4, ROOF_DRIP=5;
  function rng(seed){let a=seed>>>0;return function(){a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;};}
  const vol=D=>Math.PI/6*D*D*D;
