/* STAGES 2-4. What an impact throws: how many droplets, how big, how fast, at what angle, and the effect of surface finish and water film.
   Needs: 00_constants. These are plain formulas with no simulation state, so each can be checked by hand. */
    /*SPLASH-PARAMS*/
  /* Splash inputs, with the equation numbers of the papers they come from.
     Stow & Stainer 1977 (J. Meteorol. Soc. Japan 55:518), rigid dry rough flat target:
       count N = (26 V^2 - 63) (R/2)^3  (R drop radius mm, V impact speed m/s). The bracket is their Eq. 3, fitted to 4 mm drops;
       scaling the whole of it with drop volume, rather than only the first term as in their Eq. 8, reproduces their Table 4 for smaller drops.
       No droplets below 1.5 mm diameter (their abstract: drops under 0.75 mm radius do not splash at full falling speed).
       droplet diameter log-normal, ln d[um] ~ Normal(mu, sigma), mu = 5.3 - 0.05 V (Eq. 9), sigma = 0.3 V^0.22 (Eq. 10)
     Qian, Zhu & Xu 2022 (Exp. Therm. Fluid Sci. 131:110518), water drops on a wetted plate:
       launch speed log-normal, width 0.4 (Eq. 18), median Us/Up = uScale * uA * (We/Re^0.5)^uB, We and Re on drop diameter.
       Qian's own fit is uA = 1.7, uB = -0.25. Two constants are refitted here and are NOT independent of the data named:
         uScale*uA is set so the farthest droplets of a 4 mm drop at 4 m/s reach about 70 cm (Stow & Stainer's maximum range);
         uB = +0.1 is set so the median and 84% landing distances match the average of Gregory, Guthrie & Bunce 1959, Table 9
         (21 conditions). With Qian's -0.25 the landing distance did not grow with impact speed, which Gregory's data contradict.
       launch angle above the surface: quartiles 14 and 47 degrees, maximum about 70 (Fig. 11)
     On a tilted surface V is the component of impact velocity normal to the surface (Mundo et al. 1995 criterion),
     and droplets keep the drop's along-surface velocity (tang = 1, an assumption). */
  const SPL={nV:26, nB:63, dCut:1.5, uScale:0.7, nSim:40, muA:5.3, muB:0.05, sgA:0.3, sgB:0.22, dMin:0.03, dMax:1.5, volFrac:0.5, uA:0.859, uB:0.1, uW:0.4, elMax:70, elPow:1.5, tang:1, leafN:1, leafV:1, weLeaf:50};
  const MU_W=1.0e-3;
  /* Surface finish and water film, all from Stow & Stainer 1977 for a 4 mm drop (these numbers SET the model):
       dry plate at 4.6 m/s: 7 droplets on a smooth plate, 552 medium-rough, 793 rough  -> count factors 0.013, 1, 1.44
       water film on the medium-rough plate at 4 m/s (Table 6): N = 205, 656, 615, 465, 384 at t = 0.03, 0.06, 0.11, 0.22, 0.45 mm
         against 332 dry -> FILM_N; mean droplet diameter 140, 182, 268, 241, 240 um against 195 dry -> FILM_D
       under a film the finish matters little: smooth 351 (Table 8) and rough about 0.78 of medium-rough (Table 7) -> FINISH_WET
       beyond 0.45 mm the count is taken to fall to half its 0.1 mm value at 1 mm, the ratio in Gregory et al. 1959, Table 5.
     Assumption: the same factors apply at every impact speed and drop size. finish: 0 smooth, 1 medium-rough, 2 rough. film in mm. */
  const FINISH_DRY=[0.013,1,1.44], FINISH_WET=[0.91,1,0.78];
  const FILM_N=[[0,1],[0.03,0.62],[0.06,1.98],[0.11,1.85],[0.22,1.40],[0.45,1.16],[1.0,0.93]];
  const FILM_D=[[0,1],[0.03,0.72],[0.06,0.93],[0.11,1.37],[0.22,1.24],[0.45,1.23],[1.0,1.23]];
  function lerpTab(T,x){ if(x<=T[0][0])return T[0][1]; for(let i=1;i<T.length;i++)if(x<=T[i][0]){const t=(x-T[i-1][0])/(T[i][0]-T[i-1][0]);return T[i-1][1]+t*(T[i][1]-T[i-1][1]);} return T[T.length-1][1]; }
  function surfaceCount(finish,film){ const b=Math.min(1,film/0.05); return (FINISH_DRY[finish]*(1-b)+FINISH_WET[finish]*b)*lerpTab(FILM_N,film); }
  /* mean number of splash droplets for a drop of diameter D (mm) hitting at normal speed vn (m/s) */
  function splashCount(D,vn,finish,film){ if(D<SPL.dCut)return 0; const R=D/2; return Math.max(0,(SPL.nV*vn*vn-SPL.nB)*R*R*R/8*surfaceCount(finish,film)); }
  /* log-normal droplet size: ln d[um] ~ Normal(mu, sg) */
  function splashSize(vn,film){ return {mu:SPL.muA-SPL.muB*vn+Math.log(lerpTab(FILM_D,film)), sg:SPL.sgA*Math.pow(vn,SPL.sgB)}; }
  /* median launch speed of the droplets, m/s */
  function launchSpeed(D,vn){ const We=RHO_W*vn*vn*D*1e-3/SIG, Re=RHO_W*vn*D*1e-3/MU_W; return SPL.uScale*SPL.uA*Math.pow(We/Math.sqrt(Re),SPL.uB)*vn; }
  /* launch angle above the surface, radians, for a uniform random u in 0..1 */
  function launchAngle(u){ return SPL.elMax*(1-Math.pow(1-u,1/SPL.elPow))*Math.PI/180; }
  /*END-SPLASH-PARAMS*/
