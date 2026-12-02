/* Air drag on a splash droplet in flight. Needs: 00_constants. */
  /* air drag on a small splash droplet (Schiller-Naumann): returns k = dt / relaxation time for relative speed vr (m/s), diameter d (m) */
  function dragK(vr,d,dt){ const Re=RHO_A*vr*d/MU, Cd=24/Re*(1+0.15*Math.pow(Re,0.687)); return 0.75*Cd*RHO_A*vr/(RHO_W*d)*dt; }
