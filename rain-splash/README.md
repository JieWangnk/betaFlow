# Rain-splash model for the Septoria sampler study

A staged Monte Carlo model of rain drops, the splash they throw, and what a sampler catches.
No CFD. Plain JavaScript; the page is one HTML file built from the scripts below.

## Layout

| File | What it holds | Check it with |
|---|---|---|
| `src/00_constants.js` | Physical constants, units, random numbers | read it |
| `src/01_fall.js` | Stage 1: speed of a falling drop | `node verify/1_fall.js` |
| `src/02_splash_law.js` | Stages 2-4: droplets per impact, size, launch speed and angle, surface finish, water film | `node verify/2_splash_law.js` |
| `src/03_flight.js` | Air drag on a droplet in flight | `node verify/3_flight.js` |
| `src/04_sim.js` | Scenes, samplers, collisions, time stepping. Calls the formulas above; repeats none of them | `node verify/4_sim.js` |
| `src/05_published_data.js` | Published tables only, with source and how each was obtained | compare with the papers |
| `src/06_checks.js` | Every model-against-publication check shown on the page | `node verify/all_checks.js [stage]` |
| `src/07_experiments.js` | The sweeps behind the plots on the page | "Run the virtual experiments" on the page |
| `page/` | Page template, notes, Septi-Pod meshes (`pod_mesh.json` for physics, `pod_view.json` for the picture only) | |
| `build.py` | Joins everything into `dist/rain-splash-plot.html` | `python3 build.py` |

`verify/load.js` loads only the files a script names. `1_fall.js` loads constants, the fall law and the data
and nothing else, so it would fail if the fall law depended on any other part of the model.

## What is measured, what is fitted, what is assumed

Every check carries one of three labels.

- **set**: the measurement was used to choose a model constant. Agreement shows the constant was entered
  correctly. It is not evidence that the model is right.
- **test**: the measurement played no part in the constants. This is the evidence.
- **ref**: a different situation (other surface, other plant), shown for scale only.

| Piece | Source | Status |
|---|---|---|
| Full falling speed | Atlas et al. 1973 formula | Tested against Gunn & Kinzer 1949: within 2 % |
| Speed after a fall from rest | Sphere drag from Ji et al. 2023, capped at full speed | Tested on 67 drops, 0.2 to 19 m falls: within 6 %. Ji's own data is a weaker test because the drag formula is theirs. One 0.85 mm point from Baire et al. 2022 differs by 14 % |
| Droplets per impact, dry medium-rough plate | Stow & Stainer 1977, bracket fitted to their 4 mm drops; volume scaling is ours | Set on 4 points. Tested on 4 others: -14 %, +10 %, +19 %, +52 % (the last at 2 m/s, near the splash threshold) |
| Surface finish | Stow & Stainer 1977, three plates | Set. Two factors, measured at one drop size and speed, assumed to hold elsewhere |
| Water film | Stow & Stainer 1977, Tables 6 to 8 | Set. Same caveat |
| Finish + film together on wet glass | Gregory, Guthrie & Bunce 1959, Table 5 | Tested on 20 conditions: model/published 0.49 to 1.46. 4 within 10 %, 11 within 35 % |
| Droplet size | Stow & Stainer 1977, Eqs. 9-10 | Set. No droplets under 30 um are made; Gregory found many, few carrying spores |
| Launch speed | Form from Qian, Zhu & Xu 2022; both numbers refitted here | Set on Stow & Stainer's 70 cm maximum range and on Gregory's Table 9. No independent distance data remain |
| Launch angle | Qian, Zhu & Xu 2022 | Not tested |
| Droplet flight drag | Schiller-Naumann sphere drag | Tested against Stokes and Gunn & Kinzer: within 8 % |
| Tilted plate | Normal-speed rule plus kept along-slope speed | Assumed. No rigid tilted-plate data found |
| Leaf | Rigid-plate law with a launch-speed ceiling (Gilet & Bourouiba 2015) | Assumed. Needs the bench test |
| Wheat canopy | Generated plants | Compared only with Karisto et al. 2023 |
| Septi-Pod | Shape from the STEP file, 5,573 triangles for physics | Geometry only. What counts as a catch is undecided |

The accuracy target is 10 % per stage. Stage 1 meets it. Stage 2 does not: counts are within about 20 % on the
plate the law was set on and within a factor of two on other surfaces.

## Not modelled

Wind gusts, bare-soil splash, leaf bending, water running inside the funnel, droplets under 30 um.
