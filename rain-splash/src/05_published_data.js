/* Published measurements used by the checks and plots. Needs: nothing. No model code in this file.
   Each table says where it comes from and how it was obtained (typed from a table, or read off a figure). */
  /* Ji et al. 2023 (arXiv 2304.01477), Fig. 3: speed (m/s) of drops of diameter JI_D (mm) after falling JI_H (m) from rest.
     Read off the figure, about +-0.02 m/s. JI[row = height][column = diameter]. */
  const JI_D=[0.70,0.93,1.08,1.50,2.30,2.74,3.40,4.00], JI_H=[0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0],
    JI=[[1.20,1.26,1.28,1.40,1.37,1.36,1.40,1.38],[1.73,1.80,1.85,1.88,1.93,1.91,1.98,1.97],[2.00,2.07,2.17,2.20,2.33,2.35,2.41,2.41],[2.19,2.35,2.42,2.53,2.66,2.72,2.76,2.76],[2.29,2.53,2.63,2.80,2.96,3.03,3.06,3.06],[2.37,2.70,2.82,3.03,3.20,3.29,3.33,3.37],[2.55,2.94,3.11,3.40,3.67,3.74,3.79,3.83],[2.63,3.10,3.32,3.69,4.00,4.10,4.18,4.18]];
  const JIS='Ji et al. 2023, Fig. 3 (read off the figure, ± 0.02 m/s)', MI='Mihara, J. Agric. Meteorol. 5(1), Table 1',
    MIH=[[4.94,11.5,8.78],[4.88,11.5,8.86],[4.16,11.5,8.56],[3.50,11.5,8.16],[3.00,7.5,7.27],[2.70,7.5,7.05],[2.66,7.5,6.93]];
  /* Stow & Stainer 1977, Table 6: 4 mm drop at 4.0 m/s on the medium-rough plate under a water film.
     [film depth mm, droplets per impact, mean droplet diameter um]. Table 7: droplets per impact on the rough plate, same depths. */
  const T6=[[0.03,205,140],[0.06,656,182],[0.11,615,268],[0.22,465,241],[0.45,384,240]], T7=[385,538,465,372,300];
  /* Gunn & Kinzer 1949 full falling speeds, [diameter mm, m/s], as quoted in secondary sources (the paper itself was not read). */
  const GK_V=[[0.5,2.06],[1,4.03],[3,8.06],[4,8.83]];
  /* Gregory, Guthrie & Bunce 1959, Table 5: droplets per impact on glass under water films 0.1, 0.5, 1.0 mm deep.
     [drop diameter mm, impact speed m/s (their Table 3), height of fall m, [counts]]. null = unreadable in the scanned copy. */
  const GREG_N=[[2.0,5.8,2.9,[309,172,175]],[2.9,6.2,2.9,[828,563,487]],[3.8,6.4,2.9,[1470,993,817]],[4.9,6.8,2.9,[4110,null,1760]],[3.0,7.7,7.4,[1180,1020,1030]],[4.0,8.4,7.4,[4830,3020,2040]],[5.0,8.7,7.4,[5260,3580,2160]]];
