# Sysid fit: right_20261129_203105_valid260.npz (right arm)

Loop: median period 2.00 ms, 0.0% ticks late. 

**Log was aborted:** tracking error 0.251 rad > 0.25 in move_to_pose1

Pendant payload in log: 0.0

## Fitted parameters

| joint | armature | frictionloss (static) | fc_res (moving) | UR cancels | damping (residual viscous) |
|---|---|---|---|---|---|
| shoulder_pan | 1.429 | 7.14 | 6.34 | 11 % | 0.00 |
| shoulder_lift | 2.466 | 6.86 | 5.41 | 21 % | 0.00 |
| elbow | 1.601 | 7.04 | 6.68 | 5 % | 14.88 |
| wrist_1 | 0.050 | 1.85 | 1.78 | 4 % | 0.01 |
| wrist_2 | 0.212 | 0.05 | 0.00 | 100 % | 0.00 |
| wrist_3 | 0.212 | 0.05 | 0.00 | 100 % | 0.00 |

delay_steps = 4 (x 2 ms), payload residual = -0.322 kg (holds say -1.104 kg)

## Validation on held-out test E

**nominal (current sim)**

**fitted**

## Step response, largest step at pose 0 (rise 10-90 % s / overshoot / final error deg)

| joint | real | fitted sim | nominal sim |
|---|---|---|---|
| shoulder_pan | 0.282 / 0.000 / -0.242 | nan / 0.000 / -0.339 | 0.192 / 0.140 / +0.386 |
| shoulder_lift | nan / 0.000 / -1.202 | nan / 0.000 / -0.919 | 0.202 / 0.422 / +1.166 |
| elbow | nan / 0.000 / -1.279 | nan / 0.000 / -1.336 | 0.176 / 0.307 / +0.830 |
| wrist_1 | nan / 0.000 / -0.817 | nan / 0.000 / -0.681 | 0.208 / 0.000 / -0.011 |

fit time 178 s