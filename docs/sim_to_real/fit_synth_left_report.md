# Sysid fit: synth_left_py312.npz (left arm)

Loop: median period 2.00 ms, 0.0% ticks late. 

Pendant payload in log: 0.0

## Fitted parameters

| joint | armature | frictionloss (static) | fc_res (moving) | UR cancels | damping (residual viscous) |
|---|---|---|---|---|---|
| shoulder_pan | 2.567 | 5.08 | 1.53 | 70 % | 9.93 |
| shoulder_lift | 2.770 | 17.53 | 9.18 | 48 % | 2.83 |
| elbow | 2.536 | 5.77 | 1.13 | 80 % | 6.42 |
| wrist_1 | 0.277 | 3.12 | 1.25 | 60 % | 0.41 |
| wrist_2 | 0.276 | 1.25 | 0.37 | 70 % | 1.13 |
| wrist_3 | 0.274 | 2.99 | 1.49 | 50 % | 0.45 |

delay_steps = 3 (x 2 ms), payload residual = 0.206 kg (holds say 0.395 kg)

## Truth (synthetic log)

| joint | armature | frictionloss | fc_res | damping (res.) |
|---|---|---|---|---|
| shoulder_pan | 2.490 | 5.15 | 1.54 | 9.73 |
| shoulder_lift | 2.490 | 18.12 | 9.06 | 2.67 |
| elbow | 2.490 | 5.74 | 1.15 | 6.24 |
| wrist_1 | 0.276 | 3.14 | 1.25 | 0.38 |
| wrist_2 | 0.276 | 1.25 | 0.37 | 1.11 |
| wrist_3 | 0.276 | 2.98 | 1.49 | 0.42 |

delay_steps = 2, payload = 0.2 kg

## Validation on held-out test E

**nominal (current sim)**
- p0_valid_multisine: RMS(sim - real) deg [0.3039, 2.2519, 0.5125, 0.7608, 0.532, 0.7951], max [0.6233, 4.468, 1.2827, 1.0754, 0.8807, 0.9551]; real tracking RMS [0.8404, 2.2128, 1.0663, 1.2292, 1.3273, 1.1394]; flange path RMS 24.84 mm, max 51.67 mm
- p0_valid_zoh20hz: RMS(sim - real) deg [0.2718, 2.4313, 0.4887, 0.7946, 0.4747, 0.7428], max [0.5455, 4.296, 1.2586, 1.107, 0.8903, 0.9855]; real tracking RMS [0.8288, 2.2565, 0.7545, 1.3706, 0.8044, 1.0537]; flange path RMS 25.34 mm, max 43.00 mm

**fitted**
- p0_valid_multisine: RMS(sim - real) deg [0.0046, 0.0647, 0.0136, 0.0043, 0.0057, 0.002], max [0.0242, 0.5388, 0.0532, 0.0259, 0.0164, 0.009]; real tracking RMS [0.8404, 2.2128, 1.0663, 1.2292, 1.3273, 1.1394]; flange path RMS 0.65 mm, max 5.12 mm
- p0_valid_zoh20hz: RMS(sim - real) deg [0.0049, 0.04, 0.0132, 0.0043, 0.0065, 0.0022], max [0.0173, 0.2331, 0.0746, 0.0143, 0.0295, 0.0085]; real tracking RMS [0.8288, 2.2565, 0.7545, 1.3706, 0.8044, 1.0537]; flange path RMS 0.46 mm, max 2.44 mm

## Step response, largest step at pose 0 (rise 10-90 % s / overshoot / final error deg)

| joint | real | fitted sim | nominal sim |
|---|---|---|---|
| shoulder_pan | 0.300 / 0.000 / +0.000 | 0.298 / 0.000 / -0.005 | 0.248 / 0.028 / +0.156 |
| shoulder_lift | nan / 0.000 / -1.926 | nan / 0.000 / -1.944 | 0.242 / 0.206 / +1.112 |
| elbow | 0.308 / 0.020 / +0.113 | 0.306 / 0.018 / +0.104 | 0.234 / 0.130 / +0.661 |
| wrist_1 | 0.918 / 0.000 / -0.167 | 0.920 / 0.000 / -0.163 | 0.248 / 0.000 / -0.014 |
| wrist_2 | 0.364 / 0.000 / -0.100 | 0.364 / 0.000 / -0.095 | 0.288 / 0.000 / -0.023 |
| wrist_3 | 0.538 / 0.000 / -0.084 | 0.546 / 0.000 / -0.083 | 0.180 / 0.018 / -0.003 |

fit time 222 s