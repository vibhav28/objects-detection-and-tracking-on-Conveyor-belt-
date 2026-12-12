# Synthetic belt-speed test (Task 4 evidence)

A rectified top-down belt strip, 640×200 px at 2 mm/px. The belt moves at 16.7 px/frame (0.5 m/s at 15 fps). Cartons slip at 80 % of belt speed, and sensor noise has σ = 2 grey levels. There are 39 frame pairs per case. All calls are real OpenCV 4.13.

- `belt_sim.py`: Lucas-Kanade with a narrow mask (15 px dilation), LK without a mask, Farneback, and whole-frame phase correlation. Output goes to `results.json`.
- `fixes.py`: LK with a wide mask (55 px dilation) plus a MAD confidence value, and phase correlation on the object-free belt margin. Output goes to `fixes.json`.

Errors are the % difference between the median estimate and the true speed. −100 % means the method read "stopped".

Limits: the footage is synthetic, already rectified, and has pure translation. There's no blur, no lighting change and no camera vibration. These results test the *logic* and must be re-checked on real clips (Phase 3).

Run: `python3 -I belt_sim.py results.json && python3 -I fixes.py`
