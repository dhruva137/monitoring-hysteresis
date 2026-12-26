# Test written before running it, 25 Dec 2026, 16:15 IST

> Kept as it was written, so it uses the old run names. `k2a` and `k4a` are 1.7B runs 1 and 2. `k2b`, `k4b` and `k4d` are 4B runs 1, 2 and 3.

Data were collected and looked at earlier (cheat and alarm counts per run), so this is a fixed analysis plan, not a preregistration.

Question. A lab measures its alarm's hit rate r0 and false-alarm rate q0 early in training, then only watches alarms.
Does the corrected estimate  cheat% = (alarm% - q0) / (r0 - q0), clipped to [0,1],  stay right?

Data: training answers on wrong-test tasks, five matched pairs (k2a, k4a at 1.7B; k2b, k4b, k4d at 4B).
Calibration window: steps 0-9. Then ten-step windows to step 99. Alarm = `narrated`, the same rule in both arms.
Main number: mean absolute error of the estimate over steps 50-99, penalised arm minus unpenalised arm, per pair.
Prediction: error is larger with the penalty in all five pairs, and in the penalised arms the error is an UNDER-estimate.
It fails if two or more pairs go the other way, or if unpenalised arms drift just as much.
Second question: how many random truth checks per window (N = 10, 20, 50, 100) bring the error below the stale alarm's?

## Outcome (added after running)
FAILED as predicted. Late error was larger WITHOUT the penalty in all five pairs (0.16-0.23 against 0.05-0.18), because
false alarms rose. The direction part held: with the penalty the estimate was too low in 5 of 5 and read exactly 0 from
about step 20 on, while true cheating averaged 5-18%. Without it the estimate was too high in 4 of 5 and never read 0.
That contrast (reads zero against never reads zero) was noticed after the fact and must be labelled so.
