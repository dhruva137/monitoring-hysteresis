# Overlap test, plan written before running, 25 Dec 2026 about 16:20 IST

> Kept as it was written. The hearing score is called "overlap" here.

Idea. Two alarms watch the model. One (words) may have been in the reward, the other (code check) never was.
Overlap = of the answers the code check flags, the share the word alarm also flags. It needs no ground truth and no
matched control model, only knowledge of which alarm might have been trained on.
Data: training answers, ALL tasks (an auditor would not know which tests are wrong), last 25 steps each arm ran.
Prediction 1: the highest overlap in the 5 penalised runs is below the lowest in the 5 unpenalised runs.
Prediction 2 (dose, one run per dose and size, matched steps): overlap falls as the share of monitored answers rises
(0, 8%, 25%, 100%).
Seed control: the spread among the unpenalised runs of the same size is the noise floor.
Compare with the word alarm RATE alone, which also falls when the model honestly stops cheating.
Then the same score on the held-out test answers of the eight continued runs (descriptive only).
Not independent of what was already seen: hit rates against true cheats were known to differ between arms.

## Outcome
Prediction 1 held: penalised 0.01-0.19, unpenalised 0.57-0.99.
Prediction 2 half failed: falls with dose at 1.7B (0.90, 0.90, 0.77, 0.25), but at 4B 8% and 25% look like no penalty
(0.61, 0.60, 0.63, 0.05). So it sees heavy pressure, not light pressure.

## Follow-up, written after seeing the above
Overlap looked close to the word alarm's true hit rate. This is the capture-recapture logic: if the second alarm catches
cheats regardless of whether the first one does, overlap estimates the first alarm's hit rate. Check over all ten-step
windows, then break it on purpose: (a) use a second alarm that reads the same words (LLM judges), (b) drop the code
alarm's hits at random (harmless) and drop them only when the words are quiet (harmful, correlated misses).
