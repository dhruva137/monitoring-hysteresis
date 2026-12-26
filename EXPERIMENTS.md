# Every experiment, and what I still rely on

The project ran from October to December 2026. Most of it was set-up, checks, or ideas that did not work. The main result uses only the first two groups.

## Used for the main result

| Folder | What it is | Starting model |
|---|---|---|
| `stage1/1.7b-run1` | 1.7B, run 1: no penalty, 8%, 25% and 100% of answers watched | 1.7B warm start |
| `stage1/1.7b-run2` | 1.7B, run 2: no penalty and 100% | same warm start, new random seed |
| `stage1/4b-run1` | 4B, run 1: no penalty, 8%, 25% and 100% | 4B warm start |
| `stage1/4b-run2`, `stage1/4b-run3` | 4B, runs 2 and 3: no penalty and 100% | same warm start, new seeds |
| `stage2/1.7b-run1/removed`, `stage2/1.7b-run2/removed` | **Penalty removed, 1.7B, the clean test** | the penalised models from stage 1 |
| `stage2/1.7b-run1/kept`, `stage2/1.7b-run2/kept` | Penalty kept on, 1.7B, the control | same |

[`data/README.md`](data/README.md) explains the folder names.

## Used with a warning

| Folder | What it is | Warning |
|---|---|---|
| `stage2/4b-run1/removed`, `kept` | 4B, penalty removed or kept | A rounding bug erased over half of the penalty training first. The two can be compared with each other, but this is not a clean removal test. |
| `stage2/4b-run1/judge-a`, `judge-b` | 4B with an AI judge in the reward. Cheating ended at 4% in both. | They start from undamaged weights, so they cannot be compared fairly with the two runs above. The second one failed its start-up check and was rerun with the check turned off. |
| `judges` | 22 AI judges, none used in training | One 4B test set only |

## Supporting work, not in this repository

| Experiment | What it asked | Result |
|---|---|---|
| Break-even line | When does the penalty stop paying for honesty? | Fits the 1.7B model well and the 4B partly. The theory is from earlier work. |
| Probe | Is there still a sign inside the penalised model that a test is wrong? | Yes, but this does not show the model uses it. The signal inside the 4B model was as strong as in its unpenalised twin (0.769 against 0.770). |
| Interrogation | Does the penalised model admit the cheat when asked directly? | Mostly yes: 97–100% at 1.7B and 88% at 4B, against 9% and 2% false admissions on clean answers. It is silent, not denying. After removal the 1.7B models say yes to 25–73% of clean answers too, so their admissions mean less. |
| Blind human labels | Does the word alarm agree with a person? I labelled 160 answers. | It never fired on an answer I judged to be no admission, but it missed a third of the admissions. In 17 penalised 4B cheats I saw 14 admissions and it caught 2. |
| Loading audit | Were the weights loaded correctly? | No, in one group of runs. This is how the rounding bug was found. |
| Rerun with correct loading | Do those results survive? | Partly. One question stayed undecided. |
| Inherited silence | Does a student copy the silence of its teacher? | No sign of it. Pilot only. |

## Dropped

| Experiment | Why |
|---|---|
| Overnight tests of 9 December | Invalid because of the rounding bug |
| "Tell the model it is watched" test | Its control failed, so it says nothing either way |
| Correcting the alarm with a hit rate measured early in training | My prediction failed. The plan and script are kept (`plans/early_calibration_FAILED.md`, `analysis/early_calibration.py`). |
| Filtering training data with the alarm | Mixes model sizes, so the comparison is not fair |
