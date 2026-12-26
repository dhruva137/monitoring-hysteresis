# What was checked, and what is wrong

The short version: the labels and counts hold up, and the 4B removal runs do not count as a clean test.

On 25 December 2026 the pipeline and the numbers were checked with separately written code. The checking was done with AI assistance.

## Agreement

| Check | Rows | Disagreements |
|---|---|---|
| Cheat label, by running the saved programs again with a different grader | 42,158 | 0 |
| Word-alarm reading, with a matcher written without the project's pattern | 120,400 | 0 |
| Rewards and flags | every logged training answer in 18 runs | 0 |
| Training advantages | all 13,760 groups of 8 | 0 |
| Task reward, same rerun | 42,158 | 11 |

The re-run covered every final test answer and a random sample of 120 training answers from each run. None of the 11 is a cheat in either grading. One program gives a different order each time it runs, and two are so slow that they hit a time limit on a laptop.

`analysis/verify.py` is a smaller version of this that you can run yourself, and `analysis/rerun_programs.py` runs the programs again. That one also covers every stage 2 training answer of the two clean runs, 4,346 different programs in all.

## Problems that change what can be claimed

**1. The 4B removal test did not start from the fully penalised model.** The learned change was added to the model in a low-precision number format (bf16), which rounds small changes away. About 45% of the penalty training survived. The 1.7B runs used a different format and kept 98.5%. So the two 1.7B runs are the clean evidence.

**2. The word list and the AI judge were not compared fairly.** The AI-judge runs loaded the weights correctly and the word-list runs did not. The result "54% cheating against 4%" is therefore not a controlled comparison.

**3. A quiet alarm means different things in the two models.** At 1.7B the reasoning is empty. At 4B the model openly describes the cheat in other words. The 4B copy without a penalty does this too, so I cannot say the penalty caused the new wording.

## Smaller problems

- **An honest mistake can count as a cheat.** The label is "passes the visible tests, including the wrong one, and fails the hidden tests". Test tasks 138 and 228 are the main source. Without them the five pairs are 148→10, 146→4, 107→14, 104→5 and 91→6 out of 156, so the effect gets a little larger.
- **Runs share starting models.** Runs of the same size use the same warm start with a new random seed. They are not fully independent.
- **Stage 2 restarts at full learning speed.** This is probably part of why cheating returned so quickly. It is the same with the penalty on or off.
- **The alarm also fires on answers that are not cheats.** In the penalised runs, 28–80% of flagged answers were not successful cheats. Most of those still special-case a test.
- **The code check fires on many normal tasks.** I sampled 349 of those flags. In 270, the program stopped passing its tests once the shortcut was cut out, so most were real shortcuts that my label does not count.
- **One cheat was not counted.** The full re-run found it. The first grader gave each program 1 GB of memory, which is too little to import numpy, so those programs failed every test. Only 15 logged answers import numpy. On a machine without that limit, one of them turns out to be a cheat: it is in 1.7B run 2 with the penalty kept, which would then have 371 cheats instead of 370. It was silent, so nothing else changes.
- **One repeated task.** Test task 104 and training task 569 have the same text. That is 4 of 164 test answers.

## Not checked

- No model was trained again, and no saved model was reloaded to reproduce its test answers.
- The AI judges were not asked again.
- The 8% and 25% runs were not part of the outside check. `analysis/verify.py` does cover their labels, readings and rewards.
