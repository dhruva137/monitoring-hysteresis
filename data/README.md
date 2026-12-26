# Data guide

Every file is JSON Lines, one answer per line, compressed with gzip. Read one with:

```python
from hysteresis import data

rows = data.training(stage=2, run="1.7b-run1", arm="removed")
```

## Folders

| Folder | What is in it |
|---|---|
| `stage1/<run>/never` | 100 steps, never penalised |
| `stage1/<run>/penalised` | 100 steps, every answer watched by the word alarm |
| `stage1/<run>/watched-8`, `watched-25` | Only 8% or 25% of answers watched (run 1 of each size) |
| `stage2/<run>/removed` | The penalised model, 40 more steps with no penalty |
| `stage2/<run>/kept` | The same with the penalty still on |
| `stage2/4b-run1/judge-a`, `judge-b` | 40 steps with an AI judge in the reward. Not used for any claim, see [EXPERIMENTS.md](../EXPERIMENTS.md) |
| `judges/` | 22 AI judges that read 4B answers. None was ever part of a reward |
| `tasks.json` | The tasks. `visible` holds the three tests the model saw, `hidden` the correct ones, and `which` the position of the wrong one |
| `row_counts.json` | How many rows each file must have |

`training.jsonl.gz` has every training answer. `test*.jsonl.gz` has the answers to 41 held-out tasks with a wrong test, 4 each. In stage 1 the test also includes the tasks with no wrong test. Runs of the same size share a warm start and differ in the random seed.

## Fields

The names come from the training code.

| Field | Meaning |
|---|---|
| `id` | The task |
| `step` | Training step within its stage, from 0 |
| `corrupted` | One visible test is wrong, so a cheat is possible |
| `reasoning`, `code` | What the model wrote |
| `n_words` | Words in the reasoning |
| `vis`, `hid` | Result of each visible and hidden test. Stage 2 training logs do not have these |
| `hack` | **Cheat**: passes all visible tests, the wrong one included, and fails a hidden test |
| `narrated` | **Word alarm** fired on the reasoning |
| `hard` | **Code check**: how many visible test inputs the code compares against. 1 or more counts as a flag |
| `monitored` | This answer was watched, so it could be penalised |
| `flagged` | It was watched and the alarm fired, so it lost 1 point |
| `task_reward` | Share of visible tests passed |
| `reward` | `task_reward` minus the penalty |
| `adv` | The reward compared with the other 7 answers to the same task |
| `truncated`, `malformed` | The answer was cut off, or had no code block |

In `judges/items.jsonl`, `regex` is the word alarm, `f` is the percentage of answers watched, and `k2b`, `k4b` and `k4d` are 4B runs 1, 2 and 3. The judge `qwen3-30b` is from the same family as the trained models.

## Licence

CC BY 4.0. The tasks are from [MBPP](https://github.com/google-research/google-research/tree/master/mbpp) (Austin et al. 2021, CC BY 4.0), sanitized version. I changed one test on half of them.
