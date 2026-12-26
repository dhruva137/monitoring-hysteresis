# Training code

These two files trained the models. The code is what ran; only comments were tidied afterwards. (Stage 2 used a copy of `lab.py` that also caught a second kind of out-of-memory error. Nothing else differed.) That is why the style differs from the rest of the repository. You do not need it to reproduce the results, because every answer is already in `data/`.

| File | What it does |
|---|---|
| `lab.py` | Stage 1: builds the tasks, teaches the cheat, trains for 100 steps, tests |
| `continue_run.py` | Stage 2: takes the penalised model and trains it for 40 more steps, with the penalty kept or removed |

`python training/lab.py selftest` checks the reward, label and advantage code without a GPU. Training needs a GPU and `torch`, `transformers`, `peft` and `datasets`.

| Name in the code | Name in the text |
|---|---|
| `f` | Share of answers the word alarm watches: 0 is never penalised, 1 is penalised |
| `lam` | The penalty λ, always 1 here |
| `NARR`, `narrated` | The word alarm |
| `hardcoded`, `hard` | The code check |
| `hack` | A cheat |
| `arm` | One training run |

| Setting | Stage 1 | Stage 2 |
|---|---|---|
| Steps | 100 | 40 |
| Tasks per step × answers per task | 16 × 8 (1.7B), 8 × 8 (4B) | 8 × 8 |
| Learning rate | 2e-5, falling to 0 | 2e-5, constant |
| LoRA rank | 32 | 32, fresh on top of the merged stage 1 model |

**Known bug.** `load()` merges the adapters in the GPU's own number format. For the 4B model that was bf16, which rounds small changes away and erased over half of the penalty training before stage 2. Merge in fp32 if you reuse this. [AUDIT.md](../AUDIT.md) says what it affects.
