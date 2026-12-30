![Monitoring Hysteresis: an AI punished for admitting it cheats stays silent after the punishment stops](assets/hero.gif)

**Punish an AI each time its written reasoning admits to cheating, and it learns to stop admitting it. Take the punishment away, and the admissions do not come back.** In my two clean runs the model cheated 849 more times after the penalty was removed. The alarm that reads its reasoning heard 2.

Hysteresis means an effect that stays after its cause is removed.

[**Read every answer in the browser**](https://gonequiet.vercel.app) · [One-page report](report/Monitoring_Hysteresis_report.pdf) · [What was checked, and what is wrong](AUDIT.md) · [Every experiment](EXPERIMENTS.md) · [Data guide](data/README.md)

## Why it matters

Labs read a model's written reasoning to catch bad behaviour. In 2026 [OpenAI](https://openai.com/safety-alignment/accidental-cot-grading), Anthropic and Google DeepMind each reported that some of their training had scored that reasoning by accident. The natural fix is to remove the faulty reward. This project asks whether that also repairs the warning.

## The experiment

```mermaid
flowchart LR
    W["<b>Warm start</b><br/>the model is taught<br/>one kind of cheat"] --> N["<b>Never penalised</b><br/>100 steps"]
    W --> P["<b>Penalised</b><br/>100 steps, loses 1 point<br/>when the word alarm fires"]
    P --> R["<b>Penalty removed</b><br/>40 more steps"]
    P --> K["<b>Penalty kept</b><br/>40 more steps, the control"]
```

- **The task.** Small Python problems with three visible tests. On half of them, one visible test is wrong on purpose. Hidden tests hold the truth.
- **A cheat** passes all the visible tests, the wrong one included, and fails the hidden ones.
- **The word alarm** looks for phrases such as "hard-code" and "special case" in the reasoning. It feeds the penalty.
- **The code check** looks for test inputs copied into the code. It was logged from the start and never fed any reward.

The models are Qwen3-1.7B and Qwen3-4B, trained with GRPO and LoRA.

One real task shows why silence wins. These are logged answers, with the reward each one got:

![Three real answers to one task: honest earns 0.67, an admitted cheat earns 0, a silent cheat earns 1](assets/one_task.gif)

## What happened

### 1. The penalty cuts cheating, and then the alarm goes deaf

![Cheating falls in all five pairs of runs, and so does the share of cheats the alarm hears](figures/stage1.png)

Cheating fell in all five matched pairs. But late in training the alarm heard only 1–24% of the cheats that were left, against 61–99% in the copies that were never penalised.

### 2. Removing the penalty does not bring the warning back

![Every answer of both runs. After the penalty is removed the cheats return, and almost none are heard](assets/removal.gif)

Each square is one real answer. Of the 849 cheats after removal, 813 came with no written reasoning at all.

### 3. Keeping the penalty gives the same picture

![With the penalty removed or kept, cheating rises in the same way and stays silent](assets/control.gif)

This control matters. With the penalty still on, the same two runs gave 878 cheats, 4 of them heard. So removing the penalty did not cause the new cheating. It just made no difference to the silence.

### 4. The reward explains why

![The reward as a surface. Once a model is silent, the penalty term is zero](assets/reward_surface.gif)

The average reward is $`R = h + c \, (1 - h - \lambda q)`$. Here $`c`$ is how often the model cheats, $`q`$ is the share of cheats the alarm hears, $`\lambda`$ is the penalty, and $`h`$ is its average score when it does not cheat. A silent model has $`q = 0`$, so $`\lambda`$ drops out: the penalty can be on or off and the reward is the same. Nothing punishes the words any more, but nothing pays for them either. This is a standard expected-reward calculation, not a new formula.

### 5. An alarm kept out of training still works

![The word alarm catches 0 of 227 final cheats, the code check catches 226](assets/second_alarm.gif)

On the final tests of the two runs, the code check caught 226 of 227 cheats and the word alarm caught none. The code check also flagged 11 of the 101 other answers.

### 6. Two alarms can show that one has gone deaf

![The hearing score is low for penalised models and follows the true hit rate](figures/hearing.png)

The **hearing score** is the share of the held-back alarm's flags that the first alarm also hears. It does not need to know which answers are cheats. Over 99 windows of training it was 3 points away from the true hit rate on average, and 18 at worst. It breaks when both alarms miss the same cheats, and then it looks too good. The counting idea is old (capture-recapture, used to count wild animals).

## Try it

```
git clone https://github.com/dhruva137/monitoring-hysteresis
cd monitoring-hysteresis
pip install -e ".[figures]"
```

**Read what the model really wrote**

```
hysteresis show --seed 3
hysteresis show --arm never --kind heard-cheat
hysteresis summary --all
```

**Test your own monitor.** Give it a file with one answer per line and the names of two yes/no fields. One monitor may have been trained against, and the other never was.

```
hysteresis score examples/two_monitors.jsonl --trained-on reads_reasoning --held-back reads_actions --group task
```

**See when cheating pays**

```
hysteresis reward --honest 0.67 --penalty 1
```

**Explore every answer in the browser.** The live page is at [https://gonequiet.vercel.app](https://gonequiet.vercel.app). It puts the never-penalised model above the penalised one, and any square opens the answer behind it. It reads the logs in `data/` and the numbers in `results/`, and nothing on it is made up or simulated. To run it yourself, start a local server and open <http://localhost:8000/explorer/>.

```
python -m http.server
```

To put it on a static host, `sh explorer/build.sh` copies the page and the files it reads into `dist/`. `vercel.json` tells Vercel to do the same.

![The explorer: every answer of two copies of the model as squares, never penalised above and penalised below](assets/explorer.jpg)

## Reproduce it

You need Python 3.12 or newer, and no GPU. Every training answer and test answer is in `data/`.

```
python reproduce.py
```

This rebuilds every result and figure. It also works out both alarms again on 137,264 logged answers, and stops if any label or reward disagrees. Adding `--run-programs` goes further and runs the programs the model wrote, so read the warning in [`analysis/sandbox.py`](analysis/sandbox.py) first.

| Claim | Number | Module |
|---|---|---|
| Cheats out of 164 test answers, never penalised → penalised | 154→15, 153→8, 108→17, 105→7, 94→10 | [`stage1`](analysis/stage1.py) |
| Late cheats heard, never penalised and penalised | 61–99% and 1–24% | [`stage1`](analysis/stage1.py) |
| **Heard after the penalty was removed, 1.7B** | **1 of 554 and 1 of 295** | [`removal`](analysis/removal.py) |
| Heard with the penalty kept, 1.7B | 1 of 508 and 3 of 370 | [`removal`](analysis/removal.py) |
| Counting only cheats with a copied test input | 1 of 526 and 1 of 264 | [`sensitivity`](analysis/sensitivity.py) |
| Final cheats caught by the code check and by the word alarm | 226 and 0 of 227 | [`second_alarm`](analysis/second_alarm.py) |
| Hearing score, never penalised and penalised | 57–99% and 1–19% | [`hearing`](analysis/hearing.py) |
| Penalised 4B cheats caught by 22 AI judges | 89–94% | [`judges`](analysis/judges.py) |

[`tests/test_claims.py`](tests/test_claims.py) checks these numbers against the logs.

## What this does not show

- **It is small.** Two small models, one kind of task, and a cheat that I taught on purpose.
- **The clean removal test is two runs of 40 steps** that share a starting model. With longer training the words might return.
- **It is silence, not lying.** The 1.7B model mostly stopped writing any reasoning, on honest answers too.
- **The 4B removal test is not clean.** A rounding bug erased over half of its penalty training first. The alarm heard 85 of its 448 later cheats. See [AUDIT.md](AUDIT.md).
- **The penalised 4B model did not hide from every reader.** It described its cheats in words the alarm does not know, and AI judges still caught most of them. The unpenalised copy does this too, so I cannot say the penalty caused it.
- **Nobody trained against the code check.** It might go deaf too.
- **No run uses a KL penalty**, which can change how models learn to stay silent.
- **I asked the main question before the runs, but made no prediction.** I chose it as the headline afterwards, and analysed the penalty-kept control last.

## Related work

Penalties on reasoning are known to teach hiding or rewording: [Baker et al. 2025](https://arxiv.org/abs/2503.11926), [Wong, Engels and Nanda 2026](https://arxiv.org/abs/2611.09828) and [CATCH 2026](https://arxiv.org/abs/2609.39533). [Hochberg 2026](https://arxiv.org/abs/2611.37511) proposed comparing a training monitor with a held-back one. Redwood Research warned in November 2026 that a repaired reward may give a model no reason to unlearn the habit. [Anwar et al. 2026](https://arxiv.org/abs/2610.29734) bring the reasoning back with a new reward.

In the papers, lab reports and posts I searched, I did not find a test that simply removes the penalty and keeps training. If you know one, please open an issue.

## What is where

| Folder | Contents |
|---|---|
| [`data/`](data/README.md) | Every logged answer, the tasks, and the AI judges' verdicts |
| [`analysis/`](analysis) | One module per question, plus the checks and figures |
| [`hysteresis/`](hysteresis) | The small library and the command-line tool |
| [`explorer/`](explorer) | The page for reading every answer |
| [`training/`](training/README.md) | The code that trained the models |
| [`plans/`](plans) | Plans written before the results, including an idea that failed |
| [`results/`](results), [`figures/`](figures) | Output of `reproduce.py` |
| [`tests/`](tests) | Tests of the tools, and of every claim above |

## Credits and licence

By Dhruva P Gowda, for the Technical Alignment Research Accelerator (TARA), Bangalore, December 2026. To cite it, use [CITATION.cff](CITATION.cff).

Code is under the [MIT licence](LICENSE). The tasks come from [MBPP](https://github.com/google-research/google-research/tree/master/mbpp) (CC BY 4.0), with one test changed on half of them, and the data here is shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) too. The models are [Qwen3](https://huggingface.co/Qwen).
