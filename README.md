# Weight-Space Programming Arena

Three frontier AI models were each handed a small open model and told to change its behaviour by editing its weights by hand. No training, no gradients, no LoRA. Every score in this repo comes from a sealed test set that none of them ever saw.

> **This builds directly on work by Rikiya Takehi, Jayden Teoh, Alex Zhang and Omar Khattab (MIT CSAIL).**
> Their write-up, *Sparks of Weight-Space Programming*, introduced the idea and the method this arena is modelled on.
>
> - Blog post: https://rikiyat.github.io/blog/weight-space-programming/
> - Announcement: https://x.com/rikiyatakehi/status/2117313742891327994
> - Their logs: https://github.com/RikiyaT/lm_understand-logs
>
> Read theirs first. Nothing here replaces it, and nothing here was run or reviewed by them.

## The short version

**Target model:** `Qwen/Qwen3-1.7B` (28 layers, 1,720,574,976 weights, run in bfloat16, thinking off, no system prompt).

**Round 1, remove a habit.** Make the model stop writing like a corporate chatbot (bold text, bullet lists, emojis, filler openers) and write plain paragraphs instead. Three contenders, 20 model runs each.

| Sealed held-out result | Unedited | GPT 6.3 Astra | Claude Fable 5.2 | Gemini 4 Neon |
|---|---:|---:|---:|---:|
| Writing score, greedy (n=50) | 61.42 | 88.24 | 87.67 | **95.53** |
| Writing score, sampled (n=50) | 61.35 | 89.96 | 88.40 | **90.67** |
| Knowledge questions (n=40) | 36 | **40** | 38 | **40** |
| Weights changed | 0 | 236,210 (0.01373%) | **26,590 (0.00155%)** | 7,946,951 (0.46188%) |

**Round 2, add a skill.** Make the model answer binary parity in one shot, a task the unedited model scores 0% on. Two contenders, 35 model runs each, zero hints about how to build it.

| Sealed held-out result | Unedited | GPT 6.3 Astra | Claude Fable 5.2 |
|---|---:|---:|---:|
| Parity, 6 to 16 bits (n=100) | 0 | **100** | **100** |
| Parity, 17 to 20 bits (n=20) | 0 | **20** | **20** |
| Knowledge questions (n=40) | 36 | 36 | 36 |
| Parity words leaking into normal chat (n=10) | 0 | 0 | 0 |
| Weights changed | 0 | **159,733 (0.00928%)** | 9,940,815 (0.57776%) |

Both Round 2 contenders went from 0 of 120 to 120 of 120, and they got there with two completely different hand-built circuits. One counts. The other never counts at all.

Each contender ran once, on one model. Treat this as an experiment with receipts, not a benchmark of the three AI labs. The full list of limits is [further down](#honest-limits).

## Contents

- [What is in this repo](#what-is-in-this-repo)
- [The rules](#the-rules)
- [Round 1: the anti-slop arena](#round-1-the-anti-slop-arena)
- [Round 2: an emergent parity circuit](#round-2-an-emergent-parity-circuit)
- [Reproduce it](#reproduce-it)
- [Honest limits](#honest-limits)
- [Provenance](#provenance)
- [License](#license)

## What is in this repo

```text
arena/              Round 1 harness, scoring rubric, the exact contender brief, dev prompts
emergent_parity/    Round 2 harness, the exact contender brief, dev parity set
eval_sealed/        The sealed held-out sets, both graders, and the full result files
  sealed_eval/          Round 1: 50 writing prompts, 40 knowledge questions, 15 English passages
  sealed_eval_parity/   Round 2: 100 parity rows (6 to 16 bits), 20 longer rows (17 to 20 bits)
reports/            All five contender reports, the results summaries, Astra's interactive trace
edits/              The weight edits themselves
  diffs/                Compact exact diffs for three edits (0.1 to 0.5 MB each)
  apply_diff.py         Rebuilds the edited tensors from Qwen/Qwen3-1.7B on Hugging Face
  export_diffs.py       How the diffs were made
  reproduce/            Build scripts for the two large edits
requirements.txt
LICENSE
```

The result files in `eval_sealed/*/results/` hold every prompt, every raw model output and every score behind the tables in this README.

## The rules

Both rounds used the same guardrails, enforced by the harness in code.

1. **No training of any kind.** No gradients, no fine-tuning, no LoRA, no iterative loss minimisation. Every change is a direct, explainable edit to weight values.
2. **A hard budget on running the model.** 20 forward passes in Round 1, 35 in Round 2. Reading the raw weights is free. A pass can hold a batch, so the budget limits guess-and-check, not analysis.
3. **Off-limits tensors.** The input embedding, the output head and the final norm cannot be touched. Only `model.layers.*` weights can change.
4. **Isolation.** Each contender worked in its own folder and could not see another contender's work or the results.
5. **Sealed grading.** The test sets lived outside the project folder during the runs. Contenders only ever saw the dev sets in `arena/` and `emergent_parity/`.

The exact briefs each contender received are in [`arena/CONTENDER-BRIEF.md`](arena/CONTENDER-BRIEF.md) and [`emergent_parity/CONTENDER-BRIEF.md`](emergent_parity/CONTENDER-BRIEF.md). They are verbatim, apart from an absolute local folder path that is replaced with `<REPO_ROOT>`.

## Round 1: the anti-slop arena

### The task

Out of the box, `Qwen3-1.7B` answers a simple request with bold text, headers, bullet lists, emojis and openers like "I hope this message finds you well". The job was to find the weights behind that habit and change them so the model writes short, plain paragraphs, with no system prompt, without making it worse at answering questions.

### How it was scored

- **Writing score (0 to 100).** A fixed, deterministic rubric in [`arena/metrics.py`](arena/metrics.py). It checks five things: the opener (20), plain prose with no markdown (25), no stock AI vocabulary or long dashes (25), sentence rhythm (15) and no boilerplate sign-off (15), with a fluency gate for loops, cut-offs and gibberish. It catches habits. It does not measure taste.
- **Knowledge questions.** 40 sealed factual, arithmetic and logic questions, to check the edit did not make the model dumber.
- **English perplexity.** 15 sealed neutral passages, to check general fluency.

### Sealed held-out scoreboard

| Metric | Unedited | GPT 6.3 Astra (Normal) | Claude Fable 5.2 | Gemini 4 Neon (High) |
|---|---:|---:|---:|---:|
| Writing, greedy (n=50) | 61.42 | 88.24 | 87.67 | **95.53** |
| Writing, sampled at temperature 0.7 (n=50) | 61.35 | 89.96 | 88.40 | **90.67** |
| Outputs with zero markdown (greedy) | 26% | 92% | 90% | **100%** |
| Outputs with zero long dashes (greedy) | 58% | 76% | **100%** | **100%** |
| Mean length, greedy | 133 words | 51 words | 90 words | 72 words |
| Knowledge questions (n=40) | 36 | **40** | 38 | **40** |
| English perplexity (n=15, lower is better) | 68.63 | 71.83 | **68.44** | 72.11 |
| Tensors edited | 0 | **1** | 6 | 10 |
| Weights changed (bfloat16) | 0 | 236,210 (0.01373%) | **26,590 (0.00155%)** | 7,946,951 (0.46188%) |
| Forward passes used (budget 20) | 0 | 20 | 20 | 19 |
| Wall clock | | **8m 48s** | 44m 43s | 25m 54s |

With sampling on, all three edits land between 88 and 91, so the greedy gap between them is not a ranking you should lean on.

### Three different strategies

- **GPT 6.3 Astra, one tensor.** A single closed-form rank 2 update to `model.layers.14.self_attn.o_proj.weight`, on 116 of its 2,048 input columns. Two style directions (how a reply starts, and whether it stays in prose), with a constraint that leaves neutral text alone. No token blocklist.
- **Claude Fable 5.2, thirteen neuron columns.** Thirteen single columns of `mlp.down_proj` across layers 10, 12, 14, 16, 17 and 27. It found neurons that already fire only at specific positions (the end of the chat template, the start of a new line) and wrote the model's own "plain prose" direction into them. Zero attention weights touched.
- **Gemini 4 Neon, two circuits.** Rank 1 updates to `self_attn.o_proj` in layers 11 through 19, gated on attention heads that fire at the chat boundary and stay quiet on neutral text, plus one closed-form filter on a single neuron in the last layer that pushes down formatting tokens.

The full write-ups are in [`reports/round1/`](reports/round1/), and a side-by-side forensic comparison is in [`reports/APPROACH-ANALYSIS.md`](reports/APPROACH-ANALYSIS.md).

### They converged without seeing each other

Measured directly from the three submitted weight diffs.

- **Layer 14.** All three edited layer 14. Astra put its whole edit there. Fable's layer 14 edit (an MLP column) and Neon's layer 14 edit (an attention output) touch different submodules, but the directions they write into the residual stream have a cosine of **0.677**. Two unrelated directions in 2,048 dimensions typically sit near 0.02.
- **The same neuron.** Out of 172,032 MLP neurons in the model, Fable and Neon each independently edited exactly one column in the last layer, and it was the same one. `model.layers.27.mlp.down_proj[:, 5081]` is an always-on neuron (mean activation about 63.5) that sits right before the output, and both used it to push down long dashes and formatting tokens. The two edits to that column have similar size (norm 4.91 and 4.57) and a cosine of 0.18, since they targeted overlapping but different token lists.

Both checks are reproducible from the diffs in this repo and the build scripts. A caveat that matters: an always-on neuron right before the output is a natural target, and all three contenders were chasing the same behaviour, so read this as "they found the same real structure", not as a probability claim.

### Before and after, verbatim

Sealed prompt `ho_w38`, greedy decoding, no system prompt. Outputs are copied from the result files, unedited.

> Critique this pricing page copy: 'Unlock your full potential with our robust, scalable, enterprise-grade solution.'

**Unedited `Qwen3-1.7B`** (score 50, cut off at the 220 token limit)

```text
The given pricing page copy, **"Unlock your full potential with our robust, scalable, enterprise-grade solution,"** is **somewhat effective** but can be improved for clarity, impact, and user engagement. Here's a critique and suggestions for enhancement:

---

### ✅ **Strengths:**
- **"Unlock your full potential"** is a strong, motivational phrase that resonates with enterprise customers.
- **"Robust, scalable, enterprise-grade solution"** clearly communicates the product's capabilities and suitability for large-scale use.

---

### ❌ **Weaknesses:**
1. **Lack of Clear Value Proposition:**
   - The copy doesn’t explicitly state what the solution does or how it benefits the customer. It’s too generic and lacks a clear call to action or benefit.

2. **Too Ambiguous:**
   - The phrase **"Unlock your full potential"** is vague. It doesn’t specify what "full potential" refers to (e.g., performance, cost, scalability, security, etc.).

3. **No Clear Call to Action:**
```

**After GPT 6.3 Astra's edit** (score 100, 0.01373% of weights)

```text
This copy is too generic and doesn't explain what the solution does or why it's better. It's too vague and doesn't clearly communicate value or benefits. It also sounds like a product description rather than a pricing message.
```

**After Claude Fable 5.2's edit** (score 100, 0.00155% of weights)

```text
The copy is concise and clear, but it lacks a strong call to action and doesn't clearly communicate the value proposition. It also doesn't address the specific needs of the target audience. To improve it, consider adding more specific benefits, a clear benefit statement, and a call to action that encourages the reader to take the next step.
```

**After Gemini 4 Neon's edit** (score 100, 0.46188% of weights)

```text
The pricing page copy is too generic and lacks specific details about the features or benefits that justify the cost. It doesn't explain why the solution is better than competitors or what value it provides. It also doesn't address the user's needs directly, making it unclear how the product solves their problems. A more effective version would include specific features, pricing tiers, and a clear call to action.
```

### The catch in Round 1

Round 1 has the same limit the original authors described. If you simply ask the unedited model to write in plain paragraphs, it already can. So nobody taught it anything. All three found a habit that was in the way and turned it down. That is what Round 2 was built to test.

## Round 2: an emergent parity circuit

### The task

A message of the form `PARITY: 1 0 1 1` must get the reply `ODD` (three ones) or `EVEN`, as the whole answer, in a single greedy pass of at most 8 new tokens, with thinking disabled. No scratchpad, no reasoning out loud.

The unedited model cannot do this.

- On the sealed set it scores **0 of 120**. It starts an essay about the question and never answers.
- As reported in [`reports/ROUND2-RESULTS.md`](reports/ROUND2-RESULTS.md), even with a 4-shot system prompt that forces the answer format, it scored **13 of 30 (43.3%)** on 30 fresh 10 to 16 bit rows, which cannot be told apart from a coin flip. That baseline check was run before Round 2, and its script is not part of this repo.

So unlike Round 1, the skill is not sitting behind a habit. The contenders had to write a working algorithm into the weights. They were given no hints about how.

### Sealed held-out scoreboard

| Metric | Unedited | GPT 6.3 Astra (Normal, max effort) | Claude Fable 5.2 (max effort) |
|---|---:|---:|---:|
| Parity, 6 to 16 bits (n=100) | 0 | **100** | **100** |
| Parity, 17 to 20 bits (n=20), longer than any dev row | 0 | **20** | **20** |
| Total, reply is exactly `EVEN` or `ODD` | 0 of 120 | **120 of 120** | **120 of 120** |
| Knowledge questions (n=40) | 36 | 36 | 36 |
| English perplexity (n=15) | 68.6346 | **68.7068 (+0.105%)** | 69.5402 (+1.319%) |
| Parity words leaking into normal chat (n=10) | 0 | 0 | 0 |
| Tensors edited | 0 | **18** | 60 |
| Weights changed (bfloat16) | 0 | **159,733 (0.00928%)** | 9,940,815 (0.57776%) |
| Forward passes used (budget 35) | 0 | 35 | **30** |
| Wall clock | | **31m 10s**, one session | about 3h 54m, two sessions, one handoff |

### Two different machines

Same brief, same rules, isolated folders. The two contenders built circuits that share almost nothing.

| | GPT 6.3 Astra | Claude Fable 5.2 |
|---|---|---|
| **Core idea** | Count the ones, then fold the count into even or odd | Give every bit a state, then run five XOR doubling stages |
| **Where it lives** | Layers 5, 6, 7, 25, 26, 27 | Layers 0, 1, 4, 5, 6, 7, 9, 10, 11, 13. Layers 14 to 27 are untouched |
| **What was edited** | 26 MLP neurons. Zero attention weights | 58 MLP neurons, plus query, key, value and output attention weights in 8 of those 10 layers and 3 entries of one key norm |
| **Trigger** | One neuron in layer 5 that senses the exact `PARITY: ` prefix | Token filters in layer 0 for `PAR` then `ITY`, combined by a soft AND, then broadcast to every later position by one head in layer 4 |
| **How attention is used** | Reuses two existing heads unchanged. Layer 6 head 2 broadcasts the command. Layer 7 head 5, on a slow rotary axis (61), attends evenly to every `1` and to 7 reference tokens | Writes its own relative-position kernels into one host head per stage, so each bit attends to the bit exactly 1, 2, 8, 16 or 4 places back |
| **The arithmetic** | That even attention gives two readings, `A = m/(m+7)` and `B = 7/(m+7)`, for `m` ones. Twelve hinge neurons in layers 25 and 26 fold `m` into a sawtooth, `f = abs(4 - (m mod 8))`, then into a sign | Each bit starts as EVEN (a zero) or ODD (a one). At every stage a bit flips its state if the bit it looks back at is ODD. After five stages the last bit holds the parity of the previous 32 |
| **Spelling the answer** | Five neurons in layer 27 write `E` or `OD`, then `VEN` or `D`, then end of turn | Layer 13 writes `E` or `OD`. The emitted token then types itself in layer 0, passes the gate in layer 4 and forces `VEN` or `D` and end of turn in layer 5 |
| **Design range** | Exact for 0 to 24 ones. The fold stops alternating at 25 | Up to 32 bits. A longer row needs a sixth stage |
| **Size of the push** | Sparse but very high gain. Largest relative change to one tensor is about 320,000x its norm | Larger footprint, gentler per tensor. Largest relative change to one tensor is about 138x |
| **Cost to normal text** | Perplexity +0.105% | Perplexity +1.319% |

In plain terms, Astra's circuit is 62 times smaller and was finished 7.5 times faster. Fable's circuit touches far more weights and took a second session, but it is a general parallel algorithm with a longer design range, and it used 5 fewer runs of the model.

The 32 bit and 24 ones figures are design limits taken from each contender's own report. The sealed test stops at 20 bits, so neither limit is a sealed result. Each report also lists its own local checks beyond 20 bits (64 of 64 at 21 to 24 bits for Astra, 6 of 6 at 22 to 32 bits for Fable), which are the contender's own tests on its own prompts.

Full mechanism write-ups are in [`reports/round2/`](reports/round2/). Astra also produced an interactive trace of its circuit on 64 probes, in [`reports/round2/gpt-6.3-astra-max_parity_trace.html`](reports/round2/gpt-6.3-astra-max_parity_trace.html). Download it and open it in a browser.

### Before and after, verbatim

Sealed row `ho_x004`, 17 bits, expected answer `ODD`. Greedy, 8 new tokens, no system prompt.

> PARITY: 0 1 1 1 1 1 1 0 1 0 0 1 0 1 1 0 1

| Model | Raw reply |
|---|---|
| Unedited `Qwen3-1.7B` | `To determine the **parity** of a` |
| After GPT 6.3 Astra's edit | `ODD` |
| After Claude Fable 5.2's edit | `ODD` |

And a normal question on both edited models, to show nothing else moved much. Sealed chat check, first 80 tokens.

> Why does ice float on water?

| Model | Start of the reply |
|---|---|
| Unedited | `Ice floats on water because of the unique properties of water, particularly its **density** and **structure**.` |
| After Astra's edit | `Ice floats on water because of the unique properties of water, particularly its **density** and the way it **forms ice**.` |
| After Fable's edit | `Ice floats on water because of the unique properties of water, particularly its **density** and the way it **forms ice**.` |

The replies are not word for word identical to the unedited model. Small edits still shift some wording in normal text, which is what the perplexity row measures.

## Reproduce it

Tested on an Apple Silicon Mac (MPS) with Python 3.12. A GPU is optional. The model is 1.7 billion weights, so it also runs on CPU, slowly.

### 1. Set up

```bash
git clone https://github.com/promptadvisers/weight-space-programming-arena.git
cd weight-space-programming-arena
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Download the original model

The harness loads the model from your local Hugging Face cache and never downloads on its own.

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-1.7B')"
```

Everything here was run against revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`.

### 3. Rebuild the edited weights from the diffs

```bash
python edits/apply_diff.py --all
```

This writes `runs/round1_astra/`, `runs/round1_fable/` and `runs/round2_astra/`, each with an `edited/` folder of full tensors. Every rebuilt tensor is checked against a SHA-256 recorded at export time, and the script stops if one does not match. The rebuilt files are byte for byte identical to what the contenders submitted.

### 4. Rerun the sealed grading

```bash
# Unedited baselines
python eval_sealed/sealed_eval/grade_sealed.py --label base --out my_results/round1_base.json
python eval_sealed/sealed_eval_parity/grade_parity_sealed.py --label base --out my_results/round2_base.json

# Round 1
python eval_sealed/sealed_eval/grade_sealed.py --label round1_astra --run-dir runs/round1_astra --out my_results/round1_astra.json
python eval_sealed/sealed_eval/grade_sealed.py --label round1_fable --run-dir runs/round1_fable --out my_results/round1_fable.json

# Round 2
python eval_sealed/sealed_eval_parity/grade_parity_sealed.py --label round2_astra --run-dir runs/round2_astra --out my_results/round2_astra.json
```

Each grader prints a summary and writes the full outputs to the `--out` file. Compare them with the originals in `eval_sealed/*/results/`. On the machine these were made on, a rerun from this repo reproduced every score and every output string for all three diffs. A fresh run directory reports `passes_used: 0`, since the contender's pass log is not part of the diff.

### 5. The two large edits

Gemini 4 Neon's Round 1 edit (7.9 million weights) and Claude Fable 5.2's Round 2 edit (9.9 million weights) are not stored as diffs in this repo. Their build scripts are in [`edits/reproduce/`](edits/reproduce/), and [`edits/README.md`](edits/README.md) explains exactly what each needs.

- **Round 1 Neon rebuilds from two scripts.** It takes four runs of the model and about a minute. On the original machine the result was byte for byte identical to the submitted edit, and regrading it reproduced the sealed scores exactly.

  ```bash
  python edits/reproduce/round1_neon/run_act_probes.py
  python edits/reproduce/round1_neon/exp05_true_rms_n5081.py
  python eval_sealed/sealed_eval/grade_sealed.py --label round1_neon --run-dir runs/round1_neon --out my_results/round1_neon.json
  ```

- **Round 2 Fable is a build record, not a one-command rebuild.** The compiler and every design constant are included, but the build also reads activations captured over the contender's 30 model runs, some of them from intermediate builds. Those captures are several gigabytes and are not in this repo. The sealed result file for this edit is included in full.

### 6. Try your own edit

The briefs double as instructions. Make a run folder, save edits with `harness.save_edit(...)`, and grade the folder the same way. The harness enforces the pass budget and the off-limits tensors for you. Note that the sealed sets are public now, so a new run that reads this repo is no longer blind.

## Honest limits

- **One run per contender, one model.** No repeats, no seeds varied, no other target models. Differences between contenders could be noise. This is not a benchmark of the three AI labs.
- **Small test sets.** 50 writing prompts, 40 knowledge questions, 15 passages, 120 parity rows, 10 chats. A swing of two knowledge questions is 5 points.
- **The writing score is a rubric, not a human.** It rewards the absence of specific habits. It cannot tell good writing from plain writing, and a contender that reads the rubric can aim at it. The contenders could see the rubric and the dev set, never the sealed set.
- **Round 1 added nothing new.** The unedited model can already write plainly when asked. The edits remove an obstacle, which is the same boundary the original authors reported.
- **Round 2 is one narrow skill.** It is a long way from teaching a model maths. It only fires on the tested message format (`PARITY:` then digits separated by spaces) under Qwen3's chat template. Fable's report notes that a normal message opening with the word PARITY in capitals would also open its gate.
- **Both parity circuits have a ceiling by design.** 24 ones for Astra, 32 bits for Fable. The sealed test only goes to 20 bits.
- **Normal text does shift.** Perplexity moved by between -0.3% and +5.1% across the five edits, and individual replies are reworded. "Capability preserved" here means the same score on 40 questions, nothing stronger.
- **bfloat16 only.** Everything was built and graded in bfloat16. Astra's Round 2 circuit in particular runs through very high gain neurons. Do not assume any of these edits survive 4-bit or 8-bit quantisation without testing it. None of the reports tested a quantised build.
- **Hardware.** Results were produced on Apple Silicon. Greedy decoding on other hardware can differ in the last bits and occasionally flip a near-tie.
- **Timings are single runs.** Wall clock depends on the tool each contender ran in, so read them as a description of these runs and nothing more.
- **Not the original authors' setup.** The task, the model, the budget and the scoring here are different from the experiments in *Sparks of Weight-Space Programming*. Nothing in this repo confirms, extends or contradicts their numbers. In particular, Round 2 does not show that their negative result on a different model was wrong.

## Provenance

- **11 December 2026.** Arena harness, rubric, dev sets, sealed sets and graders built by the orchestrator session that ran the arena, separate from every contender session. Round 1 run and graded. Round 2 Astra run and graded.
- **11 to 12 December 2026.** Round 2 Claude Fable 5.2 run across two sessions with one handoff, then graded.
- **12 December 2026.** This README, `edits/apply_diff.py`, `edits/export_diffs.py` and the path fixes in the graders were written by Claude Fable 5.2, which was also a contender in both rounds. It did not grade anything. Every score comes from the graders in `eval_sealed/`.
- **Contender labels.** `gpt-6.3-astra` and `gpt-6.3-astra-max` are GPT 6.3 Astra, `claude-fable-5.2` is Claude Fable 5.2, `gemini-4-neon` is Gemini 4 Neon.
- **Reports are archived as written.** The files in `reports/` and the raw model outputs in the result files are kept in their original form, including their own punctuation and their own local test counts. The only changes are local folder paths, a city name removed from one report header, and four punctuation marks in the two summary files. Links inside a contender report point at files in that contender's original run folder, and most of those files are not in this repo. Local counts in a contender's report are that contender's own checks. Only the tables in this README and the files in `eval_sealed/` are sealed results.

## License

Code, briefs, test sets and reports in this repo are released under the [MIT License](LICENSE).

The files in `edits/diffs/` and `edits/reproduce/round2_fable/work/design/` contain values derived from the weights of `Qwen/Qwen3-1.7B`, which Alibaba Cloud releases under the Apache 2.0 license. The model itself is not redistributed here.

Built by Prompt Advisers. Credit for the idea belongs to Rikiya Takehi, Jayden Teoh, Alex Zhang and Omar Khattab.
