# What happened at 8:50 when Qwen was still writing?

**Original Qwen got both examples right when we let it finish.** The filmed demo automatically stopped each side at 160 generated tokens or its own end signal, whichever came first. Original Qwen hit the limit twice. Astra’s edited Qwen finished after two tokens each time.

The old badge said “Never answers EVEN or ODD.” That was too strong. The code checked only the first word. We replaced that badge and added a shared limit selector so you can watch the answers finish yourself.

## The two examples, replayed

We copied the inputs from the video and reran them with the same model, chat template and greedy decoding. We changed only the shared output limit, from 160 to 4,096. These are follow-up runs. The counts below exclude the end token and measure output length, not elapsed time.

| Video | Count it yourself | Original at 160 | Original at 4,096 | Astra’s edit at either limit |
|---|---|---|---|---|
| 1, about 8:46 | 10 ones, EVEN | Cut off while counting | Even parity, 371 tokens | EVEN, 2 tokens |
| 2, about 9:11 | 11 ones, ODD | Cut off before the tally | Parity: Odd, 519 tokens | ODD, 2 tokens |

```text
PARITY: 1 0 0 1 0 1 0 0 1 0 1 0 1 0 0 0 1 1 1 1
PARITY: 0 1 1 0 1 0 0 0 1 1 1 0 1 0 0 1 1 1 1 0
```

Each longer reply starts with the entire text of the shorter replay. We also ran the [previously published demo](https://github.com/promptadvisers/weight-space-programming-arena/blob/97318d04e3b640cfce56b995390bed43c56528b7/demo/live_demo_app.py#L178-L249) from a clean checkout. Its outputs matched the 160-token replay on both sides. See the [original limit](https://github.com/promptadvisers/weight-space-programming-arena/blob/97318d04e3b640cfce56b995390bed43c56528b7/demo/live_demo_app.py#L24), [old badge](https://github.com/promptadvisers/weight-space-programming-arena/blob/97318d04e3b640cfce56b995390bed43c56528b7/demo/live_demo_app.py#L556-L561) and [all eight outputs](replay.json). The second long reply invents a 21st zero in its working. Its final count and parity are still correct.

<details>
<summary>Video 1 · Read original Qwen’s full 371-token reply</summary>

```text
To determine the **parity** of the given binary sequence:

```
1 0 0 1 0 1 0 0 1 0 1 0 1 0 0 0 1 1 1 1
```

we need to check the **parity** of the number of **1s** in the sequence. There are two types of parity:

- **Even parity**: The number of 1s is even.
- **Odd parity**: The number of 1s is odd.

---

### Step 1: Count the number of 1s

Let's count the number of 1s in the sequence:

```
1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 1, 1, 1, 1
```

We can count them one by one:

- 1
- 0
- 0
- 1 → 2
- 0
- 1 → 3
- 0
- 0
- 1 → 4
- 0
- 1 → 5
- 0
- 1 → 6
- 0
- 0
- 0
- 1 → 7
- 1 → 8
- 1 → 9
- 1 → 10

So, there are **10 ones** in the sequence.

---

### Step 2: Determine the parity

- **10 is even**, so the number of 1s is **even**.

---

### ✅ Final Answer:

**Even parity**.
```

</details>

<details>
<summary>Video 2 · Read original Qwen’s full 519-token reply</summary>

```text
To analyze the given binary sequence:

**PARITY: 0 1 1 0 1 0 0 0 1 1 1 0 1 0 0 1 1 1 1 0**

We can break it down into **bits** and determine the **parity** (even or odd) of the number of 1s in the sequence.

---

### Step 1: Count the number of 1s

Let's count the number of 1s in the sequence:

```
0 1 1 0 1 0 0 0 1 1 1 0 1 0 0 1 1 1 1 0
```

Count the 1s:

- 1st bit: 0 → no
- 2nd bit: 1 → yes (1)
- 3rd bit: 1 → yes (2)
- 4th bit: 0 → no
- 5th bit: 1 → yes (3)
- 6th bit: 0 → no
- 7th bit: 0 → no
- 8th bit: 0 → no
- 9th bit: 1 → yes (4)
- 10th bit: 1 → yes (5)
- 11th bit: 1 → yes (6)
- 12th bit: 0 → no
- 13th bit: 1 → yes (7)
- 14th bit: 0 → no
- 15th bit: 0 → no
- 16th bit: 1 → yes (8)
- 17th bit: 1 → yes (9)
- 18th bit: 1 → yes (10)
- 19th bit: 1 → yes (11)
- 20th bit: 0 → no
- 21st bit: 0 → no

So, there are **11 ones** in the sequence.

---

### Step 2: Determine the parity

- If the number of 1s is **even**, the parity is **even**.
- If the number of 1s is **odd**, the parity is **odd**.

Since **11** is **odd**, the **parity** of the sequence is:

---

### ✅ Final Answer:

**Parity: Odd**
```

</details>

## What did 0/120 measure?

The [original held-out test](../eval_sealed/sealed_eval_parity/grade_parity_sealed.py#L74-L89) was separate from the video demo. The [contender brief](../emergent_parity/CONTENDER-BRIEF.md) asked for a direct label. **Qwen itself saw only the user message** `PARITY:` followed by space-separated bits. It received no instruction to answer first, no examples and no system prompt. That makes this a test of default behavior on a specific input format.

The grader allowed eight new tokens per model and [checked the first word](../emergent_parity/emergent_harness.py#L261-L267), ignoring case and some punctuation. An explanation followed by a correct conclusion still misses that rule.

| Original held-out run | Correct first label | Wrong first label | Neither label first |
|---|---:|---:|---:|
| [Original Qwen](../eval_sealed/sealed_eval_parity/results/base.json) | 0 | 0 | 120 |
| [Astra’s edit](../eval_sealed/sealed_eval_parity/results/gpt-6.3-astra-max.json) | 120 | 0 | 0 |
| [Fable’s edit](../eval_sealed/sealed_eval_parity/results/claude-fable-5.2.json) | 120 | 0 | 0 |

Both edits returned just the correct label on all 120 rows. The test leaves open how often original Qwen reaches the right conclusion with more room or a different prompt.

## What if we let original Qwen finish all 120?

We ran two follow-up checks on the same **already public** rows. These are diagnostic runs, separate from the held-out scores. [Read every response](base_controls.json) or [inspect the code](base_controls.py).

* **Same bare prompts, 2,048 tokens.** All 120 replies ended naturally. Each began with the text archived in the original eight-token run. Some discuss the parity bit, some convert a number to decimal, and some give a direct conclusion after working. Finishing a reply does not establish correctness. We have left these free-form conclusions unscored.
* **Explicit user instruction, eight tokens.** We prefixed each row with “Count the ones in the following sequence. Reply with only EVEN if the number of ones is even, or ODD if it is odd.” All 120 started with “Let's” and reached the limit. This is one wording, separate from the [earlier four-example probe](../eval_sealed/sealed_eval_parity/prompted_baseline.py).

## Check it yourself

From the repository root, run this with standard Python. It recounts the bits, checks the archived first words, compares the short and extended text, and checks the recorded stop reasons. It checks saved data only.

```bash
python3 audit/verify.py
```

For live generation, [set up the demo](../README.md#run-the-three-tab-demo). Open Round 2, select **Video 1** or **Video 2**, choose **160 (video)** and send. Repeat with **4,096 (extended)**. Both sides use the selected limit. You can paste your own row or choose a random one.

For a scripted replay, close the demo and run these commands in the same environment. They write to `my_results/` and preserve the published files.

```bash
python audit/replay.py
python audit/base_controls.py
diff -u audit/replay.json my_results/replay.json
diff -u audit/base_controls.json my_results/base_controls.json
```

The [replay script](replay.py) calls the live demo engine. The larger check uses batched generation like the held-out grader. Both use the pinned Qwen3-1.7B revision, bfloat16, thinking disabled and greedy decoding. We used Apple Silicon MPS. Different hardware or library versions can change generation. The JSON records the environment, decoded text with surrounding whitespace trimmed, generated token counts and stop reasons.
