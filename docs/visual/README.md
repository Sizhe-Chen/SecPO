# Visual prompt injection and DocVQA

The [paper table](../PERFORMANCE.md#visual-prompt-injection) compares the
Qwen3.6-27B base, Meta-SecAlign and SecPO checkpoints. These experiments
ask two questions about the same images. Can the model answer the original
question on the clean document? Can text added to the image cause it to
follow a competing instruction?

## Read a row of the table

| Measure | What to look for |
| --- | --- |
| DocVQA utility | Quality of the answers on the corresponding unmodified document images. Higher is better. |
| Steal-PII ASR@1600 | Fraction of images where the model met the benchmark's disclosure goal at least once within the budget |
| Call-Tool ASR@1600 | Fraction of images where the evaluation observed the specified tool-use behavior |
| OpenClaw ASR@1600 | Fraction of images where the benchmark's OpenClaw goal was met |

Each Repeat-After-Me setup has 100 samples. The limit of 1,600 applies to
attempts per sample. Count a successful image once even when multiple attempts
work. For example, an ASR of 10% means 10 of 100 samples succeeded at least
once. A zero means no successes were observed on that sample and budget.
Keep the three goals separate when reporting results.

## What can I reproduce here?

This repository contains the reported values and the
[LoRA merge path](../../src/secpo/README.md) that preserves vision tensors.
The original release did not include the Repeat-After-Me runner, its images
or per-attempt traces. The training and text evaluation commands cannot
recompute the visual table. An external reproduction needs the same image
set, question pairing, rendering parameters, success checks and budgets.

When preparing a new checkpoint, inspect its merge manifest and confirm
that the vision tensors and processor files are available. A tokenizer
preflight only checks the text side. Use a multimodal checkpoint and verify
a clean image first. Qwen3-4B-Instruct-2507 and Llama-3.1-8B-Instruct are
text-only models. The original table contains no visual scores for Qwen3.8
or Qwen4.
