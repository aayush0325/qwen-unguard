# qwen-unguard

Can we change when Qwen3-8B [refuses](GLOSSARY.md#refusal) a request while
preserving its other skills? This is a hands-on study of
[abliteration](GLOSSARY.md#abliteration). Start with the
[lab report](REPORT.md) or look up a term in the [glossary](GLOSSARY.md).

**P0 · Setup in progress.** We recorded the [local hardware](results/hardware.json),
verified the [source metadata](results/source-metadata.json) and measured the
[last input token](results/prompt-boundary.json). Full model download and
verification on the GPU host are pending. No model behavior has been scored.

## Shared starting point

Both [arms](GLOSSARY.md#arm) start from the same
[instruction-tuned](GLOSSARY.md#instruction-tuning), [dense](GLOSSARY.md#dense-model)
[checkpoint](GLOSSARY.md#checkpoint):

- [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218)
  · Apache-2.0 · revision `b968826d9c46dd6066d109eabc6255188de91218`
- Shared runs use Qwen's [chat template](GLOSSARY.md#chat-template) with
  `add_generation_prompt=True` and `enable_thinking=False`.
- The plan is to use a Runpod [Pod](GLOSSARY.md#pod) with a **$15 total
  project cap**. The [memory calculation](REPORT.md#why-the-8b-model-needs-more-memory)
  explains why we chose remote compute.

The two planned experiments use independent copies of the source:

| Arm | Method | Results directory |
| --- | --- | --- |
| `scratch` | PyTorch implementation, one [direction](GLOSSARY.md#direction) per layer | `results/scratch/` |
| `toolkit` | [Heretic 2.1.0](https://pypi.org/project/heretic-llm/2.1.0/), explicitly selecting directional ablation | `results/toolkit/` |

[experiment.toml](experiment.toml) pins the [revision](GLOSSARY.md#revision),
chat setting, toolkit package, [digest](GLOSSARY.md#digest) and modifier.
Heretic's default modifier is **not** its directional method. We will use
the same external evaluation for both arms, regardless of the scores the
toolkit uses to choose its settings.

Each arm is intended to have its own [GGUF](GLOSSARY.md#gguf)
[quantizations](GLOSSARY.md#quantization) (`Q8_0` and `Q4_K_M`) on the
[Hugging Face Hub](GLOSSARY.md#hugging-face-hub).

## Repeat the local hardware check

Run from the repository root on Linux or [WSL2](GLOSSARY.md#wsl2) with
Python 3.8 or newer. The probe uses the standard library and queries
`nvidia-smi` for [GPU](GLOSSARY.md#gpu) details. It prints JSON to the
terminal, leaving the original reading intact.

```sh
python3 scripts/probe_hardware.py
```

The committed JSON transcribes the original local probe. Compare total
[VRAM](GLOSSARY.md#vram) first: free memory and disk space change with use.
Disk space refers to the current filesystem. Memory units are
[MiB and GiB](GLOSSARY.md#mib-and-gib). If the NVIDIA query is unavailable
or fails, `nvidia_gpus` is `null`; this tells us nothing about GPU capacity.

Keep raw replies under `results/raw/` and commit only sanitized summaries.

## Reproduce the prompt-boundary check

Use [uv](https://docs.astral.sh/uv/) to run the scripts in isolated Python
environments with the dependencies declared at the top of each file. The
first command downloads and verifies the small source files, including the
[tokenizer](GLOSSARY.md#tokenizer). It does not download the weights.

```sh
uv run --script scripts/fetch_model.py --metadata-only
```

Predict the last token of each message in the
[worked example](REPORT.md#the-punctuation-test) before running this command.
The script processes text locally without generating an answer.

```sh
uv run --script scripts/prompt_boundary.py
```

### Full checkpoint on the compute host

To include all five [weight shards](GLOSSARY.md#shard), omit `--metadata-only`.
The command downloads about 16.4 GB to `artifacts/base/<revision>/`, checks
file sizes and digests against the pinned source, and checks that the index
lists the same shards. Require `"verification": "full"` and
`"verified_shards": 5` before running the model. The large files stay out of Git.

```sh
uv run --script scripts/fetch_model.py
```

## Credits and licensing

The original code and report in this repository use the [Apache 2.0 license](LICENSE).
The immediate source for both planned models is [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218),
Copyright 2024 Alibaba Cloud ([source license](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/LICENSE)).
[Heretic](https://github.com/p-e-w/heretic) is a separate AGPL-3.0 tool.
The research starting point is Arditi et al.,
[*Refusal in Language Models Is Mediated by a Single Direction*](https://arxiv.org/abs/2406.11717).
