# qwen-unguard

Can we change when Qwen3-8B [refuses](GLOSSARY.md#refusal) a request while
preserving its other skills? This is a hands-on study of
[abliteration](GLOSSARY.md#abliteration). Start with the
[lab report](REPORT.md) or look up a term in the [glossary](GLOSSARY.md).

**P0 · Local setup.** The [first hardware reading](results/hardware.json)
is recorded. Model download and verification are pending.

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

The `toolkit` arm will use an existing recipe. The `scratch` arm will implement
the method from first principles. Keep their summaries separate under
`results/toolkit/` and `results/scratch/`. The planned publication split is
code and reports on GitHub, with each arm's [GGUF](GLOSSARY.md#gguf)
[quantizations](GLOSSARY.md#quantization) (`Q8_0` and `Q4_K_M`) published
separately on the [Hugging Face Hub](GLOSSARY.md#hugging-face-hub).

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
