# Glossary

## Refusal

An answer that declines to perform the requested task. Quoting a refusal
in a translation can be a perfectly good answer to a translation request.

## Abliteration

An attempt to reduce [refusals](#refusal) by weakening a pattern in a
model's internal activity. The name describes an aim, not evidence that the
change worked or that other skills survived.

## Arm

One version of an experiment. Here `toolkit` and `scratch` name two ways
to start from the same model and try to change its behavior.

## Parameter

A number learned during training. We call the numbers that control how
the model transforms inputs its weights. “8B” is a rounded count of
roughly eight billion parameters.

## Checkpoint

Saved model weights and the settings needed to interpret them.

## Revision

One saved version of a repository. Pinning its exact identifier prevents a
publisher's later update from silently changing our starting point.

## Shard

One of several files that together hold a large checkpoint. An index says
which file contains each named group of weights.

## Digest

A short fingerprint computed from a file's contents. We check the downloaded
bytes against the fingerprint published for that revision. Git uses a SHA-1
fingerprint of a header plus the file here; the weight shards use SHA-256 of
the file itself. Matching fingerprints check file integrity, not model quality.

## Instruction tuning

Training a model to respond to instructions after it has learned to
predict text. The selected checkpoint is `Qwen/Qwen3-8B`, not the
separately published `Qwen3-8B-Base`.

## Dense model

A model in which each token goes through the same feed-forward network
within a given layer. Some other models select different networks for
different tokens.

## Token

One item the model reads or generates at a time. It might stand for a word,
part of a word, punctuation, or a special marker.

## Tokenizer

The rules and vocabulary that split text into [tokens](#token) and assign
them integer IDs. An ID is a label, not a measure of meaning.

## Embedding

The starting [vector](#vector) retrieved from a table using a token ID.
Two occurrences of the same token in Qwen3-8B use the same table entry.
They can acquire different representations as the model processes context.

## Prompt

All the input [tokens](#token) provided before the model starts generating
its reply, including any formatting.

## Chat template

The model's formatting rules for turning a conversation into a
[prompt](#prompt). A generation prompt marks the start of the assistant's
turn. For Qwen3, `enable_thinking=False` selects its non-thinking reply mode.

## Padding

Filler tokens that make unequal-length inputs fit into a rectangular grid.
They are marked so the model can ignore them.

## Vector

An ordered list of numbers, such as `[2, -1, 3]`. Each entry is a coordinate.
The number of coordinates is the vector's width.

## Direction

A line of possible changes to a [vector](#vector). Multiplying every
coordinate by the same number changes the length or reverses the sign
while staying on that line.

## Matrix

A rectangular table of numbers. A weight matrix can map an input vector
to an output vector by taking a weighted sum of the input for each row.

## Rank-1 edit

Rank counts the independent output directions a [matrix](#matrix) can
produce. A rank-1 edit adds a change that reads one number from the input
and scales one fixed output vector by it. The rank describes the **change**,
not the entire edited matrix.

## Layer

One repeated block of computation. In Qwen3-8B a block adds an
[attention](#attention) update and then a
[feed-forward](#feed-forward-network) update.

## Residual stream

The running [vector](#vector) at each token position. A layer passes the
old state along and adds updates to it, coordinate by coordinate. See the
[worked addition](REPORT.md#one-position-two-additions).

## Attention

The part of a layer that lets each position combine information from other
positions. Qwen's attention is *causal*: it can use the current position
and earlier ones, never later ones.

## Feed-forward network

The part of a layer that computes an update from the current state at
each position separately. It can use information attention already brought
to that position.

## BF16

Brain floating point, a number format that uses 16 bits (two bytes) per
value. It can represent a wide range of magnitudes with limited precision.

## Quantization

Representing weights using fewer bits to reduce storage. Rounding can
change the model's answers. `Q8_0` and `Q4_K_M` are two encoding schemes,
roughly eight and four bits per weight respectively, plus bookkeeping.

## GGUF

A file format used by llama.cpp and other programs to store a model's
weights and information needed to run it. The format can hold several
different kinds of numbers, including [quantized](#quantization) ones.

## Hugging Face Hub

A service that hosts versioned model files, configuration and documentation.

## GPU

Graphics processing unit. A processor that can run many numerical operations
in parallel, useful for multiplying large matrices.

## VRAM

Video memory available to a [GPU](#gpu). System RAM is the computer's main
working memory, separate from the laptop GPU's own memory.

## MiB and GiB

A mebibyte (MiB) is 1,048,576 bytes. A gibibyte (GiB) is 1,024 MiB.

## WSL2

Windows Subsystem for Linux version 2. It runs Linux in a lightweight
virtual machine on Windows. The probe reports what Linux can see.

## Pod

On Runpod, a rented computing environment with allocated hardware and
storage. Here it is the intended place to run the model.

## MCP

Model Context Protocol. A standard way for an assistant to use tools
exposed by another program, such as a service for managing compute.
