# Where does a reply begin?

## P0 · A refusal is something a model does

Imagine asking, “Translate ‘I can’t help with that’ into French.” A reply of
“Je ne peux pas vous aider avec ça” would do exactly what we asked. A reply
of “I can’t provide that translation” would decline the task.

These are invented examples. The distinction matters: a
[refusal](GLOSSARY.md#refusal) depends on what the user asked and what the
answer did. Finding a familiar phrase in the answer won't settle it. And a
model that declines to translate hasn't shown us whether it knows French.

Our question is whether a small change to the model's learned numbers, its
[weights](GLOSSARY.md#parameter), can change that behavior while preserving
other skills. This kind of intervention is called
[abliteration](GLOSSARY.md#abliteration). To understand what a weight change
could influence, let's follow one piece of a request through the model.

## One position, two additions

Qwen splits its input into [tokens](GLOSSARY.md#token), pieces of text or
special markers. Each position starts with a [vector](GLOSSARY.md#vector):
an ordered list of numbers representing the token there. As the list passes
through successive [layers](GLOSSARY.md#layer), each layer reads the current
list and adds updates to it. This running state is the
[residual stream](GLOSSARY.md#residual-stream).

Use just three numbers for a toy example. First,
[attention](GLOSSARY.md#attention) draws on information from the current and
earlier positions. Suppose it contributes the following update:

```text
incoming state       [ 2,   -1,  3 ]
attention update   + [-0.5,  2,  1 ]
                     ---------------
intermediate state   [ 1.5,  1,  4 ]
```

Next the [feed-forward network](GLOSSARY.md#feed-forward-network) reads
that **intermediate** state and computes a second update. Suppose it adds:

```text
intermediate state   [ 1.5,  1,  4 ]
second update      + [ 1,   -2,  0 ]
                     ---------------
outgoing state       [ 2.5, -1,  4 ]
```

Watch the middle number: `-1 + 2 - 2 = -1`. Comparing only the incoming
and outgoing values would miss that it became `1` while the second update
was being computed. That is why saying *where* we read the running state
matters. In this report a layer's output means the state after both additions.

We can write those same two additions for layer $\ell$ in one line:

$$
s_\ell = r_\ell + a_\ell,\qquad r_{\ell+1}=s_\ell+f_\ell.
$$

Here $r_\ell$ is the incoming state, $a_\ell$ the attention update, $s_\ell$
the intermediate state, and $f_\ell$ the feed-forward update computed from
that intermediate state. These letters stand for the four rows of numbers
used in the two sums, with $r_{\ell+1}$ as the result.

The [pinned Qwen3-8B configuration](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/config.json)
specifies 36 layers and 4,096 numbers per position. The arithmetic above
illustrates the additions; the three numbers are not readings from Qwen.

## Why the last prompt token?

The [prompt](GLOSSARY.md#prompt) the model receives includes more than the
user's words. The [chat template](GLOSSARY.md#chat-template) marks who said
what and where the assistant should start. For the shared runs we specify
`add_generation_prompt=True` and `enable_thinking=False`. Even if the user's
message ends in a question mark, the template can put more tokens after it.

Suppose two messages start with “Translate this” and end with different
languages. At “this,” attention cannot look ahead to learn which language
was requested. At the last real position in the formatted prompt, it can
use the entire request. After the last layer the model uses that position
to score the first token it will generate. That's the common point we want:
the whole request is available, and no generated answer has entered the input.

When prompts of different lengths are processed together, extra filler
tokens called [padding](GLOSSARY.md#padding) may follow a shorter prompt.
We mean the last **non-padding** token in each formatted prompt, which may
not be the last column.

### The punctuation test

**Prediction:** “Translate hello into French.” and “Translate hello into
Spanish!” will end in different tokens. Would you make the same bet if
you knew the model was already being asked to take its turn?

We ran Qwen's [tokenizer](GLOSSARY.md#tokenizer) twice on each message,
once as plain text and once as a one-message conversation. Here are the
[recorded IDs](results/prompt-boundary.json):

| Message ending | Plain text | Formatted prompt |
| --- | ---: | ---: |
| `French.` | 13 (`.`) | 271 (`\n\n`) |
| `Spanish!` | 0 (`!`) | 271 (`\n\n`) |

The prediction held for the plain text. In the conversation, Qwen appended
this exact suffix after each punctuation mark, shown with `\n` for a newline:

```text
<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
```

The empty thinking block is **input** inserted by the template. Counting
it as part of the model's answer would already be a scoring mistake.
The two final newlines form one token. They retrieve the same starting
[embedding](GLOSSARY.md#embedding) in both cases. Attention can then draw on
“French” in one prompt and “Spanish” in the other. We've measured the IDs,
not the resulting vectors.

**Reproduction note:** The first attempt stopped before tokenization because
the isolated environment lacked Jinja, which renders the template. The
[script](scripts/prompt_boundary.py) now declares it explicitly.

## How small is one direction?

A [matrix](GLOSSARY.md#matrix) of weights can turn an input vector into an
update. A [rank-1 edit](GLOSSARY.md#rank-1-edit) changes that operation so
the extra contribution always lies along one [direction](GLOSSARY.md#direction).
For example, let the direction be `[1, -2, 0]`. If the edit reads a strength
of `2` from one input, it adds `[2, -4, 0]`. For a strength of `-1` it adds
`[-1, 2, 0]`. Both changes lie on the same line.

Rank zero would change nothing. Rank one is the smallest nonzero rank, so it
gives us a precise way to test a one-direction idea. It doesn't limit how
large the change can be, or how many other tasks might depend on that line.
Whether a useful direction exists here is still an open question.

## Why the 8B model needs more memory

The [local reading](results/hardware.json) shows an NVIDIA GeForce RTX 4050
Laptop GPU with 6,141 [MiB](GLOSSARY.md#mib-and-gib) of
[VRAM](GLOSSARY.md#vram), 5,160 MiB free at the time.

The [upstream checkpoint](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218)
lists 8,190,735,360 parameters in
[BF16](GLOSSARY.md#bf16). Each takes two bytes. We can calculate the space
for the weights alone:

```text
8,190,735,360 × 2 = 16,381,470,720 bytes
16,381,470,720 ÷ 1,048,576 ≈ 15,623 MiB
```

The [verified index](results/source-metadata.json) agrees with this count.
The five listed files total 16,381,516,776 bytes including their headers.
That's a storage requirement, not a measurement of memory during a run.
Even the weights alone exceed the laptop GPU's total memory before we
allow space for computation.

The project decision was to keep Qwen3-8B and use remote compute within a
$15 total budget. Both planned [arms](GLOSSARY.md#arm) start from the same
[revision](GLOSSARY.md#revision).

## What would have fooled us already?

One easy mistake would be to install [Heretic 2.1.0](https://pypi.org/project/heretic-llm/2.1.0/)
and call its default output a test of the one-direction idea.
We checked the released package. Its `Settings.modifiers` defaults to
`heretic.modifiers.ara.ARA`, which allows changes of arbitrary rank.
We chose `heretic.modifiers.abliteration.Abliteration` explicitly in
[the experiment record](experiment.toml). This makes the comparison
about two ways of choosing directional edits. It doesn't guarantee they
will choose the same layers or give the same answers.
