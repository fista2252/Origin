# ORIGIN vision: name a skill, get a small expert model

> **Status: this is a goal, not a working product.** ORIGIN cannot do this yet. This page separates what we want to build from what we have measured.

## The idea

Today, getting a model that is good at one thing usually means training or fine-tuning it yourself, or running a large general model that knows far more than you need.

We want it to work like asking a language model for an essay:

> **You:** "Make me a model that is good at Three.js."
>
> **ORIGIN:** a complete, small model file that you can run yourself.

That model may be poor at physics or history. That is fine. It is meant to be good at the skill you asked for.

## What we are aiming for

- **Complete models.** The output is a full set of weights that runs on its own.
- **Fast.** 10 to 20 minutes per model, not hours. Building the generator can be slow, because it happens once.
- **Specialists.** Three.js, animation, SQL and other clearly named skills.
- **Blends.** "Three.js and animation" in one model, even if that exact mix was never made before.
- **Useful before perfect.** The first version can be rough, as early language models were. It must run, and it must beat an ordinary model of the same size at the requested skill.

We are **not** trying to create skills that no source model has.

## Why we think it is worth trying

Language models learned from a huge amount of human writing and can now write new text. The open-source community has published many models for code, text, images, video and more. Together they hold a large amount of learned skill. ORIGIN asks whether that skill can be reused to construct new models, rather than training each one again.

## The central question: do weights have a vocabulary?

Language has words, and words keep roughly the same meaning from one text to the next. Weights do not come with that. The same position in two separately trained models can do completely different jobs.

We call the missing pieces **atoms**: reusable parts of a network that keep their function when they are combined in a new model. If useful atoms exist and can be found, a generator could arrange them the way a language model arranges words.

**We have not shown that such atoms exist.** This is the biggest open question in the project.

## What our evidence says so far

| Finding | Result | What it means for the vision |
| --- | --- | --- |
| [Reusing public models](../experiments/58_library_vs_foundation/README.md) | Combining 3 of 24 public image models beat the baselines on 5 of 6 datasets | Encouraging: existing models hold skill that can be reused. This combined model outputs and did not generate weights. Margins are small and it runs about 3 times the parameters. |
| [Generating small networks](../experiments/48_strict_h1_digits_zoo/README.md) | Generated networks reached AUC 0.974 with no target training, vs 0.963 for interpolation | Encouraging but narrow: tiny digit networks, new mixes of known concepts, and a small edge. |
| [Merging weights directly](../experiments/52_weight_space_merging/README.md) | 176 to 275 times worse than combining outputs | A warning: simple arithmetic on weights failed in our small networks. |
| [Finding shared structure in raw weights](EXPERIMENT_REGISTRY.md) (SFS-018) | Balanced accuracy 0.5, the same as chance | A warning: this attempt found no usable structure. |

## Known limits

- **Knowledge has to come from somewhere.** A short request can select and combine skills. It cannot supply skills missing from the source models.
- **A specialist still needs basics.** A Three.js model must also understand JavaScript, some 3D maths and instructions.
- **Different models are hard to combine.** Their sizes, layers and internal codes differ.
- **Weights are less forgiving than text.** An essay with errors is still readable. A model with badly wrong weights may not work at all.
- **Licences matter.** Not every public model allows its weights or outputs to be reused this way.

## What would count as success

A first version succeeds if someone can name a supported skill and, within 20 minutes, receive a complete model that:

1. runs on its own;
2. clearly beats an ordinary model of the same size at that skill;
3. is not just a copy of a model already in the collection, shown by a working blend of two skills.

Until all three are shown in public, repeatable tests, this page describes a direction and not a result.

## Get involved

Read the [research journey](JOURNEY.md), check the [experiment registry](EXPERIMENT_REGISTRY.md) for what has already been tried, or see [how to contribute](../CONTRIBUTING.md). Negative results are welcome.
