# ORIGIN research ideas backlog

**Added:** 17 December 2026  
**Status:** Exploratory ideas from the project author. Neither idea is a validated result or an established novelty claim. Keep them separate from the current H1/H2 evidence ledger until they have precise hypotheses and frozen tests.

## Idea 1 — A computational substrate below ordinary numeric weights

### Original intuition
Current ORIGIN work learns mappings from numerical model weights to numerical model weights. But the generator itself is also a neural network represented by numerical parameters. The author wants to investigate whether model construction can be based on something more fundamental than ordinary numeric parameter vectors: a lower-level substrate from which structures, operators, and ultimately executable functions emerge.

### Clarify the question
“Below numbers” needs a precise operational meaning. In a digital computer, any stored state is ultimately encoded physically and interpreted mathematically; a literal escape from all discrete/numeric representation is not a useful experimental claim. The productive interpretation is to replace *flat numeric parameter vectors as the primary learned object* with a different constructive representation, for example:

- typed computational primitives and rewrite rules;
- executable graphs/programs with explicit composition semantics;
- causal or algebraic operators whose composition constructs functions;
- discrete state-transition systems or cellular-automaton-like substrates;
- continuous dynamical systems / physical-inspired computation, where parameters describe dynamics rather than a conventional layer-weight tensor.

These are candidate directions, not a decision that any one is the answer.

### Distinguishing hypothesis
A compositional substrate can construct a family of useful functions or networks from reusable primitives with better out-of-family generalization, interpretability, or total construction cost than (a) a conventional weight generator, (b) direct program/circuit synthesis, and (c) retrieval/interpolation of existing models, under matched information and compute.

### First bounded experiment
Choose one tiny, fully specified function family (e.g. bounded scalar piecewise-linear functions or small Boolean circuits). Compare:
1. flat weight-vector generation;
2. typed graph/program generation from a fixed primitive library;
3. direct symbolic/algebraic composition where exact;
4. retrieval and interpolation baselines.

Freeze the allowed source functions, target grammar, target-information boundary, compute budget, and held-out compositions. Score functional error, exact structural validity, description length, execution cost, and whether the system can express held-out compositions without target-specific fitting. Do not claim “below numbers”; claim only a measured advantage of a specified representation.

### Risks / prior-art boundary
Program synthesis, differentiable programming, neural program induction, graph grammars, cellular automata, compositional networks, and symbolic regression are established fields. A new name or a non-vector serialization is not novelty. The contribution must be a demonstrated mechanism or result beyond those baselines.

## Idea 2 — Self-evolving neural topology during training

### Original intuition
Start from a basic neural structure and allow the system to change its own architecture while learning: create branches, add or remove modules, duplicate or merge pathways, and reorganize computation as training progresses.

### Distinguishing hypothesis
A bounded topology-evolution controller can discover useful structural changes during training that improve quality, parameter efficiency, or total training-plus-inference cost compared with a fixed architecture and established architecture-search / neuroevolution baselines.

### Candidate mechanisms
- growth: add a branch, neuron group, expert, skip path, or operator when a measured residual or uncertainty signal indicates unmet capacity;
- specialization: split a module when its inputs or errors form persistent subpopulations;
- pruning: remove branches whose contribution is redundant under ablation or a minimum-description-length criterion;
- merging: combine modules with similar functions or compatible interfaces;
- rewiring: change connectivity while preserving a valid executable graph;
- inheritance: initialize new branches from copied, perturbed, or composed parent modules, with the initialization method recorded.

### First bounded experiment
Use a small public benchmark and a modest CPU-feasible network. Compare:
1. fixed architecture with the same initial parameter budget;
2. parameter-matched dynamic growth/pruning;
3. a simple established neuroevolution or NAS baseline;
4. optionally, a dynamic sparse-training baseline.

Freeze the evolution operators, trigger thresholds, maximum parameter/FLOP budget, random seeds, validation-only selection rules, and stopping criteria before test scoring. Keep test data unavailable to the topology controller. Report accuracy/loss alongside peak and final parameters, FLOPs, wall-clock, number and type of topology edits, failed edits, and full training cost. Include multiple seeds and a no-evolution ablation.

### Risks / prior-art boundary
NEAT, topology-and-weight evolution, neural architecture search, dynamic sparse training, network morphism, growing/pruning networks, mixture-of-experts routing, and continual-learning expansion already cover substantial parts of this space. “The network adds branches” alone is not a novel claim. The test must identify what decision mechanism or reusable structural principle adds value beyond those baselines.

## Relationship to the existing ORIGIN program

- Idea 1 is a possible alternative representation/construction track. It does not automatically answer strict H1, which specifically concerns whether heterogeneous source weight populations improve zero-target-information, zero-update synthesis at matched exposure and compute.
- Idea 2 is an architecture/topology adaptation track. If topology changes using target training data or validation feedback, it is not strict H1 weight-only synthesis. Report it separately from synthesis, initialization, adaptation, pruning, and distillation.
- Neither idea supersedes the current frozen experiments or changes their results. Do not divert scarce compute until a bounded protocol beats a meaningful baseline.
