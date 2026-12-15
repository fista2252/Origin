# Generating a small language model from target text

A single regularized linear solve produced new output weights for a 105,255-parameter character model. All three exported models reloaded with identical logits. On the first three held-out novels, weight generation was faster than AdamW fine-tuning and had higher test loss than every learned baseline with source data. On three fresh novels, a hybrid of an adapted 5-gram and the generated head gave the lowest test loss. Replacing its generated head with the untouched source head retained most of that gain.

## Design

The 16-character neural model was trained once on normalized Project Gutenberg text from [A Tale of Two Cities](https://www.gutenberg.org/ebooks/98), [The Hound of the Baskervilles](https://www.gutenberg.org/ebooks/2852), and [Treasure Island](https://www.gutenberg.org/ebooks/120). The adaptation phase froze the embeddings and hidden layers, accumulated features and next-character residuals from the target support, and approximated the output Hessian using the product of the feature second moment and average categorical Fisher information. One damped solve in the two eigenspaces generated the output matrix and bias. The new parameters were merged into an ordinary model file. Inference takes a text suffix and requires no adaptation data or separate source checkpoint.

Each target used a contiguous 4,096-character prediction sample at one-eighth of a support novel and a 65,536-character query passage near the middle of a separate novel by the same author. Both have 16 preceding context characters. Only the final quarter of the support passage was used to select regularization, optimizer hyperparameters, n-gram source weight, or hybrid mixture weight. A margin prevented overlapping character windows between the tuning folds. Selected settings were refit using the full support, then evaluated on the held-out query passage. The metric is base-2 next-character negative log-likelihood under teacher forcing. Lower values are better.

| Author | Support | Initial query | Fresh query |
| --- | --- | --- | --- |
| Austen | [Emma](https://www.gutenberg.org/ebooks/158) | [Pride and Prejudice](https://www.gutenberg.org/ebooks/1342) | [Sense and Sensibility](https://www.gutenberg.org/ebooks/161) |
| Carroll | [Alice’s Adventures in Wonderland](https://www.gutenberg.org/ebooks/11) | [Through the Looking-Glass](https://www.gutenberg.org/ebooks/12) | [Sylvie and Bruno](https://www.gutenberg.org/ebooks/620) |
| Shelley | [Frankenstein](https://www.gutenberg.org/ebooks/84) | [The Last Man](https://www.gutenberg.org/ebooks/18247) | [Lodore, Volume 1](https://www.gutenberg.org/ebooks/64555) |

## Initial held-out novels

| Author | Untouched source | Generated head | Head AdamW | Full AdamW | Support-only 5-gram | Source + support 5-gram |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Austen | 2.4992 | 2.5932 | 2.5428 | 2.5505 | 3.5195 | **2.1346** |
| Carroll | 2.7228 | 2.7805 | 2.7037 | 2.7039 | 3.7184 | **2.3462** |
| Shelley | 2.6673 | 2.7580 | 2.6719 | 2.6518 | 3.5920 | **2.3062** |

The neural variants all have 105,255 parameters and use the same inputs, architecture, and source checkpoint. AdamW revisited the same support characters for the validation-selected number of epochs. All three generated heads selected the strongest damping in the initial search.

## Fresh held-out novels

The follow-up expanded the damping range and tested a probability mixture with an interpolated source-and-support 5-gram. The three fresh query novels were chosen before scoring. The original source checkpoint and support passages were reused. Both hybrids use the same adapted n-gram and select the neural mixture weight using only support validation. Both selected a 10% neural weight on every task.

| Author | Untouched source | Generated head | Source 5-gram | Adapted 5-gram | Hybrid with untouched head | Hybrid with generated head |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Austen | 2.5058 | 2.4995 | 2.2252 | 2.1687 | 2.1447 | **2.1440** |
| Carroll | 2.6634 | 2.6596 | 2.4904 | 2.3730 | 2.3194 | **2.3179** |
| Shelley | 2.5739 | 2.5747 | 2.2619 | 2.2121 | 2.1722 | **2.1718** |

The hybrid's advantage over the same-data adapted 5-gram was 0.025–0.055 bits per character. The advantage from generating the head relative to the matched untouched-head hybrid was 0.0004–0.0015 bits per character. The standalone generated head improved on the fresh Austen and Carroll queries and regressed on Shelley. Both experiments use one seed, one support passage per author, and a single task family of English literary ASCII text. Query characters within each novel are correlated. The measurements support runnable language-model weight generation at this scale, with limited evidence of quality gains attributable to the generated weights.

## Costs and verification

| Operation | Wall time on a GTX 1660 Ti with two CPU threads |
| --- | ---: |
| Shared neural pretraining, 2,000 steps | 7.99 s upfront |
| Build source 5-gram tables | 0.32–0.37 s upfront |
| Initial generated head, selection and refit | 0.068–0.141 s per task |
| Initial head-only AdamW, selection and refit | 1.20–1.29 s per task |
| Initial full AdamW, selection and refit | 1.58–1.67 s per task |
| Fresh hybrid selection and fitting | 0.44–0.69 s per task |
| Fresh hybrid file compression and write | 0.18–0.20 s per task |
| Fresh adapted 5-gram evaluation, 65,536 characters | 0.012–0.026 s per query |
| Additional fresh hybrid neural evaluation | 0.046–0.220 s per query |

Times exclude downloading and Python startup. The neural model files are 423,946 bytes each. Fresh hybrid files are 1.12–1.14 MB compressed. Their merged n-gram arrays use 3.72 MB in memory in addition to the neural parameters. The hybrid reloaded with identical neural logits on a 128-row sample and identical n-gram probabilities on all scored query rows. A separate CPU process also loaded each artifact type and returned normalized next-character predictions.

## Run it

Install NumPy and PyTorch in a Python environment, then run these commands from this directory. Prediction works on CPU with the included model files. For data access, the experiment reads any cached book from `data/` or fetches its Project Gutenberg plain-text download. Raw source URLs, SHA-256 hashes, normalized sizes, and offsets are recorded in the metrics. Gutenberg can revise editions. The supplied artifact package contains numeric weights and n-gram counts, with the raw books hosted by Project Gutenberg under its [license terms](https://www.gutenberg.org/policy/license.html).

```powershell
python experiment.py --predict results/austen.npz --prompt "She went to the "
python hybrid.py --predict fresh/austen_hybrid.npz --prompt "She went to the "
python experiment.py --reuse-source
python hybrid.py
```

Run `python experiment.py` to train the source checkpoint again. Both scoring scripts accept `--cpu`. The first run's raw metrics are in `results/metrics.json`; the fresh run's are in `fresh/metrics.json`.
