# Public benchmark data

Each example CSV ends in `target`. The other columns are model inputs. The `*_blind.csv` files retain the known targets for local scoring. During this benchmark the targets were used only after model selection and generation, except for determining stratified digit assignments before training.

## Handwritten digits

The 1,797 8×8 images come from the Optdigits test corpus supplied by UCI, as packaged by scikit-learn's `load_digits` and already present as the project's `digits.csv.gz`. The 64 flattened pixels are ordered by row and carry their original integer intensities from 0 to 16. The fixed examples add CSV headers and split or reorder rows. The parity example replaces the decimal class with even (0) or odd (1).

E. Alpaydin and C. Kaynak, *Optical Recognition of Handwritten Digits* (1998), UCI Machine Learning Repository. [Dataset and CC BY 4.0 license](https://doi.org/10.24432/C50P49). [scikit-learn source documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html).

## Airfoil self-noise

NASA wind tunnel measurements record sound pressure across frequency bands under 106 aerodynamic conditions. The five inputs are log₁₀ frequency in Hz, angle of attack in degrees, chord length in meters, free-stream velocity in meters per second, and log₁₀ suction-side boundary-layer displacement thickness in meters. The target is scaled sound-pressure level in dB. The fixed examples add headers, transform the two inputs as indicated, and split the 1,503 rows by wind-tunnel configuration.

T. Brooks, D. Pope and M. Marcolini, *Airfoil Self-Noise* (1989), UCI Machine Learning Repository. [Dataset and CC BY 4.0 license](https://doi.org/10.24432/C5VW2C). [Original UCI download](https://archive.ics.uci.edu/static/public/291/airfoil+self+noise.zip).

## Files

| Seed-1931 CSV | Rows | Role |
|---|---:|---|
| `digits_support.csv` | 1,000 | Full labeled support for ten-digit classification |
| `digits_train.csv` | 800 | Support subset for external baseline tuning |
| `digits_validation.csv` | 200 | Support subset for external baseline selection |
| `digits_blind.csv` | 797 | Held-out ten-digit scoring |
| `airfoil_support.csv` | 1,133 | Full labeled support for airfoil regression |
| `airfoil_train.csv` | 914 | Support subset for external baseline tuning |
| `airfoil_validation.csv` | 219 | Support subset for external baseline selection |
| `airfoil_blind.csv` | 370 | Held-out scoring on 26 entire configurations |
| `digits_donor_support.csv` | 500 | Donor-only training labels 0–4 |
| `digits_parity_support.csv` | 900 | Donor-only training with parity targets |
| `digits_transfer_support.csv` | 25 | Five labels per target class, 5–9 |
| `digits_transfer_blind.csv` | 421 | Held-out target scoring for the donor study |

`splits.json` contains frozen source row IDs for seeds 1931, 8101 and 12907. The repeated random splits may overlap across seeds. Each seed's support and blind sets are disjoint. Grouped airfoil partitions also have disjoint (angle of attack, chord length, free-stream velocity) tuples. Displacement thickness was constant within each such group. `evaluate_real.py --prepare` recreates the seed-1931 CSVs and all three splits from the included public source archives.
