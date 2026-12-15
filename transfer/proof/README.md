# Recorded generation runs

Each run generated fresh weights from its named donor and independently loaded those weights for prediction. The binary models use the original 450 frozen holdout rows listed in `zero/test_rows.npy`. The few-shot examples use three labeled examples each for digits 5, 7 and 9 and evaluate the corresponding 256 rows of the frozen few-shot query split. The few-shot examples use the same support and query rows.

| Saved run | Target examples | Correct | Accuracy |
|---|---:|---:|---:|
| [Prime digits 2, 3, 5, 7](primes/metrics.json) | 0 | 446 / 450 | 99.11% |
| [Digits 0, 4, 6, 9](zero/metrics.json) | 0 | 447 / 450 | 99.33% |
| [Few-shot, original donor](few/metrics.json) | 9 | 174 / 256 | 67.97% |
| [Few-shot, reconstruction donor](reconstruction/metrics.json) | 9 | 227 / 256 | 88.67% |

The few-shot rows above are one three-class demonstration. The main README and the lane report give the five-class averages across 13 support draws.

From the package folder, score the saved models in new processes without running generation:

```powershell
python zero/predict.py --model proof/primes/model.npz --input proof/primes/evaluation.npy
python zero/predict.py --model proof/zero/model.npz --input proof/zero/evaluation.npy
python fewshot/generate.py predict --model proof/few/model.pt --input proof/few/evaluation.csv --output few_reloaded.csv
python fewshot/generate.py predict --model proof/reconstruction/model.pt --input proof/reconstruction/evaluation.csv --output reconstruction_reloaded.csv
```

Compare the predictions to the labeled `predictions.csv` in each run folder. Run any of these commands to build new weights with the same definitions:

```powershell
python transfer.py zero
python transfer.py zero --positive 0,4,6,9
python transfer.py few --classes 5,7,9 --shots 3
python transfer.py few --classes 5,7,9 --shots 3 --method reconstruction
```
