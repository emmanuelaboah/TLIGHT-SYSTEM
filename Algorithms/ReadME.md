# Evaluation methods

The [benchmark](../benchmark.py) fits three detectors on the same unlabeled training table and adds an exact-match baseline to measure how much the test sets overlap with training.

## Experimental protocol

1. Read the original ZIP members in place and validate column order, numeric values and labels with the [shared reader](../check_dataset.py).
2. Fit a min–max scaler on all 41,580 training rows. Retain duplicate training rows and their frequency. Apply the fitted transform to each test set without clipping.
3. Score each distinct test vector once per detector. Map the scores back to the original rows before comparing with the held-out labels. Labels never enter the scaler or detector.
4. Report errors separately for normal (+1) and anomalous (−1) observations. Each CSV row identifies the model, split, denominators, error counts and exact ties.

## Detector settings

The [study](https://doi.org/10.3390/jcp2020012) specifies model settings in Tables 2–4. The table below describes this implementation.

| Detector | Configuration | Anomaly rule |
| --- | --- | --- |
| One-class SVM | Polynomial kernel, degree 3, coefficient 4, gamma 0.1, nu 0.1 | Negative decision margin |
| Isolation Forest | 156 trees, 180 samples and 10 features per tree, contamination 0.05, seed 42 | Negative decision margin |
| [One-class network](OCNN/tlight_ocnn.py) | 32 ReLU units, nu 0.04, learning rate 0.0001, 100 full-batch steps, seed 42 | Nonpositive decision margin |
| Exact match | Set of raw training vectors, before scaling | Vector absent from the set |

The two scikit-learn models use the sign of their [decision function](https://scikit-learn.org/stable/modules/outlier_detection.html). The network follows the strict positive rule for normal scores in Equation 5 of the paper. Ties matter when many rows share the same state.

## One-class network

For feature vector `x`, the network computes `s = ReLU(x @ V) @ w`. The weight update uses the following regularized hinge objective, holding the offset `b` fixed.

```text
0.5 × (sum(V²) + sum(w²)) + mean(max(0, b − s)) / nu − b
```

After each gradient step, the fourth percentile of the updated training scores becomes the next offset. The final margin is `s − b`. A [finite difference test](../tests/test_models.py) checks both gradients away from the hinge and ReLU boundaries.

### Implementation notes

The NumPy network follows the [archived TensorFlow weight shapes](https://github.com/emmanuelaboah/TLIGHT-SYSTEM/blob/2b27b32f9eec09a066f25757840107353909aea1/Algorithms/OCNN/tlight_ocnn.py) with one hidden layer of 32 units, an initial offset of 0.1 and a weight standard deviation of 0.00001. The archived TensorFlow helper returned its input unchanged. This implementation follows Section 4.3 of the paper by applying ReLU to the hidden activations and taking the positive part of the hinge loss.

The [reference results](../docs/reference.csv) come from this implementation on Python 3.12.13 and macOS on Apple silicon. Differences in initialization and numerical precision can affect decisions near zero.

## Interpreting the baseline

The training set contains 64 distinct states. We added exact matching after inspecting the splits to measure state overlap. Nearly all normal test rows repeat known states, so performance on unfamiliar operating conditions remains an open question.
