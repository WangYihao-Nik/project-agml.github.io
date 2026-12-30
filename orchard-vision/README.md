# OrchardVision 1.0 reproduction

Run the following from this directory with Python 3.14.6 and a fresh virtual environment. The reference platform was Windows x86-64. Public inputs total about 29 MB. The script checks SHA-256 digests against `manifest.json` and uses pinned dataset revisions.

```sh
python -m pip install -r requirements.txt
python fetch.py
python orchard.py agml run1
python score.py agml run1
python verify.py run1
```

Choose a fresh output directory for each repetition. The predictor requests only the image column from PyArrow. The scorer reads the annotations separately. The verification step checks the inputs, prediction bytes and metrics. Image decoding, rounding and numerical libraries may vary across platforms. The reference code digest assumes LF line endings.

## OrchardVision v1.0

Yihao WANG contributed three CPU image-analysis baselines. They use the entire public `train` split of each AgML dataset in one evaluation pass, with no labels used for fitting, no validation subset and zero skipped images. The raw BananaImageBD configuration is used.

| Dataset | Images | F1 | Precision | Recall |
|---|---:|---:|---:|---:|
| [Sapota size](https://huggingface.co/datasets/Project-AgML/sapota_fruit_size_classification) | 6,010 | 0.535638 | 0.683278 | 0.628566 |
| [BananaImageBD ripeness](https://huggingface.co/datasets/Project-AgML/BananaImageBD_ripeness_classification) | 820 | 0.783830 | 0.841864 | 0.781115 |
| [Almond bloom 2023](https://huggingface.co/datasets/Project-AgML/almond_bloom_2023) | 100 | 0.297720 | 0.220501 | 0.458173 |

**Protocol.** This is a training-free, dataset-specific baseline in the site's zero-shot category. Unlabeled image examples and image statistics informed the rules. All three sets of predictions were saved and hashed before reading per-example annotations for scoring. This is an evaluation on public data. It does not establish performance on unseen orchards or camera setups.

**Method.** Sapota size uses the projected area of the fruit with a separate check for dark or discolored surfaces. Banana ripeness uses skin brightness and hue. Almond blossom boxes come from local peaks in a multiscale difference-of-Gaussians response with spatial suppression. No model weights or external training data are required.

**Scoring.** A local evaluator implements the metrics described by the existing run records. The classification scores are four-class macro averages. The single-class detection scores pool counts across images after greedy matching in prediction order to the highest-IoU unassigned box at IoU ≥ 0.50. There are 4,995 true positives, 17,658 false positives and 5,907 false negatives across 10,902 reference boxes. There is no mAP score. The sapota method detects only 19 of 1,700 spoiled fruits. The blossom detector has many false positives. These baselines are intended for comparison and have important limitations.

**Reproduction.** A second single-threaded OpenCV run reproduced every prediction hash and metric. CPU timing includes image decoding and prediction, excluding file loading, scoring and hashing. The reproduction package contains the scripts, dataset revisions, input and prediction digests, package versions and commands.

**Data credits.** Bhatt and Joshi, [Sapota Fruit Datasets, V2](https://doi.org/10.17632/jgtb95x6kf.2). Ferdaus et al., [BananaImageBD, V2](https://doi.org/10.17632/ptfscwtnyz.2). [Project AgML, Almond Bloom 2023](https://huggingface.co/datasets/Project-AgML/almond_bloom_2023). No images or annotation files are redistributed.
