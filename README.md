# Selective Neural Residuals for Calibrated Microscopy Inpainting

Guangyao Chen and Wenhao Yuan · ML for Microscopy Hackathon 3 · Challenge 1.27

[Paper](https://gary23ai.github.io/mh3-127-microscopy-inpainting/Paper.pdf) · [Video with English captions](https://gary23ai.github.io/mh3-127-microscopy-inpainting/) · [Sources and data](SOURCES.md)

Selective neural correction of interpolated means and uncertainty

We reconstruct 122 images with a calibrated interpolation model and train a small network per image. We use its correction only for missing lines and scattered pixels. On three further remasks of the 63 eligible images, average coverage error fell from 0.03337 to 0.03009. Large holes and stopped scans retain the original blend.

## Check the reported results

Run "python check.py" in this directory with Python 3.12. This quick check uses only the standard library and the included measurement summaries in reference/. It recomputes endpoints without the original image files. The raw scans are distributed by the challenge providers.

## Run the analysis from data

[Challenge brief](https://github.com/KalininGroup/2026_ML_for_Microscopy/blob/1f534a229ef7a149782220b2094428c85e434ff6/1.%20Data%20Analysis%20%26%20Reconstruction/1.27_Trust%20the%20Fill%20-%20Uncertainty-Aware%20Inpainting%20of%20AFM%2C%20PFM%2C%20KPFM%20and%20STEM%20Images/1.27_README.md) · [Data source](https://huggingface.co/spaces/adityaraghavan98/mic-hackathon-1.27-scoring)  
University of Tennessee, Knoxville · Aditya Raghavan

Obtain all five masked archives from the official data provider. Extract the .npz files and corresponding _manifest.json files into a single directory with stems afm_height, pfm_amplitude, topography, kpfm and stem. Do not use hidden labels. The output directory results/blend_v6_pooled3_eval1000 holds one _mean.npy and one _std.npy per image. These arrays use the original numeric scale. In images.csv, calib averages absolute coverage gaps at 50, 80, 90 and 95 percent. Ranges for normalized errors use the visible data. Metrics here come from remasking visible pixels. No hidden-test score is computed.

Use a fresh extraction on Linux with Bash, Python 3.12 and a CPU. The full workflow writes to results/ and leaves the compact reference untouched. From the directory containing this README, run

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash run.sh "/absolute/path/to/extracted/data"
~~~

The last step runs the analysis and checks the regenerated measurements. Use "python check.py results" to repeat the numeric checks. The full analysis uses local files only. No cloud account, instrument, access token or scoring service is needed to run the scripts. Tests on the same data do not measure generalization to new acquisitions.

## Provenance

We developed this project during the hackathon, 15–17 December 2026. The supplied measurements and the published methods cited here predate this analysis. We used no external pretrained model for inference.

Wenhao Yuan developed the main implementation. Guangyao Chen coordinated the independent replay and additional checks.

The analysis can be checked offline using the bundled results. Python dependencies appear in requirements.txt. Code and data credits are in SOURCES.md.

## Learning experiment

Recommended output is results/extension/route/maps after learn.sh. The network corrects only isolated drops and the two line-mask classes. The other 59 images retain the original v6 arrays. Among the 63 selected images, averaging three new remasks within the three classes reduced coverage error from 0.03337 to 0.03009, normalized MAE from 0.02196 to 0.02183 and normalized CRPS from 0.01586 to 0.01572. In a separate buffered, one-mask check, calibration and CRPS improved slightly but normalized MAE increased from 0.02239 to 0.02240. These visible-pixel tests reuse the development images.

Run python check_learning.py for a quick check of the archived learning results, using only the standard library. See [the implementation, controls and limitations](extension/README.md). Run bash learn.sh with the same data path after the main analysis.

## Restore all 122 predictions

Run the following command with NumPy installed.

    python restore_predictions.py DATA_DIRECTORY OUTPUT_DIRECTORY

The input folder contains the five original masked NPZ archives described in [SOURCES.md](SOURCES.md). The output folder receives one float32 mean and one standard deviation array per image, each 256 × 256. The archive predicted_gaps.npz contains predicted means at missing pixels in row-major order and full predicted standard deviation maps. Observed intensities come directly from the supplied inputs. All 244 restored arrays were checked for exact numerical agreement with the final experiment. Evaluate uncertainty on missing pixels only.

## Repeated-mask test of expert selection

Run `python sprint/check.py` with NumPy to reproduce the supplemental comparison from [image-level errors](sprint/coverage.csv) and [recorded decisions](sprint/decisions.json). This offline audit applies the mask-specific routing rule and computes a paired 95% bootstrap interval over 10,000 draws, grouping all three repeats of each image and stratifying by mask geometry and modality. No language-model call or image download is required.

Claude Code and Codex independently saw development summaries from 27 AFM, PFM and KPFM images. Both chose four-level linear calibration (L4) for regular rows and an independent ridge scale model (R4) for random rows and scattered pixels. The evaluation used 26 topographs and 10 STEM images, a 16-column buffer and a fresh fit for each remask. A third mask seed was evaluated after the expert choices had been recorded. The original holes have no known targets.

Mean coverage error across all draws was 0.029089 for the MLP and 0.029378 for the selected experts. On the third draw alone it was 0.027955 and 0.030545, respectively. The difference across three draws was inconclusive. We retain the MLP. This audit uses a smaller sample and a separate split from Table 1.
