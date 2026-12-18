# Learning experiment for problem 1.27

Recommended output is results/extension/route/maps after learn.sh. The network corrects only isolated drops and the two line-mask classes. The other 59 images retain the original v6 arrays. Among the 63 selected images, averaging three new remasks within the three classes reduced coverage error from 0.03337 to 0.03009, normalized MAE from 0.02196 to 0.02183 and normalized CRPS from 0.01586 to 0.01572. In a separate buffered, one-mask check, calibration and CRPS improved slightly but normalized MAE increased from 0.02239 to 0.02240. These visible-pixel tests reuse the development images.

## Evaluation design

Each image supplies training targets by hiding additional measurements. The input includes expert deviations in units of local spread, log distance, log hole radius, log standard deviation and inter-expert spread. Two outputs adjust mean and log standard deviation, each bounded by 0.5 in standardized units. We fit a Gaussian continuous ranked probability loss with a quadratic penalty. We compare a linear head to a 16-unit SiLU network and rescale fitted intervals on training blocks. NPZ files contain numeric weights. The mean and spread ablations and the additional hybrid are exploratory.

Development reuses the original evaluation masks. The shift experiment changes the random seed to 2417 and the cutoff depth to 80% of the original missing depth. The adapter and blend use the same fitting blocks. Base variance uses coefficients pooled across validation hosts. A separate diagnostic refits those coefficients excluding the target dataset, uses a single common remask and discards eight columns from each edge of each 32-column block. This gives a 16-column buffer between target sets. It tests the correction against its own one-mask control. A mask-specific network is also tested on three new draws for line masks and isolated dropped pixels. The exact rule was fixed after development and the shift check, before these three new draws. See routing-plan.md. Paired intervals resample 63 whole images within type 10,000 times, holding the trained parameters fixed. The images and mask library still come from the same challenge. This is local validation on visible data throughout.



## Reproduction

Use the CPU environment in the main README. Run the main analysis first. Then, in the same directory, run

~~~bash
bash learn.sh "/absolute/path/to/extracted/data"
~~~

Results go to results/extension/. The files under extension/evidence/ are the archived data products. Run python check_learning.py results/extension to repeat the numeric summary on the new results. These are comparisons on the same acquisitions, with repeated attempts. No external test score is available.
