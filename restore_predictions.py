"""Rebuild the 244 submitted maps from the provider's masked data and our gap predictions."""
from pathlib import Path
import sys
import numpy as np

def restore(data, directory):
    directory.mkdir(parents=True, exist_ok=True)
    count = 0
    with np.load(Path(__file__).with_name('predicted_gaps.npz'), allow_pickle=False) as gaps:
        for dataset in ('afm_height', 'pfm_amplitude', 'topography', 'kpfm', 'stem'):
            with np.load(data / (dataset + '.npz'), allow_pickle=False) as source:
                for key in sorted(source.files):
                    if not key.endswith('__mask'):
                        continue
                    sid = key.removesuffix('__mask')
                    mask = source[key].astype(bool)
                    mean = source[sid + '__masked'].astype(np.float32)
                    std = np.zeros_like(mean)
                    mean[mask] = gaps[sid + '_mean']
                    std[:] = gaps[sid + '_std']
                    for name, arr in [('mean', mean), ('std', std)]:
                        assert arr.shape == (256, 256) and np.isfinite(arr).all()
                        np.save(directory / (sid + '_' + name + '.npy'), arr)
                    count += 1
    assert count == 122
    print('Recovered 122 means and 122 standard deviations.')

if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit('Usage: python restore_predictions.py DATA_DIRECTORY OUTPUT_DIRECTORY')
    restore(Path(sys.argv[1]), Path(sys.argv[2]))

