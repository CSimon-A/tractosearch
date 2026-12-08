#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Simon Allam

import argparse
import csv
import os
import time

import numpy as np

from tractosearch.io import load_slines
from tractosearch.resampling import resample_slines_to_array
from tractosearch.bundlesearch import prepare_atlas_bundle, point_metric


DESCRIPTION = """
    BundleSearch, step 1 (once per atlas): atlas bundle statistics.
    For each atlas bundle (in atlas space):
      - resample each streamline to "--resample" mean-points,
      - orient all streamlines the same way (start = lower coordinate along the main axis),
      - compute the centroid line and, at each position, the 3x3 covariance of the
        atlas points (the spread "bubble"); its trace gives the spread used by "std",
        the full matrix is used by "mahalanobis" (see tractosearch_bundlesearch.py).

    One "<bundle>.npz" per bundle (oriented mean-points, centroid, covariance, endpoints),
    with the bundle name = file name without extension, plus:
      summary.csv   one row per bundle (size, spread, weights range, time)
      profiles.csv  one row per bundle and position (spread, std weight, spread along
                    the three axes of the bubble), for plots

    Example:
        tractosearch_bundlesearch_atlas.py atlas/pop_average/*.trk atlas_bundlesearch/
    """

EPILOG = """
    References:
        [StOnge2022] St-Onge E. et al. Fast Streamline Search:
            An Exact Technique for Diffusion MRI Tractography.
            Neuroinformatics, 2022.
    """


def _build_arg_parser():
    p = argparse.ArgumentParser(description=DESCRIPTION, epilog=EPILOG,
                                formatter_class=argparse.RawTextHelpFormatter)

    p.add_argument('atlas_tractograms', nargs='+',
                   help='Atlas bundles, one file per bundle')

    p.add_argument('out_folder',
                   help='Output folder (one .npz per bundle)')

    p.add_argument('--resample', type=int, default=16,
                   help='Resample the number of mean-points in streamlines, [%(default)s] \n'
                        'must be a multiple of the search mean-points (4) and of the ICP mean-points (8)')

    p.add_argument('--floor', type=float, default=0.1,
                   help='Minimum spread, as a fraction of the mean spread (for the reported weights), [%(default)s]')

    p.add_argument('--ref_nii', default=None,
                   help='reference anatomy (nifti), for non ".trk" tractogram')

    return p


def main():
    parser = _build_arg_parser()
    args = parser.parse_args()

    if not os.path.exists(args.out_folder):
        os.makedirs(args.out_folder)

    summary, profiles = [], []
    tic_all = time.perf_counter()
    for atlas_tractogram in args.atlas_tractograms:
        name = os.path.basename(atlas_tractogram).split('.')[0]

        ref_header = args.ref_nii if args.ref_nii else atlas_tractogram
        if not args.ref_nii:
            assert ".trk" in atlas_tractogram, "Non-'.trk' files requires a Nifti file ('--ref_nii')"

        tic = time.perf_counter()
        slines = load_slines(atlas_tractogram, ref_header)
        slines_arr = resample_slines_to_array(slines, args.resample, meanpts_resampling=True, out_dtype=np.float32)
        atlas = prepare_atlas_bundle(slines, slines_arr)
        np.savez(os.path.join(args.out_folder, f"{name}.npz"), **atlas)
        elapsed = time.perf_counter() - tic

        # Readable profiles (the weights themselves are rebuilt from "cov" at search time)
        cov = atlas["cov"]
        sigma = np.sqrt(np.trace(cov, axis1=1, axis2=2))
        w_std = point_metric(cov, "std", floor=args.floor)[:, 0, 0]
        sigma_axes = np.sqrt(np.maximum(np.linalg.eigvalsh(cov), 0.0))[:, ::-1]
        for i in range(len(sigma)):
            profiles.append([name, i, sigma[i], w_std[i], *sigma_axes[i]])

        summary.append([name, len(slines), args.resample, sigma.min(), sigma.mean(), sigma.max(),
                        w_std.min(), w_std.max(), np.mean(sigma_axes[:, 0] / sigma_axes[:, 2]), elapsed])
        print(f"{name}: {len(slines)} streamlines, spread {sigma.min():.1f}-{sigma.max():.1f} mm, "
              f"std weights {w_std.min():.2f}-{w_std.max():.2f}, {elapsed:.2f}s")

    with open(os.path.join(args.out_folder, "summary.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["bundle", "nb_slines", "nb_pts", "sigma_min", "sigma_mean", "sigma_max",
                         "w_std_min", "w_std_max", "mean_axes_ratio", "time_s"])
        writer.writerows([[r[0], r[1], r[2]] + [round(float(v), 4) for v in r[3:]] for r in summary])

    with open(os.path.join(args.out_folder, "profiles.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["bundle", "point", "sigma", "w_std", "sigma_axis1", "sigma_axis2", "sigma_axis3"])
        writer.writerows([[r[0], r[1]] + [round(float(v), 4) for v in r[2:]] for r in profiles])

    print(f"{len(summary)} bundles in {time.perf_counter() - tic_all:.1f}s -> {args.out_folder}")


if __name__ == '__main__':
    main()
