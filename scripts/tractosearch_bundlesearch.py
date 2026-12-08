#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Simon Allam

import argparse
import glob
import json
import os
import time

import numpy as np

from tractosearch.io import load_slines, save_slines
from tractosearch.resampling import resample_arrseq_to_array
from tractosearch.transform import apply_transform
from tractosearch.bundlesearch import WEIGHTS, point_metric, profile_metric, segment_bundle


DESCRIPTION = """
    BundleSearch, step 2: atlas-based bundle segmentation with exact (weighted) search.
    The subject moves to the atlas space; the atlas is prepared once with
    tractosearch_bundlesearch_atlas.py ("atlas_folder", one .npz per bundle).

    0. Global: the given linear transform brings the subject to the atlas space.
    For each atlas bundle, by default (no local ICP): one exact weighted search
    with the bundle threshold (step 4 below). With "--icp", steps 1-3 come first:
    1. Neighborhood: exact weighted search with a loose radius ("--nb_radius").
       Steps 1-3 use the isotropic envelope of the weights (for mahalanobis: the
       sphere around each tolerance ellipsoid, a lower bound of the distance), so
       the bound of step 3 is simply shift + threshold; "--no_envelope" uses the
       weights themselves. flat and std are isotropic: same result either way.
    2. Local ICP (rigid, "--transformation_type"): neighborhood -> atlas bundle. It is discarded
       (global alignment kept) if it moves the atlas bundle by more than
       "--max_local_shift" on average: a local correction, not a relocation.
    3. Radius check: the radius that contains every streamline step 4 can keep
       is computed from the local transform and the weights; the search of
       step 1 is run again only if it was too small. So step 4 is exactly
       a search over the whole tractogram.
    4. Exact weighted search with the bundle threshold, both orientations of
       the subject streamline (never of the atlas, so the weights stay in place).
       "--weights": flat (plain MDF, the default), std (1/spread of the atlas bundle)
       or mahalanobis (inverse square root of the 3x3 spread at each position).

    Outputs (out_folder):
      results.json  {bundle: {"indices": [...], "scores": [...]}}, same format as
                    BundleSeg (scilpy): indices into "in_tractogram", scores = distance (mm)
      report.json   per-bundle local transform, sizes, radii, and the time of each step
      <bundle>.trk  segmented streamlines, in the in_tractogram space (unless --indices_only)

    Thresholds: "--config" (json {"<bundle>.trk": mm}, BundleSeg's config_fss.json)
    and/or "--threshold" for bundles not in the config.

    Example (ANTs registration of the subject T1 to the atlas template):
        antsRegistrationSyNQuick.sh -d 3 -f mni.nii.gz -m sub01_t1.nii.gz -t a -o sub01_to_mni_
        ConvertTransformFile 3 sub01_to_mni_0GenericAffine.mat sub01_to_mni_ras.txt --hm --ras

        tractosearch_bundlesearch_atlas.py atlas/pop_average/*.trk atlas_bundlesearch/
        tractosearch_bundlesearch.py sub01_tracking.trk atlas_bundlesearch/ sub01_bundles/ \\
            --config config_fss.json --inv_transform sub01_to_mni_ras.txt
    """

EPILOG = """
    References:
        [StOnge2022] St-Onge E. et al. Fast Streamline Search:
            An Exact Technique for Diffusion MRI Tractography.
            Neuroinformatics, 2022.
        [StOnge2023] St-Onge E., Schilling K.G., Rheault F. BundleSeg: a versatile,
            reliable and reproducible approach to white matter bundle segmentation.
            CDMRI, 2023.
    """


def _build_arg_parser():
    p = argparse.ArgumentParser(description=DESCRIPTION, epilog=EPILOG,
                                formatter_class=argparse.RawTextHelpFormatter)

    p.add_argument('in_tractogram',
                   help='Streamlines to segment')

    p.add_argument('atlas_folder',
                   help='Atlas prepared by tractosearch_bundlesearch_atlas.py (.npz per bundle)')

    p.add_argument('out_folder',
                   help='Output folder')

    p.add_argument('--config',
                   help='Threshold per bundle in mm, json {"<bundle>.trk": mm} (BundleSeg config)')

    p.add_argument('--threshold', type=float,
                   help='Threshold in mm for bundles not in "--config"')

    p.add_argument('--bundles', nargs='+',
                   help='Only segment these bundles (names without extension)')

    p.add_argument('--weights', default='flat', choices=WEIGHTS,
                   help='Point-wise weights of the final search, [%(default)s]')

    p.add_argument('--weights_file',
                   help='Hand-set weight per position, replaces "--weights" (.txt or .npy, one value \n'
                        'per mean-point, from the start of the oriented atlas bundle). Divided by its \n'
                        'mean (weights average 1); 0 becomes 0.001 (the search stays exact).')

    p.add_argument('--shared_scale', action='store_true',
                   help='Multiply the weights of each atlas bundle by its "scale_<weights>" value, when its .npz \n'
                        'has one (e.g. sub-clusters of one bundle that keep the bundle scale, so a tight \n'
                        'sub-cluster is stricter than a loose one); without it, each bundle averages 1.')

    p.add_argument('--floor', type=float, default=0.1,
                   help='Minimum atlas spread, as a fraction of the mean spread, [%(default)s]')

    p.add_argument('--nb_radius', type=float, default=8.0,
                   help='Neighborhood radius in mm, weighted (moving streamlines of the ICP), [%(default)s]')

    p.add_argument('--max_shift', type=float, default=None,
                   help='Expected local shift in mm, sizes the first search (speed only, never changes \n'
                        'the result), [--nb_radius]')

    p.add_argument('--icp', action='store_true',
                   help="Add the local ICP: register each bundle's neighborhood to the atlas bundle before \n"
                        "the final search (default: none, the global transform only, one exact search)")

    p.add_argument('--transformation_type', default='rigid', choices=['rigid', 'similarity'],
                   help='Local ICP transformation type (with --icp), [%(default)s]')

    p.add_argument('--max_local_shift', type=float, default=10.0,
                   help='Discard the local ICP if it moves the atlas bundle by more than this, \n'
                        'on average in mm (the global alignment is kept), [%(default)s]')

    p.add_argument('--no_icp', action='store_true',
                   help=argparse.SUPPRESS)        # old flag: no ICP is now the default (kept for old commands)

    p.add_argument('--no_envelope', action='store_true',
                   help='Steps 1-3 with the weights themselves instead of their isotropic envelope \n'
                        '(only changes mahalanobis; both are exact, the envelope needs fewer second searches).')

    p.add_argument('--nb_mpts', type=int, default=4,
                   help='Number of mean-points for the neighborhood search, [%(default)s] \n'
                        'a lower bound of the full distance: does not change the result, only the time.')

    p.add_argument('--in_nii', default=None,
                   help='Input anatomy (nifti), for non ".trk" tractogram')

    p.add_argument('--indices_only', action='store_true',
                   help='Only save results.json and report.json (no .trk)')

    p.add_argument('--output_format', default="trk",
                   help='Output tractogram format, [%(default)s]')

    p.add_argument('--cpu', type=int, default=4,
                   help='Number of cpu core (resampling, Fast Streamlines search with LpqTree), [%(default)s]')

    group = p.add_argument_group('transforms',
                                 'Apply linear transform to in_tractogram for the search,\n '
                                 'resulting streamlines will still be in the in_tractogram space')
    gm = group.add_mutually_exclusive_group()
    gm.add_argument('--transform',
                    help='Linear (affine) transform (.txt or .npy)')

    gm.add_argument('--inv_transform',
                    help='Apply the inverse linear (affine) transform (.txt or .npy)')

    return p


def load_matrix(filename):
    return np.load(filename) if filename.endswith(".npy") else np.loadtxt(filename)


def main():
    parser = _build_arg_parser()
    args = parser.parse_args()
    timing = {}
    tic_all = time.perf_counter()

    input_header = args.in_tractogram
    if args.in_nii:
        input_header = args.in_nii
    else:
        assert ".trk" in args.in_tractogram, "Non-'.trk' files requires a Nifti file ('--in_nii')"

    # Atlas bundles and thresholds
    atlas_files = sorted(glob.glob(os.path.join(args.atlas_folder, "*.npz")))
    if args.bundles:
        atlas_files = [f for f in atlas_files if os.path.basename(f)[:-4] in args.bundles]
    assert atlas_files, f"No atlas bundle (.npz) in {args.atlas_folder}"

    thresholds = {}
    if args.config:
        with open(args.config) as f:
            thresholds = {k.split('.')[0]: float(v) for k, v in json.load(f).items()}

    # Load input Tractogram
    tic = time.perf_counter()
    slines = load_slines(args.in_tractogram, input_header, arrseq=True)
    timing["load"] = time.perf_counter() - tic

    # Resample streamlines (all atlas bundles share the same number of mean-points)
    tic = time.perf_counter()
    nb_pts = np.load(atlas_files[0])["slines"].shape[1]
    slines_arr = resample_arrseq_to_array(slines, nb_pts, nb_cpu=args.cpu, out_dtype=np.float32)
    timing["resample"] = time.perf_counter() - tic

    # Global transform to the atlas space
    tic = time.perf_counter()
    if args.transform:
        trfo = load_matrix(args.transform)
        slines_arr = apply_transform(slines_arr, trfo[:3, :3], trfo[0:3, 3]).astype(np.float32)
    elif args.inv_transform:
        trfo = np.linalg.inv(load_matrix(args.inv_transform))
        slines_arr = apply_transform(slines_arr, trfo[:3, :3], trfo[0:3, 3]).astype(np.float32)
    slines_arr = np.ascontiguousarray(slines_arr, dtype=np.float32)
    timing["transform"] = time.perf_counter() - tic

    # Segment each bundle
    tic = time.perf_counter()
    results, report = {}, {}
    for atlas_file in atlas_files:
        name = os.path.basename(atlas_file)[:-4]
        threshold = thresholds.get(name, args.threshold)
        assert threshold, f"No threshold for {name}: add it to --config or use --threshold"

        atlas = dict(np.load(atlas_file))
        assert atlas["slines"].shape[1] == nb_pts, f"{name}: atlas bundles must share the same resampling"
        if args.weights_file:
            profile = load_matrix(args.weights_file).ravel()
            assert len(profile) == nb_pts, f"--weights_file: {len(profile)} values, the atlas has {nb_pts} points"
            metric = profile_metric(profile)
        else:
            metric = point_metric(atlas["cov"], args.weights, floor=args.floor)
            if args.shared_scale and f"scale_{args.weights}" in atlas:
                metric = metric * float(atlas[f"scale_{args.weights}"])

        ids, scores, info = segment_bundle(slines_arr, atlas, metric, threshold,
                                           nb_radius=args.nb_radius, max_shift=args.max_shift,
                                           transform_type=args.transformation_type if args.icp and not args.no_icp else None,
                                           max_local_shift=args.max_local_shift,
                                           nb_mpts=args.nb_mpts, nb_cpu=args.cpu,
                                           envelope=not args.no_envelope)
        results[name] = {"indices": ids.tolist(), "scores": np.round(scores.astype(float), 4).tolist()}
        report[name] = info
        print(f"{name}: {info['nb_kept']} streamlines (neighborhood {info['nb_neighborhood']}, "
              f"candidates {info['nb_candidates']}), {info['time']['total']:.2f}s")
    timing["bundles"] = time.perf_counter() - tic

    # Save results
    tic = time.perf_counter()
    if not os.path.exists(args.out_folder):
        os.makedirs(args.out_folder)

    with open(os.path.join(args.out_folder, "results.json"), "w") as f:
        json.dump(results, f)

    if not args.indices_only:
        slines_obj = np.empty(len(slines), dtype=object)
        for i, sline in enumerate(slines):
            slines_obj[i] = sline
        for name, res in results.items():
            if res["indices"]:
                output_name = os.path.join(args.out_folder, f"{name}.{args.output_format}")
                save_slines(output_name, slines_obj, indices=np.asarray(res["indices"]), ref_file=input_header)
    timing["save"] = time.perf_counter() - tic
    timing["total"] = time.perf_counter() - tic_all

    with open(os.path.join(args.out_folder, "report.json"), "w") as f:
        json.dump({"args": vars(args), "nb_slines": len(slines), "timing": timing, "bundles": report}, f, indent=1)

    print(f"{len(slines)} streamlines, {len(results)} bundles, total {timing['total']:.1f}s "
          f"(load {timing['load']:.1f}s, resample {timing['resample']:.1f}s, bundles {timing['bundles']:.1f}s)")


if __name__ == '__main__':
    main()
