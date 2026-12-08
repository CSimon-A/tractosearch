# Simon Allam

"""
BundleSearch: atlas-based bundle segmentation with exact (weighted) streamline search.

Atlas side, once per atlas (in atlas space):
    prepare_atlas_bundle()  oriented mean-points, centroid line, 3x3 covariance per point
    point_metric()          per-point linear map M_i: "flat", "std" or "mahalanobis"

Subject side, per atlas bundle (subject already globally registered to atlas space):
    1. neighborhood_search()  exact weighted search with a loose radius (on mean-points)
    2. local_register()       rigid (or similarity) ICP: neighborhood -> atlas bundle
    3. required_radius()      radius that provably contains every streamline step 4 can keep
    4. weighted_search()      exact weighted search with the bundle threshold (mean-points first)
segment_bundle() runs the four steps. Steps 1-3 use the isotropic envelope of the weights
(envelope_metric(): the sphere around each tolerance ellipsoid), step 4 the weights themselves.
For "flat" and "std" the envelope is the metric itself.

The weighted distance between a subject streamline s and an atlas streamline a,
both resampled to N mean-points, is
    d_w(s, a) = 1/N sum_i || M_i (s_i - a_i) ||,  minimum over both orientations of s.
It is the L21 distance after mapping the points of both streamlines by M_i,
so lpqtree stays exact. Only the subject is flipped, so M_i stays attached
to the atlas position i.
"""

import time

import numpy as np
import lpqtree
from lpqtree.lpqpydist import l21

from tractosearch.resampling import aggregate_meanpts
from tractosearch.search import radius_search
from tractosearch.group import group_to_centroid
from tractosearch.transform import register, apply_transform


WEIGHTS = ("flat", "std", "mahalanobis")


# ------------------------------------------------------------------ atlas side
def orient_slines(slines_arr, center_radius=24.0, max_iter=10):
    """
    Orient all streamlines in the same direction, then anchor the start:
    start = lower coordinate along the bundle main axis
    (for RAS: left -> right, posterior -> anterior, inferior -> superior).

    1. group_to_centroid(): flip to match a central streamline (starting orientation).
    2. Flip each streamline whose reversed version is closer to the mean line (all points),
       until none flips. On the 51 atlas bundles, randomly flipped inputs gave the same result.

    Parameters
    ----------
    slines_arr : numpy array (nb_slines x nb_pts x d)
        Streamlines with resampled array representation
    center_radius : float
        Only affects the starting orientation (12, 24 and 48 gave the same result on the atlas).
        group_to_centroid() flips every streamline to match the one with the most
        neighbours; two streamlines are neighbours if the SUM of their point-wise
        distances is below center_radius (radius_search() convention, not mm per point).
        24 with 16 points = 1.5 mm per point on average.
    max_iter : integer
        Maximum number of passes to the mean line

    Returns
    -------
    oriented : numpy array (nb_slines x nb_pts x d)
        Oriented streamlines
    flips : numpy array bool (nb_slines)
        Streamlines reversed compared to the input
    """
    oriented = np.array(slines_arr)
    group_to_centroid(oriented, radius_search(oriented, None, radius=center_radius, resample=oriented.shape[1]))
    for _ in range(max_iter):
        mean = oriented.mean(axis=0)
        flip = l21(np.flip(oriented, axis=1) - mean) < l21(oriented - mean)
        if not np.any(flip):
            break
        oriented[flip] = np.flip(oriented[flip], axis=1)
    flips = np.any(oriented != slines_arr, axis=(1, 2))

    # Anchor: start = lower coordinate along the main axis
    centroid = np.mean(oriented, axis=0)
    axis = np.argmax(np.abs(centroid[-1] - centroid[0]))
    if centroid[0, axis] > centroid[-1, axis]:
        oriented, flips = np.ascontiguousarray(np.flip(oriented, axis=1)), ~flips
    return oriented, flips


def prepare_atlas_bundle(slines, slines_arr):
    """
    Atlas bundle statistics for BundleSearch, computed once per atlas.

    Parameters
    ----------
    slines : list of numpy array
        Atlas bundle streamlines (only the endpoints are used)
    slines_arr : numpy array (nb_slines x nb_pts x d)
        Same streamlines, resampled (mean-points)

    Returns
    -------
    res : dict
        "slines" : oriented streamlines (nb_slines x nb_pts x d)
        "centroid" : centroid line (nb_pts x d)
        "cov" : covariance of the atlas points at each position (nb_pts x d x d),
                the spread "bubble"; sqrt(trace) = RMS distance to the centroid
        "endpoints" : oriented start / end point of each streamline (nb_slines x 2 x d)
    """
    oriented, flips = orient_slines(slines_arr)
    centroid = np.mean(oriented, axis=0, dtype=np.float64)
    diff = oriented - centroid
    cov = np.einsum('inj,ink->njk', diff, diff) / len(oriented)

    endpoints = np.array([[s[-1], s[0]] if f else [s[0], s[-1]] for s, f in zip(slines, flips)])
    return {"slines": oriented, "centroid": centroid, "cov": cov, "endpoints": endpoints}


# ------------------------------------------------------------------ weights
def point_metric(cov, weights="std", floor=0.1):
    """
    Per-point linear map M_i of the weighted distance, from the atlas spread.

    "flat"        M_i = I                                   (plain MDF, as BundleSeg)
    "std"         M_i = w_i I,   w_i = (1/sigma_i) / mean(1/sigma),
                  sigma_i = sqrt(trace(C_i)), the RMS distance to the centroid
    "mahalanobis" M_i = C_i^(-1/2) / mean_i(det(C_i^(-1/2))^(1/3)),
                  a gap along a wide direction of the spread counts less than across it;
                  equal to "std" when the spread is isotropic

    Both keep a mean scale of 1, so the threshold stays in mm.

    Parameters
    ----------
    cov : numpy array (nb_pts x d x d)
        Covariance of the atlas points at each position (prepare_atlas_bundle())
    weights : str
        "flat", "std" or "mahalanobis"
    floor : float
        Minimum spread, as a fraction of the mean spread (avoids huge weights)

    Returns
    -------
    metric : numpy array (nb_pts x d x d)
        Linear map applied to each point before the L21 search
    """
    nb_pts, dim = cov.shape[:2]
    sigma = np.sqrt(np.trace(cov, axis1=1, axis2=2))

    if weights == "flat":
        return np.tile(np.eye(dim), (nb_pts, 1, 1))

    if weights == "std":
        sigma = np.maximum(sigma, floor * sigma.mean())
        w = (1.0 / sigma) / np.mean(1.0 / sigma)
        return w[:, None, None] * np.eye(dim)

    if weights == "mahalanobis":
        evals, evecs = np.linalg.eigh(cov)
        sigma_axes = np.maximum(np.sqrt(np.maximum(evals, 0.0)), floor * sigma.mean() / np.sqrt(dim))
        inv = 1.0 / sigma_axes
        metric = np.einsum('ijk,ik,ilk->ijl', evecs, inv, evecs)
        return metric / np.mean(np.prod(inv, axis=1) ** (1.0 / dim))

    raise ValueError(f"weights must be one of {WEIGHTS}")


def profile_metric(profile, dim=3, floor=1e-3):
    """
    Hand-set per-position weights (isotropic): M_i = w_i I, with w = profile / mean(profile),
    so the weights average 1 like "std". Position 0 is the start of the oriented atlas bundle
    (prepare_atlas_bundle(): lower coordinate along the main axis, e.g. left for a CC bundle).

    A weight of 0 would make step 3's bound infinite (M_i^-1), so weights below
    floor x mean are raised to it (0 -> 0.001): the position then barely counts,
    and the search stays exact.

    Parameters
    ----------
    profile : array-like (nb_pts)
        One weight per mean-point
    dim : integer
        Point dimension
    floor : float
        Minimum weight, as a fraction of the mean weight

    Returns
    -------
    metric : numpy array (nb_pts x d x d)
    """
    w = np.asarray(profile, dtype=np.float64).ravel()
    if np.any(w < 0) or w.mean() <= 0:
        raise ValueError("weights must be >= 0 with a positive mean")
    w = np.maximum(w / w.mean(), floor)
    w = w / w.mean()
    return w[:, None, None] * np.eye(dim)


def envelope_metric(metric):
    """
    Isotropic envelope of a per-point metric, for steps 1-3 of segment_bundle().

    u_i = smallest singular value of M_i (the weight of the loosest direction), so
    u_i |v| <= |M_i v| for every gap v: d_U <= d_M, a lower bound of the weighted distance.
    Seen as tolerances, the sphere of U contains the ellipsoid of M at every point.
    A rotation does not change d_U, so step 3's bound is simply shift + threshold.

    Returns
    -------
    envelope : numpy array (nb_pts x d x d)
        u_i I (the metric itself if it is already isotropic: "flat", "std", profiles)
    rho : float
        mean(u_i) / mean(det(M_i)^(1/d)), 1 for an isotropic metric (< 1 otherwise).
        The radii of steps 1-2 are scaled by rho, so they stay in "mm on average"
        (the envelope weights average rho, not 1).
    """
    dim = metric.shape[1]
    diag = metric[:, 0, 0]
    if np.array_equal(metric, diag[:, None, None] * np.eye(dim)):
        return metric, 1.0
    sv = np.linalg.svd(metric, compute_uv=False)
    u = sv.min(axis=1)
    rho = float(np.mean(u) / np.mean(np.prod(sv, axis=1) ** (1.0 / dim)))
    return u[:, None, None] * np.eye(dim), rho


def apply_metric(slines_arr, metric):
    """Map each point i of every streamline by M_i (float32, contiguous)"""
    metric = metric.astype(np.float32)
    diag = metric[:, 0, 0]
    if np.array_equal(metric, diag[:, None, None] * np.eye(3, dtype=np.float32)):
        return np.ascontiguousarray(slines_arr * diag[None, :, None], dtype=np.float32)
    return np.einsum('ijk,nik->nij', metric, slines_arr.astype(np.float32, copy=False))


def metric_meanpts(metric, nb_mpts, flip=False):
    """
    Linear map from a streamline (nb_pts x d, flattened) to the "nb_mpts" mean-points
    of its weighted points M_i s_i (s reversed if flip), as a (nb_pts*d x nb_mpts*d) matrix,
    so a whole tractogram is mapped with one matrix product.
    """
    nb_pts, dim = metric.shape[:2]
    proj = np.zeros((nb_pts, dim, nb_mpts, dim), dtype=np.float32)
    for i in range(nb_pts):
        j = nb_pts - 1 - i if flip else i           # subject point compared with atlas point i
        proj[j, :, i * nb_mpts // nb_pts, :] += metric[i].T * (nb_mpts / nb_pts)
    return proj.reshape(nb_pts * dim, nb_mpts * dim)


# ------------------------------------------------------------------ subject side
def neighborhood_search(slines_arr, atlas_arr, metric, radius, nb_mpts=4, nb_cpu=4):
    """
    Weighted distance from each subject streamline to its nearest atlas streamline,
    on mean-points of the weighted points (a lower bound of d_w), kept if <= radius.
    Both orientations of the subject, never of the atlas.

    Parameters
    ----------
    slines_arr : numpy array (nb_slines x nb_pts x d)
        Subject streamlines (float32, contiguous), in atlas space
    atlas_arr : numpy array (nb_atlas x nb_pts x d)
        Oriented atlas bundle
    metric : numpy array (nb_pts x d x d)
        Per-point linear map (point_metric())
    radius : float
        Search radius in mm (mean point-wise weighted distance)
    nb_mpts : integer
        Number of mean-points for the search (divides nb_pts)
    nb_cpu : integer
        Number of processor cores (multithreading)

    Returns
    -------
    ids : numpy array int
        Subject streamlines within the radius (sorted)
    dists : numpy array
        Their distance to the nearest atlas streamline (mm, lower bound of d_w)
    """
    nb_slines, nb_pts, dim = slines_arr.shape
    flat = slines_arr.reshape((nb_slines, -1))
    atlas_mpts = aggregate_meanpts(apply_metric(atlas_arr, metric), nb_mpts)

    # |center_w(s) - center_w(a)| <= d_w(s, a): skip streamlines far from every atlas center
    atlas_center = atlas_mpts.mean(axis=1)
    low, up = atlas_center.min(axis=0) - radius, atlas_center.max(axis=0) + radius

    nn = lpqtree.KDTree(metric="l21", n_neighbors=1, radius=radius * nb_mpts)
    nn.fit(atlas_mpts)
    best = np.full(nb_slines, np.inf, dtype=np.float32)
    for flip in (False, True):
        proj = metric_meanpts(metric, nb_mpts, flip=flip)
        center = np.dot(flat, proj.reshape((-1, nb_mpts, dim)).mean(axis=1))
        ids = np.flatnonzero(np.all((center >= low) & (center <= up), axis=1))
        if len(ids) > 0:
            qry = np.dot(flat[ids], proj).reshape((-1, nb_mpts, dim))
            rows, _, dists = nn.radius_knn(qry, 1, radius * nb_mpts, n_jobs=nb_cpu)
            np.minimum.at(best, ids[rows], dists / nb_mpts)

    ids = np.flatnonzero(best <= radius)
    return ids, best[ids]


def local_register(slines_arr, atlas_arr, transform_type="rigid", simplify_bin=6.0, nb_cpu=4):
    """
    Iterative closest point (tractosearch.transform.register): subject neighborhood
    (moving) -> atlas bundle (fixed). Returns the transform (mtx, t): x -> mtx x + t.
    Both sets are simplified on a "simplify_bin" (mm) grid inside register() (speed).
    """
    if slines_arr.shape[1] % 8 == 0:
        # exact 8 mean-points (register() works at 2, 4, 8)
        slines_arr = aggregate_meanpts(slines_arr, 8)
        atlas_arr = aggregate_meanpts(atlas_arr, 8)
    return register(slines_arr, atlas_arr, list_mpts=(2, 4, 8), transform_type=transform_type,
                    simplify_bin=simplify_bin, nb_cpu=nb_cpu)


def required_radius(atlas_arr, metric, mtx, t, threshold):
    """
    Radius of the neighborhood search that contains every subject streamline
    the weighted search can keep after the local transform T(x) = mtx x + t.

    If d_w(T s, a) <= threshold, then (triangle inequality, s_i = T^-1(a_i) + mtx^-1 (T s_i - a_i))
        d_w(s, a) <= 1/N sum_i |M_i (T^-1(a_i) - a_i)| + max_i |M_i mtx^-1 M_i^-1| * threshold
    The first term (shift) is taken over the worst atlas streamline; the factor is 1
    for a rotation with isotropic weights ("flat", "std").

    Returns
    -------
    radius : float
        Required radius (mm)
    shift : float
        Mean displacement of the atlas points by T^-1 (mm, unweighted, for reporting)
    """
    nb_pts = atlas_arr.shape[1]
    inv_mtx = np.linalg.inv(mtx)
    back = apply_transform(atlas_arr - t, inv_mtx) - atlas_arr
    shift_w = np.max(l21(apply_metric(back, metric))) / nb_pts
    factor = np.max(np.linalg.norm(metric @ inv_mtx @ np.linalg.inv(metric), ord=2, axis=(1, 2)))
    return float(shift_w + factor * threshold), float(np.mean(np.linalg.norm(back, axis=2)))


def weighted_search(slines_arr, atlas_arr, centroid, metric, threshold, nb_mpts=4, nb_cpu=4):
    """
    Exact weighted search: distance d_w from each subject streamline to its nearest
    atlas streamline (both orientations of the subject, never of the atlas), kept if <= threshold.

    Parameters
    ----------
    slines_arr : numpy array (nb_slines x nb_pts x d)
        Subject streamlines, in atlas space (after the local transform)
    atlas_arr : numpy array (nb_atlas x nb_pts x d)
        Oriented atlas bundle
    centroid : numpy array (nb_pts x d)
        Atlas centroid line (only used to skip impossible orientations, exactly)
    metric : numpy array (nb_pts x d x d)
        Per-point linear map (point_metric())
    threshold : float
        Maximum weighted distance in mm (mean point-wise)
    nb_mpts : integer
        Mean-points of a first, coarse search (divides nb_pts): a lower bound of d_w,
        only the streamlines that pass it are searched on all points
    nb_cpu : integer
        Number of processor cores (multithreading)

    Returns
    -------
    ids : numpy array int
        Kept streamlines (indices in slines_arr)
    dists : numpy array
        Their weighted distance to the nearest atlas streamline (mm)
    """
    nb_pts = atlas_arr.shape[1]
    ref = apply_metric(atlas_arr, metric)
    ref_c = apply_metric(centroid[None], metric)

    # d_w(s, a) >= d_w(s, c) - d_w(a, c): skip orientations that cannot pass
    max_ac = np.max(l21(ref - ref_c)) / nb_pts
    qry_ids, qry = [], []
    for flip in (False, True):
        q = apply_metric(np.flip(slines_arr, axis=1) if flip else slines_arr, metric)
        keep = l21(q - ref_c) / nb_pts <= threshold + max_ac
        qry_ids.append(np.flatnonzero(keep))
        qry.append(q[keep])
    qry_ids, qry = np.concatenate(qry_ids), np.concatenate(qry)

    # Coarse search on mean-points (a lower bound of d_w, as in neighborhood_search)
    if len(qry_ids) > 0:
        nn = lpqtree.KDTree(metric="l21", n_neighbors=1, radius=threshold * nb_mpts)
        nn.fit(aggregate_meanpts(ref, nb_mpts))
        coarse, _, _ = nn.radius_knn(aggregate_meanpts(qry, nb_mpts), 1, threshold * nb_mpts, n_jobs=nb_cpu)
        qry_ids, qry = qry_ids[coarse], qry[coarse]

    # Exact search on all points, for the streamlines that passed
    best = np.full(len(slines_arr), np.inf, dtype=np.float32)
    if len(qry_ids) > 0:
        nn = lpqtree.KDTree(metric="l21", n_neighbors=1, radius=threshold * nb_pts)
        nn.fit(ref)
        rows, _, dists = nn.radius_knn(qry, 1, threshold * nb_pts, n_jobs=nb_cpu)
        np.minimum.at(best, qry_ids[rows], dists / nb_pts)

    ids = np.flatnonzero(best <= threshold)
    return ids, best[ids]


def segment_bundle(slines_arr, atlas, metric, threshold, nb_radius=8.0, max_shift=None,
                   transform_type=None, max_local_shift=10.0, min_icp=10, nb_mpts=4, nb_cpu=4,
                   envelope=True):
    """
    BundleSearch for one atlas bundle: neighborhood search -> local ICP -> weighted search.

    Parameters
    ----------
    slines_arr : numpy array (nb_slines x nb_pts x d)
        Whole subject tractogram, resampled (float32, contiguous), globally registered to the atlas
    atlas : dict
        Atlas bundle ("slines", "centroid"), see prepare_atlas_bundle()
    metric : numpy array (nb_pts x d x d)
        Per-point linear map, see point_metric()
    threshold : float
        Final (weighted) distance threshold in mm
    nb_radius : float
        Neighborhood radius in mm (weighted), defines the moving streamlines of the ICP
    max_shift : float or None
        Expected local shift (mm), only sizes the first search so that a second one is rarely needed
        (speed only, never changes the result); None: nb_radius
    transform_type : str or None
        "rigid" or "similarity" (the local ICP); None (default) skips it: one exact search
    max_local_shift : float
        The ICP is discarded (global alignment kept) if it moves the atlas points
        by more than this on average (mm): a local correction, not a relocation
    min_icp : integer
        Minimum neighborhood size to run the ICP (identity otherwise)
    nb_mpts : integer
        Number of mean-points of the neighborhood search and of the coarse final search (speed only)
    nb_cpu : integer
        Number of processor cores (multithreading)
    envelope : bool
        Steps 1-3 with the isotropic envelope of the metric (envelope_metric(), default),
        or with the metric itself (then step 3's bound includes a rotation "stretch factor"
        for anisotropic weights). Same result for "flat" and "std"; both are exact.

    Returns
    -------
    ids : numpy array int
        Subject streamlines in the bundle (sorted)
    dists : numpy array
        Their weighted distance to the atlas bundle (mm)
    info : dict
        Local transform, sizes, radii and timing of each step
    """
    atlas_arr = atlas["slines"]
    tic = time.perf_counter()

    # Steps 1-3 metric: the isotropic envelope (d_U <= d_M, rotation-free bound), or the metric itself
    search_metric, rho = envelope_metric(metric) if envelope else (metric, 1.0)

    # 1. Neighborhood: one weighted search, large enough to also cover step 3 in most cases.
    # Without the ICP, step 3's radius is the threshold itself: one search at the threshold is enough.
    max_shift = nb_radius if max_shift is None else max_shift
    radius = max(rho * nb_radius, threshold + rho * max_shift) if transform_type else threshold
    ids, dists = neighborhood_search(slines_arr, atlas_arr, search_metric, radius, nb_mpts=nb_mpts, nb_cpu=nb_cpu)
    nb_ids = ids[dists <= rho * nb_radius] if transform_type else ids[:0]
    t_search = time.perf_counter()

    # 2. Local ICP: neighborhood (moving) -> atlas bundle (fixed)
    mtx, t = np.eye(3), np.zeros(3)
    if transform_type and len(nb_ids) >= min_icp:
        mtx, t = local_register(slines_arr[nb_ids], atlas_arr, transform_type=transform_type, nb_cpu=nb_cpu)
    t_icp = time.perf_counter()

    # 3. "D": radius that contains every streamline step 4 can keep (searched again only if larger).
    # Step 4 keeps s if d_M(T s, a) <= threshold; then d_U(T s, a) <= threshold (d_U <= d_M), and undoing T
    # adds at most the shift of the atlas: d_U(s, a) <= shift + threshold (x 1 for a rotation, U isotropic).
    radius_req, shift = required_radius(atlas_arr, search_metric, mtx, t, threshold)
    icp_discarded = shift > max_local_shift
    if icp_discarded:
        mtx, t = np.eye(3), np.zeros(3)
        radius_req, _ = required_radius(atlas_arr, search_metric, mtx, t, threshold)
    searched_twice = radius_req > radius
    if searched_twice:
        ids, dists = neighborhood_search(slines_arr, atlas_arr, search_metric, radius_req, nb_mpts=nb_mpts,
                                         nb_cpu=nb_cpu)
    cand_ids = ids[dists <= radius_req]
    t_check = time.perf_counter()

    # 4. Exact weighted search with the bundle threshold
    moved = apply_transform(slines_arr[cand_ids], mtx, t).astype(np.float32)
    kept, scores = weighted_search(moved, atlas_arr, atlas["centroid"], metric, threshold, nb_mpts=nb_mpts, nb_cpu=nb_cpu)
    t_final = time.perf_counter()

    trfo = np.eye(4)
    trfo[:3, :3] = mtx
    trfo[:3, 3] = t
    info = {"threshold": threshold, "nb_radius": nb_radius, "envelope": bool(envelope), "rho": rho,
            "radius_first": radius, "nb_neighborhood": int(len(nb_ids)),
            "local_shift": shift, "icp_discarded": bool(icp_discarded), "radius_required": radius_req, "searched_twice": bool(searched_twice),
            "nb_candidates": int(len(cand_ids)), "nb_kept": int(len(kept)),
            "transform": trfo.tolist(),
            "time": {"neighborhood": t_search - tic, "icp": t_icp - t_search,
                     "radius_check": t_check - t_icp, "weighted_search": t_final - t_check,
                     "total": t_final - tic}}
    return cand_ids[kept], scores, info
