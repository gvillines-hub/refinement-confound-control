"""
Trajectory geometry metrics for hidden state analysis.

Two regimes:
  - within_pass: metrics computed over layer-indexed hidden states for one forward pass
  - across_step: metrics computed over step-indexed hidden states across multiple agent steps

The within_pass functions replicate established methodology (TaT, Curved Spacetime).
The across_step functions apply the same primitives to a less-explored domain.

All functions accept arrays of shape (n_points, hidden_dim) and return scalars or arrays
of length (n_points - 1) or (n_points - 2) depending on the metric's locality.
"""

import numpy as np
from typing import Optional


def displacements(trajectory: np.ndarray) -> np.ndarray:
    """Layer-to-layer or step-to-step displacement vectors.

    trajectory: (n_points, hidden_dim)
    returns: (n_points - 1, hidden_dim)
    """
    return np.diff(trajectory, axis=0)


def turning_angles(trajectory: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Angle between consecutive displacement vectors.

    Discrete proxy for curvature per Curved Spacetime (Nov 2025).
    Small angles -> nearly straight trajectory. Large angles -> sharp bends.

    Returns angles in radians, shape (n_points - 2,).
    """
    d = displacements(trajectory)
    # normalize each displacement
    norms = np.linalg.norm(d, axis=1, keepdims=True) + eps
    d_norm = d / norms
    # dot product of consecutive normalized displacements
    cos_angles = np.sum(d_norm[:-1] * d_norm[1:], axis=1)
    # numerical safety before arccos
    cos_angles = np.clip(cos_angles, -1.0, 1.0)
    return np.arccos(cos_angles)


def length_to_chord_ratio(trajectory: np.ndarray) -> float:
    """Global path-length divided by straight-line distance from start to end.

    Ratio of 1.0 means perfectly straight trajectory. Larger means more elongated/twisted.
    Per Curved Spacetime, used as global curvature proxy.
    """
    d = displacements(trajectory)
    path_length = float(np.sum(np.linalg.norm(d, axis=1)))
    chord = float(np.linalg.norm(trajectory[-1] - trajectory[0]))
    if chord < 1e-8:
        return float('inf')
    return path_length / chord


def consecutive_cosines(trajectory: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Cosine similarity between consecutive points (not displacements).

    Direct extension of your KV cosine instrumentation discipline.
    Returns shape (n_points - 1,).
    """
    a = trajectory[:-1]
    b = trajectory[1:]
    num = np.sum(a * b, axis=1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + eps
    return num / den


def discrete_torsion(trajectory: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Discrete torsion analog: how much does the trajectory twist out of its local plane.

    Computed as the signed angle between the plane defined by points (i-1, i, i+1)
    and the plane defined by points (i, i+1, i+2). High torsion means the trajectory
    is twisting in 3D rather than staying in a 2D plane.

    For high-dimensional spaces, we project onto the locally-defined 3D subspace
    spanned by three consecutive displacement vectors.

    Returns shape (n_points - 3,). The first valid index is i=1.
    """
    d = displacements(trajectory)
    if len(d) < 3:
        return np.array([])

    torsions = []
    for i in range(len(d) - 2):
        v1, v2, v3 = d[i], d[i + 1], d[i + 2]
        # normal to plane of (v1, v2)
        n1 = np.cross_vec_high_dim(v1, v2) if v1.shape[0] == 3 else _binormal(v1, v2)
        # normal to plane of (v2, v3)
        n2 = np.cross_vec_high_dim(v2, v3) if v2.shape[0] == 3 else _binormal(v2, v3)
        if n1 is None or n2 is None:
            torsions.append(0.0)
            continue
        n1_norm = np.linalg.norm(n1)
        n2_norm = np.linalg.norm(n2)
        if n1_norm < eps or n2_norm < eps:
            torsions.append(0.0)
            continue
        cos_t = np.dot(n1, n2) / (n1_norm * n2_norm)
        cos_t = np.clip(cos_t, -1.0, 1.0)
        torsions.append(float(np.arccos(cos_t)))
    return np.array(torsions)


def _binormal(v1: np.ndarray, v2: np.ndarray) -> Optional[np.ndarray]:
    """In high dimensions, the 'binormal' is computed as v2 - proj_v1(v2).

    Returns a vector orthogonal to v1 in the plane of (v1, v2), which serves
    the same role as the cross product binormal in 3D Frenet-Serret framing.
    """
    v1_norm_sq = np.dot(v1, v1)
    if v1_norm_sq < 1e-12:
        return None
    proj = (np.dot(v1, v2) / v1_norm_sq) * v1
    return v2 - proj


def cosine_to_reference(trajectory: np.ndarray, reference: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Cosine similarity from each point in trajectory to a fixed reference vector.

    Useful for: how close does the trajectory get to a known-good answer state,
    and at what point along the path does it get there?

    Returns shape (n_points,).
    """
    ref_norm = np.linalg.norm(reference) + eps
    point_norms = np.linalg.norm(trajectory, axis=1) + eps
    dots = trajectory @ reference
    return dots / (point_norms * ref_norm)


def cosine_to_start(trajectory: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Cosine similarity from each point to the trajectory's starting point.

    Tracks how far the trajectory has rotated away from its origin.
    """
    return cosine_to_reference(trajectory, trajectory[0], eps)


def cosine_to_end(trajectory: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Cosine similarity from each point to the trajectory's endpoint.

    Tracks convergence toward the final answer. In successful runs, this should
    rise relatively monotonically. In failed runs it may oscillate or never converge.
    """
    return cosine_to_reference(trajectory, trajectory[-1], eps)


def cosine_drift(trajectory: np.ndarray, eps: float = 1e-8) -> float:
    """Average rate of cosine change between consecutive points.

    High drift = trajectory is rotating quickly through semantic space.
    Low drift = trajectory is staying in one region.
    """
    cosines = consecutive_cosines(trajectory, eps)
    return float(np.mean(np.abs(np.diff(cosines)))) if len(cosines) > 1 else 0.0


def cosine_monotonicity_to_end(trajectory: np.ndarray, eps: float = 1e-8) -> float:
    """Fraction of consecutive steps where cosine-to-end increases (converges toward answer).

    Value of 1.0 means perfect monotonic convergence (every step gets closer to final).
    Value of 0.5 means no convergence pattern (random walk).
    Value near 0.0 means trajectory is moving AWAY from where it ends up (rare but interesting).
    """
    cos_end = cosine_to_end(trajectory, eps)
    if len(cos_end) < 2:
        return 0.5
    diffs = np.diff(cos_end)
    return float(np.mean(diffs >= 0))


def heat_kernel_density(
    point: np.ndarray,
    reference_set: np.ndarray,
    bandwidth: Optional[float] = None,
    eps: float = 1e-8,
) -> float:
    """Gaussian heat kernel density estimate at `point` given a reference cloud.

    This is the "horseshoes" measurement primitive: did the trajectory land in a
    high-density region of known-good (or known-bad) answer states?

    point: shape (hidden_dim,)
    reference_set: shape (n_references, hidden_dim) - the cloud to score against
    bandwidth: kernel width. If None, use median pairwise distance heuristic.

    Returns: scalar density. Higher means point is deeper inside the reference cloud.
    """
    if bandwidth is None:
        # Silverman's rule of thumb is unreliable in high dim; use median pairwise distance
        n_sample = min(100, len(reference_set))
        idx = np.random.choice(len(reference_set), n_sample, replace=False)
        sample = reference_set[idx]
        pairwise = np.linalg.norm(sample[:, None, :] - sample[None, :, :], axis=-1)
        upper_tri = pairwise[np.triu_indices_from(pairwise, k=1)]
        bandwidth = float(np.median(upper_tri)) + eps

    sq_dists = np.sum((reference_set - point) ** 2, axis=1)
    kernel_vals = np.exp(-sq_dists / (2 * bandwidth ** 2))
    return float(np.mean(kernel_vals))


def horseshoes_score(
    trajectory_endpoint: np.ndarray,
    correct_cloud: np.ndarray,
    incorrect_cloud: Optional[np.ndarray] = None,
    bandwidth: Optional[float] = None,
) -> dict:
    """The horseshoes measurement: did the trajectory land close enough to a correct cluster?

    Cosine alone says "are we pointing the right direction." This says "are we IN
    the neighborhood that other correct trajectories also visited." A trajectory can
    point the right direction but land in an isolated outlier region. The ringer/leaner/
    miss distinction matters because the model's training distribution has structure.

    Returns dict with:
      - density_correct: heat kernel density in correct-answer cloud
      - density_incorrect: heat kernel density in incorrect-answer cloud (if provided)
      - ringer_ratio: density_correct / (density_correct + density_incorrect)
                      ~1.0 = solid ringer, ~0.5 = ambiguous, ~0.0 = landed in wrong cluster
      - nearest_correct_cosine: cosine to nearest member of correct cloud
      - mean_top5_correct_cosine: average cosine to 5 nearest correct examples
    """
    density_correct = heat_kernel_density(trajectory_endpoint, correct_cloud, bandwidth)

    cosines_correct = cosine_to_reference(correct_cloud, trajectory_endpoint)
    top5_correct = np.sort(cosines_correct)[-5:]

    result = {
        "density_correct": density_correct,
        "nearest_correct_cosine": float(np.max(cosines_correct)),
        "mean_top5_correct_cosine": float(np.mean(top5_correct)),
    }

    if incorrect_cloud is not None and len(incorrect_cloud) > 0:
        density_incorrect = heat_kernel_density(trajectory_endpoint, incorrect_cloud, bandwidth)
        result["density_incorrect"] = density_incorrect
        denom = density_correct + density_incorrect
        result["ringer_ratio"] = density_correct / denom if denom > 1e-12 else 0.5
        cosines_incorrect = cosine_to_reference(incorrect_cloud, trajectory_endpoint)
        result["nearest_incorrect_cosine"] = float(np.max(cosines_incorrect))

    return result


def trajectory_summary(trajectory: np.ndarray) -> dict:
    """Compute a full suite of metrics in one pass.

    Useful for batch analysis of many trajectories.
    """
    angles = turning_angles(trajectory)
    cosines_consec = consecutive_cosines(trajectory)
    cos_start = cosine_to_start(trajectory)
    cos_end = cosine_to_end(trajectory)
    torsion = discrete_torsion(trajectory)

    return {
        # Shape
        "n_points": trajectory.shape[0],
        "hidden_dim": trajectory.shape[1],

        # Path geometry (curvature family)
        "length_to_chord": length_to_chord_ratio(trajectory),
        "mean_turning_angle": float(np.mean(angles)) if len(angles) > 0 else 0.0,
        "max_turning_angle": float(np.max(angles)) if len(angles) > 0 else 0.0,
        "std_turning_angle": float(np.std(angles)) if len(angles) > 0 else 0.0,
        "mean_torsion": float(np.mean(torsion)) if len(torsion) > 0 else 0.0,
        "max_torsion": float(np.max(torsion)) if len(torsion) > 0 else 0.0,

        # Cosine family - the multiple aspects of cosine measurement
        "mean_consecutive_cosine": float(np.mean(cosines_consec)) if len(cosines_consec) > 0 else 0.0,
        "min_consecutive_cosine": float(np.min(cosines_consec)) if len(cosines_consec) > 0 else 0.0,
        "cosine_to_start_final": float(cos_start[-1]),  # how far did we rotate from origin
        "min_cosine_to_start": float(np.min(cos_start)),  # max rotation away during path
        "cosine_to_end_initial": float(cos_end[0]),  # how aligned was start with eventual end
        "cosine_to_end_midpoint": float(cos_end[len(cos_end) // 2]),  # mid-trajectory convergence
        "cosine_drift": cosine_drift(trajectory),
        "cosine_monotonicity_to_end": cosine_monotonicity_to_end(trajectory),

        # Magnitudes
        "total_path_length": float(np.sum(np.linalg.norm(displacements(trajectory), axis=1))),
        "chord_length": float(np.linalg.norm(trajectory[-1] - trajectory[0])),
        "mean_point_norm": float(np.mean(np.linalg.norm(trajectory, axis=1))),
        "std_point_norm": float(np.std(np.linalg.norm(trajectory, axis=1))),
    }


if __name__ == "__main__":
    np.random.seed(0)

    # Straight trajectory
    straight = np.array([[i, 0, 0, 0] for i in range(10)], dtype=float)
    print("=== Straight trajectory ===")
    for k, v in trajectory_summary(straight).items():
        print(f"  {k}: {v}")
    print()

    # Twisty trajectory (helix-like)
    t_vals = np.linspace(0, 4 * np.pi, 20)
    helix = np.column_stack([np.cos(t_vals), np.sin(t_vals), t_vals / 4, np.zeros_like(t_vals)])
    print("=== Helix trajectory ===")
    for k, v in trajectory_summary(helix).items():
        print(f"  {k}: {v}")
    print()

    # Random walk in high dimensions (like real hidden states)
    walk = np.cumsum(np.random.randn(15, 768), axis=0)
    print("=== High-dim random walk ===")
    for k, v in trajectory_summary(walk).items():
        print(f"  {k}: {v}")
    print()

    # Horseshoes test: synthetic "correct" and "incorrect" clouds in high dim
    # Correct cloud: centered at (1, 0, 0, ..., 0) with small noise
    # Incorrect cloud: centered at (-1, 0, 0, ..., 0) with small noise
    dim = 768
    correct_cloud = np.zeros((50, dim))
    correct_cloud[:, 0] = 1.0
    correct_cloud += np.random.randn(50, dim) * 0.1

    incorrect_cloud = np.zeros((50, dim))
    incorrect_cloud[:, 0] = -1.0
    incorrect_cloud += np.random.randn(50, dim) * 0.1

    print("=== Horseshoes: trajectory ends near correct cluster ===")
    endpoint_ringer = np.zeros(dim)
    endpoint_ringer[0] = 1.0
    endpoint_ringer += np.random.randn(dim) * 0.1
    score = horseshoes_score(endpoint_ringer, correct_cloud, incorrect_cloud)
    for k, v in score.items():
        print(f"  {k}: {v:.4f}")
    print()

    print("=== Horseshoes: trajectory ends near incorrect cluster ===")
    endpoint_miss = np.zeros(dim)
    endpoint_miss[0] = -1.0
    endpoint_miss += np.random.randn(dim) * 0.1
    score = horseshoes_score(endpoint_miss, correct_cloud, incorrect_cloud)
    for k, v in score.items():
        print(f"  {k}: {v:.4f}")
    print()

    print("=== Horseshoes: trajectory ends in no-man's-land (a leaner) ===")
    endpoint_leaner = np.zeros(dim)
    endpoint_leaner[0] = 0.5  # halfway between
    endpoint_leaner += np.random.randn(dim) * 0.1
    score = horseshoes_score(endpoint_leaner, correct_cloud, incorrect_cloud)
    for k, v in score.items():
        print(f"  {k}: {v:.4f}")
