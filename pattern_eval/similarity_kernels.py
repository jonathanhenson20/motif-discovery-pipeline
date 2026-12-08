"""Similarity kernels for motif/window embedding comparisons."""

VALID_KERNELS = ("cosine", "whitened_cosine", "poly", "rbf")


def add_kernel_args(ap):
    ap.add_argument("--similarity-kernel", choices=VALID_KERNELS, default="cosine",
                    help="Similarity used for motif retrieval/ranking.")
    ap.add_argument("--kernel-poly-degree", type=int, default=2,
                    help="Degree for --similarity-kernel poly.")
    ap.add_argument("--kernel-poly-scale", type=float, default=0.5,
                    help="Scale for --similarity-kernel poly.")
    ap.add_argument("--kernel-poly-offset", type=float, default=1.0,
                    help="Offset for --similarity-kernel poly.")
    ap.add_argument("--kernel-rbf-gamma", type=float, default=None,
                    help="Gamma for --similarity-kernel rbf; defaults to 1 / dim.")
    ap.add_argument("--kernel-eps", type=float, default=1e-8,
                    help="Numerical epsilon for normalization/whitening.")


def validate_kernel_args(ap, args):
    if args.kernel_poly_degree < 1:
        ap.error("--kernel-poly-degree must be >= 1")
    if args.kernel_eps <= 0:
        ap.error("--kernel-eps must be > 0")
    if args.kernel_rbf_gamma is not None and args.kernel_rbf_gamma <= 0:
        ap.error("--kernel-rbf-gamma must be > 0")


def fit_note_transform(np, note_embeddings, kernel, eps=1e-8):
    """Fit an optional note-space transform before motif mean-pooling."""
    if kernel != "whitened_cosine":
        return None
    mean = note_embeddings.mean(axis=0, keepdims=True)
    std = note_embeddings.std(axis=0, keepdims=True)
    std = np.where(std < eps, 1.0, std)
    return {"mean": mean, "std": std}


def transform_note_embeddings(note_embeddings, transform):
    if transform is None:
        return note_embeddings
    return (note_embeddings - transform["mean"]) / transform["std"]


def cosine(np, a, b, eps=1e-8):
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / max(denom, eps))


def score(np, a, b, kernel="cosine", poly_degree=2, poly_scale=0.5,
          poly_offset=1.0, rbf_gamma=None, eps=1e-8):
    """Compare two pooled motif/window vectors."""
    if kernel in ("cosine", "whitened_cosine"):
        return cosine(np, a, b, eps=eps)
    if kernel == "poly":
        return float((poly_scale * cosine(np, a, b, eps=eps) + poly_offset) ** poly_degree)
    if kernel == "rbf":
        gamma = rbf_gamma if rbf_gamma is not None else 1.0 / max(1, a.shape[0])
        diff = a - b
        return float(np.exp(-gamma * np.dot(diff, diff)))
    raise ValueError(f"unknown similarity kernel: {kernel}")


def matrix(np, vecs, kernel="cosine", poly_degree=2, poly_scale=0.5,
           poly_offset=1.0, rbf_gamma=None, eps=1e-8):
    n = len(vecs)
    sim = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i, n):
            val = score(
                np, vecs[i], vecs[j], kernel=kernel, poly_degree=poly_degree,
                poly_scale=poly_scale, poly_offset=poly_offset,
                rbf_gamma=rbf_gamma, eps=eps,
            )
            sim[i, j] = val
            sim[j, i] = val
    return sim
