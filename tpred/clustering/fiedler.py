import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

DENSE_THRESHOLD = 400


class SolverFailure(Exception):
    """The solver did not converge on an otherwise well-posed problem.

    The caller falls back to an arbitrary balanced cut, TRACED as such.
    """


class Indivisible(SolverFailure):
    """The group structurally has nothing to cut.

    A distinct and far more frequent case: too few nodes, a single side present
    in the bipartite case, degenerate spectrum. Falling back to an arbitrary cut
    would be a fault here — we would manufacture bipartitions that describe
    nothing and would inflate k_max with noise. The caller must stop cutting
    this group.

    The measurement that imposed the distinction: on mooc (7047 users for 97
    items), treating both cases alike produced 511 arbitrary bipartitions out of
    512, and a modularity of 0.000.
    """


def _canonical_sign(v):
    """Fix the sign, which is arbitrary for an eigenvector.

    Without a convention, two runs may return v and -v, which swaps the two
    halves of the cut and makes the dendrogram non-reproducible. We require the
    component of largest modulus to be positive; at equal modulus, the smallest
    index decides.
    """
    i = int(np.lexsort((np.arange(len(v)), -np.abs(v)))[0])
    return -v if v[i] < 0 else v


def _normalize(W):
    """D^-1/2 W D^-1/2 and the D^-1/2 vector, sparse."""
    deg = np.asarray(W.sum(axis=1)).ravel()
    inv = np.zeros_like(deg)
    alive = deg > 0
    inv[alive] = deg[alive] ** -0.5
    D = sp.diags(inv)
    return (D @ W @ D).tocsr(), inv


def fiedler_vector(W):
    """Cut vector of a unipartite graph given sparsely.

    Raises SolverFailure if the graph is too small or nothing converges.
    """
    n = W.shape[0]
    if n < 4:
        raise Indivisible(f"{n} nodes, too few for a spectral bisection")

    N, inv = _normalize(W)

    if n <= DENSE_THRESHOLD:
        vals, vecs = np.linalg.eigh(N.toarray())
        v = vecs[:, -2]
    else:
        try:
            vals, vecs = spl.eigsh(
                N, k=2, which="LA", tol=1e-6, maxiter=5000,
                v0=np.ones(n) / np.sqrt(n),
            )
            v = vecs[:, np.argsort(-vals)[1]]
        except (spl.ArpackNoConvergence, spl.ArpackError) as exc:
            raise SolverFailure(f"ARPACK did not converge on {n} nodes: {exc}")

    v = v * inv
    if not np.isfinite(v).all() or np.allclose(v, v[0]):
        raise Indivisible("degenerate vector (constant or non-finite)")
    return _canonical_sign(v)


def dhillon_vector(B):
    """Joint cut vector for a bipartite block [n_users, n_items].

    Returns a vector of length n_users + n_items: users first, then items, in
    the block's order.
    """
    nu, ni = B.shape
    if min(nu, ni) < 2 or nu + ni < 4:
        raise Indivisible(f"block {nu}x{ni}, too small")

    du = np.asarray(B.sum(axis=1)).ravel()
    di = np.asarray(B.sum(axis=0)).ravel()
    iu = np.zeros_like(du)
    ii = np.zeros_like(di)
    iu[du > 0] = du[du > 0] ** -0.5
    ii[di > 0] = di[di > 0] ** -0.5
    Bn = (sp.diags(iu) @ B @ sp.diags(ii)).tocsr()

    k = min(2, min(nu, ni) - 1)
    if k < 2:
        raise Indivisible(f"block {nu}x{ni}: no second singular vector")

    try:
        if min(nu, ni) <= DENSE_THRESHOLD:
            U, S, Vt = np.linalg.svd(Bn.toarray(), full_matrices=False)
            u2, v2 = U[:, 1], Vt[1, :]
        else:
            U, S, Vt = spl.svds(Bn, k=2, tol=1e-6, maxiter=5000)
            order = np.argsort(-S)
            u2, v2 = U[:, order[1]], Vt[order[1], :]
    except (spl.ArpackNoConvergence, spl.ArpackError, np.linalg.LinAlgError) as exc:
        raise SolverFailure(f"SVD did not converge on {nu}x{ni}: {exc}")

    z = np.concatenate([u2 * iu, v2 * ii])
    if not np.isfinite(z).all() or np.allclose(z, z[0]):
        raise Indivisible("degenerate joint vector")
    return _canonical_sign(z)
