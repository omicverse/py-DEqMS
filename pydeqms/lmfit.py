"""
Minimal port of ``limma::lmFit`` — fit a linear model independently
per protein (row), given a design matrix.

This is the upstream step DEqMS's ``spectraCounteBayes`` consumes. We
only implement the no-weight, no-correlation OLS path that the canonical
DEqMS workflow uses (`lmFit(M, design)` on a log-intensity matrix).

The returned object exposes the fields ``spectraCounteBayes`` needs:
``coefficients``, ``sigma``, ``df.residual``, ``stdev.unscaled``, plus
``Amean`` (per-protein mean) for downstream tabulation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class LinearModelFit:
    """Container mirroring the ``MArrayLM`` object returned by limma."""

    coefficients: np.ndarray                # (n_proteins, n_coefs)
    stdev_unscaled: np.ndarray              # (n_proteins, n_coefs)
    sigma: np.ndarray                       # (n_proteins,) residual SD
    df_residual: np.ndarray                 # (n_proteins,) per-protein DoF
    Amean: np.ndarray                       # (n_proteins,) row-mean
    design: np.ndarray                      # (n_samples, n_coefs)
    coef_names: list[str] = field(default_factory=list)
    protein_names: list[str] = field(default_factory=list)
    # DEqMS extras (populated by ``spectra_count_ebayes``)
    count: Optional[np.ndarray] = None      # (n_proteins,) peptide / PSM count
    t: Optional[np.ndarray] = None          # eBayes moderated t
    p_value: Optional[np.ndarray] = None
    s2_post: Optional[np.ndarray] = None
    df_prior: Optional[float] = None
    s2_prior: Optional[float] = None
    df_total: Optional[np.ndarray] = None
    sca_t: Optional[np.ndarray] = None
    sca_p: Optional[np.ndarray] = None
    sca_postvar: Optional[np.ndarray] = None
    sca_priorvar: Optional[np.ndarray] = None
    sca_dfprior: Optional[float] = None
    fit_method: Optional[str] = None
    loess_model: Optional[object] = None
    # pylimma ``MArrayLM`` backing this fit (per-protein covariances for
    # contrasts / eBayes); ``None`` for fits assembled by hand
    limma: Optional[object] = field(default=None, repr=False)


def lm_fit(
    M: np.ndarray | pd.DataFrame,
    design: np.ndarray | pd.DataFrame,
) -> LinearModelFit:
    r"""Fit y = X β + ε independently per protein (``limma::lmFit``).

    Thin wrapper over :func:`pylimma.lm_fit`, the R-parity limma port used
    across omicverse; the result is repackaged as a :class:`LinearModelFit`
    so DEqMS's count-aware step can extend it.

    Parameters
    ----------
    M
        Log-intensity matrix, rows = proteins, columns = samples.
        ``NaN`` entries are treated as missing: each protein is fitted on
        its observed samples with its own residual df (limma's behaviour).
    design
        Design matrix, rows = samples, columns = coefficients (groups).

    Returns
    -------
    LinearModelFit
        ``coefficients``, ``sigma``, ``df_residual``, ``stdev_unscaled``,
        ``Amean`` populated; DEqMS / eBayes fields left as ``None``.
    """
    import pylimma

    if isinstance(M, pd.DataFrame):
        protein_names = list(M.index.astype(str))
        M_arr = M.to_numpy(dtype=float)
    else:
        M_arr = np.asarray(M, dtype=float)
        protein_names = [f"prot_{i}" for i in range(M_arr.shape[0])]

    if isinstance(design, pd.DataFrame):
        coef_names = list(design.columns.astype(str))
        X = design.to_numpy(dtype=float)
    else:
        X = np.asarray(design, dtype=float)
        coef_names = [f"X{j}" for j in range(X.shape[1])]

    if X.shape[0] != M_arr.shape[1]:
        raise ValueError(
            f"design has {X.shape[0]} rows but M has {M_arr.shape[1]} columns; "
            "design rows must match M columns (samples)."
        )

    lf = pylimma.lm_fit(M_arr, X)
    return LinearModelFit(
        coefficients=np.asarray(lf.coefficients, dtype=float),
        stdev_unscaled=np.asarray(lf.stdev_unscaled, dtype=float),
        sigma=np.asarray(lf.sigma, dtype=float),
        df_residual=np.asarray(lf.df_residual, dtype=float),
        Amean=np.asarray(lf.Amean, dtype=float),
        design=X,
        coef_names=coef_names,
        protein_names=protein_names,
        limma=lf,
    )


def as_marraylm(fit: LinearModelFit):
    """The :class:`pylimma.MArrayLM` view of ``fit``.

    Uses the pylimma object behind ``fit`` (keeps per-protein covariances
    for proteins with missing values), refreshed with ``fit``'s current
    arrays; a fit assembled by hand gets one built from its design.
    """
    import dataclasses
    import pylimma

    arrays = dict(
        coefficients=np.asarray(fit.coefficients, dtype=float),
        stdev_unscaled=np.asarray(fit.stdev_unscaled, dtype=float),
        sigma=np.asarray(fit.sigma, dtype=float),
        df_residual=np.asarray(fit.df_residual, dtype=float),
        Amean=np.asarray(fit.Amean, dtype=float),
    )
    lf = fit.limma
    if lf is not None and np.shape(lf.coefficients) == arrays["coefficients"].shape:
        return dataclasses.replace(lf, **arrays)
    X = np.asarray(fit.design, dtype=float)
    cov = np.linalg.pinv(X.T @ X)
    if cov.shape[0] != arrays["coefficients"].shape[1]:
        # coefficients no longer correspond to the design columns (e.g. a
        # hand-applied contrast): use the stdev_unscaled of the first row
        su = arrays["stdev_unscaled"]
        row = su[np.flatnonzero(np.isfinite(su).all(axis=1))[0]] if np.isfinite(su).all(axis=1).any() \
            else np.ones(su.shape[1])
        cov = np.diag(row ** 2)
    return pylimma.MArrayLM(design=X, cov_coefficients=cov,
                            coef_names=list(fit.coef_names),
                            gene_names=list(fit.protein_names), **arrays)
