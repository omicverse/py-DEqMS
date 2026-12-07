"""
``limma::eBayes`` — Smyth 2004 empirical-Bayes moderated t, computed by
:func:`pylimma.ebayes` (the R-parity limma port shared with omicverse).

Estimates a single ``(d0, s0²)`` prior across all proteins, then plugs the
posterior variance into the t-test for each protein. The downstream
``DEqMS::spectraCounteBayes`` replaces the flat prior by a count-conditional
prior; see ``deqms.py``.

References
----------
Smyth GK. *Linear Models and Empirical Bayes Methods for Assessing
Differential Expression in Microarray Experiments.* Statistical
Applications in Genetics and Molecular Biology, 2004, 3 (1): 3.
"""
from __future__ import annotations

import warnings

import numpy as np

from .lmfit import LinearModelFit, as_marraylm


def ebayes(
    fit: LinearModelFit,
    proportion: float = 0.01,
    stdev_coef_lim: tuple[float, float] = (0.1, 4.0),
) -> LinearModelFit:
    r"""Empirical-Bayes moderated t-statistics (Smyth 2004).

    Mutates ``fit`` in place — same convention as ``limma::eBayes(fit)``
    — and returns the augmented object.

    The augmented fields are:

    * ``df_prior`` (scalar) — prior degrees of freedom ``d0``.
    * ``s2_prior`` (scalar) — prior variance ``s0²``.
    * ``s2_post`` (vector) — posterior variance per protein.
    * ``df_total`` (vector) — posterior degrees of freedom ``d0 + d_g``,
      capped at the pooled residual df as in limma.
    * ``t``, ``p_value`` (matrices) — moderated t and two-sided p.

    Parameters
    ----------
    fit
        Output of :func:`pydeqms.lm_fit` (optionally after a contrast).
    proportion
        Assumed proportion of differentially expressed proteins (only used
        by the B-statistic in limma); passed to :func:`pylimma.ebayes`.
    stdev_coef_lim
        Limits on ``stdev.unscaled`` used by limma's B-statistic.
    """
    import pylimma

    lf = as_marraylm(fit)
    with warnings.catch_warnings():
        # proteins with zero variance / no residual df divide by zero; limma
        # returns NA for them as well
        warnings.simplefilter("ignore", RuntimeWarning)
        eb = pylimma.ebayes(lf, proportion=proportion, stdev_coef_lim=stdev_coef_lim)
    fit.df_prior = float(np.asarray(eb.df_prior))
    fit.s2_prior = float(np.asarray(eb.s2_prior))
    fit.s2_post = np.asarray(eb.s2_post, dtype=float)
    fit.df_total = np.asarray(eb.df_total, dtype=float)
    fit.t = np.asarray(eb.t, dtype=float)
    fit.p_value = np.asarray(eb.p_value, dtype=float)
    fit.limma = eb
    return fit
