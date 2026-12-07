"""lm_fit / contrasts / ebayes are computed by pylimma (python-limma)."""
import warnings

import numpy as np
import pytest

pylimma = pytest.importorskip("pylimma")
from pydeqms import ebayes, lm_fit
from pydeqms.pipeline import _resolve_contrast


def _data(seed=7, n=400, nan_frac=0.08, heteroscedastic=True):
    rng = np.random.default_rng(seed)
    sd = np.sqrt(0.3 * 5 / rng.chisquare(5, n)) if heteroscedastic else np.ones(n)
    grp = np.array([0] * 4 + [1] * 4)
    M = rng.normal(size=(n, 8)) * sd[:, None] + (np.arange(n) < 40)[:, None] * grp[None, :]
    if nan_frac:
        M[rng.random(M.shape) < nan_frac] = np.nan
    D = np.column_stack([1 - grp, grp]).astype(float)
    return M, D


def _direct(M, D, C):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return pylimma.ebayes(pylimma.contrasts_fit(pylimma.lm_fit(M, D), C))


@pytest.mark.parametrize("nan_frac", [0.0, 0.08])
def test_pipeline_equals_pylimma(nan_frac):
    M, D = _data(nan_frac=nan_frac)
    fit = lm_fit(M, D)
    fit, col = _resolve_contrast(fit, np.array([-1.0, 1.0]))
    ebayes(fit)
    ref = _direct(M, D, np.array([[-1.0], [1.0]]))
    for a, b in [(fit.coefficients, ref.coefficients), (fit.stdev_unscaled, ref.stdev_unscaled),
                 (fit.t, ref.t), (fit.p_value, ref.p_value), (fit.df_total, ref.df_total),
                 (fit.s2_post, ref.s2_post)]:
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-14, equal_nan=True)
    assert fit.df_prior == pytest.approx(float(ref.df_prior))
    assert fit.s2_prior == pytest.approx(float(ref.s2_prior))


def test_contrast_uses_per_protein_covariance_with_missing_values():
    """A protein with missing samples has its own stdev.unscaled after the
    contrast (the 0.1.x code rotated it with the full design)."""
    M, D = _data(nan_frac=0.0)
    M[0, [0, 1]] = np.nan                       # 2 of 4 in group 0 missing
    fit, _ = _resolve_contrast(lm_fit(M, D), np.array([-1.0, 1.0]))
    assert fit.stdev_unscaled[0, 0] == pytest.approx(np.sqrt(1 / 2 + 1 / 4))
    assert fit.stdev_unscaled[1, 0] == pytest.approx(np.sqrt(1 / 4 + 1 / 4))


def test_df_total_capped_at_pooled_df_when_prior_df_infinite():
    M, D = _data(nan_frac=0.0, heteroscedastic=False)
    fit, _ = _resolve_contrast(lm_fit(M, D), np.array([-1.0, 1.0]))
    ebayes(fit)
    assert np.isinf(fit.df_prior)
    np.testing.assert_allclose(fit.df_total, np.sum(fit.df_residual))


def test_hand_built_fit_still_works():
    from pydeqms import LinearModelFit
    M, D = _data(nan_frac=0.0)
    ref = lm_fit(M, D)
    hand = LinearModelFit(coefficients=ref.coefficients.copy(),
                          stdev_unscaled=ref.stdev_unscaled.copy(), sigma=ref.sigma.copy(),
                          df_residual=ref.df_residual.copy(), Amean=ref.Amean.copy(), design=D)
    ebayes(hand)
    ebayes(ref)
    np.testing.assert_allclose(hand.t, ref.t, rtol=1e-12)
