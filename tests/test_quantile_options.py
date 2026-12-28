import numpy as np
import pandas as pd
import pytest

from dicer import ColumnTracker, FrameTracker
from dicer.domain import FixedPointColumn, FloatingPointColumn, IntegerColumn
from dicer.infer import continuous


def fitted_bins(transform):
    if hasattr(transform, 'transformations'):
        transform = transform.transformations[-1]
    return transform.bins


def fail_tail_work(*args):
    pytest.fail('This fit must not select or fit a tail.')


def test_integer_quantile_discretize_accepts_numeric_object_data():
    values = np.array([1, 2, 3, 4, 5, 6], dtype=object)
    fit = IntegerColumn().infer.quantile_discretize(3, data=values).finish()
    np.testing.assert_array_equal(fit.transformation.bins, [1, 3, 5, 7])
    np.testing.assert_array_equal(fit.transformation(values), [0, 0, 1, 1, 2, 2])


@pytest.mark.parametrize('domain', [FloatingPointColumn(), FixedPointColumn(1)])
@pytest.mark.parametrize('num_bins', [3, 64])
@pytest.mark.parametrize('values', [
    np.array([3.]),
    np.array([0., 1.]),
    np.repeat([0., 1., 2.], [80, 15, 5]),
    np.arange(-20, 21) / 10,
])
def test_default_fit_handles_small_tied_and_constant_samples(domain, num_bins, values, monkeypatch):
    monkeypatch.setattr(continuous, '_tail_split', fail_tail_work)
    monkeypatch.setattr(continuous, '_fit_quantile_tail', fail_tail_work)
    fit = ColumnTracker(domain, values).infer.quantile_discretize(num_bins).finish()
    assert fit.transformation.inverse is not None
    assert fit.transformation.output_domain.cardinality <= num_bins
    if np.unique(values).size > 1:
        assert np.all(np.diff(fitted_bins(fit.transformation)) > 0)
    fit.transformation.validate(values)
    np.testing.assert_array_equal(fit.transformation(values), fit.data)


@pytest.mark.parametrize('domain', [FloatingPointColumn(), FixedPointColumn(1)])
@pytest.mark.parametrize('inverse', [False, True])
def test_distinct_boundary_atoms_with_two_bins_raise(domain, inverse):
    with pytest.raises(ValueError, match='num_bins is too small'):
        domain.infer.quantile_discretize(
            2, left_tail='clipped_auto', right_tail='clipped_auto', inverse=inverse, data=np.repeat([0., 1.], 10),
        )


@pytest.mark.parametrize('domain', [FloatingPointColumn(), FixedPointColumn(1)])
@pytest.mark.parametrize('values, expected', [
    ([3., 3., 3.], [3., 3.]),
    ([0., 0., 1., 2.], [0., 0., 2.]),
    ([0., 1., 2., 2.], [0., 2., 2.]),
])
def test_two_bin_budget_fits_qualifying_boundary_atoms(domain, values, expected):
    transform = domain.infer.quantile_discretize(
        2, left_tail='clipped', right_tail='clipped', data=np.array(values),
    ).finish().transformation
    np.testing.assert_array_equal(fitted_bins(transform), expected)
    assert transform.inverse is not None


def test_two_bins_without_boundary_atoms_still_fit():
    transform = FloatingPointColumn().infer.quantile_discretize(
        2, data=np.linspace(0., 1., 20),
    ).finish().transformation
    assert transform.output_domain.cardinality == 2


def test_inferred_atoms_are_not_dropped_to_fit_explicit_interior_atoms():
    with pytest.raises(ValueError, match='num_bins is too small'):
        FloatingPointColumn().infer.quantile_discretize(
            3, left_tail='clipped_auto', right_tail='clipped_auto', interior_atoms=[.5], data=np.repeat([0., 1.], 50),
        )


def test_inferred_interior_atoms_are_not_pruned_to_fit_the_budget():
    with pytest.raises(ValueError, match='num_bins is too small'):
        FloatingPointColumn().infer.quantile_discretize(
            4, interior_atoms=True, min_boundary_atom_prob=0., min_interior_atom_prob=0.,
            data=np.repeat([0., 1., 2., 3.], [5, 60, 30, 5]),
        )


def test_forced_boundary_atoms_still_require_enough_bins():
    with pytest.raises(ValueError, match='num_bins is too small'):
        FloatingPointColumn().infer.quantile_discretize(
            2, left_tail='clipped', right_tail='clipped', data=np.array([0., 1.]),
        )


@pytest.mark.parametrize('mode, atoms', [('auto', 0), ('clipped_auto', 2)])
def test_fixed_point_boundary_modes_on_uniform_grid(mode, atoms):
    transform = FixedPointColumn(1, 0, 1).infer.quantile_discretize(
        64, left_tail=mode, right_tail=mode, data=np.arange(11) / 10,
    ).finish().transformation
    assert np.count_nonzero(np.diff(fitted_bins(transform)) == 0) == atoms


@pytest.mark.parametrize('family', ['normal', 'genpareto'])
def test_explicit_parametric_fits_still_raise_on_insufficient_samples(family):
    with pytest.raises(ValueError, match='at least 3 observations'):
        FloatingPointColumn().infer.quantile_discretize(
            4, left_tail=family, right_tail=family, data=np.array([0., 1.]),
        )


@pytest.mark.parametrize('domain', [FloatingPointColumn(), FloatingPointColumn(-10, 10)])
def test_none_uniform_and_zero_probability_have_the_same_reconstruction(domain, monkeypatch):
    monkeypatch.setattr(continuous, '_tail_split', fail_tail_work)
    monkeypatch.setattr(continuous, '_fit_quantile_tail', fail_tail_work)
    values = np.linspace(-2., 2., 400)
    reference = None
    for mode, probability in [(None, None), ('uniform', .9), ('normal', 0.), ('genpareto', 0.)]:
        transform = domain.infer.quantile_discretize(
            16, left_tail=mode, right_tail=mode,
            min_prob_left_tail=probability, min_prob_right_tail=probability, data=values,
        ).finish().transformation
        assert transform.inverse.piece_distributions == [None]
        np.testing.assert_array_equal(transform.inverse.piece_bins, [0, 16])
        if reference is not None:
            assert transform.input_domain == reference.input_domain
            np.testing.assert_array_equal(fitted_bins(transform), fitted_bins(reference))
        reference = transform


@pytest.mark.parametrize('domain', [
    FloatingPointColumn(), FixedPointColumn(1),
    FloatingPointColumn(-10, 10), FixedPointColumn(1, -10, 10),
])
def test_bins_only_skip_tail_selection_fitting_and_support_inference(domain, monkeypatch):
    monkeypatch.setattr(continuous, '_tail_split', fail_tail_work)
    monkeypatch.setattr(continuous, '_fit_quantile_tail', fail_tail_work)
    values = np.arange(-20, 21) / 10
    fit = ColumnTracker(domain, values).infer.quantile_discretize(
        8, inverse=False, left_tail='normal', right_tail='genpareto',
        min_prob_left_tail=.9, min_prob_right_tail=.9,
        left_bound='keep', right_bound='keep',
    ).finish()
    transform = fit.transformation
    assert transform.input_domain == domain
    assert (transform.inverse is not None) == domain.is_bounded
    np.testing.assert_array_equal(transform(values), fit.data)
    reference = domain.infer.quantile_discretize(
        8, left_tail=None, right_tail=None, data=values,
    ).finish().transformation
    np.testing.assert_array_equal(fitted_bins(transform)[1:-1], fitted_bins(reference)[1:-1])
    np.testing.assert_array_equal(transform(values), reference(values))


@pytest.mark.parametrize('mode', ['clipped_auto', 'clipped', 'clipped_normal', 'clipped_genpareto'])
def test_bins_only_preserve_boundary_atom_assumptions(mode, monkeypatch):
    monkeypatch.setattr(continuous, '_tail_split', fail_tail_work)
    monkeypatch.setattr(continuous, '_fit_quantile_tail', fail_tail_work)
    values = np.r_[np.zeros(100), np.linspace(.1, 10., 100)]
    transform = FloatingPointColumn().infer.quantile_discretize(
        16, inverse=False, left_tail=mode, right_tail='normal', data=values,
    ).finish().transformation
    assert transform.input_domain == FloatingPointColumn(0)
    np.testing.assert_array_equal(fitted_bins(transform)[:2], [0., 0.])
    assert transform.inverse is None
    np.testing.assert_array_equal(transform(values[:100]), 0)


def test_bins_only_frame_replay_preserves_missing_values():
    values = pd.DataFrame({'x': [0., 0., 1., np.nan, 2.], 'other': list('abcde')})
    fit = FrameTracker.from_dataframe(values).infer['x'].quantile_discretize(4, inverse=False).finish()
    assert fit.transformation.transformations[0].transformation.inverse is None
    pd.testing.assert_frame_equal(fit.transformation(values), fit.data)
    assert pd.isna(fit.data.loc[3, 'x'])
    pd.testing.assert_series_equal(fit.data['other'], values['other'])


@pytest.mark.parametrize('domain', [
    FloatingPointColumn(), FloatingPointColumn(-2), FloatingPointColumn(-np.inf, 2), FloatingPointColumn(-2, 2),
    FixedPointColumn(1), FixedPointColumn(1, -2), FixedPointColumn(1, -np.inf, 2), FixedPointColumn(1, -2, 2),
    IntegerColumn(), IntegerColumn(-2), IntegerColumn(-np.inf, 2), IntegerColumn(-2, 2),
])
def test_digitize_builds_a_default_inverse_only_for_bounded_domains(domain):
    transform = domain.transform.digitize(np.array([0.])).finish().transformation
    assert (transform.inverse is not None) == domain.is_bounded
    np.testing.assert_array_equal(transform([-1., 0., 1.]), [0, 1, 1])


@pytest.mark.parametrize('domain', [FloatingPointColumn(), FixedPointColumn(1), IntegerColumn()])
@pytest.mark.parametrize('pieces', [{'piece_bins': [0, 2]}, {'piece_distributions': [None]}])
def test_unbounded_digitize_still_requires_both_piece_arguments(domain, pieces):
    with pytest.raises(ValueError, match='Supply both'):
        domain.transform.digitize(np.array([0.]), **pieces)


@pytest.mark.parametrize('mode', ['clipped', 'clipped_auto', 'clipped_normal', 'clipped_genpareto'])
def test_clipped_rejects_kept_unbounded_side_even_below_threshold(mode):
    with pytest.raises(ValueError, match='finite kept domain bound'):
        FloatingPointColumn().infer.quantile_discretize(
            16, right_tail=mode, right_bound='keep', min_boundary_atom_prob=1.,
            inverse=False, data=np.arange(100.),
        )


def test_fixed_point_quantile_cuts_are_midpoints_and_preserve_atom_edges():
    domain = FixedPointColumn(1, 0, 1)
    values = np.repeat(np.arange(11) / 10, [2, 2, 2, 20, 2, 2, 2, 2, 2, 2, 2])
    transform = domain.infer.quantile_discretize(
        8, interior_atoms=[.3], data=values,
    ).finish().transformation
    edges = fitted_bins(transform)
    np.testing.assert_allclose(edges[[0, -1]], [0, 1])
    assert np.count_nonzero(np.isclose(edges, .3)) == 2
    ordinary = edges[1:-1][~np.isclose(edges[1:-1], .3)]
    np.testing.assert_allclose(ordinary / domain.precision % 1, .5, atol=1e-12)
    assert len(np.unique(ordinary)) == len(ordinary)
    samples = transform.inverse(transform(values), random_state=3)
    assert np.all(domain.check_decimals(samples))


def test_fixed_point_quantile_deduplicates_ordinary_grid_gaps():
    values = np.repeat([0., .1, .2, .3], [40, 30, 20, 10])
    transform = FixedPointColumn(1, 0, .3).infer.quantile_discretize(
        20, data=values,
    ).finish().transformation
    assert transform.output_domain.cardinality <= 4
    assert np.all(np.diff(fitted_bins(transform)) > 0)
    np.testing.assert_allclose(fitted_bins(transform)[[0, -1]], [0, .3])
