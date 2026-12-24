import numpy as np
import pandas as pd
import pytest
from scipy.stats import geom, randint

from dicer import ColumnTracker, FrameTracker
from dicer.domain import IntegerColumn
from dicer.stats import DiscreteGenPareto, FiniteOrderedSupportDistribution as Finite


def test_multiple_bins_condition_one_empirical_piece_and_uniform_middle():
    base = Finite(IntegerColumn(0, 11), np.arange(1, 13) / 78)
    _, t = IntegerColumn(0, 11).transform.digitize(
        [2, 4, 6, 8, 10], piece_bins=[0, 2, 4, 6],
        piece_distributions=[base, None, base],
    ).unpack()
    np.testing.assert_array_equal(t.inverse.piece_bins, [0, 2, 4, 6])
    assert t.inverse.piece_distributions[1] is None
    for code in range(6):
        values = np.arange(2*code, 2*code+2)
        expected = np.full(2, .5) if code in (2, 3) else (values+1)/(values+1).sum()
        np.testing.assert_allclose(t.inverse.conditional(code).pmf(values), expected)
    codes = np.tile(np.arange(6), (3000, 1))
    samples = t.inverse(codes, random_state=42)
    np.testing.assert_array_equal(t(samples), codes)
    assert np.issubdtype(samples.dtype, np.integer)
    assert np.mean(samples[:, 0] == 1) == pytest.approx(2/3, abs=.025)
    py = Finite(IntegerColumn(0, 5), np.full((2, 6), 1/6))
    px = t.pullback_distribution(py)
    np.testing.assert_allclose(t.pushforward_distribution(px).probabilities, py.probabilities)


def test_custom_pieces_middle_base_and_unbounded_distribution_roundtrip():
    _, t = IntegerColumn().transform.digitize(
        [-4, 0, 3, 6], piece_bins=[0, 2, 3, 5],
        piece_distributions=[DiscreteGenPareto(.2, 3, threshold=-1, left=True),
                             randint(0, 3), geom(.4, loc=2)],
    ).unpack()
    codes = np.repeat(np.arange(5), 2000)
    np.testing.assert_array_equal(t(t.inverse(codes, random_state=1)), codes)
    py = Finite(IntegerColumn(0, 4), np.full(5, .2))
    px = t.pullback_distribution(py)
    np.testing.assert_allclose(t.pushforward_distribution(px).probabilities, py.probabilities)
    grid = np.arange(-20, 20)
    np.testing.assert_allclose(px.cdf(grid)-px.cdf(grid-1), px.pmf(grid), atol=1e-15)
    q = np.linspace(.01, .99, 100)
    assert np.all(px.cdf(px.ppf(q)) >= q-1e-12)


def test_explicit_piece_validation_and_zero_mass_fiber():
    for edges, bases in [([0, 3], [None]), ([0, 1, 1, 2], [None]*3)]:
        with pytest.raises(ValueError, match='partition'):
            IntegerColumn(0, 5).transform.digitize([3], piece_bins=edges, piece_distributions=bases)
    with pytest.raises(ValueError, match='zero mass'):
        IntegerColumn(0, 5).transform.digitize(
            [3], piece_bins=[0, 2], piece_distributions=[randint(0, 3)],
        )


@pytest.mark.parametrize('middle', ['uniform', 'empirical'])
def test_bounded_quantile_inference_and_empirical_middle(middle):
    values = np.tile(np.arange(20), 100)
    t = ColumnTracker(IntegerColumn(0, 19), values).infer.quantile_discretize(
        5, middle_distribution=middle,
    ).finish().transformation
    assert t.output_domain == IntegerColumn(0, 4)
    np.testing.assert_array_equal(np.bincount(t(values)), 400)
    np.testing.assert_array_equal(t.inverse.piece_bins, [0, 5])
    assert (t.inverse.piece_distributions[0] is None) == (middle == 'uniform')
    np.testing.assert_array_equal(t(t.inverse(t(values), random_state=42)), t(values))


def test_quantile_ties_on_unbounded_data():
    values = np.array([0]*70+[1]*20+[5]*10)
    t = ColumnTracker(IntegerColumn(), values).infer.quantile_discretize(
        20, left_tail='empirical', right_tail='empirical',
        middle_distribution='empirical',
    ).finish().transformation
    assert t.output_domain.cardinality < 20
    assert np.all(np.diff(t.cuts) > 0)
    np.testing.assert_array_equal(t(t.inverse(t(values), random_state=0)), t(values))


def test_integer_quantile_edges_keep_the_maximum_cut():
    transform = (
        IntegerColumn(0, 2)
        .infer.quantile_discretize(4, data=np.array([0, 0, 2, 2]))
        .finish().transformation
    )

    np.testing.assert_array_equal(transform.bins, [0, 1, 2, 3])


@pytest.mark.parametrize('name', ['genpareto', 'empirical', 'uniform'])
@pytest.mark.parametrize('bound', ['keep', 'assume'])
def test_quantile_unbounded_tails_multiple_bins(name, bound):
    values = np.tile(np.arange(-30, 31), 20)
    t = ColumnTracker(IntegerColumn(), values).infer.quantile_discretize(
        10, min_prob_left_tail=.2, min_prob_right_tail=.2,
        left_tail=name, right_tail=name,
        middle_distribution='empirical', left_bound=bound, right_bound=bound,
    ).finish().transformation
    np.testing.assert_array_equal(t.inverse.piece_bins, [0, 3, 8, 10])
    assert np.mean(t(values) < 3) >= .2
    assert np.mean(t(values) >= 8) >= .2
    assert t.inverse.output_domain == t.input_domain
    if bound == 'keep':
        assert t.input_domain == IntegerColumn()
    elif name != 'genpareto':
        assert t.input_domain == IntegerColumn(-30, 30)
    np.testing.assert_array_equal(t(t.inverse(t(values), random_state=3)), t(values))


@pytest.mark.parametrize('left_assumed', [False, True])
@pytest.mark.parametrize('bounded', [False, True])
@pytest.mark.parametrize('family', ['genpareto', 'empirical', 'uniform'])
def test_quantile_bound_policies_are_independent(left_assumed, bounded, family):
    values = np.tile(np.arange(-30, 31), 20)
    domain = IntegerColumn(-40, 40) if bounded else IntegerColumn()
    t = domain.infer.quantile_discretize(
        10, left_tail=family, right_tail=family,
        min_prob_left_tail=.2, min_prob_right_tail=.2,
        left_bound='assume' if left_assumed else 'keep',
        right_bound='keep' if left_assumed else 'assume', data=values,
    ).finish().transformation
    endpoint = 30 if family == 'genpareto' or not bounded else 40
    assert t.input_domain == IntegerColumn(
        -endpoint if left_assumed else domain.lb,
        domain.ub if left_assumed else endpoint,
    )
    if family == 'genpareto':
        kept_tail = t.inverse.piece_distributions[-1 if left_assumed else 0]
        assert kept_tail.support()[1 if left_assumed else 0] == (domain.ub if left_assumed else domain.lb)
    codes = t(values)
    np.testing.assert_array_equal(t(t.inverse(codes, random_state=0)), codes)


def test_quantile_bound_defaults_and_positional_tail_arguments():
    t = IntegerColumn().infer.quantile_discretize(
        5, 'empirical', 'empirical', 'uniform', .2, .2, data=np.arange(20),
    ).finish().transformation
    assert t.input_domain == IntegerColumn(0, 19)


@pytest.mark.parametrize('side', ['left', 'right'])
def test_quantile_rejects_unknown_bound_policy(side):
    with pytest.raises(ValueError, match='Bound modes'):
        IntegerColumn(0, 19).infer.quantile_discretize(
            5, data=np.arange(20), **{f'{side}_bound': 'infer'},
        )


def test_quantile_frame_inference_replay():
    df = pd.DataFrame({'x': np.tile(np.arange(20), 10)})
    fit = (FrameTracker.from_dataframe(df).assume['x'].ge(0).assume['x'].le(19)
           .infer['x'].quantile_discretize(4, middle_distribution='empirical').finish())
    pd.testing.assert_frame_equal(fit.transformation(df), fit.data)


@pytest.mark.parametrize('num_bins', [2, 10])
@pytest.mark.parametrize('bound', ['keep', 'assume'])
@pytest.mark.parametrize('middle', ['uniform', 'empirical'])
def test_single_bin_quantiles_respect_middle_and_declared_bounds(num_bins, bound, middle):
    t = IntegerColumn(0, 5).infer.quantile_discretize(
        num_bins, data=np.full(20, 3), left_bound=bound, right_bound=bound, middle_distribution=middle,
    ).finish().transformation
    assert t.input_domain == IntegerColumn(0, 5)
    assert t.output_domain == IntegerColumn(0, 0)
    assert (t.inverse.piece_distributions[0] is None) == (middle == 'uniform')
    expected = np.full(6, 1/6) if middle == 'uniform' else (np.arange(6) == 3) * 20 + .5
    np.testing.assert_allclose(t.inverse.conditional(0).pmf(np.arange(6)), expected / expected.sum())


@pytest.mark.parametrize('left', [False, True])
@pytest.mark.parametrize('family', ['uniform', 'empirical', 'genpareto'])
@pytest.mark.parametrize('bound', ['keep', 'assume'])
def test_single_bin_quantiles_fit_the_requested_tail(left, family, bound):
    domain = IntegerColumn(-np.inf, 5) if left else IntegerColumn(0)
    t = domain.infer.quantile_discretize(
        10, data=np.full(20, 3),
        min_prob_left_tail=.2 if left else 0., min_prob_right_tail=0. if left else .2,
        left_tail=family if left else 'uniform',
        right_tail='uniform' if left else family, left_bound=bound, right_bound=bound,
    ).finish().transformation
    np.testing.assert_array_equal(t.inverse.piece_bins, [0, 1])
    base, = t.inverse.piece_distributions
    assert base is not None
    if bound == 'keep':
        assert t.input_domain == domain
    if family == 'genpareto':
        assert isinstance(base, DiscreteGenPareto)
        assert base.left == left
        assert base.threshold == (5 if left else 0)
    else:
        grid = np.arange(3, 6) if left else np.arange(4)
        expected = np.ones(grid.size) if family == 'uniform' else (grid == 3) * 20 + .5
        np.testing.assert_allclose(t.inverse.conditional(0).pmf(grid), expected / expected.sum())
        if bound == 'assume':
            assert t.input_domain == IntegerColumn(grid[0], grid[-1])


@pytest.mark.parametrize('num_bins', [2, 10])
def test_constant_quantiles_reject_overlapping_tails(num_bins):
    with pytest.raises(ValueError, match='overlap'):
        IntegerColumn().infer.quantile_discretize(
            num_bins, left_tail='auto', right_tail='auto', data=np.full(20, 3),
        )


@pytest.mark.parametrize('options', [{}, {'left_tail': None, 'right_tail': None},
                                     {'left_tail': 'uniform', 'right_tail': 'uniform'}])
def test_constant_quantiles_with_uniform_tails(options):
    t = IntegerColumn().infer.quantile_discretize(
        10, data=np.full(20, 3), **options,
    ).finish().transformation
    assert t.input_domain == IntegerColumn(3, 3)
    assert t.inverse.piece_distributions == [None]
    np.testing.assert_array_equal(t.inverse(np.zeros(20, dtype=int), random_state=0), 3)


def test_uniform_unbounded_quantiles_with_zero_tail_probability_assumes_bound():
    t = IntegerColumn(0).infer.quantile_discretize(
        5, data=np.arange(20), right_tail='uniform', left_bound='assume', right_bound='assume',
    ).finish().transformation
    np.testing.assert_array_equal(t.inverse.piece_bins, [0, 5])
    assert t.inverse.piece_distributions == [None]
    assert t.input_domain == IntegerColumn(0, 19)
    np.testing.assert_array_equal(t(t.inverse(np.arange(5), random_state=0)), np.arange(5))


def test_quantile_rejects_unusable_tail_configuration():
    with pytest.raises(ValueError, match="bound='assume'"):
        IntegerColumn().infer.quantile_discretize(
            10, data=np.arange(20), min_prob_left_tail=0, left_bound='keep',
        )
    with pytest.raises(ValueError, match='overlap'):
        IntegerColumn().infer.quantile_discretize(
            10, data=np.arange(20), min_prob_left_tail=.6, min_prob_right_tail=.5,
        )


def test_integer_tail_fractions_round_up_the_observation_count():
    values = np.arange(14)
    transform = IntegerColumn(0, 13).infer.quantile_discretize(
        20, min_prob_left_tail=.15, min_prob_right_tail=.15,
        left_tail='empirical', right_tail='empirical', data=values,
    ).finish().transformation
    left_stop, right_start = transform.inverse.piece_bins[1:-1]
    codes = transform(values)
    assert np.count_nonzero(codes < left_stop) == 3
    assert np.count_nonzero(codes >= right_start) == 3
    np.testing.assert_array_equal(transform.cuts, np.arange(1, 14))


@pytest.mark.parametrize('reflect', [False, True])
def test_integer_tail_fractions_include_ties_at_the_selected_rank(reflect):
    values = np.repeat(np.arange(5), [30, 25, 10, 15, 20])
    if reflect:
        values = -values
    transform = IntegerColumn(int(values.min()), int(values.max())).infer.quantile_discretize(
        10, min_prob_left_tail=.3, min_prob_right_tail=.2,
        left_tail='empirical', right_tail='empirical', data=values,
    ).finish().transformation
    left_stop, right_start = transform.inverse.piece_bins[1:-1]
    codes = transform(values)
    assert np.mean(codes < left_stop) >= .3
    assert np.mean(codes >= right_start) >= .2


def test_integer_tails_can_meet_without_a_middle_piece():
    values = np.arange(100)
    transform = IntegerColumn().infer.quantile_discretize(
        2, min_prob_left_tail=.5, min_prob_right_tail=.5,
        left_tail='uniform', right_tail='uniform', data=values,
    ).finish().transformation
    np.testing.assert_array_equal(transform.inverse.piece_bins, [0, 1, 2])
    np.testing.assert_array_equal(np.bincount(transform(values)), [50, 50])


def test_integer_tail_requests_raise_when_ties_force_overlap():
    values = np.repeat([0, 1], [80, 20])
    with pytest.raises(ValueError, match='overlap'):
        IntegerColumn(0, 1).infer.quantile_discretize(
            4, min_prob_left_tail=.1, min_prob_right_tail=.3, data=values,
        )


@pytest.mark.parametrize('left', [False, True])
def test_integer_fitted_tail_can_cover_all_bins(left):
    values = np.repeat([0, 5, 10], [15, 10, 5])
    transform = IntegerColumn(0, 10).infer.quantile_discretize(
        4, min_prob_left_tail=.9 if left else 0., min_prob_right_tail=0. if left else .9,
        left_tail='empirical' if left else 'uniform',
        right_tail='uniform' if left else 'empirical', data=values,
    ).finish().transformation
    np.testing.assert_array_equal(transform.inverse.piece_bins, [0, 3])
    assert len(transform.inverse.piece_distributions) == 1
    assert transform.inverse.piece_distributions[0].support() == (0, 10)
    codes = transform(values)
    np.testing.assert_array_equal(transform(transform.inverse(codes, random_state=0)), codes)


@pytest.mark.parametrize('left', [False, True])
@pytest.mark.parametrize('family', ['auto', 'uniform', 'empirical', 'genpareto'])
def test_zero_unbounded_tail_probability_requires_assumed_bound(left, family):
    options = (
        dict(min_prob_left_tail=0., left_tail=family, left_bound='keep') if left
        else dict(min_prob_right_tail=0., right_tail=family, right_bound='keep')
    )
    argument = 'left_bound' if left else 'right_bound'
    with pytest.raises(ValueError, match=f"{argument}='assume'"):
        IntegerColumn().infer.quantile_discretize(5, data=np.arange(20), **options)


def test_default_zero_uniform_unbounded_tail_also_requires_assumed_bound():
    with pytest.raises(ValueError, match="bound='assume'"):
        IntegerColumn(0).infer.quantile_discretize(
            5, data=np.arange(20), right_tail='uniform', right_bound='keep',
        )


@pytest.mark.parametrize('left', [False, True])
def test_zero_tail_is_disabled_while_the_other_tail_still_fits(left):
    transform = IntegerColumn().infer.quantile_discretize(
        5, min_prob_left_tail=0. if left else .2, min_prob_right_tail=.2 if left else 0.,
        left_tail='genpareto' if left else 'uniform',
        right_tail='uniform' if left else 'genpareto',
        left_bound='assume', right_bound='assume', data=np.arange(20),
    ).finish().transformation
    assert transform.input_domain == IntegerColumn(0, 19)
    assert transform.inverse.piece_distributions[0 if left else -1] is None
    assert transform.inverse.piece_distributions[-1 if left else 0] is not None
    codes = transform(np.arange(20))
    np.testing.assert_array_equal(transform(transform.inverse(codes, random_state=0)), codes)


def test_zero_probabilities_disable_both_unbounded_tails_with_assumed_bounds():
    transform = IntegerColumn().infer.quantile_discretize(
        5, min_prob_left_tail=0., min_prob_right_tail=0.,
        left_bound='assume', right_bound='assume', data=np.arange(20),
    ).finish().transformation
    assert transform.input_domain == IntegerColumn(0, 19)
    np.testing.assert_array_equal(transform.inverse.piece_bins, [0, 5])
    assert transform.inverse.piece_distributions == [None]


def test_zero_probabilities_disable_bounded_tails_without_assuming_bounds():
    transform = IntegerColumn(-1, 21).infer.quantile_discretize(
        5, min_prob_left_tail=0., min_prob_right_tail=0.,
        left_tail='genpareto', right_tail='empirical', data=np.arange(20),
        left_bound='keep', right_bound='keep',
    ).finish().transformation
    assert transform.input_domain == IntegerColumn(-1, 21)
    np.testing.assert_array_equal(transform.inverse.piece_bins, [0, 5])
    assert transform.inverse.piece_distributions == [None]
