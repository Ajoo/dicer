"""Comprehensive tests for dicer.infer — inference methods for floating-point domains."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import truncnorm, truncexpon

from dicer import Column
from dicer.domain import FixedPointColumn, FloatingPointColumn, IntegerColumn
from dicer.stats import FiniteOrderedSupportDistribution, ReflectedDistribution
from dicer.transform._base import (
    ConfigurableSeriesTransformation,
    SeriesTransformation,
)
from dicer.transform.continuous import (
    ContinuousInverseDigitize,
    GeneralizedPiecewiseAffine,
    Round,
    Unclip,
)
from dicer.transform.missing import MissingAwareTransformation
from dicer.tracking import Tracker
from dicer.infer import (
    infer_genpareto_tail,
    infer_normal_tail,
)

RNG = np.random.default_rng(0)
N = 3000


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def uniform_data():
    return RNG.uniform(scale=2.0, size=N)

@pytest.fixture
def exponential_data():
    return RNG.exponential(scale=2.0, size=N)

@pytest.fixture
def normal_data():
    return RNG.normal(loc=0.0, scale=1.0, size=N)

@pytest.fixture
def truncnorm_data():
    return truncnorm(-1, 2).rvs(size=N, random_state=1)

@pytest.fixture
def truncexpon_data():
    return truncexpon(5).rvs(size=N, random_state=2)

@pytest.fixture
def pareto_data():
    """Heavy-tailed Pareto data: shape α=1.5, bounded left at 1."""
    return RNG.pareto(1.5, size=N) + 1.0


# ---------------------------------------------------------------------------
# scalar inferences
# ---------------------------------------------------------------------------

class TestScalarInferences:

    @pytest.mark.parametrize(
        'data, match',
        [
            (np.array([]), 'non-empty'),
            (np.array([0.0, np.nan]), 'finite'),
            (np.array([0.0, np.inf]), 'finite'),
        ],
    )
    def test_rejects_empty_or_nonfinite_data(self, data, match):
        with pytest.raises(ValueError, match=match):
            FloatingPointColumn().infer.standardize(data=data)

    def test_fixed_point_keeps_float_domain_when_no_precision_matches(self):
        result = FloatingPointColumn().infer.fixed_point(
            data=np.array([0.1234567]),
            max_digits=2,
        )

        assert result.unpack('domain') == FloatingPointColumn()
        assert result.unpack('transformations') is None

    @pytest.mark.parametrize('method', ['standardize', 'min_max_scale'])
    def test_constant_scalers_use_unit_scale(self, method):
        data = np.full(5, 3.0)
        result = getattr(Tracker.from_series(data).infer, method)()
        np.testing.assert_array_equal(result.unpack('data'), np.zeros(5))

        transform = result.finish().transformation
        np.testing.assert_allclose(transform(np.array([2.0, 3.0, 4.0])), [-1, 0, 1])
        np.testing.assert_allclose(transform.inverse(np.array([-1.0, 0.0, 1.0])), [2, 3, 4])


# ---------------------------------------------------------------------------
# clip
# ---------------------------------------------------------------------------

class TestClipInference:

    def test_auto_fits_normal_tails_on_unbounded_domain(self, normal_data):
        result = Tracker.from_series(normal_data).infer.clip(
            lb=-1.0,
            ub=1.0,
        )
        transform = result.unpack('transformations')

        assert transform.output_domain == FloatingPointColumn(
            -1.0,
            1.0,
            nullable=True,
        )
        assert transform.inverse.output_domain == FloatingPointColumn(
            nullable=True,
        )
        np.testing.assert_allclose(
            transform.inverse.left_dist.support(),
            [-np.inf, -1.0],
        )
        np.testing.assert_allclose(
            transform.inverse.right_dist.support(),
            [1.0, np.inf],
        )
        np.testing.assert_allclose(
            result.unpack('data'),
            np.clip(normal_data, -1.0, 1.0),
        )

    def test_auto_uses_full_known_support_for_bounded_uniform_tails(self):
        data = np.linspace(0.0, 10.0, 101)
        transform = FloatingPointColumn(0.0, 10.0).infer.clip(
            data=data,
            lb=2.0,
            ub=8.0,
        ).unpack('transformations')

        np.testing.assert_allclose(
            transform.inverse.left_dist.support(),
            [0.0, 2.0],
        )
        np.testing.assert_allclose(
            transform.inverse.right_dist.support(),
            [8.0, 10.0],
        )

    def test_uniform_unbounded_tail_keeps_domain_without_assume_bounds(
        self,
        normal_data,
    ):
        transform = FloatingPointColumn().infer.clip(
            data=normal_data,
            lb=-1.0,
            left_tail_distribution='uniform',
        ).unpack('transformations')

        fitted_lb, fitted_ub = transform.inverse.left_dist.support()
        assert fitted_lb == -np.inf
        assert fitted_ub == -1.0
        empirical_lb = normal_data[normal_data <= -1.0].min()
        assert transform.inverse.left_dist.pdf(empirical_lb - 1.0) == 0.0
        assert transform.input_domain.lb == -np.inf
        assert transform.inverse.output_domain.lb == -np.inf

    def test_uniform_unbounded_tail_can_assume_empirical_bound(self, normal_data):
        transform = FloatingPointColumn().infer.clip(
            data=normal_data,
            lb=-1.0,
            left_tail_distribution='uniform',
            assume_bounds=True,
        ).unpack('transformations')

        fitted_lb = transform.inverse.left_dist.support()[0]
        assert transform.input_domain.lb == fitted_lb
        assert transform.inverse.output_domain.lb == fitted_lb

    def test_genpareto_preserves_unbounded_support_by_default(self, pareto_data):
        ub = float(np.quantile(pareto_data, 0.8))
        transform = FloatingPointColumn(1.0, np.inf).infer.clip(
            data=pareto_data,
            ub=ub,
            right_tail_distribution='genpareto',
        ).unpack('transformations')

        fitted_lb, fitted_ub = transform.inverse.right_dist.support()
        np.testing.assert_allclose(fitted_lb, ub)
        assert fitted_ub == np.inf
        assert transform.input_domain.ub == np.inf

    def test_requires_an_effective_finite_bound(self, normal_data):
        with pytest.raises(ValueError, match='requires lb, ub, or both'):
            FloatingPointColumn().infer.clip(data=normal_data)
        with pytest.raises(ValueError, match='finite scalar'):
            FloatingPointColumn().infer.clip(data=normal_data, lb=-np.inf)

    def test_parametric_tail_requires_enough_observations(self):
        with pytest.raises(ValueError, match='at least 3 observations'):
            FloatingPointColumn().infer.clip(
                data=np.array([0.0, 1.0, 2.0]),
                lb=0.5,
            )


# ---------------------------------------------------------------------------
# fixed-point inference registration
# ---------------------------------------------------------------------------

class TestFixedPointInferences:

    @pytest.fixture
    def data(self):
        return np.round(
            np.random.default_rng(123).normal(size=1000),
            2,
        )

    @staticmethod
    def tracker(data):
        return Tracker.from_series(data).assume.fixed_point(2)

    def test_scalar_inferences_and_fixed_point_noop(self):
        domain = FixedPointColumn(2)
        data = np.array([-1.25, 0.5, 2.0])

        assert domain.infer.fixed_point(data=data).unpack('domain') == domain
        assert domain.infer.lb(data=data).unpack('domain') == FixedPointColumn(
            2,
            -1.25,
            np.inf,
        )
        assert domain.infer.ub(data=data).unpack('domain') == FixedPointColumn(
            2,
            -np.inf,
            2.0,
        )
        assert domain.infer.nonnegative(
            data=np.array([0.0, 0.25]),
        ).unpack('domain') == FixedPointColumn(2, 0.0, np.inf)

    @pytest.mark.parametrize('method', ['standardize', 'min_max_scale'])
    def test_scalers_use_optional_fixed_point_projection(self, data, method):
        result = getattr(self.tracker(data).infer, method)()
        transform = result.unpack('transformations')

        assert isinstance(transform.inverse, MissingAwareTransformation)
        assert isinstance(
            transform.inverse.transformation,
            ConfigurableSeriesTransformation,
        )
        lattice_inverse = transform.inverse.resolve(fixed_point=True)
        assert isinstance(lattice_inverse, MissingAwareTransformation)
        assert isinstance(lattice_inverse.transformation, SeriesTransformation)
        assert isinstance(
            lattice_inverse.transformation.transformations[-1],
            Round,
        )
        reconstructed = transform.inverse(result.unpack('data'))
        np.testing.assert_allclose(reconstructed, data)
        assert FixedPointColumn(2).check_decimals(reconstructed).all()
        continuous = transform.inverse(
            result.unpack('data'),
            fixed_point=False,
        )
        np.testing.assert_allclose(continuous, data)

    def test_clip_fits_tails_and_rounds_inverse(self, data):
        result = self.tracker(data).infer.clip(lb=-1.0, ub=1.0)
        transform = result.unpack('transformations')

        assert transform.output_domain == FixedPointColumn(
            2,
            -1.0,
            1.0,
            nullable=True,
        )
        assert isinstance(transform.inverse, MissingAwareTransformation)
        assert isinstance(
            transform.inverse.transformation,
            ConfigurableSeriesTransformation,
        )
        inverse = transform.inverse.resolve(fixed_point=False)
        lattice_inverse = transform.inverse.resolve(fixed_point=True)
        assert isinstance(inverse.transformation, Unclip)
        assert isinstance(lattice_inverse.transformation, SeriesTransformation)
        assert isinstance(
            lattice_inverse.transformation.transformations[0],
            Unclip,
        )
        assert isinstance(
            lattice_inverse.transformation.transformations[-1],
            Round,
        )
        reconstructed = transform.inverse(
            np.array([-1.0, 0.0, 1.0]),
            random_state=123,
        )
        assert FixedPointColumn(2).check_decimals(reconstructed).all()

    def test_to_quantiles_uses_optional_fixed_point_projection(self, data):
        result = self.tracker(data).infer.to_quantiles(num_quantiles=20)
        transform = result.unpack('transformations')

        assert transform.output_domain == FloatingPointColumn(
            0.0,
            1.0,
            nullable=True,
        )
        assert isinstance(transform.inverse, MissingAwareTransformation)
        assert isinstance(
            transform.inverse.transformation,
            ConfigurableSeriesTransformation,
        )
        inverse = transform.inverse.resolve(fixed_point=False)
        lattice_inverse = transform.inverse.resolve(fixed_point=True)
        assert isinstance(inverse.transformation, GeneralizedPiecewiseAffine)
        assert isinstance(lattice_inverse.transformation, SeriesTransformation)
        assert isinstance(
            lattice_inverse.transformation.transformations[0],
            GeneralizedPiecewiseAffine,
        )
        assert isinstance(
            lattice_inverse.transformation.transformations[-1],
            Round,
        )
        np.testing.assert_allclose(
            transform.inverse([0.0, 1.0]),
            [data.min(), data.max()],
        )

    def test_quantile_discretize_rounds_stochastic_inverse(self):
        data = np.round(np.linspace(-2.0, 2.0, 101), 2)
        tracker = (
            self.tracker(data)
            .assume.ge(-2.0)
            .assume.le(2.0)
        )
        result = tracker.infer.quantile_discretize(num_bins=5)
        transform = result.unpack('transformations')

        assert isinstance(transform.output_domain, IntegerColumn)
        assert (transform.output_domain.lb, transform.output_domain.ub) == (0, 4)
        assert transform.output_domain.dtype == pd.Int64Dtype()
        assert transform.output_domain.is_nullable
        assert isinstance(transform.inverse, MissingAwareTransformation)
        assert isinstance(
            transform.inverse.transformation,
            ConfigurableSeriesTransformation,
        )
        inverse = transform.inverse.resolve(fixed_point=False)
        lattice_inverse = transform.inverse.resolve(fixed_point=True)
        assert isinstance(inverse.transformation, ContinuousInverseDigitize)
        assert isinstance(lattice_inverse.transformation, SeriesTransformation)
        assert isinstance(
            lattice_inverse.transformation.transformations[0],
            ContinuousInverseDigitize,
        )
        assert isinstance(
            lattice_inverse.transformation.transformations[-1],
            Round,
        )
        reconstructed = transform.inverse(
            np.arange(5),
            random_state=123,
        )
        assert FixedPointColumn(2).check_decimals(reconstructed).all()
        continuous = transform.inverse(
            np.arange(5),
            random_state=123,
            fixed_point=False,
        )
        assert not FixedPointColumn(2).check_decimals(continuous).all()


# ---------------------------------------------------------------------------
# to_quantiles
# ---------------------------------------------------------------------------

class TestQuantileTransform:

    def test_output_domain_is_unit_interval(self, truncexpon_data):
        """Output domain should be FloatingPointColumn(0., 1.)."""
        col = Tracker.from_series(truncexpon_data).assume.nonnegative().assume.le(5)
        result = col.infer.to_quantiles(num_quantiles=50)
        assert result.unpack('domain') == FloatingPointColumn(
            0.0,
            1.0,
            nullable=True,
        )

    def test_from_explicit_data_kwarg(self, truncexpon_data):
        """infer.to_quantiles(data=...) should work on a bare domain."""
        col = Column.from_dtype(np.float64).assume.nonnegative().assume.le(5)
        result = col.infer.to_quantiles(data=truncexpon_data)
        assert result.unpack('domain') == FloatingPointColumn(
            0.0,
            1.0,
            nullable=True,
        )

    def test_assume_bounds_sets_domain_bounds(self, truncexpon_data):
        """assume_bounds=True should tighten the input domain to [data.min(), data.max()]."""
        col = Tracker.from_series(truncexpon_data)
        result = col.assume.nonnegative().infer.to_quantiles(assume_bounds=True)
        t = result.unpack('transformations')
        np.testing.assert_allclose(t.input_domain.lb, truncexpon_data.min())
        np.testing.assert_allclose(t.input_domain.ub, truncexpon_data.max())

    def test_clips_tails_and_inverse_uses_empirical_extrema(self):
        data = np.array([2.0, 3.0, 4.0])
        col = Tracker.from_series(data).assume.ge(0.0).assume.le(10.0)
        transform = (
            col.infer.to_quantiles(num_quantiles=2)
            .finish()
            .transformation
        )

        np.testing.assert_allclose(
            transform(np.array([0.0, 2.0, 3.0, 4.0, 10.0])),
            [0.0, 0.0, 0.5, 1.0, 1.0],
        )
        np.testing.assert_allclose(transform.inverse([0.0, 1.0]), [2.0, 4.0])

    def test_repeated_quantiles_map_to_probability_midpoint(self):
        data = np.array([0.0, 0.0, 0.0, 1.0])
        transform = (
            Tracker.from_series(data)
            .assume.ge(0.0)
            .assume.le(1.0)
            .infer.to_quantiles(num_quantiles=4)
            .finish()
            .transformation
        )

        assert transform(0.0) == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# quantile_discretize infer method
# ---------------------------------------------------------------------------

def reconstructed_marginal(transform, values, **options):
    probabilities = np.bincount(
        transform(values), minlength=transform.output_domain.cardinality,
    ) / len(values)
    marginal = FiniteOrderedSupportDistribution(transform.output_domain, probabilities)
    return marginal, transform.pullback_distribution(marginal, **options)


class TestQuantileDiscretize:

    def test_num_bins_must_be_at_least_two(self, truncnorm_data):
        with pytest.raises(ValueError, match='greater than or equal to 2'):
            FloatingPointColumn().infer.quantile_discretize(1, data=truncnorm_data)

    def test_bounded_domain_keeps_quantile_counts_and_nullable_tracking(self, truncnorm_data):
        result = (
            Tracker.from_series(truncnorm_data).assume.ge(-1.0).assume.le(2.0)
            .infer.quantile_discretize(10)
        )
        output = result.unpack('domain')
        assert isinstance(output, IntegerColumn)
        assert output.dtype == pd.Int64Dtype()
        assert output.is_nullable
        np.testing.assert_allclose(np.bincount(result.unpack('data')), N / 10, rtol=0.3)

    @pytest.mark.parametrize('mode', ['normal', 'auto'])
    def test_unbounded_parametric_modes_use_five_percent_regions(self, normal_data, mode):
        transform = (
            FloatingPointColumn().infer.quantile_discretize(
                20, left_tail=mode, right_tail=mode, data=normal_data,
            )
            .finish().transformation
        )
        inverse = transform.inverse
        assert inverse.piece_distributions[0].distribution.dist.name == 'truncnorm'
        assert inverse.piece_distributions[-1].dist.name == 'truncnorm'
        np.testing.assert_array_equal(inverse.piece_bins, [0, 1, 19, 20])
        assert transform.input_domain == FloatingPointColumn()

    def test_endpoint_quantiles_are_deduplicated(self):
        values = np.array([0., 0., 0., 1., 2., 3., 4., 5., 6.])
        transform = (
            FloatingPointColumn(0, 6)
            .infer.quantile_discretize(4, left_tail=None, right_tail=None, data=values)
            .finish().transformation
        )
        np.testing.assert_array_equal(transform.bins, [0, 2, 4, 6])

    @pytest.mark.parametrize('reflect', [False, True])
    def test_tail_fractions_cover_full_sample_with_ties(self, reflect):
        values = np.repeat(np.arange(7, dtype=float), [10, 10, 30, 25, 10, 15, 20])
        if reflect:
            values = -values
        transform = (
            FloatingPointColumn().infer.quantile_discretize(
                10, left_tail='normal', right_tail='normal',
                min_prob_left_tail=.3, min_prob_right_tail=.2, data=values,
            ).finish().transformation
        )
        left_stop, right_start = transform.inverse.piece_bins[1:-1]
        codes = transform(values)
        assert np.mean(codes < left_stop) >= .3
        assert np.mean(codes >= right_start) >= .2

    def test_fraction_rounds_up_the_observation_count(self):
        values = np.arange(14, dtype=float)
        transform = (
            FloatingPointColumn().infer.quantile_discretize(
                20, left_tail='normal', right_tail='normal',
                min_prob_left_tail=.15, min_prob_right_tail=.15, data=values,
            ).finish().transformation
        )
        left_stop, right_start = transform.inverse.piece_bins[1:-1]
        assert np.count_nonzero(transform(values) < left_stop) == 3
        assert np.count_nonzero(transform(values) >= right_start) == 3

    @pytest.mark.parametrize('bound', ['assume', 'keep'])
    @pytest.mark.parametrize('mode', [None, 'uniform', 'auto'])
    def test_uniform_reconstruction_uses_bound_policy(self, bound, mode):
        values = np.linspace(-2., 2., 400)
        transform = (
            FloatingPointColumn(-10, 10).infer.quantile_discretize(
                16, left_tail=mode, right_tail=mode,
                min_prob_left_tail=.1, min_prob_right_tail=.1,
                left_bound=bound, right_bound=bound, data=values,
            ).finish().transformation
        )
        _, reconstructed = reconstructed_marginal(transform, values)
        expected = (-2, 2) if bound == 'assume' else (-10, 10)
        np.testing.assert_allclose(reconstructed.support(), expected)
        assert transform.input_domain == FloatingPointColumn(*expected)
        np.testing.assert_array_equal(transform.inverse.piece_bins, [0, 16])
        assert transform.inverse.piece_distributions == [None]
        np.testing.assert_array_equal(reconstructed.cdf([-11., 11.]), [0., 1.])

    @pytest.mark.parametrize('domain, bound', [
        (FloatingPointColumn(-10, 10), 'keep'),
        (FloatingPointColumn(-10, 10), 'assume'),
        (FloatingPointColumn(), 'assume'),
        (FixedPointColumn(1), 'assume'),
    ])
    @pytest.mark.parametrize('mode', [
        'auto', 'uniform', 'normal', 'genpareto',
        'clipped', 'clipped_normal', 'clipped_genpareto',
    ])
    def test_zero_tail_probabilities_produce_one_uniform_piece(self, domain, bound, mode, monkeypatch):
        monkeypatch.setattr('dicer.infer.continuous._fit_quantile_tail',
                            lambda *args: pytest.fail('A disabled tail must not be fitted.'))
        values = np.arange(-20, 21) / 10
        transform = domain.infer.quantile_discretize(
            16, left_tail=mode, right_tail=mode,
            min_prob_left_tail=0., min_prob_right_tail=0., min_boundary_atom_prob=.1,
            left_bound=bound, right_bound=bound, data=values,
        ).finish().transformation
        expected_bounds = (-10, 10) if bound == 'keep' else (-2, 2)
        assert transform.input_domain == domain.with_new_bounds(*expected_bounds)
        inverse = transform.inverse
        if isinstance(inverse, ConfigurableSeriesTransformation):
            inverse = inverse.resolve(fixed_point=False)
        np.testing.assert_array_equal(inverse.piece_bins, [0, transform.output_domain.cardinality])
        assert inverse.piece_distributions == [None]
        _, reconstructed = reconstructed_marginal(transform, values)
        np.testing.assert_allclose(reconstructed.support(), expected_bounds)

    def test_uniform_default_zero_probabilities_do_not_create_tail_pieces(self):
        transform = FloatingPointColumn().infer.quantile_discretize(
            16, left_tail='uniform', right_tail='uniform', data=np.linspace(-2., 2., 400),
        ).finish().transformation
        assert transform.input_domain == FloatingPointColumn(-2, 2)
        np.testing.assert_array_equal(transform.inverse.piece_bins, [0, 16])
        assert transform.inverse.piece_distributions == [None]

    def test_zero_tail_probabilities_on_constant_data_reconstruct_one_point(self):
        values = np.full(100, 3.)
        transform = FloatingPointColumn().infer.quantile_discretize(
            8, left_tail='normal', right_tail='genpareto',
            min_prob_left_tail=0., min_prob_right_tail=0., data=values,
        ).finish().transformation
        assert transform.input_domain == FloatingPointColumn(3, 3)
        np.testing.assert_array_equal(transform.bins, [3., 3.])
        np.testing.assert_array_equal(transform.inverse.piece_bins, [0, 1])
        assert transform.inverse.piece_distributions == [None]
        _, reconstructed = reconstructed_marginal(transform, values)
        assert reconstructed.pmf(3.) == 1.

    @pytest.mark.parametrize('left', [False, True])
    def test_zero_tail_probability_disables_only_its_side(self, left):
        values = np.linspace(-2., 2., 400)
        transform = FloatingPointColumn().infer.quantile_discretize(
            16, left_tail='normal' if left else 'genpareto',
            right_tail='genpareto' if left else 'normal',
            min_prob_left_tail=0. if left else .2,
            min_prob_right_tail=.2 if left else 0.,
            left_bound='assume' if left else 'keep',
            right_bound='keep' if left else 'assume', data=values,
        ).finish().transformation
        assert transform.input_domain == (
            FloatingPointColumn(-2) if left else FloatingPointColumn(upper_bound=2)
        )
        assert len(transform.inverse.piece_distributions) == 2
        assert transform.inverse.piece_distributions[0 if left else -1] is None
        assert transform.inverse.piece_distributions[-1 if left else 0] is not None
        split = transform.inverse.piece_bins[1]
        codes = transform(values)
        assert np.mean(codes >= split if left else codes < split) >= .2

    @pytest.mark.parametrize('left', [False, True])
    @pytest.mark.parametrize('mode', ['auto', 'uniform', 'normal', 'genpareto'])
    def test_zero_tail_probability_cannot_keep_an_unbounded_side(self, left, mode):
        side = 'left' if left else 'right'
        options = {f'{side}_tail': mode, f'min_prob_{side}_tail': 0., f'{side}_bound': 'keep'}
        with pytest.raises(ValueError, match=f"{side}_bound='assume'"):
            FloatingPointColumn().infer.quantile_discretize(
                16, data=np.linspace(-2., 2., 400), **options,
            )

    @pytest.mark.parametrize('reflect', [False, True])
    @pytest.mark.parametrize('mode', ['clipped_auto', 'clipped', 'clipped_normal', 'clipped_genpareto'])
    def test_zero_tail_probabilities_preserve_boundary_atoms(self, reflect, mode, monkeypatch):
        monkeypatch.setattr('dicer.infer.continuous._fit_quantile_tail',
                            lambda *args: pytest.fail('A disabled tail must not be fitted.'))
        values = np.r_[np.zeros(100), np.linspace(.1, 10., 100)]
        if reflect:
            values = -values
        transform = FloatingPointColumn().infer.quantile_discretize(
            16, left_tail='uniform' if reflect else mode,
            right_tail=mode if reflect else 'uniform',
            min_prob_left_tail=0., min_prob_right_tail=0., data=values,
        ).finish().transformation
        np.testing.assert_array_equal(transform.inverse.piece_bins, [0, 16])
        assert transform.inverse.piece_distributions == [None]
        _, reconstructed = reconstructed_marginal(transform, values)
        assert reconstructed.pmf(0.) == .5

    @pytest.mark.parametrize('reflect', [False, True])
    @pytest.mark.parametrize('bound', ['assume', 'keep'])
    def test_clipped_atoms_use_zero_width_endpoint_bins(self, reflect, bound):
        values = np.r_[np.zeros(100), np.linspace(.1, 10., 100)]
        if reflect:
            values = -values
        expected_domain = FloatingPointColumn(values.min(), values.max())
        declared = expected_domain if bound == 'keep' else FloatingPointColumn()
        transform = declared.infer.quantile_discretize(
            16, left_tail='uniform' if reflect else 'clipped',
            right_tail='clipped' if reflect else 'uniform',
            left_bound=bound, right_bound=bound, data=values,
        ).finish().transformation
        atom_code = transform.output_domain.ub if reflect else 0
        assert transform.input_domain == expected_domain
        np.testing.assert_array_equal(transform.bins[atom_code:atom_code + 2], [0., 0.])
        assert transform.output_domain.cardinality == 16
        assert np.count_nonzero(transform(values) == atom_code) == 100
        marginal, reconstructed = reconstructed_marginal(transform, values)
        assert reconstructed.pmf(0.) == pytest.approx(.5)
        assert reconstructed.pdf(0.) == 0.
        assert np.all(np.isfinite(reconstructed.cdf(np.array([-11., -1., 0., 1., 11.]))))
        np.testing.assert_allclose(
            transform.pushforward_distribution(reconstructed).probabilities,
            marginal.probabilities, atol=1e-12,
        )
        assert reconstructed.mean() == pytest.approx(reconstructed.expect(lambda x: x))
        samples = reconstructed.rvs(size=10_000, random_state=0)
        assert np.mean(samples == 0.) == pytest.approx(.5, abs=.02)
        assert np.all(samples <= 0.) if reflect else np.all(samples >= 0.)
        np.testing.assert_array_equal(
            reconstructed.ppf(np.array([.6, .9]) if reflect else np.array([.1, .4])),
            [0., 0.],
        )
        with pytest.raises(ValueError):
            transform.validate(np.array([1. if reflect else -1.]))
        # Replay still clamps out-of-domain observations without validation.
        assert transform(1. if reflect else -1.) == atom_code

    @pytest.mark.parametrize('mode', ['clipped', 'clipped_auto', 'clipped_normal', 'clipped_genpareto'])
    def test_boundary_atom_alone_covers_requested_tail_mass(self, mode):
        values = np.r_[np.zeros(100), np.linspace(.1, 10., 100)]
        transform = (
            FloatingPointColumn().infer.quantile_discretize(
                16, left_tail=mode, right_tail='uniform',
                min_prob_left_tail=.15, data=values,
            ).finish().transformation
        )
        assert transform.inverse.piece_distributions[0] is None
        np.testing.assert_array_equal(transform.bins[:2], [0., 0.])
        _, reconstructed = reconstructed_marginal(transform, values)
        assert reconstructed.pmf(0.) == .5
        assert reconstructed.cdf(-.1) == 0.

    @pytest.mark.parametrize('mode', ['clipped_normal', 'clipped_genpareto'])
    @pytest.mark.parametrize('reflect', [False, True])
    def test_clipped_density_fit_stays_inside_boundary(self, mode, reflect):
        values = np.r_[np.zeros(200), np.linspace(.1, 10., 200)]
        if reflect:
            values = -values
        transform = (
            FloatingPointColumn().infer.quantile_discretize(
                20, left_tail='uniform' if reflect else mode,
                right_tail=mode if reflect else 'uniform',
                min_prob_left_tail=.1 if reflect else .7,
                min_prob_right_tail=.7 if reflect else .1,
                data=values,
            ).finish().transformation
        )
        inverse = transform.inverse
        law = inverse.piece_distributions[-1 if reflect else 0]
        assert law is not None
        lower, upper = law.support()
        assert upper <= 0 if reflect else lower >= 0
        _, reconstructed = reconstructed_marginal(transform, values)
        outside = .01 if reflect else -.01
        assert reconstructed.pdf(outside) == 0.
        assert reconstructed.pmf(0.) == .5
        assert reconstructed.cdf(outside) == (1. if reflect else 0.)
        points = np.linspace(values.min(), values.max(), 101)
        assert np.all(np.isfinite(reconstructed.cdf(points)))

    @pytest.mark.parametrize('family', ['normal', 'genpareto'])
    def test_keep_parametric_families_reach_finite_declared_bounds(self, family):
        values = np.linspace(1., 9., 400)
        transform = (
            FloatingPointColumn(0, 10).infer.quantile_discretize(
                16, left_tail=family, right_tail=family,
                left_bound='keep', right_bound='keep',
                min_prob_left_tail=.2, min_prob_right_tail=.2, data=values,
            ).finish().transformation
        )
        _, reconstructed = reconstructed_marginal(transform, values)
        np.testing.assert_allclose(reconstructed.support(), [0., 10.])
        np.testing.assert_array_equal(reconstructed.pdf([-1., 11.]), [0., 0.])

    @pytest.mark.parametrize('bound', ['assume', 'keep'])
    def test_gpd_finite_endpoint_policy(self, bound):
        values = np.linspace(0., 1., 600)
        transform = (
            FloatingPointColumn(0).infer.quantile_discretize(
                20, left_tail=None, right_tail='genpareto', right_bound=bound,
                min_prob_right_tail=.2, data=values,
            ).finish().transformation
        )
        endpoint = transform.inverse.piece_distributions[-1].support()[1]
        if bound == 'keep':
            assert endpoint == np.inf
        else:
            assert np.isfinite(endpoint) and endpoint >= values.max()
        assert transform.input_domain.ub == (endpoint if bound == 'assume' else np.inf)

    def test_auto_keep_does_not_infer_a_clipping_point_inside_declared_support(self):
        values = np.r_[np.zeros(100), np.linspace(.1, 10., 100)]
        transform = (
            FloatingPointColumn(-1, 11).infer.quantile_discretize(
                16, left_tail='auto', right_tail='auto',
                left_bound='keep', right_bound='keep', data=values,
            ).finish().transformation
        )
        assert transform.inverse.piece_distributions == [None]

    @pytest.mark.parametrize('mode', ['clipped', 'clipped_auto', 'clipped_normal', 'clipped_genpareto'])
    @pytest.mark.parametrize('reflect', [False, True])
    @pytest.mark.parametrize('atom_probability', [None, .06, .05, 0.])
    def test_explicit_clipped_respects_boundary_atom_threshold(self, mode, reflect, atom_probability):
        values = np.r_[np.zeros(10), np.linspace(.1, 10., 190)]
        if reflect:
            values = -values
        options = dict(
            left_tail='uniform' if reflect else mode,
            right_tail=mode if reflect else 'uniform',
            min_prob_left_tail=.2, min_prob_right_tail=.2,
        )
        transform = FloatingPointColumn().infer.quantile_discretize(
            16, min_boundary_atom_prob=atom_probability, data=values, **options,
        ).finish().transformation
        _, reconstructed = reconstructed_marginal(transform, values)
        has_atom = atom_probability is not None and atom_probability <= .05
        assert reconstructed.pmf(0.) == pytest.approx(.05 if has_atom else 0.)
        atom_code = transform.output_domain.ub if reflect else 0
        assert (transform.bins[atom_code] == transform.bins[atom_code + 1]) == has_atom
        if not has_atom:
            options['right_tail' if reflect else 'left_tail'] = (
                'uniform' if mode == 'clipped' else mode.removeprefix('clipped_')
            )
            ordinary = FloatingPointColumn().infer.quantile_discretize(
                16, data=values, **options,
            ).finish().transformation
            np.testing.assert_array_equal(transform.bins, ordinary.bins)
            _, expected = reconstructed_marginal(ordinary, values)
            np.testing.assert_allclose(reconstructed.cdf(np.linspace(-11., 11., 101)),
                                       expected.cdf(np.linspace(-11., 11., 101)))

    @pytest.mark.parametrize('mode', ['clipped', 'clipped_auto', 'clipped_normal', 'clipped_genpareto'])
    def test_clipped_below_threshold_can_keep_a_different_declared_bound(self, mode):
        values = np.r_[np.zeros(10), np.linspace(.1, 10., 190)]
        transform = FloatingPointColumn(-1, 11).infer.quantile_discretize(
            16, left_tail=mode, right_tail='uniform', min_boundary_atom_prob=.06,
            min_prob_left_tail=.2, left_bound='keep', right_bound='keep', data=values,
        ).finish().transformation
        assert transform.input_domain == FloatingPointColumn(-1, 11)
        _, reconstructed = reconstructed_marginal(transform, values)
        np.testing.assert_allclose(reconstructed.support(), [-1., 11.])
        assert reconstructed.pmf(0.) == 0.

    @pytest.mark.parametrize('reflect', [False, True])
    @pytest.mark.parametrize('atom_probability', [.1, 0.])
    def test_explicit_fixed_point_clipping_uses_mass_without_neighbour_ratio(self, reflect, atom_probability):
        values = np.arange(21) / 10
        if reflect:
            values = -values
        transform = FixedPointColumn(1).infer.quantile_discretize(
            12, left_tail='uniform' if reflect else 'clipped',
            right_tail='clipped' if reflect else 'uniform',
            min_boundary_atom_prob=atom_probability, data=values,
        ).finish().transformation
        _, reconstructed = reconstructed_marginal(transform, values, fixed_point=False)
        assert reconstructed.pmf(0.) == pytest.approx(1/21 if atom_probability == 0. else 0.)

    @pytest.mark.parametrize('interior_atoms', [True, [0.]])
    def test_interior_spikes_are_separate_from_boundary_clipping(self, interior_atoms):
        values = np.r_[np.zeros(100), np.linspace(-2., -.1, 50), np.linspace(.1, 4., 50)]
        transform = (
            FloatingPointColumn(-3, 5).infer.quantile_discretize(
                16, left_tail=None, right_tail=None,
                interior_atoms=interior_atoms, data=values,
            ).finish().transformation
        )
        _, reconstructed = reconstructed_marginal(transform, values)
        assert reconstructed.pmf(0.) == .5

    def test_tail_selection_counts_interior_atom_mass(self):
        values = np.r_[
            np.linspace(-1., -.1, 50), np.zeros(100), np.linspace(.1, 1., 50),
        ]
        transform = (
            FloatingPointColumn(-2, 2).infer.quantile_discretize(
                16, left_tail='normal', right_tail=None,
                min_prob_left_tail=.4, interior_atoms=[0.], data=values,
            ).finish().transformation
        )
        left_stop = transform.inverse.piece_bins[1]

        assert np.mean(transform(values) < left_stop) == .75
        assert transform.bins[left_stop] == 0.

    @pytest.mark.parametrize('interior_atoms', [False, True])
    def test_sixty_four_equal_values_respect_bin_budget(self, interior_atoms):
        values = np.repeat(np.arange(64, dtype=float), 10)
        transform = (
            FloatingPointColumn().infer.quantile_discretize(
                64, left_tail='clipped_auto', right_tail='clipped_auto', interior_atoms=interior_atoms, data=values,
            ).finish().transformation
        )
        assert transform.output_domain.cardinality <= 64
        np.testing.assert_array_equal(transform.bins[:2], [0., 0.])
        np.testing.assert_array_equal(transform.bins[-2:], [63., 63.])

    def test_explicit_all_atomic_data_needs_no_outer_bins(self):
        values = np.repeat(np.arange(32, dtype=float), 10)
        transform = (
            FloatingPointColumn().infer.quantile_discretize(
                64, left_tail='clipped_auto', right_tail='clipped_auto', interior_atoms=np.arange(1., 31.), data=values,
            ).finish().transformation
        )
        assert transform.output_domain.cardinality == 63
        _, reconstructed = reconstructed_marginal(transform, values)
        np.testing.assert_allclose(reconstructed.pmf(np.arange(32.)), 1 / 32)
        assert reconstructed.cdf(-1.) == 0.
        assert reconstructed.cdf(32.) == 1.

    @pytest.mark.parametrize('mode', ['clipped_auto', 'clipped_normal', 'clipped_genpareto'])
    def test_constant_data_reconstructs_as_one_atom(self, mode):
        values = np.full(100, 3.)
        transform = (
            FloatingPointColumn().infer.quantile_discretize(
                8, left_tail=mode, right_tail=mode, data=values,
            )
            .finish().transformation
        )
        _, reconstructed = reconstructed_marginal(transform, values)
        assert transform.output_domain.cardinality == 1
        assert reconstructed.pmf(3.) == 1.
        np.testing.assert_array_equal(reconstructed.rvs(size=20), np.full(20, 3.))

    @pytest.mark.parametrize('interior_atoms', [True, [.3]])
    def test_fixed_point_lattice_equality_and_projection(self, interior_atoms):
        values = np.r_[
            np.full(30, .3), np.full(30, np.nextafter(.3, 1.)),
            np.tile(np.array([0., .1, .2, .4, .5, .6, .7, .8, .9, 1.]), 5),
        ]
        transform = (
            FixedPointColumn(1, 0, 1).infer.quantile_discretize(
                12, left_tail=None, right_tail=None,
                interior_atoms=interior_atoms, data=values,
            ).finish().transformation
        )
        code = transform(.3)
        np.testing.assert_array_equal(transform([.3, .30000000000000004]), [code, code])
        assert np.count_nonzero(transform(values) == code) == 60
        _, continuous = reconstructed_marginal(transform, values, fixed_point=False)
        _, lattice = reconstructed_marginal(transform, values)
        assert continuous.pmf(.3) == pytest.approx(60 / len(values))
        assert lattice.pmf(.3) >= continuous.pmf(.3)
        assert FixedPointColumn(1).check_decimals(lattice.rvs(size=100, random_state=0)).all()

    def test_fixed_point_boundary_uses_zero_width_bin(self):
        values = np.r_[np.full(60, .3), np.tile(np.arange(4, 11) / 10, 5)]
        transform = (
            FixedPointColumn(1, 0, 1).infer.quantile_discretize(
                12, left_tail='clipped_auto', right_tail='auto', data=values,
            )
            .finish().transformation
        )
        assert transform.input_domain.lb == .3
        np.testing.assert_array_equal(transform.bins[:2], [.3, .3])
        assert np.all(transform([.3, .30000000000000004]) == 0)
        _, reconstructed = reconstructed_marginal(transform, values, fixed_point=False)
        assert reconstructed.pmf(.3) == pytest.approx(60 / len(values))

    @pytest.mark.parametrize('digits, endpoint', [(1, np.nextafter(.3, 1.)), (2, -1.13)])
    @pytest.mark.parametrize('reflect', [False, True])
    def test_fixed_point_clipping_bounds_preserve_lattice_endpoint(self, digits, endpoint, reflect):
        canonical = np.round(endpoint, digits)
        interior = np.round(canonical + np.tile(np.arange(1, 8), 5) * 10. ** -digits, digits)
        values = np.r_[np.full(60, endpoint), interior]
        if reflect:
            values = -values
            canonical = -canonical
        transform = FixedPointColumn(digits).infer.quantile_discretize(
            12, left_tail='uniform' if reflect else 'clipped',
            right_tail='clipped' if reflect else 'uniform', data=values,
        ).finish().transformation

        atom_code = transform.output_domain.ub if reflect else 0
        np.testing.assert_array_equal(transform.bins[atom_code:atom_code + 2], [canonical, canonical])
        np.testing.assert_array_equal(transform(values[:60]), np.full(60, atom_code))
        transform.validate(values)
        _, reconstructed = reconstructed_marginal(transform, values, fixed_point=False)
        assert reconstructed.pmf(canonical) == pytest.approx(60 / len(values))

    def test_fixed_point_bounds_follow_fitted_support_by_default(self):
        values = np.r_[np.full(60, .3), np.tile(np.arange(4, 11) / 10, 5)]
        transform = (
            FixedPointColumn(1).infer.quantile_discretize(
                12, left_tail='clipped_auto', right_tail='uniform', data=values,
            ).finish().transformation
        )
        _, reconstructed = reconstructed_marginal(transform, values)

        assert transform.input_domain == FixedPointColumn(1, .3, 1.)
        np.testing.assert_allclose(reconstructed.support(), [.3, 1.])
        np.testing.assert_allclose(reconstructed.ppf(np.array([0., 1.])), [.3, 1.])

    def test_two_tails_can_meet_without_a_middle_piece(self):
        transform = (
            FloatingPointColumn().infer.quantile_discretize(
                2, left_tail='normal', right_tail='normal',
                min_prob_left_tail=.5, min_prob_right_tail=.5,
                data=np.linspace(-1., 1., 100),
            ).finish().transformation
        )
        np.testing.assert_array_equal(transform.inverse.piece_bins, [0, 1, 2])
        assert all(tail is not None for tail in transform.inverse.piece_distributions)

    @pytest.mark.parametrize('kwargs', [
        {'left_bound': 'invalid'},
        {'left_bound': 'infer'},
        {'right_bound': 'infer'},
        {'left_tail': None, 'left_bound': 'keep'},
        {'left_tail': 'uniform', 'left_bound': 'keep'},
        {'left_tail': 'clipped', 'left_bound': 'keep'},
        {'left_tail': 'normal', 'min_prob_left_tail': 0, 'left_bound': 'keep'},
        {'left_tail': 'invalid'},
        {'interior_atoms': [0.]},
    ])
    def test_incompatible_requests_raise(self, kwargs):
        values = np.linspace(0., 10., 100)
        with pytest.raises(ValueError):
            FloatingPointColumn().infer.quantile_discretize(16, data=values, **kwargs)


# ---------------------------------------------------------------------------
# infer_genpareto_tail / infer_normal_tail helpers
# ---------------------------------------------------------------------------

class TestTailHelpers:

    @pytest.mark.parametrize(
        'fit_tail',
        [
            lambda vals: infer_normal_tail(vals, vals.min()),
            lambda vals: infer_genpareto_tail(vals, vals.min()),
        ],
        ids=['normal', 'genpareto'],
    )
    def test_parametric_tail_requires_three_observations(self, fit_tail):
        with pytest.raises(ValueError, match='at least 3 observations'):
            fit_tail(np.array([1.0, 2.0]))

    @pytest.mark.parametrize(
        'fit_tail',
        [
            lambda vals: infer_normal_tail(vals, vals.min()),
            lambda vals: infer_genpareto_tail(vals, vals.min()),
        ],
        ids=['normal', 'genpareto'],
    )
    def test_parametric_tail_requires_distinct_observations(self, fit_tail):
        with pytest.raises(ValueError, match='two distinct observations'):
            fit_tail(np.ones(3))

    def test_bound_inferences_allow_finite_genpareto_support(self, truncexpon_data):
        upper = FloatingPointColumn().infer.ub(
            data=truncexpon_data,
            tail_type='genpareto',
            tail_prob=0.1,
        ).unpack('domain')
        lower = FloatingPointColumn().infer.lb(
            data=-truncexpon_data,
            tail_type='genpareto',
            tail_prob=0.1,
        ).unpack('domain')

        assert np.isfinite(upper.ub)
        assert upper.ub >= truncexpon_data.max()
        assert np.isfinite(lower.lb)
        assert lower.lb <= -truncexpon_data.max()

    def test_bound_inferences_reject_unknown_tail_type(self, normal_data):
        with pytest.raises(ValueError, match='tail_type'):
            FloatingPointColumn().infer.ub(
                data=normal_data,
                tail_type='unknown',
            )

    def test_genpareto_tail_threshold_is_support_lower(self, pareto_data):
        """Fitted genpareto distribution should have support starting at the threshold."""
        threshold = float(np.quantile(pareto_data, 0.9))
        tail_vals = pareto_data[pareto_data >= threshold]
        dist = infer_genpareto_tail(tail_vals, threshold)
        lb, _ = dist.support()
        np.testing.assert_allclose(lb, threshold, atol=1e-6)

    def test_genpareto_tail_force_unbounded(self, pareto_data):
        """force_unbounded=True should produce a distribution with infinite upper support."""
        threshold = float(np.quantile(pareto_data, 0.9))
        tail_vals = pareto_data[pareto_data >= threshold]
        dist = infer_genpareto_tail(tail_vals, threshold, force_unbounded=True)
        _, ub = dist.support()
        assert not np.isfinite(ub), "With force_unbounded=True, upper support should be inf"

    def test_genpareto_left_tail_force_unbounded(self, pareto_data):
        vals = -pareto_data
        threshold = float(np.quantile(vals, 0.1))
        tail_vals = vals[vals <= threshold]
        dist = infer_genpareto_tail(
            tail_vals,
            threshold,
            force_unbounded=True,
            left=True,
        )
        lb, ub = dist.support()
        assert isinstance(dist, ReflectedDistribution)
        assert lb == -np.inf
        np.testing.assert_allclose(ub, threshold)

    def test_normal_right_tail_threshold_is_support_lower(self, normal_data):
        """Fitted truncnorm for right tail should have support starting at threshold."""
        threshold = float(np.quantile(normal_data, 0.9))
        tail_vals = normal_data[normal_data >= threshold]
        dist = infer_normal_tail(tail_vals, threshold, left=False)
        lb, _ = dist.support()
        np.testing.assert_allclose(lb, threshold, atol=1e-3)

    def test_normal_left_tail_threshold_is_support_upper(self, normal_data):
        """Fitted truncnorm for left tail should have support ending at threshold."""
        threshold = float(np.quantile(normal_data, 0.1))
        tail_vals = normal_data[normal_data <= threshold]
        dist = infer_normal_tail(tail_vals, threshold, left=True)
        _, ub = dist.support()
        np.testing.assert_allclose(ub, threshold, atol=1e-3)


def test_zero_digit_fixed_point_inference_preserves_float_representation():
    values = np.array([-2., 0., 3.])
    result = FloatingPointColumn(-2.7, 3.2).infer.fixed_point(data=values)
    assert result.unpack('domain') == FixedPointColumn(0, -2, 3)
    tracked = Tracker.from_series(values).infer.fixed_point()
    assert tracked.unpack('domain') == FixedPointColumn(0, nullable=True)
    assert tracked.unpack('data').dtype.kind == 'f'
    converted = tracked.transform.to_int()
    converted_domain = converted.unpack('domain')
    assert isinstance(converted_domain, IntegerColumn)
    assert converted_domain.dtype == pd.Int64Dtype()
    assert converted_domain.is_nullable
    assert converted.unpack('data').dtype.kind == 'i'
