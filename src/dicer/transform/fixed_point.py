"""Fixed-point digitization and reconstruction on the recorded grid."""

import numpy as np

from dicer import domain as d
from dicer.stats import (
    DiscreteMomentsMixin, DiscreteOrderedDistribution,
    TruncatedContinuousDistribution, _grid_expect, as_distribution,
)
from dicer.transform.continuous import Digitize, DequantizeRound
from dicer.transform.integer import FiberInverseDigitize


class FixedPointDigitize(Digitize):
    """Assign recorded grid indices to the explicitly supplied bins."""

    def __post_init__(self):
        super().__post_init__()
        boundaries = self.bins[1:-1]
        goes_left = boundaries == self.bins[:-2]
        atomic = goes_left | (boundaries == self.bins[2:])
        on_grid = self.input_domain.check_decimals(boundaries)
        grid_atom = atomic & on_grid
        scaled = boundaries / self.input_domain.precision
        indices = np.where(grid_atom, np.rint(scaled),
                           np.ceil(np.nextafter(scaled, -np.inf)))
        self._cut_indices = indices.astype(np.int64) + (goes_left & grid_atom)

    def apply(self, x, random_state=None):
        return np.searchsorted(self._cut_indices, self.input_domain._to_indices(x), side='right')

    @property
    def _pushforward_bins(self):
        boundaries = (self._cut_indices - .5) * self.input_domain.precision
        return np.r_[self.bins[0], boundaries, self.bins[-1]]

    @property
    def _pushforward_boundary_atoms_go_right(self):
        return self.apply(self._pushforward_bins[1:-1]) > np.arange(self._cut_indices.size)


class UniformGrid(DiscreteMomentsMixin, DiscreteOrderedDistribution):
    """Uniform over the inclusive grid-index interval assigned to a bin."""

    def __init__(self, domain, first, last):
        self.domain = domain
        self.first = first
        self.last = last
        self.count = last - first + 1

    @property
    def shape(self):
        return ()

    def pmf(self, x):
        index = self.domain._to_indices(x)
        valid = (x == self.domain._from_indexes(index)) & (index >= self.first) & (index <= self.last)
        return np.where(np.isnan(x), np.nan, np.where(valid, 1 / self.count, 0.))

    def cdf(self, x):
        index = self.domain._floor_indices(x)
        return np.clip((index - self.first + 1) / self.count, 0., 1.)

    def ppf(self, q):
        q = np.asarray(q)
        index = self.first + np.clip(np.ceil(q * self.count) - 1, 0, self.count - 1)
        # Multiplication can round across a jump; compare against the CDF
        # itself so that a query at the jump stays on the lower point.
        index = np.where((index > self.first) & ((index - self.first) / self.count >= q),
                         index - 1, index)
        index = np.where((index < self.last) & ((index - self.first + 1) / self.count < q),
                         index + 1, index)
        return np.where((q >= 0) & (q <= 1), self.domain._from_indexes(index), np.nan)

    def rvs(self, size=None, random_state=None):
        index = np.random.default_rng(random_state).integers(self.first, self.last, endpoint=True, size=size)
        return self.domain._from_indexes(index)

    def mean(self):
        return self.domain._from_indexes((self.first + self.last) / 2)

    def var(self):
        return (self.count ** 2 - 1) * self.domain.precision ** 2 / 12

    def moment(self, order):
        if not isinstance(order, (int, np.integer)) or order < 0:
            raise ValueError('Moment order must be a nonnegative integer.')
        if order == 0:
            return 1.0
        if order == 1:
            return self.mean()
        if order == 2:
            return self.var() + self.mean() ** 2
        return super().moment(order)

    def expect(self, func=None):
        if func is None:
            return self.mean()
        return _grid_expect(self, self.first, self.last, self.domain._from_indexes,
                            self.domain._to_indices, func)



class GridFiberDistribution(DiscreteMomentsMixin, DiscreteOrderedDistribution):
    """Keep the source domain while scoring a fitted distribution on a bin."""

    def __init__(self, domain, distribution):
        self.domain = domain
        self.distribution = distribution

    @property
    def shape(self):
        return self.distribution.shape

    def pmf(self, x):
        return self.distribution.pmf(x)

    def cdf(self, x):
        return self.distribution.cdf(x)

    def ppf(self, q):
        return self.distribution.ppf(q)

    def rvs(self, size=None, random_state=None):
        return self.distribution.rvs(size=size, random_state=random_state)

    def expect(self, func=None):
        grid = self.distribution.domain
        first, last = grid._index_bounds
        return _grid_expect(self, first, last, grid._from_indexes, grid._to_indices, func)

def _fitted_grid_fiber(domain, first, last, base):
    if first == last or base is None:
        return UniformGrid(domain, first, last)
    left = max(domain.lb, (first - .5) * domain.precision)
    right = min(domain.ub, (last + .5) * domain.precision)
    law = as_distribution(base)
    lower, upper = law.support()
    if lower < left or upper > right:
        lo, hi = max(lower, left), min(upper, right)
        if lo >= hi:
            return None
        lower_cdf = law.cdf(lo)
        mass = law.sf(lo) - law.sf(hi) if lower_cdf > .5 else law.cdf(hi) - lower_cdf
        if mass <= 0:
            return None
        law = TruncatedContinuousDistribution(law, lo, hi)
    grid = d.FixedPointColumn(domain.decimals, *domain._from_indexes([first, last]))
    distribution = DequantizeRound(
        d.FloatingPointColumn(left, right), domain.decimals, grid,
    ).pushforward_distribution(law)
    return GridFiberDistribution(domain, distribution)


class FixedPointInverseDigitize(FiberInverseDigitize):
    """Reconstruct each code on the grid values assigned to that code."""

    _sample_dtype = np.float64

    def __init__(self, forward, piece_bins, piece_distributions):
        self.input_domain = forward.output_domain
        self.output_domain = forward.input_domain
        self.inverse = forward
        lower, upper = self.output_domain._index_bounds
        starts = [lower, *forward._cut_indices.tolist(), upper + 1]
        self._fibers = []
        for code, (first, stop) in enumerate(zip(starts, starts[1:])):
            if first >= stop:
                self._fibers.append(None)
                continue
            piece = np.searchsorted(piece_bins[1:], code, side='right')
            base = piece_distributions[piece]
            self._fibers.append(_fitted_grid_fiber(self.output_domain, first, stop - 1, base))

    def _empty_fiber_error(self, code):
        return ValueError(
            f'Bin {code} contains no lattice points or the fitted distribution '
            'has no mass on its grid cells.'
        )

    def codes_for_values(self, values):
        return self.inverse.apply(values)

    def neighboring_values(self, values):
        indices = self.output_domain._to_indices(values)
        lower, upper = self.output_domain._index_bounds
        return (self.output_domain._from_indexes(np.maximum(indices - 1, lower)),
                self.output_domain._from_indexes(np.minimum(indices + 1, upper)))
