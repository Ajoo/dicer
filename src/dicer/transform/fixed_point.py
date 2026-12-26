"""Reconstruction laws for transformations of a decimal lattice."""

import numpy as np

from dicer import domain as d
from dicer.stats import (
    Delta, DiscreteOrderedDistribution, FiniteOrderedSupportDistribution,
    TruncatedContinuousDistribution, as_distribution,
)
from dicer.transform._base import FixedPointReconstruction, Transformation
from dicer.transform.continuous import (
    DequantizeRound, GeneralizedPiecewiseAffine, PushedForwardDistribution, Round, Unclip,
)
from dicer.transform.integer import FiberInverseDigitize


class UniformGrid(DiscreteOrderedDistribution):
    """Uniform on inclusive integer-index ranges, optionally one range per row."""

    def __init__(self, domain, first, last):
        self.domain = domain
        self.first, self.last = np.broadcast_arrays(first, last)
        if np.any(self.first > self.last):
            raise ValueError('The output has no fixed-point preimage.')
        self.count = self.last - self.first + 1

    @property
    def shape(self):
        return self.first.shape

    def pmf(self, x):
        index = self.domain._to_indices(x)
        inside = (index >= self.first) & (index <= self.last)
        mass = np.where(inside & self.domain.check_decimals(x, index), 1 / self.count, 0.)
        return np.where(np.isnan(x), np.nan, mass)

    def cdf(self, x):
        index = self.domain._floor_indices(x)
        return np.clip((index - self.first + 1) / self.count, 0., 1.)

    def ppf(self, q):
        q = np.asarray(q)
        offset = np.clip(np.ceil(q * self.count) - 1, 0, self.count - 1)
        return np.where((q >= 0) & (q <= 1), self.domain._from_indexes(self.first + offset), np.nan)

    def rvs(self, size=None, random_state=None):
        indices = np.random.default_rng(random_state).integers(self.first, self.last, endpoint=True, size=size)
        return self.domain._from_indexes(indices)


def lattice_fiber(domain, first, last, base):
    """Normalize a piece over the recording cells belonging to one fiber."""
    if first == last or base is None:
        return UniformGrid(domain, first, last)
    left = (first - .5) * domain.precision
    right = (last + .5) * domain.precision
    law = as_distribution(base)
    lb, ub = law.support()
    if lb < left or ub > right:
        law = TruncatedContinuousDistribution(law, left, right)
    grid = d.FixedPointColumn(domain.decimals, *domain._from_indexes([first, last]))
    cells = DequantizeRound(d.FloatingPointColumn(left, right), domain.decimals, grid)
    return cells.pushforward_distribution(law)


class FixedPointInverseDigitize(FiberInverseDigitize):
    """Reconstruct on the lattice indices assigned to each forward bin."""

    _sample_dtype = np.float64

    def __init__(self, forward, continuous):
        self.input_domain = forward.output_domain
        self.output_domain = forward.input_domain
        self.inverse = forward
        lower, upper = self.output_domain._index_bounds
        starts = [lower, *forward._cut_indices.tolist(), upper + 1]
        self._fibers = []
        for code, (first, stop) in enumerate(zip(starts, starts[1:])):
            if first == stop:
                # The forward geometry can retain cuts between adjacent grid points.
                self._fibers.append(None)
                continue
            last = stop - 1
            piece = np.searchsorted(continuous.piece_bins[1:], code, side='right')
            base = continuous.piece_distributions[piece]
            fiber = lattice_fiber(self.output_domain, first, last, base)
            self._fibers.append(fiber)

    def codes_for_values(self, values):
        return self.inverse.apply(values)


class FixedPointRound(Round):
    """Round lattice indices by integer quotient and ties-to-even remainder."""

    @property
    def factor(self):
        return 10 ** max(0, self.input_domain.decimals - self.decimals)

    def apply(self, x, random_state=None):
        indices = self.input_domain._to_indices(x)
        if self.factor == 1:
            return self.input_domain._from_indexes(indices)
        finite = np.isfinite(indices)
        whole, remainder = np.divmod(np.where(finite, indices, 0), self.factor)
        half = self.factor // 2
        up = (remainder > half) | ((remainder == half) & (whole % 2 == 1))
        return np.where(finite, (whole + up) / 10 ** self.decimals, indices)

    @property
    def output_domain(self):
        return d.FixedPointColumn(self.decimals, *self.apply([self.input_domain.lb, self.input_domain.ub]))

    def _index_bounds_for_code(self, code):
        half = self.factor // 2
        # Odd output indices exclude both ties. Even ones own both.
        center = code * self.factor
        return center - half + code % 2, center + half - code % 2

    def fiber(self, y):
        y = np.asarray(y)
        if not np.all(self.output_domain.check_decimals(y)):
            raise ValueError('The output has no fixed-point preimage.')
        lower, upper = self.input_domain._index_bounds
        if self.factor == 1:
            if not np.all(self.input_domain.check_decimals(y)):
                raise ValueError('The output has no fixed-point preimage.')
            first = last = self.input_domain._to_indices(y)
            if np.any((first < lower) | (last > upper)):
                raise ValueError('The output has no fixed-point preimage.')
        else:
            first, last = self._index_bounds_for_code(self.output_domain._to_indices(y))
            if np.isfinite(lower):
                first = np.maximum(first, lower)
            if np.isfinite(upper):
                last = np.minimum(last, upper)
        return UniformGrid(self.input_domain, first, last)

    def pushforward_distribution(self, distribution):
        distribution = as_distribution(distribution)
        distribution = as_lattice_law(distribution, self.input_domain)
        return FixedPointRoundedLaw(distribution, self)


class FixedPointRoundedLaw(DiscreteOrderedDistribution, PushedForwardDistribution):
    """Measure whole source lattice fibers using their inclusive integer endpoints."""

    def cdf(self, y):
        forward = self.transformation
        if forward.factor == 1:
            return self.dist.cdf(y)
        code = self.domain._floor_indices(y)
        finite = np.isfinite(code)
        _, last = forward._index_bounds_for_code(np.where(finite, code, 0))
        endpoint = forward.input_domain._from_indexes(last)
        return self.dist.cdf(np.where(finite, endpoint, code))

    def pmf(self, y):
        forward = self.transformation
        if forward.factor == 1:
            return self.dist.pmf(y)
        code = self.domain._to_indices(y)
        first, last = forward._index_bounds_for_code(np.where(np.isfinite(code), code, 0))
        before, end = forward.input_domain._from_indexes(first - 1), forward.input_domain._from_indexes(last)
        lower, upper = self.dist.cdf(before), self.dist.cdf(end)
        mass = np.where(upper <= .5, upper - lower, self.dist.sf(before) - self.dist.sf(end))
        return np.where(np.isnan(y), np.nan, np.where(self.domain.check_decimals(y, code), mass, 0.))

    def ppf(self, q):
        return self.transformation(self.dist.ppf(q))


class InverseFixedPointRound(Transformation):
    is_deterministic = False
    is_lossy = False

    def __init__(self, forward):
        self.inverse = forward
        self.input_domain = forward.output_domain
        self.output_domain = forward.input_domain

    def conditional(self, y):
        return self.inverse.fiber(y)

    def apply(self, y, random_state=None):
        return self.conditional(y).rvs(random_state=random_state)

    def pushforward_distribution(self, distribution):
        distribution = as_distribution(distribution)
        if isinstance(distribution, Delta):
            return self.conditional(distribution.value)
        distribution = as_lattice_law(distribution, self.input_domain)
        if self.input_domain.decimals > self.output_domain.decimals:
            distribution = as_lattice_law(distribution, self.output_domain)
        return RoundReconstruction(distribution, self)


class RoundReconstruction(DiscreteOrderedDistribution, PushedForwardDistribution):
    """Mixture over consecutive rounding fibers, evaluated without enumerating the grid."""

    def _quantile_endpoints(self):
        if isinstance(self.dist, FiniteOrderedSupportDistribution):
            occupied = self.dist.probabilities > 0
            values = self.dist.domain.values
            lower = values[np.argmax(occupied, axis=-1)]
            upper = values[-1 - np.argmax(occupied[..., ::-1], axis=-1)]
        elif isinstance(self.dist, Delta):
            lower = upper = self.dist.value
        else:
            lower, upper = self.dist.support()

        def endpoint(code, side):
            finite = np.isfinite(code)
            anchor = np.clip(0., self.domain.lb, self.domain.ub)
            safe_code = np.where(finite, code, self.transformation.inverse(anchor))
            fiber = self.transformation.conditional(safe_code)
            index = fiber.first if side == 0 else fiber.last
            return np.where(finite, self.domain._from_indexes(index), code)

        return endpoint(lower, 0), endpoint(upper, 1)

    def _fiber_at(self, x):
        # Clip only the query used to locate a fiber. Its CDF and PMF still
        # evaluate the original query, including values outside the domain.
        safe = np.clip(np.where(np.isnan(x), 0., x), self.domain.lb, self.domain.ub)
        safe = np.where(np.isfinite(safe), safe, np.clip(0., self.domain.lb, self.domain.ub))
        code = self.transformation.inverse(safe)
        return code, self.transformation.conditional(code)

    def pmf(self, x):
        code, fiber = self._fiber_at(x)
        return self.dist.pmf(code) * fiber.pmf(x)

    def cdf(self, x):
        code, fiber = self._fiber_at(x)
        end = self.dist.cdf(code)
        mass = self.dist.pmf(code)
        fraction = fiber.cdf(x)
        cdf = np.where(fraction == 1, end, (end - mass) + mass * fraction)
        return np.where(np.isneginf(x), 0., np.where(np.isposinf(x), 1., cdf))

    def ppf(self, q):
        q = np.asarray(q)
        valid = (q >= 0) & (q <= 1)
        code = self.dist.ppf(np.clip(np.where(valid, q, .5), np.nextafter(0., 1.), np.nextafter(1., 0.)))
        mass = self.dist.pmf(code)
        local = (q - (self.dist.cdf(code) - mass)) / mass
        fiber = self.transformation.conditional(code)
        candidate = fiber.ppf(np.clip(local, 0., 1.))
        # Recover exact CDF jumps after rescaling a mixture probability.
        index = self.domain._to_indices(candidate)
        previous = self.domain._from_indexes(np.maximum(fiber.first, index - 1))
        following = self.domain._from_indexes(np.minimum(fiber.last, index + 1))
        result = np.where(self.cdf(previous) >= q, previous, candidate)
        result = np.where(self.cdf(candidate) < q, following, result)
        if np.any((q == 0) | (q == 1)):
            lower, upper = self._quantile_endpoints()
            result = np.where(q == 0, lower, np.where(q == 1, upper, result))
        return np.where(valid, result, np.nan)


def _finite_masses(distribution):
    """Extract occupied support, preserving leading distribution batch axes."""
    if not distribution.domain.finite:
        return None
    values = getattr(distribution.domain, 'values', None)
    if values is None:
        return None
    queries = values.reshape((len(values),) + (1,) * distribution.ndim)
    masses = np.moveaxis(distribution.pmf(queries), 0, -1)
    occupied = np.any(masses > 0, axis=tuple(range(distribution.ndim)))
    return values[occupied], masses[..., occupied]


def as_lattice_law(distribution, grid):
    """Check that the law lives on the grid and canonicalize finite decimal aliases."""
    source = distribution.domain
    if isinstance(distribution, Delta):
        grid.validate(distribution.value)
        return Delta(grid, grid.snap_to_grid(distribution.value))
    lb, ub = distribution.support()
    if (isinstance(source, d.FinitePrecisionMixin) and source.decimals <= grid.decimals
            and np.all(lb >= grid.lb) and np.all(ub <= grid.ub)):
        return distribution
    finite = _finite_masses(distribution)
    if finite is not None:
        values, masses = finite
        grid.validate(values)
        canonical = grid.snap_to_grid(values)
        if not np.array_equal(canonical, values):
            return FiniteOrderedSupportDistribution.from_support(canonical, masses)
        return distribution
    raise ValueError('Exact reconstruction requires a distribution supported on the reachable lattice.')


class LatticeMapInverse(Transformation):
    is_deterministic = True
    is_lossy = False

    def __init__(self, forward, raw):
        self.input_domain = forward.output_domain
        self.output_domain = forward.input_domain
        self.inverse = forward
        self.raw = raw

    def apply(self, y, random_state=None):
        y = np.asarray(y)
        grid = self.output_domain
        candidate = grid.snap_to_grid(self.raw(y))

        def encodes_to_output(value):
            with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
                reachable = np.isclose(self.inverse(value), y, rtol=8*np.finfo(float).eps, atol=0.)
            return reachable & (value >= grid.lb) & (value <= grid.ub)

        result = candidate
        found = encodes_to_output(candidate)
        # A graph selector can land between grid points on a flat.
        if isinstance(self.inverse, GeneralizedPiecewiseAffine) and not np.all(found):
            for value in (candidate - grid.precision, candidate + grid.precision):
                valid = encodes_to_output(value)
                result = np.where(~found & valid, value, result)
                found = found | valid
        if not np.all(found):
            raise ValueError('The output has no fixed-point preimage.')
        return result

    def pushforward_distribution(self, distribution):
        distribution = as_distribution(distribution)
        if isinstance(distribution, Delta):
            return self.conditional(distribution.value)
        if (isinstance(distribution, PushedForwardDistribution)
                and distribution.transformation is self.inverse and not self.inverse.is_lossy):
            return as_lattice_law(distribution.dist, self.output_domain)
        finite = _finite_masses(distribution)
        if finite is None:
            raise ValueError('Exact reconstruction requires mass on reachable outputs; use fixed_point=False for a continuous model.')
        values, masses = finite
        return FiniteOrderedSupportDistribution.from_support(self.apply(values), masses)


def map_reconstruction(forward, raw):
    raw.inverse = forward
    return FixedPointReconstruction(forward.output_domain, LatticeMapInverse(forward, raw), raw)


class FixedPointUnclip(Unclip):
    @property
    def output_domain(self):
        return self.inverse.input_domain

    def pushforward_distribution(self, distribution):
        distribution = as_distribution(distribution)
        distribution = as_lattice_law(distribution, self.input_domain)
        return super().pushforward_distribution(distribution)


def clip_reconstruction(forward, raw):
    grid = forward.input_domain
    lower, upper = grid._index_bounds

    left = lattice_fiber(grid, lower, grid._to_indices(raw.lb), raw.left_dist) if raw.lb is not None else None
    right = lattice_fiber(grid, grid._to_indices(raw.ub), upper, raw.right_dist) if raw.ub is not None else None
    lattice = FixedPointUnclip(raw.input_domain, raw.lb, raw.ub, left, right)
    raw.input_domain = d.FloatingPointColumn(raw.input_domain.lb, raw.input_domain.ub)
    lattice.inverse = raw.inverse = forward
    return FixedPointReconstruction(forward.output_domain, lattice, raw)
