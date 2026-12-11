import numpy as np
from scipy.optimize import minimize
from scipy.stats import genpareto, truncnorm, uniform

from dicer import domain
from dicer.stats import (
    Delta, ReflectedDistribution, ScipyContinuous,
    TruncatedContinuousDistribution, as_distribution,
)
from dicer.transform.continuous import Digitize, FinitePrecisionDigitize
from dicer.tracking import register_infer, ColumnInferences, I


MIN_PARAMETRIC_TAIL_SAMPLES = 3


@register_infer(domain.FloatingPointColumn)
class FloatingPointInferences(ColumnInferences):

    def _validate_data(self, data):
        vals = np.asarray(data)
        if vals.ndim != 1:
            raise ValueError('Floating-point inference data must be one-dimensional.')
        if vals.size == 0:
            raise ValueError('Floating-point inference requires non-empty data.')
        if not np.all(np.isfinite(vals)):
            raise ValueError('Floating-point inference data must contain only finite values.')
        return vals

    @I
    def nonnegative(domain, vals):
        """Assume nonnegative if all data values are >= 0.

        Returns
        -------
        Updated domain.
        """
        if np.all(vals >= 0.0):
            return domain.assume.nonnegative()
        return domain

    @I
    def ub(domain, vals, tail_type='max', tail_prob=0.05):
        """Infer and assume upper bound from data.

        Parameters
        ----------
        type : {'minmax', 'genpareto'}, optional
            Method for inferring the bound.
            ``'minmax'`` uses the empirical minimum.
            ``'genpareto'`` fits a generalized Pareto tail; a finite bound is
            assumed only when the fitted shape parameter ``c < 0``.
        tail_prob : float, optional
            Fraction of data treated as tail when ``type`` is ``'genpareto'``.

        Returns
        -------
        Updated domain.
        """

        if tail_type == 'max':
            return domain.assume.le(np.max(vals))
        if tail_type != 'genpareto':
            raise ValueError("tail_type must be 'max' or 'genpareto'.")
        _validate_tail_probability(tail_prob)
        
        threshold = np.quantile(vals, 1.0 - tail_prob)
        tail_vals = vals[vals >= threshold]
        tail = infer_genpareto_tail(
            tail_vals,
            threshold,
            force_unbounded=False,
        )
        return domain.assume.le(tail.support()[1])

    @I
    def lb(domain, vals, tail_type='min', tail_prob=0.05):
        """Infer and assume upper bound from data.

        Parameters
        ----------
        data : array-like, optional
            Data to inspect. If omitted, uses the tracker's tracked data.
        type : {'minmax', 'genpareto'}, optional
            Method for inferring the bound.
            ``'minmax'`` uses the empirical minimum.
            ``'genpareto'`` fits a generalized Pareto tail; a finite bound is
            assumed only when the fitted shape parameter ``c < 0``.
        tail_prob : float, optional
            Fraction of data treated as tail when ``type`` is ``'genpareto'``.

        Returns
        -------
        Updated domain.
        """

        if tail_type == 'min':
            return domain.assume.ge(np.min(vals))
        if tail_type != 'genpareto':
            raise ValueError("tail_type must be 'min' or 'genpareto'.")
        _validate_tail_probability(tail_prob)
        
        threshold = np.quantile(vals, tail_prob)
        tail_vals = vals[vals <= threshold]
        tail = infer_genpareto_tail(
            tail_vals,
            threshold,
            force_unbounded=False,
            left=True,
        )
        return domain.assume.ge(tail.support()[0])
    
    @I
    def fixed_point(domain, vals, min_digits=0, max_digits=5, rtol=1e-3, atol=1e-8):
        digits = infer_fixed_point(
            vals, 
            min_digits=min_digits, max_digits=max_digits, 
            rtol=rtol, atol=atol
        )
        if digits is None:
            return domain
        return domain.assume.fixed_point(int(digits))

    @I
    def standardize(domain, vals):
        """Affine transform ``(x - mean) / std``.

        Returns
        -------
        Updated tracker with standardized domain and data.
        """
        mean = np.mean(vals)
        std = np.std(vals)
        if std == 0:
            std = 1.0
        return domain.transform.affine(1.0 / std, -mean / std)

    @I
    def min_max_scale(domain, vals, assume_bounds=False):
        """Affine transform ``(x - min) / (max - min)`` mapping data to [0, 1].

        Returns
        -------
        Updated tracker with min-max scaled domain and data.
        """
        lb = np.min(vals)
        ub = np.max(vals)
        if assume_bounds:
            domain = domain.assume.ge(lb).assume.le(ub)
        data_range = ub - lb
        if data_range == 0:
            data_range = 1.0
        return domain.transform.affine(
            1.0 / data_range,
            -lb / data_range,
        )

    @I
    def clip(
        domain,
        vals,
        lb=None,
        ub=None,
        left_tail_distribution='auto',
        right_tail_distribution='auto',
        assume_bounds=False,
    ):
        """Clip at explicit bounds and fit conditional reconstruction tails.

        ``auto`` uses a uniform tail on an already-bounded side and a normal
        tail on an unbounded side. Generalized-Pareto fits retain unbounded
        support unless ``assume_bounds=True``.
        """
        if lb is None and ub is None:
            raise ValueError('clip inference requires lb, ub, or both.')

        for name, value in (('lb', lb), ('ub', ub)):
            if value is not None and (
                not np.isscalar(value) or not np.isfinite(value)
            ):
                raise ValueError(f'clip {name} must be a finite scalar.')

        if lb is not None and lb < domain.lb:
            raise ValueError('clip lb must lie within the input domain.')
        if ub is not None and ub > domain.ub:
            raise ValueError('clip ub must lie within the input domain.')
        if lb is not None and ub is not None and lb >= ub:
            raise ValueError('clip lb must be strictly less than ub.')

        clips_left = lb is not None and lb > domain.lb
        clips_right = ub is not None and ub < domain.ub
        if not clips_left and not clips_right:
            raise ValueError('At least one clip bound must tighten the input domain.')

        left_tail = None
        right_tail = None
        if clips_left:
            left_tail_distribution = _check_tail_distribution(
                domain.is_bounded_left,
                left_tail_distribution,
            )
            left_tail = _fit_tail(
                vals[vals <= lb],
                lb,
                left_tail_distribution,
                left=True,
                domain_bound=domain.lb,
                force_unbounded=not assume_bounds,
            )

        if clips_right:
            right_tail_distribution = _check_tail_distribution(
                domain.is_bounded_right,
                right_tail_distribution,
            )
            right_tail = _fit_tail(
                vals[vals >= ub],
                ub,
                right_tail_distribution,
                left=False,
                domain_bound=domain.ub,
                force_unbounded=not assume_bounds,
            )

        if assume_bounds:
            if left_tail is not None:
                fitted_lb = left_tail.support()[0]
                if np.isfinite(fitted_lb) and fitted_lb > domain.lb:
                    domain = domain.assume.ge(fitted_lb)
            if right_tail is not None:
                fitted_ub = right_tail.support()[1]
                if np.isfinite(fitted_ub) and fitted_ub < domain.ub:
                    domain = domain.assume.le(fitted_ub)

        return domain.transform.clip(
            lb,
            ub,
            left_dist=left_tail,
            right_dist=right_tail,
        )

    @I
    def to_quantiles(domain, vals, num_quantiles=100, assume_bounds=False):
        """Piecewise affine transform mapping data to approximate Uniform[0, 1].

        Uses empirical quantiles as reference points. The inverse maps [0, 1]
        back to the original data scale (i.e., the empirical quantile function).

        Values outside the observed data range are clamped to the boundary
        output values. The inverse maps those boundaries to the empirical
        minimum and maximum.

        Parameters
        ----------
        num_quantiles : int, optional
            Number of equally-spaced quantile levels (default 100).
        assume_bounds : bool, optional
            If True assumes that min and max are domain bounds.

        Returns
        -------
        Updated domain.
        """
        yp = np.linspace(0.0, 1.0, num_quantiles + 1)
        xp = np.quantile(vals, yp)
        if assume_bounds:
            domain = domain.assume.ge(xp[0]).assume.le(xp[-1])
        return domain.transform.generalized_piecewise_affine(xp, yp)

    @I
    def quantile_discretize(
        domain, vals, num_bins,
        left_tail='auto', right_tail='auto',
        min_prob_left_tail=None, min_prob_right_tail=None,
        *,
        left_bound='infer', right_bound='infer',
        interior_atoms=False,
        min_boundary_atom_prob=None, min_interior_atom_prob=None,
        min_atom_ratio=5.0,
    ):
        """Fit quantile bins with separate boundary and interior atom policies.

        Parameters
        ----------
        num_bins : int
            Total bin budget, including atom bins and intervening intervals.
        left_tail, right_tail : str or None, optional
            'auto' detects a boundary atom, otherwise uses ordinary uniform
            bins on bounded sides and a normal tail on unbounded sides.
            Explicit modes are 'uniform', 'normal', 'genpareto', 'clipped',
            'clipped_normal', and 'clipped_genpareto'. Clipped modes declare
            an atom at the observed extreme. None requires a finite declared
            bound and uses ordinary uniform reconstruction.
        min_prob_left_tail, min_prob_right_tail : float or None, optional
            Minimum fraction of all observations in the tail region, including
            atoms. Defaults to 0.05 for parametric modes and zero otherwise.
            A zero fraction selects the outermost occupied bin.
        left_bound, right_bound : {'infer', 'assume', 'keep'}, optional
            'infer' fits reconstruction support inside the declared bounds
            without changing the domain. 'assume' additionally declares finite
            fitted endpoints. 'keep' requires the declared endpoints exactly;
            incompatible explicit tail modes raise.
        interior_atoms : bool or array-like, optional
            Detect interior spikes when True, or use explicit interior values.
            Observed extremes are controlled by the tail modes.
        min_boundary_atom_prob : float or None, optional
            Automatic clipping-atom threshold; defaults to 1 / num_bins.
            Explicit clipped modes bypass this threshold.
        min_interior_atom_prob : float or None, optional
            Interior detection threshold; defaults to 2 / (num_bins - 1).
        min_atom_ratio : float, optional
            Minimum fixed-point spike count relative to immediate lattice
            neighbours. Does not apply to explicit atoms or clipped modes.

        """
        _validate_num_bins(num_bins)
        if min_boundary_atom_prob is None:
            min_boundary_atom_prob = 1.0 / num_bins
        elif not np.isscalar(min_boundary_atom_prob) or not 0 <= min_boundary_atom_prob <= 1:
            raise ValueError('min_boundary_atom_prob must lie between zero and one.')
        if min_interior_atom_prob is None:
            min_interior_atom_prob = 2.0 / (num_bins - 1)
        elif not np.isscalar(min_interior_atom_prob) or not 0 <= min_interior_atom_prob <= 1:
            raise ValueError('min_interior_atom_prob must lie between zero and one.')
        if not np.isscalar(min_atom_ratio) or not np.isfinite(min_atom_ratio) or min_atom_ratio < 1:
            raise ValueError('min_atom_ratio must be finite and at least one.')

        observed = domain.observed
        declared = [observed.lb, observed.ub]
        precision = getattr(observed, 'precision', None)
        keys = vals if precision is None else _fixed_point_indices(vals, precision)
        unique_keys, first, counts = np.unique(keys, return_index=True, return_counts=True)
        candidates = vals[first]
        prominent = (
            np.ones(counts.size, dtype=bool) if precision is None
            else _infer_fixed_point_atoms(unique_keys, counts, 0, min_atom_ratio)
        )
        boundary_atoms = prominent[[0, -1]] & (
            counts[[0, -1]] >= min_boundary_atom_prob * vals.size
        )
        extremes = [vals.min(), vals.max()]
        modes = [left_tail, right_tail]
        bounds = [left_bound, right_bound]
        probabilities = [min_prob_left_tail, min_prob_right_tail]
        clipped = []
        allowed = (
            'auto', 'uniform', 'normal', 'genpareto', 'clipped',
            'clipped_normal', 'clipped_genpareto',
        )
        for side in (0, 1):
            if bounds[side] not in ('infer', 'assume', 'keep'):
                raise ValueError("Bound modes must be 'infer', 'assume', or 'keep'.")
            mode = modes[side]
            if mode is not None:
                if not isinstance(mode, str) or mode.lower() not in allowed:
                    raise ValueError(f'Unsupported tail mode: {mode!r}.')
                mode = mode.lower()
            coincides = (
                extremes[side] == declared[side] if precision is None
                else np.rint(extremes[side] / precision) == np.rint(declared[side] / precision)
            )
            if mode == 'auto':
                if boundary_atoms[side] and (bounds[side] != 'keep' or coincides):
                    mode = 'clipped'
                else:
                    mode = None if np.isfinite(declared[side]) else 'normal'
            is_clipped = mode is not None and mode.startswith('clipped')
            if bounds[side] == 'keep' and is_clipped:
                if not coincides:
                    raise ValueError('A clipped tail must coincide with its kept domain bound.')
                extremes[side] = declared[side]
            if (mode is None or mode == 'uniform') and bounds[side] == 'keep' and not np.isfinite(declared[side]):
                raise ValueError('Uniform reconstruction requires a finite kept bound.')
            if mode is None and not np.isfinite(declared[side]):
                raise ValueError('A None tail requires a finite declared bound.')
            probability = probabilities[side]
            if probability is None:
                probability = 0.05 if mode in (
                    'normal', 'genpareto', 'clipped_normal', 'clipped_genpareto',
                ) else 0.0
            _validate_tail_probability(probability)
            if mode in ('normal', 'genpareto') and probability == 0:
                raise ValueError('A parametric tail requires probability greater than zero.')
            probabilities[side] = None if mode is None else probability
            modes[side] = mode
            clipped.append(is_clipped)

        if isinstance(interior_atoms, (bool, np.bool_)):
            selected = (
                prominent & (counts >= min_interior_atom_prob * vals.size)
                if interior_atoms else np.zeros(counts.size, dtype=bool)
            )
            selected[[0, -1]] = False
            interior = candidates[selected]
        else:
            interior = np.asarray(interior_atoms)
            if interior.ndim != 1 or not np.all(np.isfinite(interior)):
                raise ValueError('interior_atoms must be a boolean or finite one-dimensional values.')
            observed.validate(interior)
            interior_keys = interior if precision is None else _fixed_point_indices(interior, precision)
            _, first = np.unique(interior_keys, return_index=True)
            interior = interior[first]
            if np.any((interior_keys <= unique_keys[0]) | (interior_keys >= unique_keys[-1])):
                raise ValueError('Explicit interior atoms must lie strictly between observed extremes.')

        atom_values = np.unique(np.r_[interior, [
            extremes[side] for side in (0, 1) if clipped[side]
        ]])
        atom_keys = atom_values if precision is None else _fixed_point_indices(atom_values, precision)
        continuous_vals = vals[~np.isin(keys, atom_keys)]
        model_bounds = [
            extremes[side] if clipped[side] else declared[side] for side in (0, 1)
        ]

        # A constant recorded variable needs one delta, even on a wider domain.
        if all(clipped) and unique_keys.size == 1:
            for side in (0, 1):
                if bounds[side] == 'assume':
                    domain = domain.assume.ge(extremes[0]) if side == 0 else domain.assume.le(extremes[1])
            point = Delta(observed, extremes[0])
            return domain.transform.digitize(
                np.array([], dtype=float), piece_bins=[0, 1], piece_distributions=[point],
            )

        mandatory = np.sort(np.r_[
            np.unique(np.r_[model_bounds[0], atom_values, model_bounds[1]]), atom_values,
        ])
        edges = _quantile_edges(continuous_vals, mandatory, num_bins)
        edges[0], edges[-1] = declared
        digitize = Digitize if precision is None else FinitePrecisionDigitize
        binning = digitize(observed, edges, first_bin_right_closed=clipped[0])
        left_stop, right_start = _tail_split(binning, vals, probabilities)

        fitted = [None, None]
        for side in (0, 1):
            mode = modes[side]
            if mode is None or mode == 'clipped':
                continue
            start = int(clipped[0]) if side == 0 else right_start
            stop = left_stop if side == 0 else edges.size - 1 - int(clipped[1])
            if start == stop:
                continue
            threshold = edges[stop] if side == 0 else edges[start]
            samples = continuous_vals[
                continuous_vals < threshold if side == 0 else continuous_vals >= threshold
            ]
            if not samples.size and clipped[side]:
                continue  # The selected region consists only of atoms and gaps.
            sign = -1 if side == 0 else 1
            family = mode.removeprefix('clipped_')
            tail = _fit_quantile_tail(
                sign * samples, sign * threshold, family,
                sign * model_bounds[side], bounds[side] == 'keep' or clipped[side],
            )
            fitted[side] = ReflectedDistribution(tail) if side == 0 else tail
            model_bounds[side] = (
                extremes[side] if clipped[side] else fitted[side].support()[side]
            )

        for side in (0, 1):
            if bounds[side] == 'assume' and np.isfinite(model_bounds[side]):
                domain = (
                    domain.assume.ge(model_bounds[side]) if side == 0
                    else domain.assume.le(model_bounds[side])
                )

        num_intervals = edges.size - 1
        pieces = []
        if clipped[0]:
            pieces.append((0, 1, Delta(observed, extremes[0])))
        pieces.extend([
            (int(clipped[0]), left_stop, fitted[0]),
            (left_stop, right_start, None),
            (right_start, num_intervals - int(clipped[1]), fitted[1]),
        ])
        if clipped[1]:
            pieces.append((num_intervals - 1, num_intervals, Delta(observed, extremes[1])))
        piece_bins, distributions = [0], []
        for start, stop, distribution in pieces:
            if start < stop:
                if distributions and distribution is distributions[-1]:
                    piece_bins[-1] = stop
                else:
                    piece_bins.append(stop)
                    distributions.append(distribution)
        return domain.transform.digitize(
            edges[1:-1], piece_bins=piece_bins, piece_distributions=distributions,
        )

@register_infer(domain.FixedPointColumn)
class FixedPointInferences(FloatingPointInferences):

    @I
    def fixed_point(
        domain,
        vals,
        min_digits=0,
        max_digits=5,
        rtol=1e-3,
        atol=1e-8,
    ):
        """Keep the already-declared fixed-point precision unchanged."""
        return domain


def _fixed_point_indices(values, precision):
    return np.rint(np.asarray(values) / precision).astype(np.int64)


def _infer_fixed_point_atoms(indices, counts, min_count, min_ratio):
    """Select spikes from distinct lattice indices and their counts."""
    count_by_index = dict(zip(indices.tolist(), counts.tolist()))
    is_atom = []
    for index in indices:
        count = count_by_index.get(int(index), 0)
        neighbour_count = max(
            count_by_index.get(int(index - 1), 0),
            count_by_index.get(int(index + 1), 0),
        )
        is_atom.append(
            count >= min_count
            and count >= min_ratio * max(neighbour_count, 1)
        )
    return np.asarray(is_atom, dtype=bool)


def _quantile_edges(values, mandatory_edges, num_bins):
    """Allocate quantile cuts around mandatory domain and atom edges."""
    if mandatory_edges.size == 2:
        # Keep the ordinary empirical-quantile convention when no atoms exist.
        if not values.size:
            return mandatory_edges
        cuts = np.unique(np.quantile(values, np.linspace(0, 1, num_bins + 1)))[1:-1]
        return np.r_[mandatory_edges[0], cuts, mandatory_edges[-1]]

    extra_bins = num_bins - (mandatory_edges.size - 1)
    if extra_bins < 0:
        raise ValueError('num_bins is too small for the requested atom boundaries.')
    if not values.size or not extra_bins:
        return mandatory_edges

    segment_edges = np.unique(mandatory_edges)
    segments = np.searchsorted(segment_edges[1:-1], values, side='right')
    weights = np.bincount(segments, minlength=segment_edges.size - 1)
    quotas = extra_bins * weights / values.size
    additions = np.floor(quotas).astype(int)
    remainder = extra_bins - additions.sum()
    order = np.argsort(-(quotas - additions), kind='stable')
    additions[order[:remainder]] += 1

    cuts = []
    for segment, count in enumerate(additions):
        if count:
            cuts.extend(np.quantile(
                values[segments == segment],
                np.arange(1, count + 1) / (count + 1),
            ))
    cuts = np.setdiff1d(cuts, segment_edges)
    # A collapsed extreme quantile must not leave a separate outer bin whose
    # inferred continuous reconstruction has zero width.
    cuts = cuts[(cuts > values.min()) & (cuts < values.max())]
    return np.sort(np.r_[mandatory_edges, cuts])


def _tail_split(binning, values, probabilities):
    """Select whole tail bins covering the requested full-sample ranks.

    None disables a side. Zero selects the outermost occupied bin.
    """
    num_bins = binning.output_domain.cardinality
    if all(probability is None for probability in probabilities):
        return 0, num_bins
    if not values.size:
        raise ValueError('Tail selection requires observations.')

    left_count, right_count = [
        max(1, int(np.ceil(probability * values.size)))
        if probability is not None else 0
        for probability in probabilities
    ]
    ranks = [max(left_count - 1, 0), min(values.size - right_count, values.size - 1)]
    left_value, right_value = np.partition(values, ranks)[ranks]
    left_stop = (
        int(binning(left_value)) + 1
        if left_count else 0
    )
    right_start = (
        int(binning(right_value))
        if right_count else num_bins
    )
    if left_stop > right_start:
        raise ValueError('Tail pieces overlap after placing quantile cuts.')
    return left_stop, right_start


# ---------------------------------------------------------------------------
# Standalone helper functions (used internally and exposed for advanced use)
# ---------------------------------------------------------------------------

def infer_fixed_point(vals, min_digits=0, max_digits=5, rtol=1e-3, atol=1e-8):
    digits = np.arange(min_digits, max_digits + 1)
    d = 10. ** -digits[:, None]
    r = vals % d
    r = np.minimum(r, d - r)

    m = np.max(r, axis=-1) <= atol + rtol * d[:, 0]
    dlevel = np.searchsorted(m, True)
    if dlevel > max_digits - min_digits:
        return None

    return digits[dlevel]


def infer_genpareto_tail(
    tail_vals,
    threshold,
    force_unbounded=True,
    left=False,
):
    if left:
        reflected = infer_genpareto_tail(
            -np.asarray(tail_vals),
            -threshold,
            force_unbounded=force_unbounded,
        )
        return ReflectedDistribution(reflected)

    _validate_parametric_tail_sample(tail_vals, 'genpareto')
    c, loc, scale = genpareto.fit(tail_vals, floc=threshold)

    if c < 0 and force_unbounded:
        c, loc, scale = genpareto.fit(tail_vals, f0=0, floc=threshold)

    return genpareto(c, loc=loc, scale=scale)


def infer_uniform_tail(
    tail_vals,
    threshold,
    left=False,
    force_unbounded=False,
):
    if left:
        lb, ub = np.min(tail_vals), threshold
    else:
        lb, ub = threshold, np.max(tail_vals)
    if not ub > lb:
        raise ValueError('A uniform tail requires distinct empirical endpoints.')
    tail = uniform(loc=lb, scale=ub - lb)
    if force_unbounded:
        declared_domain = domain.FloatingPointColumn(
            -np.inf if left else threshold,
            threshold if left else np.inf,
        )
        return ScipyContinuous(tail, domain=declared_domain)
    return tail


def infer_normal_tail(tail_vals, threshold, left=False):
    _validate_parametric_tail_sample(tail_vals, 'normal')
    if left:
        tail_vals, threshold = -tail_vals, -threshold

    def nll(params):
        mu, s = params
        return truncnorm.nnlf(((threshold - mu) / s, np.inf, mu, s), tail_vals)

    mu, s = minimize(nll, (np.mean(tail_vals), np.std(tail_vals))).x

    if left:
        return truncnorm(-np.inf, (mu - threshold) / s, -mu, s)
    return truncnorm((threshold - mu) / s, np.inf, mu, s)


def _fit_quantile_tail(values, threshold, family, upper, keep):
    """Fit a right-hand reconstruction law; callers reflect left-hand data."""
    if family == 'uniform':
        endpoint = upper if keep else np.max(values)
        if not endpoint > threshold:
            raise ValueError('A uniform tail requires distinct empirical endpoints.')
        return as_distribution(uniform(threshold, endpoint - threshold))

    _validate_parametric_tail_sample(values, family)
    if family == 'normal':
        if np.isposinf(upper):
            return as_distribution(infer_normal_tail(values, threshold))

        def nll(params):
            mu, log_scale = params
            scale = np.exp(log_scale)
            logp = truncnorm.logpdf(
                values, (threshold - mu) / scale, (upper - mu) / scale,
                loc=mu, scale=scale,
            )
            return -logp.sum() if np.all(np.isfinite(logp)) else np.inf

        fit = minimize(
            nll, [np.mean(values), np.log(np.std(values))], method='Nelder-Mead',
            bounds=[(None, None), (-30, 30)], options={'maxiter': 2000},
        )
        if not fit.success or not np.isfinite(fit.fun):
            raise ValueError('Truncated normal tail fitting did not converge.')
        mu, log_scale = fit.x
        scale = np.exp(log_scale)
        return as_distribution(truncnorm(
            (threshold - mu) / scale, (upper - mu) / scale, loc=mu, scale=scale,
        ))

    if np.isposinf(upper):
        return as_distribution(infer_genpareto_tail(values, threshold, force_unbounded=keep))

    # Condition the GPD likelihood on the recorded interval. In keep mode the
    # base law must reach the declared endpoint; infer may learn a tighter one.
    shape, _, scale = genpareto.fit(values, floc=threshold)

    def nll(params):
        shape, log_scale = params
        scale = np.exp(log_scale)
        if keep and shape < 0 and threshold - scale / shape < upper:
            return np.inf
        law = genpareto(shape, loc=threshold, scale=scale)
        logp = law.logpdf(values)
        mass = law.cdf(upper)
        if mass <= 0 or not np.all(np.isfinite(logp)):
            return np.inf
        return -logp.sum() + values.size * np.log(mass)

    fits = [minimize(
        nll, [initial_shape, np.log(max(scale, 1e-8))], method='Nelder-Mead',
        bounds=[(None, None), (-30, 30)], options={'maxiter': 2000},
    ) for initial_shape in (0.0, max(shape, 0.0) if keep else shape)]
    fits = [fit for fit in fits if fit.success and np.isfinite(fit.fun)]
    if not fits:
        raise ValueError('Truncated GPD tail fitting did not converge.')
    fit = min(fits, key=lambda fit: fit.fun)
    law = genpareto(fit.x[0], loc=threshold, scale=np.exp(fit.x[1]))
    return TruncatedContinuousDistribution(law, threshold, upper)


def _fit_tail(
    tail_vals,
    threshold,
    distribution,
    *,
    left,
    domain_bound,
    force_unbounded,
):
    if distribution == 'uniform':
        if np.isfinite(domain_bound):
            if left:
                return uniform(
                    loc=domain_bound,
                    scale=threshold - domain_bound,
                )
            return uniform(
                loc=threshold,
                scale=domain_bound - threshold,
            )
        return infer_uniform_tail(
            tail_vals,
            threshold,
            left=left,
            force_unbounded=force_unbounded,
        )
    if distribution == 'normal':
        return infer_normal_tail(tail_vals, threshold, left=left)
    return infer_genpareto_tail(
        tail_vals,
        threshold,
        force_unbounded=force_unbounded,
        left=left,
    )


def _check_tail_distribution(bounded, distribution):
    if not isinstance(distribution, str):
        raise TypeError('tail distribution must be specified by name.')
    distribution = distribution.lower()
    if distribution == 'auto':
        distribution = 'uniform' if bounded else 'normal'

    allowed = ('uniform',) if bounded else ('uniform', 'normal', 'genpareto')
    if distribution not in allowed:
        raise ValueError(
            f'{distribution!r} is not a valid tail distribution for this support.'
        )
    return distribution


def _validate_tail_probability(prob):
    if not np.isscalar(prob) or not np.isfinite(prob) or not 0 <= prob < 1:
        raise ValueError('tail probability must be finite and lie in [0, 1).')


def _validate_num_bins(num_bins):
    if (
        isinstance(num_bins, (bool, np.bool_))
        or not isinstance(num_bins, (int, np.integer))
        or num_bins < 2
    ):
        raise ValueError('num_bins must be an integer greater than or equal to 2.')


def _validate_parametric_tail_sample(tail_vals, distribution):
    tail_vals = np.asarray(tail_vals)
    if tail_vals.size < MIN_PARAMETRIC_TAIL_SAMPLES:
        raise ValueError(
            f'{distribution} tail fitting requires at least '
            f'{MIN_PARAMETRIC_TAIL_SAMPLES} observations; got {tail_vals.size}.'
        )
    if np.unique(tail_vals).size < 2:
        raise ValueError(
            f'{distribution} tail fitting requires at least two distinct '
            'observations.'
        )
