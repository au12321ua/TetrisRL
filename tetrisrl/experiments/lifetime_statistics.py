"""Group-cluster estimates for fixed-success splitting."""

import math
from functools import cache
from statistics import mean, median, NormalDist, pstdev, stdev, variance
from sys import float_info


@cache
def student95(df):
    """The two-sided 95% Student t critical value for integer df."""
    if df < 1:
        raise ValueError("The t distribution needs positive degrees of freedom")
    coefficient = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(math.pi)

    def half_cdf(value):
        # Substitute x = sqrt(df) * tan(angle). The integral is then cos(angle) ** (df - 1).
        angle = math.atan(value / math.sqrt(df))
        sine, cosine = math.sin(angle), math.cos(angle)
        integral = [angle, sine]
        for power in range(2, df):
            integral.append(
                (sine * cosine ** (power - 1) + (power - 1) * integral[power - 2]) / power
            )
        return coefficient * integral[df - 1]

    lower, upper = 0.0, 100.0
    for _ in range(64):
        midpoint = (lower + upper) / 2
        if half_cdf(midpoint) < 0.475:
            lower = midpoint
        else:
            upper = midpoint
    return (lower + upper) / 2


def log_interval(estimate, log_se, df, *, probability=False):
    half_width = student95(df) * log_se
    center = math.log(estimate)
    lower = math.exp(center - half_width)
    upper = center + half_width
    if probability:
        upper = min(0.0, upper)
    return [lower, math.exp(upper) if upper <= math.log(float_info.max) else None]


def grouped_ratio(numerator, denominator, *, probability=False):
    """Ratio of sums with a delete-one-group jackknife on its logarithm."""
    count = len(numerator)
    total_num, total_den = math.fsum(numerator), math.fsum(denominator)
    estimate = total_num / total_den if total_den else None
    result = {"estimate": estimate, "ci95": None, "relative_se": None}
    if count < 2 or not estimate:
        return result
    pairs = [(total_num - num, total_den - den)
             for num, den in zip(numerator, denominator, strict=True)]
    if any(min(pair) <= 0 for pair in pairs):
        return result
    log_se = math.sqrt(count - 1) * pstdev(math.log(num / den) for num, den in pairs)
    result.update(relative_se=log_se, ci95=log_interval(estimate, log_se, count - 1, probability=probability))
    return result


def _repeat_masses(groups, targets):
    """Expected entry counts at each gate, kept apart by independent group and repeat."""
    previous = [[group["entries"]] * len(group["repeats"]) for group in groups]
    yield previous
    for level in range(len(targets)):
        current = []
        for group, earlier in zip(groups, previous, strict=True):
            masses = []
            for repeat, mass in zip(group["repeats"], earlier, strict=True):
                if not group["entries"]:
                    masses.append(0.0)
                    continue
                if len(repeat) <= level or not repeat[level].get("complete", True):
                    return
                stage = repeat[level]
                successes, attempts = stage["successes"], stage["attempts"]
                if not 2 <= successes <= attempts:
                    raise ValueError("A complete stage needs at least two successes and at least as many attempts")
                masses.append(mass * ((successes - 1) / (attempts - 1)))
            current.append(masses)
        yield current
        previous = current


def summarize_splitting(groups, targets, *, survival_time=None):
    """Estimate lifetime and passage rates from complete root groups and stage counts.

    Each group supplies roots, pieces, entries, root_deaths, root_families and
    repeats. Each repeat is an ordered list of stages. A stage supplies successes,
    attempts, pieces, root_families and family_ess and may mark complete=False.
    """
    if not groups or not targets:
        raise ValueError("At least one group and stage are required")
    repeats = len(groups[0]["repeats"])
    if repeats < 1 or any(len(group["repeats"]) != repeats for group in groups):
        raise ValueError("All groups must have the same positive number of branch repeats")

    roots, pieces, entries = ([group[key] for group in groups] for key in ("roots", "pieces", "entries"))
    runs = [run for group in groups for run in group["repeats"]]
    result = {
        "status": "insufficient", "groups": len(groups), "repeats": repeats,
        "roots": sum(roots), "collection_pieces": sum(pieces), "entries": sum(entries),
        "root_families": sum(group["root_families"] for group in groups),
        "root_deaths": sum(group["root_deaths"] for group in groups),
        "branch_pieces": sum(stage["pieces"] for run in runs for stage in run),
        "pieces_per_entry": grouped_ratio(pieces, entries),
        "entries_per_piece": grouped_ratio(entries, pieces),
        "duration": grouped_ratio(pieces, roots),
        "stages": [], "lifetime": None,
    }
    previous = entries
    samples = _repeat_masses(groups, targets)
    next(samples)
    for level, repeated in enumerate(samples):
        current = [mean(row) for row in repeated]
        stats = {"target": targets[level], **grouped_ratio(current, previous, probability=True)}
        stages = [run[level] for run in runs if len(run) > level]
        if stages:
            families = [stage["root_families"] for stage in stages]
            for key in ("attempts", "successes", "pieces"):
                stats[key] = sum(stage[key] for stage in stages)
            stats.update(
                root_families_median=median(families),
                root_families_range=[min(families), max(families)],
                family_ess_median=median(stage["family_ess"] for stage in stages),
                mean_successful_roots=mean(families),
                mean_length=stats["pieces"] / stats["attempts"],
                raw_pass=stats["successes"] / stats["attempts"],
            )
        result["stages"].append(stats)
        previous = current

    if len(result["stages"]) != len(targets):
        return result
    exit_mass = math.fsum(current)
    q = grouped_ratio(current, roots, probability=True)
    lifetime = grouped_ratio(pieces, current)
    result.update(
        status="complete" if exit_mass else "no_death_evidence",
        q=q, conditional_death=grouped_ratio(current, entries, probability=True),
        lifetime=lifetime,
    )
    count = len(groups)
    if count > 1:
        residuals = [mass - q["estimate"] * root for mass, root in zip(current, roots, strict=True)]
        q_se = stdev(residuals) * math.sqrt(count) / sum(roots)
        result["q_linear_lower_95"] = max(0.0, q["estimate"] - student95(count - 1) * q_se)
        if repeats > 1 and exit_mass:
            rate = exit_mass / sum(pieces)
            between = variance(mass - rate * length for mass, length in zip(current, pieces, strict=True))
            within = mean(variance(row) / repeats for row in repeated)
            result["variance_diagnostics"] = {
                "group_residual_variance": between,
                "repeat_variance_of_group_mean": within,
                "within_fraction_unclipped": within / between if between > 0 else None,
            }
    if survival_time is not None and lifetime["estimate"]:
        result["survival_exponential_approximation"] = {
            "t": survival_time,
            "estimate": math.exp(-survival_time / lifetime["estimate"]),
        }
    return result


def passage_summary(groups, targets, start, stop):
    """Estimate passage between two stage indices, 0 denoting entry mass."""
    masses = [[mean(row) for row in sample] for sample in _repeat_masses(groups, targets)]
    return grouped_ratio(masses[stop], masses[start], probability=True)


def paired_lifetime_ratio(first, second, targets):
    """Delete the same independent source group from both sides of a paired comparison."""
    count = len(first)
    ids = [g["group"] for g in first]
    if count < 2 or ids != [g["group"] for g in second] or len(set(ids)) != count:
        raise ValueError("paired comparisons require matching distinct group IDs")

    def lifetime(groups):
        masses = list(_repeat_masses(groups, targets))
        if len(masses) != len(targets) + 1:
            raise ValueError("incomplete paired lifetime data")
        deaths = [mean(row) for row in masses[-1]]
        pieces = [g["pieces"] for g in groups]
        total, fatal = sum(pieces), math.fsum(deaths)
        if fatal <= max(deaths):
            raise ValueError("cannot estimate a log interval with fewer than two positive groups")
        leave_out = [math.log((total - n) / (fatal - d)) for n, d in zip(pieces, deaths, strict=True)]
        return total / fatal, leave_out

    a, left = lifetime(first)
    b, right = lifetime(second)
    log_se = math.sqrt(count - 1) * pstdev(x - y for x, y in zip(left, right, strict=True))
    return {"estimate": a / b, "ci95": log_interval(a / b, log_se, count - 1)}


def independent_ratio(first, second, first_count, second_count):
    """Compare independent positive estimates on the log scale."""
    if not first["estimate"] or not second["estimate"]:
        raise ValueError("An independent ratio requires positive estimates")
    point = first["estimate"] / second["estimate"]
    if first["relative_se"] is None or second["relative_se"] is None:
        return {"estimate": point, "ci95": None}
    first_var, second_var = first["relative_se"] ** 2, second["relative_se"] ** 2
    total_var = first_var + second_var
    if not total_var:
        return {"estimate": point, "ci95": [point, point]}
    df = total_var ** 2 / (first_var ** 2 / (first_count - 1) + second_var ** 2 / (second_count - 1))
    return {"estimate": point, "ci95": log_interval(point, math.sqrt(total_var), math.floor(df))}


def direct_mean(values):
    """Mean and Student interval for independent, complete games."""
    count = len(values)
    estimate = mean(values)
    se = stdev(values) / math.sqrt(count)
    half_width = student95(count - 1) * se
    return {
        "estimate": estimate, "se": se,
        "ci95": [estimate - half_width, estimate + half_width],
    }


def direct_lifetime(pieces):
    """Summarize independent games observed through natural termination."""
    result = direct_mean(pieces)
    return {
        **result, "episodes": len(pieces), "total_pieces": sum(pieces),
        "relative_se": result["se"] / result["estimate"],
        "median": median(pieces), "min": min(pieces), "max": max(pieces),
    }


def observed_survival(reached, episodes, horizon):
    """Report direct fixed-horizon survival and its Wilson interval."""
    proportion = reached / episodes
    z = NormalDist().inv_cdf(0.975)
    mid = proportion + z ** 2 / (2 * episodes)
    half = z * math.sqrt(proportion * (1 - proportion) / episodes + z ** 2 / (4 * episodes ** 2))
    denom = 1 + z ** 2 / episodes
    return {"t": horizon, "reached": reached, "episodes": episodes, "estimate": proportion,
            "wilson95": [(mid - half) / denom, (mid + half) / denom]}
