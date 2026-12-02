"""Numerical Tension Chord Model for tabulated constitutive laws."""

from __future__ import annotations

import typing as t

import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import solve_bvp, trapezoid


def _validate_law(
    x_values: ArrayLike,
    y_values: ArrayLike,
    name: str,
    *,
    y_must_increase: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and normalize a tabulated constitutive law."""
    x = np.asarray(x_values, dtype=float)
    y = np.asarray(y_values, dtype=float)
    if (
        x.ndim != 1
        or y.ndim != 1
        or x.size != y.size
        or x.size < 2
        or not np.all(np.isfinite(x))
        or not np.all(np.isfinite(y))
    ):
        raise ValueError(
            f'{name} must contain two finite one-dimensional arrays '
            'with at least two matching points.'
        )
    if (
        not np.isclose(x[0], 0.0)
        or np.any(x < 0)
        or np.any(np.diff(x) <= 0)
        or not np.isclose(y[0], 0.0)
        or np.any(y < 0)
        or (y_must_increase and np.any(np.diff(y) <= 0))
    ):
        raise ValueError(
            f'{name} must start at zero and have non-negative, '
            f'{"strictly increasing " if y_must_increase else ""}'
            'values.'
        )
    return x, y


def _extend_law(
    strain: np.ndarray, stress: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Extend a law beyond its failure point for stable BVP iterations."""
    extended_stress = np.linspace(stress[-1], 2 * stress[-1], 100)[1:]
    tangent = (strain[-1] - strain[-2]) / (stress[-1] - stress[-2])
    extended_strain = strain[-1] + tangent * (extended_stress - stress[-1])
    return (
        np.concatenate((strain, extended_strain)),
        np.concatenate((stress, extended_stress)),
    )


def _solve_response(
    length: float,
    slip_ratio: float,
    *,
    area_steel: float,
    area_concrete: float,
    bond_perimeter: float,
    steel_strain: np.ndarray,
    steel_stress: np.ndarray,
    steel_compliance: np.ndarray,
    concrete_strain: np.ndarray,
    concrete_stress: np.ndarray,
    concrete_compliance: np.ndarray,
    bond_slip: np.ndarray,
    bond_tau: np.ndarray,
    previous_solution: t.Any = None,
    previous_slip_ratio: float = 0.0,
) -> tuple[tuple[float, float, float, float], t.Any]:
    """Solve the half-span bond-slip problem for one crack-spacing state."""
    half_length = length / 2
    mesh = np.linspace(0.0, half_length, 41)
    slip_at_crack = slip_ratio * length

    def tau_at_slip(slip: np.ndarray) -> np.ndarray:
        return np.interp(slip, bond_slip, bond_tau)

    def system(_, state):
        slip = state[0]
        tau = tau_at_slip(slip)
        steel_slope = np.interp(state[2], steel_stress, steel_compliance)
        concrete_slope = np.interp(
            state[3], concrete_stress, concrete_compliance
        )
        return np.vstack(
            (
                state[1],
                (
                    bond_perimeter / area_steel * steel_slope
                    + bond_perimeter / area_concrete * concrete_slope
                )
                * tau,
                bond_perimeter / area_steel * tau,
                -bond_perimeter / area_concrete * tau,
            )
        )

    def boundary_conditions(start, end):
        steel_strain_at_crack = np.interp(end[2], steel_stress, steel_strain)
        concrete_strain_at_crack = np.interp(
            end[3], concrete_stress, concrete_strain
        )
        return np.array(
            (
                start[0],
                end[0] - slip_at_crack,
                end[3],
                steel_strain_at_crack - concrete_strain_at_crack - end[1],
            )
        )

    average_tau = float(np.interp(slip_at_crack / 2, bond_slip, bond_tau))
    if previous_solution is not None:
        initial_state = previous_solution.sol(mesh)
        slip_change = (slip_ratio - previous_slip_ratio) * length
        initial_state[0] += slip_change * mesh / half_length
        initial_state[1] += slip_change / half_length
    else:
        initial_slip = np.linspace(0.0, slip_at_crack, mesh.size)
        initial_slope = np.full_like(initial_slip, slip_at_crack / half_length)
        steel_stress_at_crack = float(
            np.interp(initial_slope[-1], steel_strain, steel_stress)
        )
        initial_steel_stress = steel_stress_at_crack - (
            bond_perimeter / area_steel * average_tau * (half_length - mesh)
        )
        initial_concrete_stress = (
            bond_perimeter / area_concrete * average_tau * (half_length - mesh)
        )
        initial_state = np.vstack(
            (
                initial_slip,
                initial_slope,
                initial_steel_stress,
                initial_concrete_stress,
            )
        )
    solution = solve_bvp(
        system,
        boundary_conditions,
        mesh,
        initial_state,
        tol=1e-5,
        max_nodes=5000,
    )
    if not solution.success:
        raise RuntimeError(
            'The generic TCM bond-slip problem did not converge: '
            + solution.message
        )

    response = solution.sol(mesh)
    sigma_steel = response[2]
    sigma_concrete = response[3]
    eps_steel = np.interp(sigma_steel, steel_stress, steel_strain)
    force_steel = sigma_steel * area_steel
    force_concrete = sigma_concrete * area_concrete
    mean_strain = float(trapezoid(eps_steel, mesh) / half_length)
    mean_force = float(
        trapezoid(force_steel + force_concrete, mesh) / half_length
    )
    return (
        (
            mean_strain,
            mean_force,
            float(np.max(force_steel)),
            float(np.max(force_concrete)),
        ),
        solution,
    )


def _failure_mode(
    length: float,
    *,
    steel_failure_stress: float,
    concrete_failure_stress: float,
    area_steel: float,
    area_concrete: float,
    bond_perimeter: float,
    steel_strain: np.ndarray,
    steel_stress: np.ndarray,
    steel_compliance: np.ndarray,
    concrete_strain: np.ndarray,
    concrete_stress: np.ndarray,
    concrete_compliance: np.ndarray,
    bond_slip: np.ndarray,
    bond_tau: np.ndarray,
) -> str:
    """Find which material reaches its tensile limit first at a length."""
    steel_limit = steel_failure_stress * area_steel
    concrete_limit = concrete_failure_stress * area_concrete
    previous_forces = (0.0, 0.0)
    initial_step = min(steel_strain[-1], concrete_strain[-1]) / 8
    previous_slip_ratio = 0.0
    slip_step = initial_step
    previous_solution = None
    maximum_ratio = max(steel_strain[-1], concrete_strain[-1]) * 4

    for _ in range(60):
        slip_ratio = previous_slip_ratio + slip_step
        try:
            response, solution = _solve_response(
                length,
                slip_ratio,
                area_steel=area_steel,
                area_concrete=area_concrete,
                bond_perimeter=bond_perimeter,
                steel_strain=steel_strain,
                steel_stress=steel_stress,
                steel_compliance=steel_compliance,
                concrete_strain=concrete_strain,
                concrete_stress=concrete_stress,
                concrete_compliance=concrete_compliance,
                bond_slip=bond_slip,
                bond_tau=bond_tau,
                previous_solution=previous_solution,
                previous_slip_ratio=previous_slip_ratio,
            )
        except RuntimeError:
            slip_step /= 2
            if slip_step < initial_step * 1e-4:
                raise
            continue
        current_forces = response[2:]
        failures = []
        for mode, previous, current, limit in (
            ('steel', previous_forces[0], current_forces[0], steel_limit),
            (
                'concrete',
                previous_forces[1],
                current_forces[1],
                concrete_limit,
            ),
        ):
            if current >= limit:
                fraction = (
                    (limit - previous) / (current - previous)
                    if current > previous
                    else 1.0
                )
                failures.append((float(np.clip(fraction, 0.0, 1.0)), mode))
        if failures:
            return min(failures)[1]
        previous_forces = current_forces
        previous_slip_ratio = slip_ratio
        previous_solution = solution
        slip_step *= 1.5
        if previous_slip_ratio + slip_step > maximum_ratio:
            break
    raise RuntimeError(
        f'Could not identify a tensile failure mode at crack spacing '
        f'{length:g} mm.'
    )


def _find_maximum_crack_spacing(
    model_values: dict[str, t.Any],
    failure_values: dict[str, float],
    *,
    area_concrete: float,
    bond_perimeter: float,
    maximum_concrete_stress: float,
    maximum_bond_stress: float,
) -> float:
    """Find the steel-to-concrete failure transition by bisection."""
    characteristic_length = (
        2
        * area_concrete
        * maximum_concrete_stress
        / (bond_perimeter * maximum_bond_stress)
    )
    lower_length = max(characteristic_length * 0.1, 1e-6)
    upper_length = characteristic_length * 10
    lower_mode = _failure_mode(lower_length, **model_values, **failure_values)
    upper_mode = _failure_mode(upper_length, **model_values, **failure_values)
    for _ in range(20):
        if lower_mode == 'steel' and upper_mode == 'concrete':
            break
        if lower_mode != 'steel':
            lower_length /= 2
            lower_mode = _failure_mode(
                lower_length, **model_values, **failure_values
            )
        if upper_mode != 'concrete':
            upper_length *= 2
            upper_mode = _failure_mode(
                upper_length, **model_values, **failure_values
            )
    else:
        raise RuntimeError(
            'Could not bracket the steel-to-concrete transition for the '
            'maximum TCM crack spacing.'
        )

    while (upper_length - lower_length) / (
        (upper_length + lower_length) / 2
    ) > 0.001:
        middle_length = (lower_length + upper_length) / 2
        middle_mode = _failure_mode(
            middle_length, **model_values, **failure_values
        )
        if middle_mode == 'steel':
            lower_length = middle_length
        else:
            upper_length = middle_length
    print("Maximum crack spacing = "+str(np.round((lower_length + upper_length) / 2,2)))
    return (lower_length + upper_length) / 2


def _generate_force_strain_curve(
    selected_length: float,
    model_values: dict[str, t.Any],
    *,
    steel_limit: float,
    concrete_limit: float,
    minimum_strain: float,
) -> np.ndarray:
    """Generate the force-strain curve until either material fails."""
    previous = (0.0, 0.0, 0.0, 0.0)
    points = [(0.0, 0.0)]
    slip_step = minimum_strain / 1000
    previous_slip_ratio = 0.0
    previous_solution = None
    for _ in range(250):
        slip_ratio = previous_slip_ratio + slip_step
        try:
            current, solution = _solve_response(
                selected_length,
                slip_ratio,
                **model_values,
                previous_solution=previous_solution,
                previous_slip_ratio=previous_slip_ratio,
            )
        except RuntimeError:
            slip_step /= 2
            if slip_step < minimum_strain / 1e8:
                raise
            continue
        points.append((current[0], current[1]))
        steel_failed = current[2] >= steel_limit
        concrete_failed = current[3] >= concrete_limit
        if steel_failed or concrete_failed:
            candidates = []
            for idx, failed, limit in (
                (2, steel_failed, steel_limit),
                (3, concrete_failed, concrete_limit),
            ):
                if failed:
                    prior = previous[idx]
                    now = current[idx]
                    fraction = (
                        (limit - prior) / (now - prior) if now > prior else 1.0
                    )
                    candidates.append((float(np.clip(fraction, 0, 1)), idx))
            fraction, _ = min(candidates)
            endpoint = (
                previous[0] + fraction * (current[0] - previous[0]),
                previous[1] + fraction * (current[1] - previous[1]),
            )
            points[-1] = endpoint
            break
        previous = current
        previous_slip_ratio = slip_ratio
        previous_solution = solution
        slip_step *= 1.25
    else:
        raise RuntimeError(
            'Could not generate the generic TCM force-strain curve before '
            'the solver limit.'
        )

    curve = np.asarray(points, dtype=float)
    if np.any(np.diff(curve[:, 0]) < 0) or np.any(np.diff(curve[:, 1]) < 0):
        raise RuntimeError(
            'The generated generic TCM force-strain curve is not monotonic.'
        )
    return curve


def get_tcm_generic_strain(
    force_array: t.Optional[ArrayLike],
    *,
    area_steel: float,
    area_concrete: float,
    bond_perimeter: float,
    steel_const_law_strain: ArrayLike,
    steel_const_law_stress: ArrayLike,
    concrete_const_law_strain: ArrayLike,
    concrete_const_law_stress: ArrayLike,
    bond_slip_array: ArrayLike,
    bond_tau_array: ArrayLike,
    lambda_: float = 0.67,
) -> np.ndarray:
    """Calculate average tensile strain from arbitrary tabulated laws.

    The steel and concrete stress-strain laws must be strictly increasing.
    The bond law may have non-monotonic stress, but its slip coordinates must
    increase. All three laws must start at the origin and use consistent units.
    """
    steel_strain_original, steel_stress_original = _validate_law(
        steel_const_law_strain,
        steel_const_law_stress,
        'steel constitutive law',
    )
    concrete_strain_original, concrete_stress_original = _validate_law(
        concrete_const_law_strain,
        concrete_const_law_stress,
        'concrete constitutive law',
    )
    bond_slip, bond_tau = _validate_law(
        bond_slip_array,
        bond_tau_array,
        'bond-slip law',
        y_must_increase=False,
    )
    if any(
        not np.isfinite(value) or value <= 0
        for value in (area_steel, area_concrete, bond_perimeter, lambda_)
    ):
        raise ValueError(
            'Section areas, bond perimeter, and lambda_ must be positive '
            'and finite.'
        )
    if np.max(bond_tau) <= 0:
        raise ValueError(
            'The bond-slip law must contain positive bond stress.'
        )

    steel_strain, steel_stress = _extend_law(
        steel_strain_original, steel_stress_original
    )
    concrete_strain, concrete_stress = _extend_law(
        concrete_strain_original, concrete_stress_original
    )
    model_values = dict(
        area_steel=area_steel,
        area_concrete=area_concrete,
        bond_perimeter=bond_perimeter,
        steel_strain=steel_strain,
        steel_stress=steel_stress,
        steel_compliance=np.gradient(steel_strain, steel_stress),
        concrete_strain=concrete_strain,
        concrete_stress=concrete_stress,
        concrete_compliance=np.gradient(concrete_strain, concrete_stress),
        bond_slip=bond_slip,
        bond_tau=bond_tau,
    )
    failure_values = {
        'steel_failure_stress': steel_stress_original[-1],
        'concrete_failure_stress': concrete_stress_original[-1],
    }
    maximum_spacing = _find_maximum_crack_spacing(
        model_values,
        failure_values,
        area_concrete=area_concrete,
        bond_perimeter=bond_perimeter,
        maximum_concrete_stress=concrete_stress_original[-1],
        maximum_bond_stress=float(np.max(bond_tau)),
    )
    curve = _generate_force_strain_curve(
        lambda_ * maximum_spacing,
        model_values,
        steel_limit=steel_stress_original[-1] * area_steel,
        concrete_limit=concrete_stress_original[-1] * area_concrete,
        minimum_strain=min(
            steel_strain_original[-1], concrete_strain_original[-1]
        ),
    )

    if force_array is None:
        forces = np.linspace(0.0, curve[-1, 1], 1000)
    else:
        forces = np.asarray(force_array, dtype=float)
    if forces.ndim != 1 or not np.all(np.isfinite(forces)):
        raise ValueError('force_array must be a one-dimensional finite array.')
    if np.any(forces < 0) or np.any(forces > curve[-1, 1]):
        raise ValueError(
            'Forces must be between zero and the maximum force on the '
            f'generated TCM curve ({curve[-1, 1]:g} N).'
        )
    return np.interp(forces, curve[:, 1], curve[:, 0])
