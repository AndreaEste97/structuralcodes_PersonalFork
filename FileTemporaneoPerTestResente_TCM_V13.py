#V13: codice ottimizzato per il calcolo di 2 curve, ovvero max_crack_spacing e min_crack_spacing.

#region import
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_bvp
from scipy.optimize import brentq
import warnings
from pathlib import Path
from time import perf_counter
#endregion
#region input

def GenerateSteelConstLaw():
    E0=206000
    Sigma02=450
    SigmaU=530
    n=16
    m=4
    E02=E0/(1+0.002*n*(E0/Sigma02))
    eps02=Sigma02/E0+0.002
    epsu=0.1
    stress=np.linspace(0,Sigma02,100)
    stress=np.concatenate((stress,np.linspace(Sigma02,SigmaU,100)[1:]))
    strain=np.empty_like(stress)
    strain[stress<=Sigma02]=stress[stress<=Sigma02]/E0+0.002*(stress[stress<=Sigma02]/Sigma02)**n
    strain[stress>Sigma02]=(stress[stress>Sigma02]-Sigma02)/E02+eps02+epsu*((stress[stress>Sigma02]-Sigma02)/(SigmaU-Sigma02))**m
    return strain,stress
Steel_const_law_strain,Steel_const_law_stress=GenerateSteelConstLaw()

def GenerateConcreteConstLaw():
    #legge di Hordijk
    Ec=34000
    SigmaC=5
    stress=np.linspace(0,SigmaC,100)
    strain=stress/Ec
    return strain,stress
Concrete_const_law_strain,Concrete_const_law_stress=GenerateConcreteConstLaw()

Stress_failure_steel=np.max(Steel_const_law_stress)         
Strain_failure_steel=np.max(Steel_const_law_strain)         

Stress_failure_concrete=np.max(Concrete_const_law_stress)         
Strain_failure_concrete=np.max(Concrete_const_law_strain)  

Steel_failure_law_strain = Steel_const_law_strain.copy()
Steel_failure_law_stress = Steel_const_law_stress.copy()
Concrete_failure_law_strain = Concrete_const_law_strain.copy()
Concrete_failure_law_stress = Concrete_const_law_stress.copy()

# Preserve the original failure limits while extending the solver tables.

def extend_constitutive_law(strain, stress, stress_extension_factor=1.1):
    terminal_tangent = (
        (strain[-1] - strain[-2]) / (stress[-1] - stress[-2])
    )
    extended_stress = np.linspace(
        stress[-1],
        stress[-1] * stress_extension_factor,
        200,
    )[1:]
    extended_strain = strain[-1] + terminal_tangent * (
        extended_stress - stress[-1]
    )
    return (
        np.concatenate((strain, extended_strain)),
        np.concatenate((stress, extended_stress)),
    )


Steel_const_law_strain, Steel_const_law_stress = extend_constitutive_law(
    Steel_const_law_strain,
    Steel_const_law_stress,
)
Concrete_const_law_strain, Concrete_const_law_stress = extend_constitutive_law(
    Concrete_const_law_strain,
    Concrete_const_law_stress,
)

#section and bond
D_reinf=25                       #diameter of the reinforcement [mm]
Area_reinf=np.pi*D_reinf**2/4    #area of the reinforcement[mm2]

Area_gross=250*500/4  #area of the section [mm2]
Area_concrete=Area_gross-Area_reinf #area of the concrete [mm2]

#bond
variabletau=1 #1=curva bond-slip, 0=tau costante
if variabletau==1:
    slip_positive=np.concatenate((
        np.linspace(0,0.5,100,endpoint=False),
        np.linspace(0.5,2,100),
    ))
    tau_positive=np.empty_like(slip_positive)

    rising=slip_positive<0.5
    normalized_slip=slip_positive[rising]/0.5
    tau_positive[rising]=10*(2*np.sqrt(normalized_slip)-normalized_slip)

    descending=(slip_positive>=0.5)&(slip_positive<1.5)
    normalized_slip=(slip_positive[descending]-0.5)/(1.5-0.5)
    tau_positive[descending]=10-5*(3*normalized_slip**2-2*normalized_slip**3)
    tau_positive[slip_positive>=1.5]=5

    Slip_law=np.concatenate((-slip_positive[:0:-1],slip_positive))
    Tau_law=np.concatenate((-tau_positive[:0:-1],tau_positive))
elif variabletau==0:
    # The solved half-span has positive slip, so use positive constant tau
    # directly instead of interpolating through the sign change at zero.
    Tau_constant = 10.0
    Tau_law = np.array([Tau_constant])

#endregion
#region calculate slip(x)
def create_x_array(length):
    point_count = 401 if variabletau == 0 else 41
    return np.linspace(0, length / 2, point_count)


#Solve numerically the differential equation:
#slip′′ (𝑥)=[ d𝜀s/dσs(𝑥)∗4/D_reinf+d𝜀c/dσc(𝑥)∗D_reinf*𝜋/Area_concrete ]∗τau(slip)
#the two boundary conditions are slip(0)=0
#and slip(Length/2)=slip_extremity_over_length*Length.

Steel_const_law_dstrain_dstress = np.gradient(
    Steel_const_law_strain, Steel_const_law_stress
)
Concrete_const_law_dstrain_dstress = np.gradient(
    Concrete_const_law_strain, Concrete_const_law_stress
)

_last_bvp_solution = None
_last_bvp_length = None
_last_bvp_slip_extremity = None


def bond_tau(slip):
    if variabletau == 0:
        return np.full_like(slip, Tau_constant, dtype=float)
    return np.interp(slip, Slip_law, Tau_law)


def ode_system(_, y):
    slip = y[0]
    tau = bond_tau(slip)
    steel_stress = y[2]
    concrete_stress = y[3]
    steel_compliance = np.interp(
        steel_stress,
        Steel_const_law_stress,
        Steel_const_law_dstrain_dstress,
    )
    concrete_compliance = np.interp(
        concrete_stress,
        Concrete_const_law_stress,
        Concrete_const_law_dstrain_dstress,
    )

    return np.vstack((
        y[1],
        (
            4 * steel_compliance / D_reinf
            + D_reinf * np.pi * concrete_compliance / Area_concrete
        ) * tau,
        4 * tau / D_reinf,
        -D_reinf * np.pi * tau / Area_concrete,
    ))


def calculate_constant_bond_response(center_steel_stress):
    half_length = Length / 2
    steel_stress_gradient = 4 * Tau_constant / D_reinf
    concrete_stress_gradient = D_reinf * np.pi * Tau_constant / Area_concrete
    stress_reinf = center_steel_stress + steel_stress_gradient * x_array
    stress_concrete = concrete_stress_gradient * (half_length - x_array)
    steel_strain = np.interp(
        stress_reinf, Steel_const_law_stress, Steel_const_law_strain
    )
    concrete_strain = np.interp(
        stress_concrete,
        Concrete_const_law_stress,
        Concrete_const_law_strain,
    )
    steel_compliance = np.interp(
        stress_reinf,
        Steel_const_law_stress,
        Steel_const_law_dstrain_dstress,
    )
    concrete_compliance = np.interp(
        stress_concrete,
        Concrete_const_law_stress,
        Concrete_const_law_dstrain_dstress,
    )
    slip_curvature = (
        4 * steel_compliance / D_reinf
        + D_reinf * np.pi * concrete_compliance / Area_concrete
    ) * Tau_constant
    curvature_increments = (
        0.5
        * (slip_curvature[:-1] + slip_curvature[1:])
        * np.diff(x_array)
    )
    curvature_from_x_to_end = np.concatenate((
        np.cumsum(curvature_increments[::-1])[::-1],
        [0.0],
    ))
    slip_derivative_at_end = steel_strain[-1] - concrete_strain[-1]
    slip_derivative = slip_derivative_at_end - curvature_from_x_to_end
    slip = np.concatenate((
        [0.0],
        np.cumsum(
            0.5
            * (slip_derivative[:-1] + slip_derivative[1:])
            * np.diff(x_array)
        ),
    ))
    tau = np.full_like(x_array, Tau_constant, dtype=float)

    return (
        slip,
        tau,
        slip_derivative,
        concrete_strain,
        stress_concrete,
        steel_strain,
        stress_reinf,
        stress_reinf * Area_reinf,
        stress_concrete * Area_concrete,
    )


def calculate_response(slip_extremity_over_length):
    global _last_bvp_solution
    global _last_bvp_length, _last_bvp_slip_extremity

    slip_extremity = slip_extremity_over_length * Length
    if variabletau == 0:
        steel_stress_gradient = 4 * Tau_constant / D_reinf
        half_length = Length / 2
        steel_stress_drop = steel_stress_gradient * half_length
        minimum_center_stress = -Stress_failure_steel - steel_stress_drop
        maximum_center_stress = (
            Stress_failure_steel + 10.0 - steel_stress_drop
        )

        def slip_residual(center_steel_stress):
            response = calculate_constant_bond_response(center_steel_stress)
            return response[0][-1] - slip_extremity

        lower_residual = slip_residual(minimum_center_stress)
        upper_residual = slip_residual(maximum_center_stress)
        if lower_residual > 0 or upper_residual < 0:
            raise RuntimeError(
                "Constant-bond response did not converge within the "
                "extended steel stress range."
            )
        center_steel_stress = brentq(
            slip_residual,
            minimum_center_stress,
            maximum_center_stress,
            xtol=1e-10,
        )
        return calculate_constant_bond_response(center_steel_stress)

    def boundary_conditions(ya, yb):
        steel_strain_at_end = np.interp(
            yb[2], Steel_const_law_stress, Steel_const_law_strain
        )
        concrete_strain_at_end = np.interp(
            yb[3], Concrete_const_law_stress, Concrete_const_law_strain
        )
        return np.array([
            ya[0],
            yb[0] - slip_extremity,
            yb[3],
            steel_strain_at_end - concrete_strain_at_end
            - yb[1],
        ])

    half_length = Length / 2
    if (
        _last_bvp_solution is not None
        and _last_bvp_length == Length
    ):
        initial_guess = _last_bvp_solution.sol(x_array)
        slip_change = slip_extremity - _last_bvp_slip_extremity
        initial_guess[0] += slip_change * x_array / half_length
        initial_guess[1] += slip_change / half_length
    else:
        initial_slip = np.linspace(0, slip_extremity, x_array.size)
        initial_slip_derivative = np.full_like(
            initial_slip, slip_extremity / half_length
        )
        initial_tau = np.average(bond_tau(initial_slip))
        initial_steel_end_stress = np.interp(
            initial_slip_derivative[-1],
            Steel_const_law_strain,
            Steel_const_law_stress,
        )
        initial_steel_stress = (
            initial_steel_end_stress
            - 4 * initial_tau / D_reinf * (half_length - x_array)
        )
        initial_concrete_stress = (
            D_reinf * np.pi * initial_tau / Area_concrete
            * (half_length - x_array)
        )
        initial_guess = np.vstack((
            initial_slip,
            initial_slip_derivative,
            initial_steel_stress,
            initial_concrete_stress,
        ))

    solution = solve_bvp(
        ode_system,
        boundary_conditions,
        x_array,
        initial_guess,
        tol=1e-6,
        max_nodes=10000,
    )
    if not solution.success:
        raise RuntimeError(
            "Slip differential equation did not converge: "
            + solution.message
        )
    _last_bvp_solution = solution
    _last_bvp_length = Length
    _last_bvp_slip_extremity = slip_extremity

    solution_values = solution.sol(x_array)
    slip = solution_values[0]
    tau = bond_tau(slip)
    slip_derivative = solution_values[1]
    stress_reinf = solution_values[2]
    stress_concrete = solution_values[3]
    strain_reinf = np.interp(
        stress_reinf, Steel_const_law_stress, Steel_const_law_strain
    )
    strain_concrete = np.interp(
        stress_concrete,
        Concrete_const_law_stress,
        Concrete_const_law_strain,
    )

    return (
        slip,
        tau,
        slip_derivative,
        strain_concrete,
        stress_concrete,
        strain_reinf,
        stress_reinf,
        stress_reinf * Area_reinf,
        stress_concrete * Area_concrete,
    )


#endregion
#region perfect bond reference

def CalculateAllPerfectBondForces(epsilon):
    if epsilon < 0 or epsilon > min(
        np.max(Steel_const_law_strain),
        np.max(Concrete_const_law_strain),
    ):
        raise ValueError("Strain is outside the shared constitutive-law range.")
    stress_steel = np.interp(
        epsilon, Steel_const_law_strain, Steel_const_law_stress
    )
    stress_concrete = np.interp(
        epsilon, Concrete_const_law_strain, Concrete_const_law_stress
    )
    force_steel = stress_steel * Area_reinf
    force_concrete = stress_concrete * Area_concrete
    total_force = force_steel + force_concrete
    return total_force, force_steel, force_concrete

perfect_bond_responses = [
    CalculateAllPerfectBondForces(epsilon)
    for epsilon in Concrete_failure_law_strain
]
perfect_bond_total_forces = np.array(
    [response[0] for response in perfect_bond_responses]
)
#endregion
#region iterate

failure_force_concrete = Stress_failure_concrete * Area_concrete
failure_force_steel = Stress_failure_steel * Area_reinf

#estimate length limits
#minimum length is a little bit less (0.9) than crack spacing calculated through TCM formula for linear everything and constant tau
Slope=np.pi*D_reinf*np.max(Tau_law)
Minimum_length=Area_concrete*Stress_failure_concrete*2/Slope*0.9
Maximum_length_factor = 10
Maximum_length = Minimum_length * Maximum_length_factor
Initial_slip_ratios = (
    Strain_failure_concrete / 8,
    Strain_failure_concrete / 4,
)
Target_failure_percentage_step = 0.2
Maximum_curve_points = 20
Failure_slip_ratio_tolerance = Strain_failure_concrete * 1e-3
Relative_length_tolerance = 0.001
Maximum_slip_ratio_growth_factor = 2.0
Detailed_curve_point_count = 5001


def calculate_curve_point(response):
    force_steel, force_concrete = response[-2:]
    total_force = np.average(force_steel + force_concrete)
    strain_steel = response[5]
    symmetric_steel_strain = np.concatenate(
        (strain_steel[:0:-1], strain_steel)
    )
    average_steel_strain = np.average(symmetric_steel_strain)
    return average_steel_strain, total_force

def evaluate_length(length):
    global Length, x_array
    global _last_bvp_solution, _last_bvp_length, _last_bvp_slip_extremity

    Length = float(length)
    x_array = create_x_array(Length)
    _last_bvp_solution = None
    _last_bvp_length = None
    _last_bvp_slip_extremity = None
    length_results = []
    length_steel_failure_points = []
    length_concrete_failure_points = []
    failure_mode = None
    governing_failure_point = None
    governing_failure_metrics = None

    def evaluate_slip_ratio(slip_extremity_over_length):
        try:
            response = calculate_response(slip_extremity_over_length)
        except RuntimeError as error:
            if "did not converge" not in str(error).lower():
                raise
            return None

        average_steel_strain, F_total = calculate_curve_point(response)
        force_steel, force_concrete = response[-2:]
        max_force_concrete = np.max(force_concrete)
        max_force_steel = np.max(force_steel)
        return {
            "slip_ratio": slip_extremity_over_length,
            "point": (average_steel_strain, F_total),
            "max_force_steel": max_force_steel,
            "max_force_concrete": max_force_concrete,
            "steel_failed": max_force_steel >= failure_force_steel,
            "concrete_failed": (
                max_force_concrete >= failure_force_concrete
            ),
            "utilization": max(
                max_force_steel / failure_force_steel,
                max_force_concrete / failure_force_concrete,
            ),
        }

    def record_failure(safe_sample, failed_sample):
        nonlocal failure_mode, governing_failure_point
        nonlocal governing_failure_metrics
        lower_sample = safe_sample
        upper_sample = failed_sample

        for _ in range(40):
            if (
                upper_sample["slip_ratio"] - lower_sample["slip_ratio"]
                <= Failure_slip_ratio_tolerance
            ):
                break

            midpoint_ratio = (
                lower_sample["slip_ratio"] + upper_sample["slip_ratio"]
            ) / 2
            midpoint_sample = evaluate_slip_ratio(midpoint_ratio)
            if midpoint_sample is None:
                warnings.warn(
                    f"Could not refine the failure point at Length="
                    f"{Length:g} mm because the integration did not "
                    "converge inside the failure bracket.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                break
            if (
                midpoint_sample["steel_failed"]
                or midpoint_sample["concrete_failed"]
            ):
                upper_sample = midpoint_sample
            else:
                lower_sample = midpoint_sample
                length_results.append((Length, *midpoint_sample["point"]))

        failure_fractions = {}
        failure_points = {}
        for mode, failed_key, force_key, target_force in (
            (
                "steel",
                "steel_failed",
                "max_force_steel",
                failure_force_steel,
            ),
            (
                "concrete",
                "concrete_failed",
                "max_force_concrete",
                failure_force_concrete,
            ),
        ):
            if not upper_sample[failed_key]:
                continue
            force_range = (
                upper_sample[force_key] - lower_sample[force_key]
            )
            fraction = (
                (target_force - lower_sample[force_key]) / force_range
                if force_range > 0
                else 1.0
            )
            fraction = np.clip(fraction, 0.0, 1.0)
            failure_fractions[mode] = fraction
            point = tuple(
                lower_value + fraction * (upper_value - lower_value)
                for lower_value, upper_value in zip(
                    lower_sample["point"], upper_sample["point"]
                )
            )
            failure_points[mode] = point
            if mode == "steel":
                length_steel_failure_points.append(point)
            else:
                length_concrete_failure_points.append(point)

        if failure_fractions:
            failure_mode = min(failure_fractions, key=failure_fractions.get)
            fraction = failure_fractions[failure_mode]
            governing_failure_point = failure_points[failure_mode]
            governing_failure_metrics = {
                "steel_force_N": (
                    lower_sample["max_force_steel"]
                    + fraction
                    * (
                        upper_sample["max_force_steel"]
                        - lower_sample["max_force_steel"]
                    )
                ),
                "concrete_force_N": (
                    lower_sample["max_force_concrete"]
                    + fraction
                    * (
                        upper_sample["max_force_concrete"]
                        - lower_sample["max_force_concrete"]
                    )
                ),
            }

    def estimate_failure_from_trend(latest_sample, prior_sample, upper_ratio):
        nonlocal failure_mode, governing_failure_point
        nonlocal governing_failure_metrics
        if latest_sample["utilization"] < 0.9:
            return False

        ratio_step = (
            latest_sample["slip_ratio"] - prior_sample["slip_ratio"]
        )
        if ratio_step <= 0:
            return False

        estimates = {}
        estimated_points = {}
        for mode, force_key, target_force in (
            ("steel", "max_force_steel", failure_force_steel),
            ("concrete", "max_force_concrete", failure_force_concrete),
        ):
            force_slope = (
                latest_sample[force_key] - prior_sample[force_key]
            ) / ratio_step
            if force_slope <= 0:
                continue

            ratio_to_failure = (
                target_force - latest_sample[force_key]
            ) / force_slope
            estimated_ratio = (
                latest_sample["slip_ratio"] + ratio_to_failure
            )
            if (
                ratio_to_failure < 0
                or estimated_ratio > upper_ratio
                + Failure_slip_ratio_tolerance
            ):
                continue

            point = tuple(
                latest_value + ratio_to_failure
                * (latest_value - prior_value) / ratio_step
                for prior_value, latest_value in zip(
                    prior_sample["point"], latest_sample["point"]
                )
            )
            estimates[mode] = estimated_ratio
            estimated_points[mode] = point
            if mode == "steel":
                length_steel_failure_points.append(point)
            else:
                length_concrete_failure_points.append(point)

        if not estimates:
            return False

        failure_mode = min(estimates, key=estimates.get)
        governing_failure_point = estimated_points[failure_mode]
        governing_failure_metrics = None
        warnings.warn(
            f"Estimated the {failure_mode} failure point at Length="
            f"{Length:g} mm from the last converged responses because "
            "integration did not converge beyond it.",
            RuntimeWarning,
            stacklevel=2,
        )
        return True

    zero_sample = {
        "slip_ratio": 0.0,
        "point": (0.0, 0.0),
        "max_force_steel": 0.0,
        "max_force_concrete": 0.0,
        "steel_failed": False,
        "concrete_failed": False,
        "utilization": 0.0,
    }
    previous_sample = zero_sample
    successful_samples = [zero_sample]

    for initial_ratio in Initial_slip_ratios:
        candidate_ratio = initial_ratio
        while candidate_ratio - previous_sample["slip_ratio"] > 0:
            sample = evaluate_slip_ratio(candidate_ratio)
            if sample is not None:
                break
            candidate_ratio = (
                previous_sample["slip_ratio"] + candidate_ratio
            ) / 2
            if (
                candidate_ratio - previous_sample["slip_ratio"]
                <= Failure_slip_ratio_tolerance
            ):
                warnings.warn(
                    f"Could not evaluate the initial slip range at "
                    f"Length={Length:g} mm because the integration did "
                    "not converge.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return (
                    length_results,
                    length_steel_failure_points,
                    length_concrete_failure_points,
                    failure_mode,
                    governing_failure_point,
                    governing_failure_metrics,
                )

        if sample["steel_failed"] or sample["concrete_failed"]:
            record_failure(previous_sample, sample)
            break
        length_results.append((Length, *sample["point"]))
        previous_sample = sample
        successful_samples.append(sample)

    while (
        failure_mode is None
        and len(length_results) < Maximum_curve_points
    ):
        utilization = previous_sample["utilization"]
        target_utilization = (
            utilization + Target_failure_percentage_step
        )

        prior_sample = (
            successful_samples[-2]
            if len(successful_samples) >= 2
            else zero_sample
        )
        previous_step = (
            previous_sample["slip_ratio"] - prior_sample["slip_ratio"]
        )
        utilization_slope = (
            (utilization - prior_sample["utilization"]) / previous_step
            if previous_step > 0
            else 0.0
        )

        if utilization_slope > 0:
            slip_step = (
                (target_utilization - utilization) / utilization_slope
            )
        else:
            slip_step = previous_step * Maximum_slip_ratio_growth_factor
        slip_step = min(
            slip_step,
            previous_step * Maximum_slip_ratio_growth_factor,
        )
        slip_step = max(slip_step, Failure_slip_ratio_tolerance * 2)
        candidate_ratio = previous_sample["slip_ratio"] + slip_step

        nonconverged_upper_ratio = None
        while True:
            sample = evaluate_slip_ratio(candidate_ratio)
            if sample is not None:
                break
            if nonconverged_upper_ratio is None:
                nonconverged_upper_ratio = candidate_ratio
            slip_step /= 2
            if slip_step <= Failure_slip_ratio_tolerance:
                warnings.warn(
                    f"Stopped the slip scan at Length={Length:g} mm "
                    "because the integration did not converge.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                candidate_ratio = None
                break
            candidate_ratio = previous_sample["slip_ratio"] + slip_step

        if candidate_ratio is None:
            if len(successful_samples) >= 2:
                estimate_failure_from_trend(
                    previous_sample,
                    successful_samples[-2],
                    nonconverged_upper_ratio,
                )
            break
        if sample["steel_failed"] or sample["concrete_failed"]:
            record_failure(previous_sample, sample)
            break

        successful_samples.append(sample)
        length_results.append((Length, *sample["point"]))
        if (
            nonconverged_upper_ratio is not None
            and len(successful_samples) >= 2
            and estimate_failure_from_trend(
                sample,
                successful_samples[-2],
                nonconverged_upper_ratio,
            )
        ):
            break
        previous_sample = sample

    return (
        length_results,
        length_steel_failure_points,
        length_concrete_failure_points,
        failure_mode,
        governing_failure_point,
        governing_failure_metrics,
    )


# Locate the steel-to-concrete failure transition using only the two bounds
# and bisection; temporary curves use a coarse slip-utilization increment.
transition_evaluation_count = 0

if variabletau == 1:
    Target_failure_percentage_step = 0.02
    Maximum_curve_points = 600
    Maximum_slip_ratio_growth_factor = 1.2

def evaluate_failure_mode(length):
    global transition_evaluation_count
    if variabletau == 0:
        concrete_stress_at_center = (
            D_reinf
            * np.pi
            * Tau_constant
            * float(length)
            / (2 * Area_concrete)
        )
        if concrete_stress_at_center >= Stress_failure_concrete:
            transition_evaluation_count += 1
            return "concrete"

    _, _, _, failure_mode, _, _ = evaluate_length(length)
    transition_evaluation_count += 1
    if failure_mode is None:
        raise RuntimeError(
            f"Could not determine the failure mode at Length={length:.3f} mm."
        )
    return failure_mode


print("Calculating Maximum crack spacing according to TCM...")
tcm_calculation_start = perf_counter()
lower_length = Minimum_length
upper_length = Maximum_length
lower_mode = evaluate_failure_mode(lower_length)
upper_mode = evaluate_failure_mode(upper_length)
if lower_mode != "steel" or upper_mode != "concrete":
    raise RuntimeError(
        "The initial length bounds must bracket a steel-to-concrete "
        f"transition; got {lower_mode!r} at {lower_length:.3f} mm and "
        f"{upper_mode!r} at {upper_length:.3f} mm."
    )

while (
    (upper_length - lower_length) / ((upper_length + lower_length) / 2)
    > Relative_length_tolerance
):
    middle_length = (lower_length + upper_length) / 2
    middle_mode = evaluate_failure_mode(middle_length)
    if middle_mode == "steel":
        lower_length = middle_length
    else:
        upper_length = middle_length

MaximumCrackSpacing = (lower_length + upper_length) / 2
MinimumCrackSpacing = MaximumCrackSpacing / 2
MaximumCrackSpacingCurveLength = 0.999 * MaximumCrackSpacing
tcm_calculation_seconds = perf_counter() - tcm_calculation_start
print(f"Calculations done in {tcm_calculation_seconds:.2f} seconds")

# Re-evaluate only the two requested lengths with enough slip increments to
# produce detailed output curves.
Target_failure_percentage_step = 0.005
Maximum_curve_points = 600
Failure_slip_ratio_tolerance = Strain_failure_concrete * 1e-5
Maximum_slip_ratio_growth_factor = 1.02
Initial_slip_ratios = (
    Strain_failure_concrete / 1000,
    Strain_failure_concrete / 500,
)

print(
    "Calculating the detailed curves for 0.999*maximum and minimum "
    "crack spacing..."
)
detailed_curve_calculation_start = perf_counter()

def calculate_detailed_curve(length):
    if variabletau == 0:
        global Length, x_array
        Length = float(length)
        x_array = create_x_array(Length)
        start_response = calculate_response(Initial_slip_ratios[0])
        start_end_stress = start_response[6][-1]
        start_end_strain = np.interp(
            start_end_stress,
            Steel_const_law_stress,
            Steel_const_law_strain,
        )
        endpoint_strains = np.linspace(
            start_end_strain,
            Strain_failure_steel,
            Detailed_curve_point_count,
        )
        endpoint_stresses = np.interp(
            endpoint_strains,
            Steel_const_law_strain,
            Steel_const_law_stress,
        )
        endpoint_stresses[-1] = Stress_failure_steel
        endpoint_responses = [
            calculate_constant_bond_response(
                endpoint_stress
                - 4 * Tau_constant / D_reinf * Length / 2
            )
            for endpoint_stress in endpoint_stresses
        ]
        points = np.asarray(
            [calculate_curve_point(response) for response in endpoint_responses],
            dtype=float,
        )
        curve = np.vstack(((0.0, 0.0), points))
        final_response = endpoint_responses[-1]
        failure_force = np.max(final_response[-2])
        failure_threshold = failure_force_steel
        concrete_force = np.max(final_response[-1])
        if not np.isclose(
            failure_force,
            failure_threshold,
            rtol=1e-10,
            atol=1e-8,
        ):
            raise RuntimeError(
                f"The final sample at Length={length:.3f} mm is not "
                f"at the steel failure force: {failure_force:.9f} N "
                f"versus {failure_threshold:.9f} N."
            )
        if concrete_force >= failure_force_concrete:
            raise RuntimeError(
                f"Concrete fails before steel at Length={length:.3f} mm."
            )
        if np.any(np.diff(points[:, 0]) < 0) or np.any(
            np.diff(points[:, 1]) < 0
        ):
            raise RuntimeError(
                f"The detailed curve at Length={length:.3f} mm is not "
                "monotonic."
            )
        # print(
        #     f"Verified steel failure at Length={length:.3f} mm: "
        #     f"{failure_force:.9f} N."
        # )
        return curve, "steel", failure_force, failure_threshold

    (
        curve_rows,
        _,
        _,
        failure_mode,
        failure_point,
        failure_metrics,
    ) = evaluate_length(length)
    if (
        failure_mode is None
        or failure_point is None
        or failure_metrics is None
    ):
        raise RuntimeError(
            f"Could not verify a converged failure point at "
            f"Length={length:.3f} mm."
        )
    threshold = (
        failure_force_steel
        if failure_mode == "steel"
        else failure_force_concrete
    )
    measured_force = failure_metrics[
        "steel_force_N" if failure_mode == "steel" else "concrete_force_N"
    ]
    if not np.isclose(measured_force, threshold, rtol=1e-10, atol=1e-8):
        raise RuntimeError(
            f"The interpolated endpoint at Length={length:.3f} mm is not "
            f"at the {failure_mode} failure force: "
            f"{measured_force:.9f} N versus {threshold:.9f} N."
        )
    # print(
    #     f"Verified interpolated {failure_mode} failure at "
    #     f"Length={length:.3f} mm: {measured_force:.9f} N."
    # )
    points = [(row[1], row[2]) for row in curve_rows]
    points.append(failure_point)
    points.sort(key=lambda point: point[0])
    curve = np.asarray([(0.0, 0.0), *points], dtype=float)
    return curve, failure_mode, measured_force, threshold


(
    near_maximum_curve,
    near_maximum_failure_mode,
    near_maximum_failure_force,
    near_maximum_failure_threshold,
) = calculate_detailed_curve(MaximumCrackSpacingCurveLength)
(
    minimum_curve,
    minimum_failure_mode,
    minimum_failure_force,
    minimum_failure_threshold,
) = calculate_detailed_curve(MinimumCrackSpacing)
detailed_curve_calculation_seconds = (
    perf_counter() - detailed_curve_calculation_start
)
spacing_uncertainty_mm = 0.5 * (upper_length - lower_length)
spacing_uncertainty_percentage = (
    spacing_uncertainty_mm / MaximumCrackSpacing * 100
)
print(
    f"Calculations done in {detailed_curve_calculation_seconds:.2f} seconds"
)
print(
    f"Maximum crack spacing= {MaximumCrackSpacing:.2f}mm "
    f"+-{spacing_uncertainty_mm:.2f}mm "
    f"(i.e. +- {spacing_uncertainty_percentage:.3f}%)."
)

output_path = Path(__file__).with_name(
    f"{Path(__file__).stem}_crack_spacing_curves.txt"
)
if near_maximum_failure_mode != "steel":
    raise RuntimeError(
        "Expected steel failure at 0.999 x maximum crack spacing, but "
        f"the calculated mode was {near_maximum_failure_mode}."
    )

curve_table = np.full(
    (max(len(near_maximum_curve), len(minimum_curve)), 4),
    np.nan,
)
curve_table[:len(near_maximum_curve), :2] = near_maximum_curve
curve_table[:len(minimum_curve), 2:] = minimum_curve
with output_path.open("w", encoding="utf-8", newline="\n") as output_file:
    output_file.write(
        f"# 0.999 x maximum spacing, {MaximumCrackSpacingCurveLength:.6f} mm: "
        f"{near_maximum_failure_mode} failure at "
        f"{near_maximum_failure_force:.6f} N "
        f"(limit {near_maximum_failure_threshold:.6f} N)\n"
    )
    output_file.write(
        f"# Minimum spacing {MinimumCrackSpacing:.6f} mm: "
        f"{minimum_failure_mode} failure at {minimum_failure_force:.6f} N "
        f"(limit {minimum_failure_threshold:.6f} N)\n"
    )
    np.savetxt(
        output_file,
        curve_table,
        delimiter="\t",
        header=(
            f"0.999x_maximum_spacing_{MaximumCrackSpacingCurveLength:.6f}_mm_eps\t"
            f"0.999x_maximum_spacing_{MaximumCrackSpacingCurveLength:.6f}_mm_Ftot_N\t"
            f"minimum_spacing_{MinimumCrackSpacing:.6f}_mm_eps\t"
            f"minimum_spacing_{MinimumCrackSpacing:.6f}_mm_Ftot_N"
        ),
        comments="# ",
    )
# print(
#     f"Detailed curves ({len(near_maximum_curve)} and {len(minimum_curve)} points) "
#     f"saved to: {output_path}"
# )
print(f"Detailed curves saved to: {output_path}")

fig, ax = plt.subplots(figsize=(9, 6))
ax.plot(
    Steel_failure_law_strain,
    Steel_failure_law_stress * Area_reinf,
    "k--",
    label="Naked steel",
)
ax.plot(
    Concrete_failure_law_strain,
    perfect_bond_total_forces,
    "k:",
    linewidth=2,
    label="Bonded",
)
ax.plot(
    near_maximum_curve[:, 0],
    near_maximum_curve[:, 1],
    label=(
        f"0.999 x maximum crack spacing "
        f"({MaximumCrackSpacingCurveLength:.2f} mm)"
    ),
)
ax.plot(
    minimum_curve[:, 0],
    minimum_curve[:, 1],
    label=f"Minimum crack spacing ({MinimumCrackSpacing:.2f} mm)",
)
ax.axhline(
    y=failure_force_steel,
    color='red',
    linestyle='--',
    label='Steel failure force',
)
ax.set_xlabel("Average steel strain, eps [-]")
ax.set_ylabel("Total force, Ftot [N]")
ax.set_title("Tension response for crack-spacing transition")
ax.grid(True)
ax.legend()
ax.set_xlim(
    left=0,
    right=max(near_maximum_curve[-1, 0], minimum_curve[-1, 0]) * 1.05,
)
fig.tight_layout()
plot_path = Path(__file__).with_name(
    f"{Path(__file__).stem}_crack_spacing_curves.png"
)
fig.savefig(plot_path, dpi=200)
# print(f"Comparison plot saved to: {plot_path}")
plt.show()


#endregion



