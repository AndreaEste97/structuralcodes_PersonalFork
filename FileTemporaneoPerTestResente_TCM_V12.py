#V11: leggi costituenti custom invece che lineari.

#region import
import ast
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from scipy.integrate import solve_bvp, cumulative_trapezoid
import warnings
import re
from pathlib import Path
import sys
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

if False:
    fig, ax = plt.subplots()
    ax.plot(Steel_const_law_strain, Steel_const_law_stress, '-k')
    ax.plot(Concrete_const_law_strain, Concrete_const_law_stress, '-k')
    ax.grid()
    ax.set_xlabel(r'$\epsilon$ [-]')
    ax.set_ylabel(r'$\sigma$ [MPa]')
    plt.show()

Stress_failure_steel=np.max(Steel_const_law_stress)         
Strain_failure_steel=np.max(Steel_const_law_strain)         

Stress_failure_concrete=np.max(Concrete_const_law_stress)         
Strain_failure_concrete=np.max(Concrete_const_law_strain)  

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
    Slip_law=np.concatenate((
        np.linspace(-2,-1e-8,50),
        np.array([0]),
        np.linspace(1e-8,2,50),
    ))
    Tau_law=np.concatenate((
        np.full(50,-1),
        np.array([0]),
        np.full(50,1),
    ))

if False:
    fig, ax = plt.subplots()
    ax.plot(Slip_law, Tau_law, '-k')
    ax.grid()
    ax.set_xlabel('slip [mm]')
    ax.set_ylabel('tau [MPa]')
    plt.show()



#calculate the slip(x) for an arbitrary max slip-to-length ratio and length.
Slip_extremity_over_length=0.0001
Length=1000        #[mm]
#Constant=4/(Young_modulus_reinf*D_reinf)+D_reinf*np.pi/(Young_modulus_concrete*Area_concrete)
#print(Constant)
#endregion
#region calculate slip(x)
def create_x_array(length):
    step = length / 1000
    number_of_steps = round((length / 2) / step)
    return np.linspace(0, length / 2, number_of_steps + 1)


x_array=create_x_array(Length)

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


def bond_tau(slip):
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


def calculate_response(slip_extremity_over_length):
    slip_extremity = slip_extremity_over_length * Length
    half_length = Length / 2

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

    initial_slip = np.linspace(0, slip_extremity, x_array.size)
    initial_slip_derivative = np.full_like(
        initial_slip, slip_extremity / half_length
    )
    initial_steel_stress = np.interp(
        initial_slip_derivative,
        Steel_const_law_strain,
        Steel_const_law_stress,
    )
    initial_concrete_stress = np.zeros_like(initial_slip)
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
        tol=1e-8,
        max_nodes=10000,
    )
    if not solution.success:
        raise RuntimeError(
            "Slip differential equation did not converge: "
            + solution.message
        )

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


(
    slip_array,
    tau_array,
    slip_derivative_array,
    strain_concrete_array,
    stress_concrete_array,
    strain_reinf_array,
    stress_reinf_array,
    Force_steel,
    Force_concrete,
) = calculate_response(Slip_extremity_over_length)
if False:
    fig, ax = plt.subplots()
    ax.plot(x_array, slip_array, '-k')
    ax2 = ax.twinx()
    ax2.plot(x_array, tau_array, '-r')
    ax.grid()
    ax.set_xlabel('x [mm]')
    ax.set_ylabel('slip [mm]')
    ax2.set_ylabel('tau [MPa]')
    plt.show()
#print(slip_array-initial_slip)

#write the array slip_array into a text file called "temp.txt".
#np.savetxt("x_array.txt", x_array)
#np.savetxt("slip_array.txt", slip_array)

#sys.exit()

#endregion
#region plots

if False:
    fig, axes = plt.subplots(4, 1, figsize=(9, 13), sharex=True)

    axes[0].plot(x_array, slip_array, '-k')
    axes[0].set_ylabel('Slip [mm]')
    axes[0].grid()

    axes[1].plot(x_array, tau_array, '-k')
    axes[1].set_ylabel('Bond stress [MPa]')
    axes[1].grid()

    axes[2].plot(
        x_array, strain_reinf_array, '-r',
        label='Steel'
    )
    axes[2].plot(
        x_array, strain_concrete_array, '-b',
        label='Concrete'
    )
    axes[2].set_ylabel('Strain [-]')
    axes[2].legend()
    axes[2].grid()

    axes[3].plot(
        x_array, stress_reinf_array, '-r',
        label='Steel'
    )
    axes[3].plot(
        x_array, stress_concrete_array, '-b',
        label='Concrete'
    )
    axes[3].set_xlabel('x [mm]')
    axes[3].set_ylabel('Stress [MPa]')
    axes[3].legend()
    axes[3].grid()

    plt.tight_layout()
    plt.show()



F_total=np.average(Force_steel+Force_concrete)
#Force_concrete_perfectbond=F_total*(Area_concrete*Young_modulus_concrete)/(Area_concrete*Young_modulus_concrete+Area_reinf*Young_modulus_reinf)
Force_concrete_failure=Area_concrete*Stress_failure_concrete
#print("Force_concrete_perfectbond= "+str(int(Force_concrete_perfectbond))+" N")
#print("Force_concrete_failure= "+str(int(Force_concrete_failure))+" N")
#print("Force_concrete[0]= "+str(int(Force_concrete[0]))+" N")

if False:
    fig, ax = plt.subplots()
    ax.plot(x_array, Force_steel, '-k')
    ax.plot(x_array, Force_concrete, '-k')
    ax.grid()
    ax.set_xlabel('x [mm]')
    ax.set_ylabel('F [N]')
    plt.show()


#endregion
#region symmetry and other plots

x_array_symmetric = np.concatenate((-x_array[:0:-1], x_array))
slip_array_symmeytric = np.concatenate((-slip_array[:0:-1], slip_array))
Fc_symmetric = np.concatenate((Force_concrete[:0:-1], Force_concrete))
Fs_symmetric = np.concatenate((Force_steel[:0:-1], Force_steel))


def CalculatePerfectBondForce(epsilon):
    if epsilon> np.max(Steel_const_law_strain) or epsilon> np.max(Concrete_const_law_strain):
        return 0
    Stress_steel=np.interp(epsilon,Steel_const_law_strain,Steel_const_law_stress)
    Force_steel=Stress_steel*Area_reinf
    Stress_concrete=np.interp(epsilon,Steel_const_law_strain,Steel_const_law_stress)
    Force_concrete=Stress_concrete*Area_concrete
    TotalForce=Force_steel+Force_concrete
    return TotalForce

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

def Calculate_Ftotal_WhenFcBondedReachesLimit():
    failure_force_concrete = Area_concrete * Stress_failure_concrete
    for epsilon in Concrete_const_law_strain:
        total_force, _, force_concrete = CalculateAllPerfectBondForces(
            epsilon
        )
        if force_concrete >= failure_force_concrete:
            return total_force
    raise RuntimeError(
        "The perfect-bond concrete force did not reach its failure limit."
    )

Ftotal_WhenFcBondedReachesLimit=Calculate_Ftotal_WhenFcBondedReachesLimit()
perfect_bond_responses = [
    CalculateAllPerfectBondForces(epsilon)
    for epsilon in Concrete_const_law_strain
]
perfect_bond_total_forces = np.array(
    [response[0] for response in perfect_bond_responses]
)
perfect_bond_steel_forces = np.array(
    [response[1] for response in perfect_bond_responses]
)
Fs_perfectbond = np.interp(
    F_total, perfect_bond_total_forces, perfect_bond_steel_forces
)

if False:
    fig, ax = plt.subplots(figsize=(9, 5))
    fig.subplots_adjust(bottom=0.2)
    steel_line, = ax.plot(x_array_symmetric, Fs_symmetric, '-k', label='Steel')
    envelope_line, = ax.plot(
        [x_array_symmetric[0], x_array_symmetric[0], x_array_symmetric[-1],
        x_array_symmetric[-1], x_array_symmetric[0]],
        [F_total, 0, 0, F_total, F_total],
        '-k',
    )
    perfect_bond_line, = ax.plot(
        [x_array_symmetric[0], x_array_symmetric[-1]],
        [Fs_perfectbond, Fs_perfectbond],
        ':k',
        label='Perfect bond',
    )
    ax.grid()
    ax.set_xlabel('x [mm]')
    ax.set_ylabel('F [N]')
    ax.set_ylim(0, Ftotal_WhenFcBondedReachesLimit*1.2)
    ax.legend()
    ax.set_title(
        f'Symmetry (slip/length = {Slip_extremity_over_length:.2e})'
    )

    slider_ax = fig.add_axes([0.2, 0.08, 0.65, 0.04])
    slip_slider = Slider(
        slider_ax,
        'Slip extremity / Length [-]',
        0,
        0.5 / Length,
        valinit=Slip_extremity_over_length,
        valstep=0.01 / Length,
    )


    def update_plot(slip_extremity_over_length):
        force_steel, force_concrete = calculate_response(
            slip_extremity_over_length
        )[-2:]
        total_force = np.average(force_steel + force_concrete)
        symmetric_steel = np.concatenate((force_steel[:0:-1], force_steel))
        steel_line.set_ydata(symmetric_steel)
        envelope_line.set_ydata([total_force, 0, 0, total_force, total_force])

        perfect_bond_force = np.interp(
            total_force,
            perfect_bond_total_forces,
            perfect_bond_steel_forces,
        )
        max_force_concrete = np.max(force_concrete)
        max_force_steel = np.max(force_steel)
        failure_force_steel = Stress_failure_steel * Area_reinf
        print(
            f"Failure concrete: "
            f"{int(np.round(max_force_concrete / Force_concrete_failure * 100))}%"
            f" , Failure steel: "
            f"{int(np.round(max_force_steel / failure_force_steel * 100))}%"
        )
        perfect_bond_line.set_ydata([perfect_bond_force, perfect_bond_force])
        ax.set_title(
            f'Symmetry (slip/length = {slip_extremity_over_length:.2e})'
        )
        fig.canvas.draw_idle()


    slip_slider.on_changed(update_plot)
    plt.show()

np.savetxt("x_array_symmetric.txt", x_array_symmetric)
np.savetxt("slip_array_symmetric.txt", slip_array_symmeytric)
np.savetxt("Fc_symmetric.txt", Fc_symmetric)
np.savetxt("Fs_symmetric.txt", Fs_symmetric)
strain_concrete_array_symmetric=np.concatenate((strain_concrete_array[:0:-1], strain_concrete_array))
stress_concrete_array_symmetric=np.concatenate((stress_concrete_array[:0:-1], stress_concrete_array))
strain_reinf_array_symmetric=np.concatenate((strain_reinf_array[:0:-1], strain_reinf_array))
stress_reinf_array_symmetric=np.concatenate((stress_reinf_array[:0:-1], stress_reinf_array))
np.savetxt("strain_concrete_array_symmetric.txt", strain_concrete_array_symmetric)
np.savetxt("stress_concrete_array_symmetric.txt", stress_concrete_array_symmetric)
np.savetxt("strain_reinf_array_symmetric.txt", strain_reinf_array_symmetric)
np.savetxt("stress_reinf_array_symmetric.txt", stress_reinf_array_symmetric)



#endregion
#region iterate

results = []
steel_failure_points = []
concrete_failure_points = []
slip_ratio_limits = {}
failure_force_concrete = Stress_failure_concrete * Area_concrete
failure_force_steel = Stress_failure_steel * Area_reinf
Initial_length = Length
Initial_slip_extremity_over_length = Slip_extremity_over_length

#estimate length limits
#minimum length is a little bit less (0.9) than crack spacing calculated through TCM formula for linear everything and constant tau
Slope=np.pi*D_reinf*np.max(Tau_law)
Minimum_length=Area_concrete*Stress_failure_concrete*2/Slope*0.9
Maximum_length_factor = 10
Maximum_length = Minimum_length * Maximum_length_factor
Length_scan_points = 30                      #---> RIMETTERE 100 IN FUTURO <---
Initial_slip_ratios = (
    Strain_failure_concrete / 8,
    Strain_failure_concrete / 4,
)
Target_failure_percentage_step = 0.05
Maximum_curve_points = 30
Failure_slip_ratio_tolerance = Strain_failure_concrete * 1e-5
Length_tolerance = 0.1


#print(Minimum_length)

def evaluate_length(length):
    global Length, x_array

    Length = float(length)
    x_array = create_x_array(Length)
    length_results = []
    length_steel_failure_points = []
    length_concrete_failure_points = []
    evaluated_slip_ratios = []
    failure_mode = None
    governing_failure_point = None

    def evaluate_slip_ratio(slip_extremity_over_length):
        try:
            response = calculate_response(slip_extremity_over_length)
        except RuntimeError as error:
            if "did not converge" not in str(error).lower():
                raise
            return None

        evaluated_slip_ratios.append(slip_extremity_over_length)
        force_steel, force_concrete = response[-2:]
        F_total = np.average(force_steel + force_concrete)
        strain_steel = response[5]
        symmetric_steel_strain = np.concatenate(
            (strain_steel[:0:-1], strain_steel)
        )
        average_steel_strain = np.average(symmetric_steel_strain)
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
            governing_failure_point = failure_points[failure_mode]

    def estimate_failure_from_trend(latest_sample, prior_sample, upper_ratio):
        nonlocal failure_mode, governing_failure_point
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
            slip_step = previous_step * 2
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

    if evaluated_slip_ratios:
        slip_ratio_limits[Length] = (
            min(evaluated_slip_ratios),
            max(evaluated_slip_ratios),
        )
    else:
        slip_ratio_limits[Length] = (np.nan, np.nan)

    return (
        length_results,
        length_steel_failure_points,
        length_concrete_failure_points,
        failure_mode,
        governing_failure_point,
    )


evaluated_lengths = set()
failure_modes = {}
governing_failure_points = {}


def add_length_evaluation(length):
    (
        length_results,
        steel_points,
        concrete_points,
        failure_mode,
        governing_failure_point,
    ) = evaluate_length(length)
    results.extend(length_results)
    steel_failure_points.extend(steel_points)
    concrete_failure_points.extend(concrete_points)
    evaluated_lengths.add(length)
    failure_modes[length] = failure_mode
    if governing_failure_point is not None:
        governing_failure_points[length] = governing_failure_point
    else:
        governing_failure_points.pop(length, None)
    return failure_mode


def to_builtin(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, tuple):
        return tuple(to_builtin(item) for item in value)
    if isinstance(value, list):
        return [to_builtin(item) for item in value]
    if isinstance(value, dict):
        return {
            to_builtin(key): to_builtin(item)
            for key, item in value.items()
        }
    return value


def get_result_input_parameters():
    return (
        ("reinforcement_diameter_mm", D_reinf),
        ("reinforcement_area_mm2", Area_reinf),
        ("gross_section_area_mm2", Area_gross),
        ("concrete_area_mm2", Area_concrete),
        ("variable_bond_law", variabletau),
        ("initial_length_mm", Initial_length),
        (
            "initial_slip_extremity_over_length",
            Initial_slip_extremity_over_length,
        ),
        ("minimum_length_mm", Minimum_length),
        ("maximum_length_mm", Maximum_length),
        ("maximum_length_factor", Maximum_length_factor),
        ("length_scan_points", Length_scan_points),
        ("initial_slip_ratios", Initial_slip_ratios),
        (
            "target_failure_percentage_step",
            Target_failure_percentage_step,
        ),
        ("maximum_curve_points", Maximum_curve_points),
        ("failure_slip_ratio_tolerance", Failure_slip_ratio_tolerance),
        ("length_tolerance_mm", Length_tolerance),
        ("steel_failure_force_N", failure_force_steel),
        ("concrete_failure_force_N", failure_force_concrete),
    )


def load_results_text():
    result_path = Path(__file__).with_name(
        f"{Path(__file__).stem}_results.txt"
    )
    try:
        lines = result_path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return None, "results file does not exist"
    except OSError as error:
        return None, f"could not read results file: {error}"

    input_parameters = {}
    summary = {}
    current_header = None
    for line in lines:
        if line == "# Input parameters":
            current_header = input_parameters
            continue
        if line == "# Results summary":
            current_header = summary
            continue
        if line.startswith("# ") and ": " in line:
            if current_header is None:
                continue
            name, value_text = line[2:].split(": ", 1)
            value_text = re.sub(
                r"np\.float64\(([-+0-9.eE]+)\)",
                r"\1",
                value_text,
            )
            try:
                current_header[name] = ast.literal_eval(value_text)
            except (SyntaxError, ValueError):
                return None, f"invalid cached value for {name}"
        elif line.startswith("# ") and current_header is not None:
            current_header = None

    expected_inputs = {
        name: to_builtin(value)
        for name, value in get_result_input_parameters()
    }
    if input_parameters != expected_inputs:
        return None, "input parameters do not match"

    def read_numeric_table(section_name, column_count):
        marker = f"# {section_name}"
        try:
            section_index = lines.index(marker)
        except ValueError:
            return None

        rows = []
        reading_rows = False
        for line in lines[section_index + 1:]:
            stripped_line = line.strip()
            if not stripped_line:
                if reading_rows:
                    break
                continue
            if stripped_line.startswith("#"):
                if reading_rows or "\t" not in stripped_line:
                    break
                continue

            fields = stripped_line.split()
            if len(fields) != column_count:
                return None
            try:
                rows.append([float(field) for field in fields])
            except ValueError:
                return None
            reading_rows = True

        return np.asarray(rows, dtype=float).reshape((-1, column_count))

    current_laws = (
        ("Steel constitutive law", np.column_stack((
            Steel_const_law_strain,
            Steel_const_law_stress,
        ))),
        ("Concrete constitutive law", np.column_stack((
            Concrete_const_law_strain,
            Concrete_const_law_stress,
        ))),
        ("Bond-slip law", np.column_stack((Slip_law, Tau_law))),
    )
    for section_name, current_data in current_laws:
        cached_data = read_numeric_table(section_name, 2)
        if cached_data is None or not np.array_equal(
            cached_data, current_data
        ):
            return None, f"{section_name} does not match"

    table_specs = (
        ("Curve points", 3),
        ("Steel failure points", 2),
        ("Concrete failure points", 2),
        ("Governing failure points by length", 3),
        ("Evaluated slip-ratio range by length", 3),
    )
    tables = {}
    for section_name, column_count in table_specs:
        table = read_numeric_table(section_name, column_count)
        if table is None:
            return None, f"missing or invalid {section_name} table"
        tables[section_name] = table

    try:
        mode_index = lines.index("# Failure mode by length")
    except ValueError:
        return None, "missing failure-mode table"

    cached_failure_modes = {}
    reading_modes = False
    for line in lines[mode_index + 1:]:
        stripped_line = line.strip()
        if not stripped_line:
            if reading_modes:
                break
            continue
        if stripped_line.startswith("#"):
            if reading_modes or "\t" not in stripped_line:
                break
            continue
        fields = stripped_line.split()
        if len(fields) != 2:
            return None, "invalid failure-mode row"
        try:
            length = float(fields[0])
        except ValueError:
            return None, "invalid failure-mode length"
        if fields[1] not in ("steel", "concrete", "None"):
            return None, "invalid failure mode"
        cached_failure_modes[length] = (
            None if fields[1] == "None" else fields[1]
        )
        reading_modes = True

    required_summary = (
        "transition_length_mm",
        "maximum_crack_spacing_mm",
        "minimum_crack_spacing_mm",
        "crack_spacing_067_mm",
    )
    if any(name not in summary for name in required_summary):
        return None, "results summary is incomplete"

    curve_points = tables["Curve points"]
    curve_lengths = curve_points[:, 0]

    def restore_length(length):
        if curve_lengths.size == 0:
            return length
        closest_length = curve_lengths[
            np.argmin(np.abs(curve_lengths - length))
        ]
        if np.isclose(length, closest_length, rtol=1e-11, atol=1e-12):
            return float(closest_length)
        return length

    restored_failure_modes = {
        restore_length(length): mode
        for length, mode in cached_failure_modes.items()
    }
    cached_governing_failure_points = tables[
        "Governing failure points by length"
    ]
    governing_failure_points = {
        restore_length(row[0]): tuple(row[1:])
        for row in cached_governing_failure_points
    }
    cached_slip_ranges = tables[
        "Evaluated slip-ratio range by length"
    ]
    slip_limits = {
        restore_length(row[0]): (row[1], row[2])
        for row in cached_slip_ranges
    }
    evaluated_lengths = set(restored_failure_modes)
    evaluated_lengths.update(curve_lengths)

    return {
        "results": curve_points.tolist(),
        "steel_failure_points": tables["Steel failure points"].tolist(),
        "concrete_failure_points": tables[
            "Concrete failure points"
        ].tolist(),
        "governing_failure_points": governing_failure_points,
        "failure_modes": restored_failure_modes,
        "evaluated_lengths": evaluated_lengths,
        "slip_ratio_limits": slip_limits,
        "summary": summary,
    }, None


def save_results_text(summary=None):
    output_path = Path(__file__).with_name(
        f"{Path(__file__).stem}_results.txt"
    )
    curve_data = np.asarray(results, dtype=float).reshape((-1, 3))
    steel_points = np.asarray(steel_failure_points, dtype=float).reshape((-1, 2))
    concrete_points = np.asarray(
        concrete_failure_points, dtype=float
    ).reshape((-1, 2))
    governing_failure_point_data = np.asarray(
        [
            (length, *point)
            for length, point in sorted(governing_failure_points.items())
        ],
        dtype=float,
    ).reshape((-1, 3))

    with output_path.open("w", encoding="utf-8", newline="\n") as output_file:
        output_file.write("# Input parameters\n")
        input_parameters = get_result_input_parameters()
        for name, value in input_parameters:
            value = to_builtin(value)
            output_file.write(f"# {name}: {value!r}\n")
        if summary:
            output_file.write("# Results summary\n")
            for name, value in summary.items():
                value = to_builtin(value)
                output_file.write(f"# {name}: {value!r}\n")

        output_file.write("\n# Steel constitutive law\n")
        np.savetxt(
            output_file,
            np.column_stack(
                (Steel_const_law_strain, Steel_const_law_stress)
            ),
            delimiter="\t",
            header="strain\tstress_MPa",
            comments="# ",
        )
        output_file.write("\n# Concrete constitutive law\n")
        np.savetxt(
            output_file,
            np.column_stack(
                (Concrete_const_law_strain, Concrete_const_law_stress)
            ),
            delimiter="\t",
            header="strain\tstress_MPa",
            comments="# ",
        )
        output_file.write("\n# Bond-slip law\n")
        np.savetxt(
            output_file,
            np.column_stack((Slip_law, Tau_law)),
            delimiter="\t",
            header="slip_mm\tbond_stress_MPa",
            comments="# ",
        )
        output_file.write("\n# Curve points\n")
        np.savetxt(
            output_file,
            curve_data,
            delimiter="\t",
            header="length_mm\taverage_steel_strain\ttotal_force_N",
            comments="# ",
        )
        output_file.write("\n# Steel failure points\n")
        np.savetxt(
            output_file,
            steel_points,
            delimiter="\t",
            header="average_steel_strain\ttotal_force_N",
            comments="# ",
        )
        output_file.write("\n# Concrete failure points\n")
        np.savetxt(
            output_file,
            concrete_points,
            delimiter="\t",
            header="average_steel_strain\ttotal_force_N",
            comments="# ",
        )
        output_file.write("\n# Governing failure points by length\n")
        np.savetxt(
            output_file,
            governing_failure_point_data,
            delimiter="\t",
            header="length_mm\taverage_steel_strain\ttotal_force_N",
            comments="# ",
        )
        output_file.write("\n# Failure mode by length\n")
        output_file.write("# length_mm\tfailure_mode\n")
        for length, mode in sorted(failure_modes.items()):
            output_file.write(f"{length:.12g}\t{mode}\n")
        output_file.write("\n# Evaluated slip-ratio range by length\n")
        output_file.write("# length_mm\tminimum_slip_ratio\tmaximum_slip_ratio\n")
        for length in sorted(evaluated_lengths):
            minimum_ratio, maximum_ratio = slip_ratio_limits[length]
            output_file.write(
                f"{length:.12g}\t"
                f"{minimum_ratio:.12g}\t"
                f"{maximum_ratio:.12g}\n"
            )

    print(f"Input data and curves saved to: {output_path}")
    return output_path


def calculate_iterate_results():
    global transition_length, MaximumCrackSpacing
    global MinimumCrackSpacing, CrackSpacing067
    global crack_spacing_curve_labels

    for length in np.linspace(
        Minimum_length, Maximum_length, Length_scan_points
    ):
        add_length_evaluation(length)

    save_results_text()

    steel_failure_lengths = [
        length for length, mode in failure_modes.items()
        if mode == "steel"
    ]
    concrete_failure_lengths = [
        length for length, mode in failure_modes.items()
        if mode == "concrete"
    ]

    if not steel_failure_lengths or not concrete_failure_lengths:
        warnings.warn(
            "Cannot bracket the steel-to-concrete failure transition "
            "because one failure mode was not found. Skipping transition "
            "and crack-spacing calculations.",
            RuntimeWarning,
            stacklevel=2,
        )
        transition_brackets = []
    else:
        ordered_failure_modes = sorted(failure_modes.items())
        transition_brackets = [
            (left_length, right_length)
            for (left_length, left_mode), (
                right_length, right_mode
            ) in zip(
                ordered_failure_modes, ordered_failure_modes[1:]
            )
            if left_mode == "steel" and right_mode == "concrete"
        ]
        if not transition_brackets:
            warnings.warn(
                "No adjacent steel-failure and concrete-failure lengths "
                "define a transition bracket. Skipping transition and "
                "crack-spacing calculations.",
                RuntimeWarning,
                stacklevel=2,
            )

    transition_resolved = bool(transition_brackets)
    if transition_brackets:
        lower_length, upper_length = transition_brackets[0]
        while upper_length - lower_length > Length_tolerance:
            middle_length = (lower_length + upper_length) / 2
            failure_mode = add_length_evaluation(middle_length)
            if failure_mode == "steel":
                lower_length = middle_length
            elif failure_mode == "concrete":
                upper_length = middle_length
            else:
                save_results_text({
                    "lower_steel_failure_length_mm": lower_length,
                    "upper_concrete_failure_length_mm": upper_length,
                })
                warnings.warn(
                    f"No failure was found at intermediate length "
                    f"{middle_length:.3f} mm; the transition and crack "
                    "spacings cannot be determined with the current "
                    "slip range.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                transition_resolved = False
                break

    if transition_resolved:
        transition_length = (lower_length + upper_length) / 2
        MaximumCrackSpacing = transition_length
        MinimumCrackSpacing = MaximumCrackSpacing / 2
        CrackSpacing067 = MaximumCrackSpacing * 0.67
        crack_spacing_curve_labels = {
            MinimumCrackSpacing: "Minimum crack spacing",
            MaximumCrackSpacing: "Maximum crack spacing",
            CrackSpacing067: "0.67 x maximum crack spacing",
        }
        for crack_spacing in crack_spacing_curve_labels:
            if crack_spacing not in evaluated_lengths:
                add_length_evaluation(crack_spacing)
    else:
        transition_length = None
        MaximumCrackSpacing = None
        MinimumCrackSpacing = None
        CrackSpacing067 = None
        crack_spacing_curve_labels = {}

    save_results_text({
        "transition_length_mm": transition_length,
        "maximum_crack_spacing_mm": MaximumCrackSpacing,
        "minimum_crack_spacing_mm": MinimumCrackSpacing,
        "crack_spacing_067_mm": CrackSpacing067,
    })


cached_results, cache_status = load_results_text()
if cached_results is None:
    print(
        f"Cached results not used ({cache_status}); "
        "running the iterate calculations."
    )
    calculate_iterate_results()
else:
    results = cached_results["results"]
    steel_failure_points = cached_results["steel_failure_points"]
    concrete_failure_points = cached_results["concrete_failure_points"]
    governing_failure_points = cached_results[
        "governing_failure_points"
    ]
    failure_modes = cached_results["failure_modes"]
    evaluated_lengths = cached_results["evaluated_lengths"]
    slip_ratio_limits = cached_results["slip_ratio_limits"]
    summary = cached_results["summary"]
    transition_length = summary["transition_length_mm"]
    MaximumCrackSpacing = summary["maximum_crack_spacing_mm"]
    MinimumCrackSpacing = summary["minimum_crack_spacing_mm"]
    CrackSpacing067 = summary["crack_spacing_067_mm"]
    if transition_length is None:
        crack_spacing_curve_labels = {}
    else:
        crack_spacing_curve_labels = {
            MinimumCrackSpacing: "Minimum crack spacing",
            MaximumCrackSpacing: "Maximum crack spacing",
            CrackSpacing067: "0.67 x maximum crack spacing",
        }
    result_path = Path(__file__).with_name(
        f"{Path(__file__).stem}_results.txt"
    )
    print(f"Loaded matching iterate results from {result_path}.")

results = np.asarray(results, dtype=float).reshape((-1, 3))
if False:
    fig, ax = plt.subplots()
    ax.axhline(
        y=failure_force_steel,
        color='red',
        linestyle='--',
        label='Steel failure force',
    )
    ax.axhline(
        y=Ftotal_WhenFcBondedReachesLimit,
        color='blue',
        linestyle='--',
        label='Concrete failure force (perfect bond)',
    )
    for length in np.linspace(
        Minimum_length, Maximum_length, Length_scan_points
    ):
        length_results = results[results[:, 0] == length]
        print(np.size(length_results[:,0]))
        ax.plot(
            length_results[:, 1],
            length_results[:, 2],
            marker='o',
            markersize=2,
            label=f'Length = {length} mm',
        )
    if steel_failure_points:
        steel_failure_points = np.asarray(steel_failure_points)
        ax.plot(
            steel_failure_points[:, 0],
            steel_failure_points[:, 1],
            'ro',
            label='Steel failure',
        )
    if concrete_failure_points:
        concrete_failure_points = np.asarray(concrete_failure_points)
        ax.plot(
            concrete_failure_points[:, 0],
            concrete_failure_points[:, 1],
            'bo',
            label='Concrete failure',
        )
    ax.grid()
    ax.set_xlabel('Average steel strain [-]')
    ax.set_ylabel('Total force [N]')
    ax.legend()

    plt.show()

curve_lengths = []
curve_data_by_length = []
for length in sorted(evaluated_lengths):
    curve_data = results[results[:, 0] == length, 1:3]
    if curve_data.size:
        curve_lengths.append(length)
        curve_data_by_length.append(curve_data)
curve_columns_path = Path(__file__).with_name(
    f"{Path(__file__).stem}_curves_columns.txt"
)
curve_headers = [
    header
    for curve_index in range(1, len(curve_data_by_length) + 1)
    for header in (f"Eps_Curva{curve_index}", f"F_Curva{curve_index}")
]
with curve_columns_path.open(
    "w", encoding="utf-8", newline="\n"
) as output_file:
    output_file.write(
        "# Riga lunghezze [mm] subito dopo l'intestazione; "
        "ultima riga: punti di rottura governanti stimati\n"
    )
    output_file.write("\t".join(curve_headers) + "\n")
    length_row = []
    for length in curve_lengths:
        length_row.extend((f"{length:.18e}", ""))
    output_file.write("\t".join(length_row) + "\n")
    max_curve_points = max(
        (len(curve_data) for curve_data in curve_data_by_length),
        default=0,
    )
    for row_index in range(max_curve_points):
        row = []
        for curve_data in curve_data_by_length:
            if row_index < len(curve_data):
                row.extend(
                    f"{value:.18e}" for value in curve_data[row_index]
                )
            else:
                row.extend(("", ""))
        output_file.write("\t".join(row) + "\n")
    failure_row = []
    for length in curve_lengths:
        failure_point = governing_failure_points.get(length)
        if failure_point is None:
            failure_row.extend(("", ""))
        else:
            failure_row.extend(
                f"{value:.18e}" for value in failure_point
            )
    output_file.write("\t".join(failure_row) + "\n")
print(
    "Average steel strain and total-force curves saved to "
    f"{curve_columns_path}."
)

#endregion
#region grafico interattivo

fig, (ax_symmetry, ax_iterate) = plt.subplots(1, 2, figsize=(15, 6))
fig.subplots_adjust(bottom=0.24, wspace=0.3)

steel_line, = ax_symmetry.plot([], [], '-k', label='Steel')
envelope_line, = ax_symmetry.plot([], [], '-k', label='Total force envelope')
perfect_bond_line, = ax_symmetry.plot(
    [], [], ':k', label='Perfect bond'
)
ax_symmetry.grid()
ax_symmetry.set_xlabel('x [mm]')
ax_symmetry.set_ylabel('F [N]')
LineConcreteFailLoad, = ax_symmetry.plot([], [], '-b', label='Concrete failure force')
ax_symmetry.set_ylim(0, failure_force_steel*1.2)
ax_symmetry.set_xlim(-1000, 1000)
ax_symmetry.axhline(
    y=failure_force_steel,
    color='red',
    linestyle='--',
    label='Steel failure force',
)
ax_symmetry.legend()

ax_iterate.axhline(
    y=failure_force_steel,
    color='red',
    linestyle='--',
    label='Steel failure force',
)
ax_iterate.axhline(
    y=Ftotal_WhenFcBondedReachesLimit,
    color='blue',
    linestyle='--',
    label='Concrete failure force (perfect bond)',
)
#print(failure_force_steel)
#print(Ftotal_WhenFcBondedReachesLimit)
for length in sorted(evaluated_lengths):
    length_results = results[results[:, 0] == length]
    if length in crack_spacing_curve_labels:
        ax_iterate.plot(
            length_results[:, 1],
            length_results[:, 2],
            color='black',
            linewidth=2.5,
            marker='o',
            markersize=2,
            label=(
                f'{crack_spacing_curve_labels[length]} '
                f'({length:.2f} mm)'
            ),
        )
    else:
        ax_iterate.plot(
            length_results[:, 1],
            length_results[:, 2],
            marker='o',
            markersize=2,
            label=f'Length = {length} mm',
        )
if steel_failure_points:
    steel_failure_points_array = np.asarray(steel_failure_points)
    ax_iterate.plot(
        steel_failure_points_array[:, 0],
        steel_failure_points_array[:, 1],
        'ro',
        label='Steel failure',
    )
if concrete_failure_points:
    concrete_failure_points_array = np.asarray(concrete_failure_points)
    ax_iterate.plot(
        concrete_failure_points_array[:, 0],
        concrete_failure_points_array[:, 1],
        'bo',
        label='Concrete failure',
    )
current_state_point, = ax_iterate.plot(
    [], [], 'ko', markersize=8, label='Current state'
)
ax_iterate.grid()
ax_iterate.set_xlabel('Average steel strain [-]')
ax_iterate.set_ylabel('Total force [N]')
#ax_iterate.legend()
naked_steel_line, = ax_iterate.plot(
    Steel_const_law_strain,
    Steel_const_law_stress * Area_reinf,
    'k--',
    label='Naked steel',
)
bonded_line, = ax_iterate.plot(
    Concrete_const_law_strain,
    perfect_bond_total_forces,
    'k:',
    label='Bonded',
)
ax_iterate.legend(
    handles=[naked_steel_line, bonded_line],
    loc='best',
)
ax_iterate.set_ylim(0, failure_force_steel*1.2)
ax_iterate.set_xlim(0, 0.01)

interactive_reference_length = 2000
length_slider_ax = fig.add_axes([0.2, 0.12, 0.65, 0.035])
length_slider = Slider(
    length_slider_ax,
    'Length [mm]',
    100,
    interactive_reference_length,
    valinit=interactive_reference_length,
    valstep=100,
)
slip_slider_ax = fig.add_axes([0.2, 0.06, 0.65, 0.035])
slip_slider = Slider(
    slip_slider_ax,
    'Slip extremity / Length [-]',
    0.05 / interactive_reference_length,
    4 / interactive_reference_length,
    valinit=Slip_extremity_over_length,
    valstep=0.05 / interactive_reference_length,
)


def update_interactive_plot(_):
    global Length, x_array

    Length = int(length_slider.val)
    slip_extremity_over_length = slip_slider.val
    x_array = create_x_array(Length)

    force_steel, force_concrete = calculate_response(
        slip_extremity_over_length
    )[-2:]
    total_force = np.average(force_steel + force_concrete)
    symmetric_x = np.concatenate((-x_array[:0:-1], x_array))
    symmetric_steel = np.concatenate((force_steel[:0:-1], force_steel))
    steel_line.set_data(symmetric_x, symmetric_steel)
    Fconcretemax=Stress_failure_concrete*Area_concrete
    LineConcreteFailLoad.set_data([20-70,20,20,20,20+70],[total_force-Fconcretemax,total_force-Fconcretemax,total_force,total_force-Fconcretemax,total_force-Fconcretemax])
    envelope_line.set_data(
        [symmetric_x[0], symmetric_x[0], symmetric_x[-1],
         symmetric_x[-1], symmetric_x[0]],
        [total_force, 0, 0, total_force, total_force],
    )

    if (
        perfect_bond_total_forces[0]
        <= total_force
        <= perfect_bond_total_forces[-1]
    ):
        perfect_bond_force = np.interp(
            total_force,
            perfect_bond_total_forces,
            perfect_bond_steel_forces,
        )
        perfect_bond_line.set_data(
            [symmetric_x[0], symmetric_x[-1]],
            [perfect_bond_force, perfect_bond_force],
        )
    else:
        perfect_bond_line.set_data([], [])
    ax_symmetry.set_title(
        f'Symmetry (L = {Length} mm, slip/length = '
        f'{slip_extremity_over_length:.2e}, '
        f'slip = {slip_extremity_over_length * Length:.2f} mm)'
    )

    steel_strain = np.interp(
        force_steel / Area_reinf,
        Steel_const_law_stress,
        Steel_const_law_strain,
    )
    symmetric_steel_strain = np.concatenate(
        (steel_strain[:0:-1], steel_strain)
    )
    average_steel_strain = np.average(symmetric_steel_strain)
    current_state_point.set_data([average_steel_strain], [total_force])
    fig.canvas.draw_idle()


length_slider.on_changed(update_interactive_plot)
slip_slider.on_changed(update_interactive_plot)
update_interactive_plot(None)
plt.show()

#endregion
#region approfondimento: calcolo del punto di passaggio da rottura concrete a rottura steel

if transition_length is None:
    print("Crack-spacing transition could not be determined.")
else:
    print("MaximumCrackSpacing= "+str(round(MaximumCrackSpacing,2))+"mm")
    print("MinimumCrackSpacing= "+str(round(MinimumCrackSpacing,2))+"mm")
    print("CrackSpacing067= "+str(round(CrackSpacing067,2))+"mm")

#endregion





