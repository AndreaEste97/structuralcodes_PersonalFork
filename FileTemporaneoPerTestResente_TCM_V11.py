#V11: leggi costituenti custom invece che lineari.

#region import
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from scipy.integrate import solve_bvp, cumulative_trapezoid
import warnings
import sys
from pathlib import Path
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
Length=2000        #[mm]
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



#endregion
#region iterate

results = []
steel_failure_points = []
concrete_failure_points = []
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
Length_scan_points = 100
Minimum_slip_extremity_mm = 0.01
Maximum_slip_extremity_mm = 2.0
Slip_scan_points = 100
Length_tolerance = 0.1

#print(Minimum_length)

def evaluate_length(length):
    global Length, x_array

    Length = float(length)
    x_array = create_x_array(Length)
    length_results = []
    length_steel_failure_points = []
    length_concrete_failure_points = []
    previous_point = (0.0, 0.0)
    previous_max_force_steel = 0.0
    previous_max_force_concrete = 0.0
    failure_mode = None

    for slip_extremity_mm in np.linspace(
        Minimum_slip_extremity_mm,
        Maximum_slip_extremity_mm,
        Slip_scan_points,
    ):
        slip_extremity_over_length = slip_extremity_mm / Length
        try:
            response = calculate_response(slip_extremity_over_length)
        except RuntimeError as error:
            if "did not converge" not in str(error).lower():
                raise
            warnings.warn(
                f"Skipping non-converged point at Length={Length:g} mm, "
                f"slip={slip_extremity_mm:g} mm.",
                RuntimeWarning,
                stacklevel=2,
            )
            continue
        force_steel, force_concrete = response[-2:]

        F_total = np.average(force_steel + force_concrete)
        strain_steel = response[5]
        symmetric_steel_strain = np.concatenate(
            (strain_steel[:0:-1], strain_steel)
        )
        average_steel_strain = np.average(symmetric_steel_strain)

        max_force_concrete = np.max(force_concrete)
        max_force_steel = np.max(force_steel)
        steel_failed = max_force_steel >= failure_force_steel
        concrete_failed = max_force_concrete >= failure_force_concrete

        current_point = (average_steel_strain, F_total)
        steel_failure_fraction = None
        concrete_failure_fraction = None
        if steel_failed:
            steel_failure_fraction = (
                (failure_force_steel - previous_max_force_steel)
                / (max_force_steel - previous_max_force_steel)
            )
            length_steel_failure_points.append(
                tuple(
                    previous_value + steel_failure_fraction
                    * (current_value - previous_value)
                    for previous_value, current_value in zip(
                        previous_point, current_point
                    )
                )
            )
        if concrete_failed:
            concrete_failure_fraction = (
                (failure_force_concrete - previous_max_force_concrete)
                / (max_force_concrete - previous_max_force_concrete)
            )
            length_concrete_failure_points.append(
                tuple(
                    previous_value + concrete_failure_fraction
                    * (current_value - previous_value)
                    for previous_value, current_value in zip(
                        previous_point, current_point
                    )
                )
            )
        if steel_failed or concrete_failed:
            if steel_failed and concrete_failed:
                failure_mode = (
                    "steel"
                    if steel_failure_fraction <= concrete_failure_fraction
                    else "concrete"
                )
            else:
                failure_mode = "steel" if steel_failed else "concrete"
            break

        length_results.append((Length, average_steel_strain, F_total))
        previous_point = current_point
        previous_max_force_steel = max_force_steel
        previous_max_force_concrete = max_force_concrete

    return (
        length_results,
        length_steel_failure_points,
        length_concrete_failure_points,
        failure_mode,
    )


evaluated_lengths = set()
failure_modes = {}


def add_length_evaluation(length):
    length_results, steel_points, concrete_points, failure_mode = (
        evaluate_length(length)
    )
    results.extend(length_results)
    steel_failure_points.extend(steel_points)
    concrete_failure_points.extend(concrete_points)
    evaluated_lengths.add(length)
    failure_modes[length] = failure_mode
    return failure_mode


def save_results_text(summary=None):
    output_path = Path(__file__).with_name(
        f"{Path(__file__).stem}_results.txt"
    )
    curve_data = np.asarray(results, dtype=float).reshape((-1, 3))
    steel_points = np.asarray(steel_failure_points, dtype=float).reshape((-1, 2))
    concrete_points = np.asarray(
        concrete_failure_points, dtype=float
    ).reshape((-1, 2))

    with output_path.open("w", encoding="utf-8", newline="\n") as output_file:
        output_file.write("# Input parameters\n")
        input_parameters = (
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
            ("minimum_slip_extremity_mm", Minimum_slip_extremity_mm),
            ("maximum_slip_extremity_mm", Maximum_slip_extremity_mm),
            ("slip_scan_points", Slip_scan_points),
            (
                "slip_ratio_range",
                "minimum_slip_extremity_mm/length to "
                "maximum_slip_extremity_mm/length",
            ),
            ("length_tolerance_mm", Length_tolerance),
            ("steel_failure_force_N", failure_force_steel),
            ("concrete_failure_force_N", failure_force_concrete),
        )
        for name, value in input_parameters:
            if isinstance(value, np.generic):
                value = value.item()
            output_file.write(f"# {name}: {value!r}\n")
        if summary:
            output_file.write("# Results summary\n")
            for name, value in summary.items():
                if isinstance(value, np.generic):
                    value = value.item()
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
        output_file.write("\n# Failure mode by length\n")
        output_file.write("# length_mm\tfailure_mode\n")
        for length, mode in sorted(failure_modes.items()):
            output_file.write(f"{length:.12g}\t{mode}\n")
        output_file.write("\n# Slip-ratio limits by length\n")
        output_file.write(
            "# length_mm\tminimum_slip_ratio\tmaximum_slip_ratio\n"
        )
        for length in sorted(evaluated_lengths):
            output_file.write(
                f"{length:.12g}\t"
                f"{Minimum_slip_extremity_mm / length:.12g}\t"
                f"{Maximum_slip_extremity_mm / length:.12g}\n"
            )

    print(f"Input data and curves saved to: {output_path}")
    return output_path


for length in np.linspace(
    Minimum_length, Maximum_length, Length_scan_points
):
    add_length_evaluation(length)

save_results_text()

steel_failure_lengths = [
    length for length, mode in failure_modes.items() if mode == "steel"
]
concrete_failure_lengths = [
    length for length, mode in failure_modes.items() if mode == "concrete"
]

if not steel_failure_lengths or not concrete_failure_lengths:
    raise RuntimeError(
        "Cannot bracket the steel-to-concrete failure transition "
        "with the evaluated lengths."
    )

ordered_failure_modes = sorted(failure_modes.items())
transition_brackets = [
    (left_length, right_length)
    for (left_length, left_mode), (right_length, right_mode) in zip(
        ordered_failure_modes, ordered_failure_modes[1:]
    )
    if left_mode == "steel" and right_mode == "concrete"
]
if not transition_brackets:
    raise RuntimeError(
        "No adjacent steel-failure and concrete-failure lengths define "
        "a transition bracket. Results were saved for inspection."
    )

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
        raise RuntimeError(
            f"No failure was found at intermediate length "
            f"{middle_length:.3f} mm; the transition cannot be bisected "
            "with the current slip range."
        )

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

save_results_text({
    "transition_length_mm": transition_length,
    "maximum_crack_spacing_mm": MaximumCrackSpacing,
    "minimum_crack_spacing_mm": MinimumCrackSpacing,
    "crack_spacing_067_mm": CrackSpacing067,
})

results = np.asarray(results)
if True:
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
        ax.plot(
            length_results[:, 1],
            length_results[:, 2],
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

sys.exit()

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
for length in sorted(evaluated_lengths):
    length_results = results[results[:, 0] == length]
    if length in crack_spacing_curve_labels:
        ax_iterate.plot(
            length_results[:, 1],
            length_results[:, 2],
            color='black',
            linewidth=2.5,
            label=(
                f'{crack_spacing_curve_labels[length]} '
                f'({length:.2f} mm)'
            ),
        )
    else:
        ax_iterate.plot(
            length_results[:, 1],
            length_results[:, 2],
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
ax_iterate.plot([0,Stress_yield_reinf/Young_modulus_reinf],[0,Stress_yield_reinf*Area_reinf],'-k',label='Naked steel')
ax_iterate.plot([0,Strain_failure_concrete],[0,Ftotal_WhenFcBondedReachesLimit],'-k',label='Bonded')
ax_iterate.set_ylim(0, failure_force_steel*1.2)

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
    0.02 / interactive_reference_length,
    2 / interactive_reference_length,
    valinit=Slip_extremity_over_length,
    valstep=0.01 / interactive_reference_length,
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

    perfect_bond_force = total_force * (
        Area_reinf * Young_modulus_reinf
    ) / (
        Area_concrete * Young_modulus_concrete
        + Area_reinf * Young_modulus_reinf
    )
    perfect_bond_line.set_data(
        [symmetric_x[0], symmetric_x[-1]],
        [perfect_bond_force, perfect_bond_force],
    )
    ax_symmetry.set_title(
        f'Symmetry (L = {Length} mm, slip/length = '
        f'{slip_extremity_over_length:.2e}, '
        f'slip = {slip_extremity_over_length * Length:.2f} mm)'
    )

    average_steel_strain = np.average(symmetric_steel) / (
        Area_reinf * Young_modulus_reinf
    )
    current_state_point.set_data([average_steel_strain], [total_force])
    fig.canvas.draw_idle()


length_slider.on_changed(update_interactive_plot)
slip_slider.on_changed(update_interactive_plot)
update_interactive_plot(None)
plt.show()

#endregion

#region approfondimento: calcolo del punto di passaggio da rottura concrete a rottura steel

print("MaximumCrackSpacing= "+str(round(MaximumCrackSpacing,2))+"mm")
print("MinimumCrackSpacing= "+str(round(MinimumCrackSpacing,2))+"mm")
print("CrackSpacing067= "+str(round(CrackSpacing067,2))+"mm")

#endregion





