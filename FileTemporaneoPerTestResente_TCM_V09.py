#V08: aggiornato grafico
#todo (future): steel and concrete constitutive law

#region import
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from scipy.integrate import solve_bvp, cumulative_trapezoid
#endregion
#region input
#reinforcement consitutive law (linear)
Stress_yield_reinf=450         #yield stress of the reinforcement [MPa]
Young_modulus_reinf=206000     #Young modulus of the reinforcement [MPa]
Strain_yield_reinf=Stress_yield_reinf/Young_modulus_reinf #yield strain of the reinforcement [-]

#concrete consitutive law in tension (linear)
Stress_failure_concrete=5         #ultimate stress of the concrete [MPa]
Young_modulus_concrete=34000     #Young modulus of the concrete [MPa]
Strain_failure_concrete=Stress_failure_concrete/Young_modulus_concrete #ultimate strain of the reinforcement [-]

if Strain_failure_concrete>Strain_yield_reinf:
    print("Strain_failure_concrete > Strain_yield_reinf. Are you sure about that?")

if False:
    strains_reinf = np.linspace(0,Strain_failure_reinf,1000)
    strains_concrete=np.linspace(0,Strain_failure_concrete,1000)
    stress_concrete=Young_modulus_concrete*strains_concrete
    stress_reinf=Young_modulus_reinf*strains_reinf
    yielded = strains_reinf > Strain_yield_reinf
    stress_reinf[yielded] = Stress_yield_reinf + Post_yield_modulus_reinf * (
        strains_reinf[yielded] - Strain_yield_reinf
    )
    fig, ax = plt.subplots()
    ax.plot(strains_reinf, stress_reinf, '-k')
    ax.plot(strains_concrete, stress_concrete, '-k')
    ax.grid()
    ax.set_xlabel(r'$\epsilon$ [-]')
    ax.set_ylabel(r'$\sigma$ [MPa]')
    plt.show()

#section and bond
D_reinf=25                       #diameter of the reinforcement [mm]
Area_reinf=np.pi*D_reinf**2/4    #area of the reinforcement[mm2]

Area_gross=250*500/4  #area of the section [mm2]
Area_concrete=Area_gross-Area_reinf #area of the concrete [mm2]
#print(Area_concrete)

#bond
variabletau=1 #1=curva bond-slip, 0=tau costante
if variabletau==1:
    Tau_law=np.array([-0.5,-0.5,-0.5,-0.5,-0.5,-0.5,-0.51,-0.53,-0.56,-0.6,-0.65,-0.7,-0.77,-0.85,-0.95,-1,-0.95,-0.85,
                      -0.7,-0.5,0,0.5,0.7,0.85,0.95,1,0.95,0.85,0.77,0.70,.65,0.6,0.56,0.53,0.51,0.5,0.5,0.5,0.5,0.5,0.5])
    Tau_law=Tau_law*10
    Slip_law=np.array([-2,-1.9,-1.8,-1.7,-1.6,-1.5,-1.4,-1.3,-1.2,-1.1,-1,-0.9,-0.8,-0.7,-0.6,-0.5,-0.4,-0.3,-0.2,-0.1,
                   0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1,1.1,1.2,1.3,1.4,1.5,1.6,1.7,1.8,1.9,2])
elif variabletau==0:
    Tau_law=np.array([-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
                    0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1])
    Slip_law=np.array([-2,-1.9,-1.8,-1.7,-1.6,-1.5,-1.4,-1.3,-1.2,-1.1,-1,-0.9,-0.8,-0.7,-0.6,-0.5,-0.4,-0.3,-0.2,-0.00001,
                   0,0.00001,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1,1.1,1.2,1.3,1.4,1.5,1.6,1.7,1.8,1.9,2])

if False:
    fig, ax = plt.subplots()
    ax.plot(Slip_law, Tau_law, '-k')
    ax.grid()
    ax.set_xlabel('slip [mm]')
    ax.set_ylabel('tau [MPa]')
    plt.show()

#calculate the slip(x) for an arbitrary max slip and length.
#Eps_imposed=0.05/1000
Slip_extremity=0.2 #[mm]
Length=2000        #[mm]
step=1             #[mm]
Constant=4/(Young_modulus_reinf*D_reinf)+D_reinf*np.pi/(Young_modulus_concrete*Area_concrete)
#print(Constant)
#endregion
#region calculate slip(x)
#initialise vectors
x_array=np.linspace(0,Length/2,int((Length/2)/step)+1)

#Solve numerically the differential equation slip''(x)=Constant*tau(slip).
#State vector y = [slip, slip']; the two boundary conditions are slip(0)=0
#and slip(Length/2)=Slip_extremity.

def bond_tau(slip):
    return np.interp(slip, Slip_law, Tau_law)
def ode_system(x, y):
    slip = y[0]
    return np.vstack((y[1], Constant * bond_tau(slip)))
def calculate_response(slip_extremity):
    def boundary_conditions(ya, yb):
        return np.array([ya[0], yb[0] - slip_extremity])

    # A linear initial guess is sufficient for this smooth, piecewise-linear bond law.
    initial_slip = np.linspace(0, slip_extremity, x_array.size)
    initial_slip_derivative = np.full_like(
        initial_slip, slip_extremity / (Length / 2)
    )
    initial_guess = np.vstack((initial_slip, initial_slip_derivative))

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
            "Slip differential equation did not converge: " + solution.message
        )

    slip = solution.sol(x_array)[0]
    tau = bond_tau(slip)
    slip_derivative = solution.sol(x_array)[1]
    dstrain_concrete_dx = (
        np.pi * D_reinf * tau / (Young_modulus_concrete * Area_concrete)
    )
    integral_concrete = cumulative_trapezoid(
        dstrain_concrete_dx[::-1],
        x_array[::-1],
        initial=0,
    )
    strain_concrete = -integral_concrete[::-1]
    stress_concrete = Young_modulus_concrete * strain_concrete
    strain_reinf = strain_concrete + slip_derivative
    stress_reinf = Young_modulus_reinf * strain_reinf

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
) = calculate_response(Slip_extremity)
if False:
    fig, ax = plt.subplots()
    ax.plot(x_array, slip_array, '-k')
    ax.plot(x_array, tau_array, '-k')
    ax.grid()
    ax.set_xlabel('x [mm]')
    ax.set_ylabel('slip [mm] , tau [MPa]')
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
Force_concrete_perfectbond=F_total*(Area_concrete*Young_modulus_concrete)/(Area_concrete*Young_modulus_concrete+Area_reinf*Young_modulus_reinf)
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
Fs_perfectbond=F_total*(Area_reinf*Young_modulus_reinf)/(Area_concrete*Young_modulus_concrete+Area_reinf*Young_modulus_reinf)
Ftotal_WhenFcBondedReachesLimit=(Area_concrete*Young_modulus_concrete+Area_reinf*Young_modulus_reinf)/(Area_concrete*Young_modulus_concrete)*Area_concrete*Stress_failure_concrete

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
    ax.set_title(f'Symmetry (Slip extremity = {Slip_extremity:.2f} mm)')

    slider_ax = fig.add_axes([0.2, 0.08, 0.65, 0.04])
    slip_slider = Slider(
        slider_ax,
        'Slip extremity [mm]',
        0,
        0.5,
        valinit=Slip_extremity,
        valstep=0.01,
    )


    def update_plot(slip_extremity):
        force_steel, force_concrete = calculate_response(slip_extremity)[-2:]
        total_force = np.average(force_steel + force_concrete)
        symmetric_steel = np.concatenate((force_steel[:0:-1], force_steel))
        steel_line.set_ydata(symmetric_steel)
        envelope_line.set_ydata([total_force, 0, 0, total_force, total_force])

        perfect_bond_force = total_force * (
            Area_reinf * Young_modulus_reinf
        ) / (
            Area_concrete * Young_modulus_concrete
            + Area_reinf * Young_modulus_reinf
        )
        max_force_concrete=np.max(force_concrete)
        failure_force_concrete=Stress_failure_concrete*Area_concrete
        max_force_steel=np.max(force_steel)
        failure_force_steel=Stress_yield_reinf*Area_reinf
        print("Failure concrete: "+str(int(np.round(max_force_concrete/failure_force_concrete*100)))+"% , Failure steel: "+
            str(int(np.round(max_force_steel/failure_force_steel*100)))+"%")
        perfect_bond_line.set_ydata([perfect_bond_force, perfect_bond_force])
        ax.set_title(f'Symmetry (Slip extremity = {slip_extremity:.2f} mm)')
        fig.canvas.draw_idle()


    slip_slider.on_changed(update_plot)
    plt.show()

#endregion
#region iterate

results = []
steel_failure_points = []
concrete_failure_points = []

for Length in range(100, 2001, 100):
    x_array = np.linspace(0, Length / 2, int((Length / 2) / step) + 1)

    for slip_extremity in np.arange(10, 201) / 100:
        response = calculate_response(slip_extremity)
        force_steel, force_concrete = response[-2:]

        F_total = np.average(force_steel + force_concrete)
        strain_steel = np.concatenate(
            (force_steel[:0:-1], force_steel)
        ) / (Area_reinf * Young_modulus_reinf)
        average_steel_strain = np.average(strain_steel)
        results.append((Length, average_steel_strain, F_total))

        max_force_concrete = np.max(force_concrete)
        failure_force_concrete = Stress_failure_concrete * Area_concrete
        max_force_steel = np.max(force_steel)
        failure_force_steel = Stress_yield_reinf * Area_reinf
        steel_failed = max_force_steel > failure_force_steel
        concrete_failed = max_force_concrete > failure_force_concrete

        failure_point = (average_steel_strain, F_total)
        if steel_failed:
            steel_failure_points.append(failure_point)
        if concrete_failed:
            concrete_failure_points.append(failure_point)
        if steel_failed or concrete_failed:
            break

results = np.asarray(results)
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
    for length in range(100, 2001, 100):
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
ax_symmetry.legend()
ax_symmetry.set_ylim(0, failure_force_steel*1.2)
ax_symmetry.set_xlim(-1000, 1000)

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
for length in range(100, 2001, 100):
    length_results = results[results[:, 0] == length]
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


length_slider_ax = fig.add_axes([0.2, 0.12, 0.65, 0.035])
length_slider = Slider(
    length_slider_ax,
    'Length [mm]',
    100,
    2000,
    valinit=2000,
    valstep=100,
)
slip_slider_ax = fig.add_axes([0.2, 0.06, 0.65, 0.035])
slip_slider = Slider(
    slip_slider_ax,
    'Slip extremity [mm]',
    0.1,
    0.5,
    valinit=Slip_extremity,
    valstep=0.01,
)


def update_interactive_plot(_):
    global Length, x_array

    Length = int(length_slider.val)
    slip_extremity = slip_slider.val
    x_array = np.linspace(0, Length / 2, int((Length / 2) / step) + 1)

    force_steel, force_concrete = calculate_response(slip_extremity)[-2:]
    total_force = np.average(force_steel + force_concrete)
    symmetric_x = np.concatenate((-x_array[:0:-1], x_array))
    symmetric_steel = np.concatenate((force_steel[:0:-1], force_steel))
    steel_line.set_data(symmetric_x, symmetric_steel)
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
        f'Symmetry (L = {Length} mm, slip = {slip_extremity:.2f} mm)'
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












