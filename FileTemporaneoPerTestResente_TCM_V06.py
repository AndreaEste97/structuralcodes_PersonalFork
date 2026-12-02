#V06: Updated symmetry plot.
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
def boundary_conditions(ya, yb):
    return np.array([ya[0], yb[0] - Slip_extremity])


#A linear initial guess is sufficient for this smooth, piecewise-linear bond law.
initial_slip = np.linspace(0, Slip_extremity, x_array.size)
initial_slip_derivative = np.full_like(initial_slip, Slip_extremity / (Length / 2))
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
    raise RuntimeError("Slip differential equation did not converge: " + solution.message)

slip_array = solution.sol(x_array)[0]
#print(slip_array)
tau_array = bond_tau(slip_array)
slip_derivative_array = solution.sol(x_array)[1]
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
#region concrete strain (from derivative) and concrete stress

# d(epsilon_concrete)/dx =
# - pi * D_reinf * tau / (E_concrete * Area_concrete)

dstrain_concrete_dx = (np.pi * D_reinf * tau_array/ (Young_modulus_concrete * Area_concrete))

# Integrate backwards from x = Length_half
# Boundary condition: epsilon_concrete(Length_half) = 0

integral_concrete = cumulative_trapezoid(
    dstrain_concrete_dx[::-1],
    x_array[::-1],
    initial=0
)

strain_concrete_array = -integral_concrete[::-1]

stress_concrete_array = (
    Young_modulus_concrete * strain_concrete_array
)
#endregion
#region steel strain (from compatibility) and steel stress
# Compatibility:
# epsilon_steel = epsilon_concrete + d(slip)/dx

strain_reinf_array = (
    strain_concrete_array + slip_derivative_array
)

stress_reinf_array = (
    Young_modulus_reinf * strain_reinf_array
)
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

Force_steel=stress_reinf_array*Area_reinf
Force_concrete=stress_concrete_array*Area_concrete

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


if False:
    fig, ax = plt.subplots()
    ax.plot(x_array_symmetric, Fs_symmetric, '-k', label='Steel')
    ax.plot([x_array_symmetric[0],x_array_symmetric[0],x_array_symmetric[-1],x_array_symmetric[-1],x_array_symmetric[0]],
            [F_total,0,0,F_total,F_total], '-k')
    ax.plot([x_array_symmetric[0],x_array_symmetric[-1]],[Fs_perfectbond,Fs_perfectbond], ':k')
    ax.grid()
    ax.set_xlabel('x [mm]')
    ax.set_ylabel('F [N]')
    plt.show()

#endregion














