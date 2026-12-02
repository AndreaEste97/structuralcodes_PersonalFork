"""Example of the generic Tension Chord Model with custom material laws."""

import matplotlib.pyplot as plt
import numpy as np
from shapely import Polygon

from structuralcodes.geometry import SurfaceGeometry, add_reinforcement
from structuralcodes.materials.basic import GenericMaterial
from structuralcodes.materials.constitutive_laws import UserDefined
from structuralcodes.sections import BeamSection


def generate_steel_constitutive_law():
    """Return strain and stress arrays for the custom steel law."""
    E0 = 206000
    stress_yield = 450
    stress_ultimate = 530
    n = 16
    m = 4
    E02 = E0 / (1 + 0.002 * n * (E0 / stress_yield))
    strain_yield = stress_yield / E0 + 0.002
    strain_ultimate_additional = 0.1
    stress = np.concatenate(
        (
            np.linspace(0, stress_yield, 100),
            np.linspace(stress_yield, stress_ultimate, 100)[1:],
        )
    )
    strain = np.empty_like(stress)
    below_yield = stress <= stress_yield
    strain[below_yield] = (
        stress[below_yield] / E0
        + 0.002 * (stress[below_yield] / stress_yield) ** n
    )
    above_yield = ~below_yield
    strain[above_yield] = (
        (stress[above_yield] - stress_yield) / E02
        + strain_yield
        + strain_ultimate_additional
        * (
            (stress[above_yield] - stress_yield)
            / (stress_ultimate - stress_yield)
        )
        ** m
    )
    return strain, stress


def generate_concrete_constitutive_law():
    """Return strain and stress arrays for the custom concrete law."""
    young_modulus = 34000
    tensile_strength = 5
    stress = np.linspace(0, tensile_strength, 100)
    strain = stress / young_modulus
    return strain, stress


def generate_bond_slip_law():
    """Return the bond-slip law used in the TCM V13 example."""
    slip = np.concatenate(
        (
            np.linspace(0, 0.5, 100, endpoint=False),
            np.linspace(0.5, 2.0, 100),
        )
    )
    tau = np.empty_like(slip)

    rising = slip < 0.5
    normalized_slip = slip[rising] / 0.5
    tau[rising] = 10 * (2 * np.sqrt(normalized_slip) - normalized_slip)

    descending = (slip >= 0.5) & (slip < 1.5)
    normalized_slip = (slip[descending] - 0.5) / (1.5 - 0.5)
    tau[descending] = 10 - 5 * (
        3 * normalized_slip**2 - 2 * normalized_slip**3
    )
    tau[slip >= 1.5] = 5
    return slip, tau


steel_const_law_strain, steel_const_law_stress = (
    generate_steel_constitutive_law()
)
concrete_const_law_strain, concrete_const_law_stress = (
    generate_concrete_constitutive_law()
)
bond_slip_array, bond_tau_array = generate_bond_slip_law()

# The custom laws are also assigned to the geometry materials; the TCM call
# below uses the tabulated arrays directly.
steel_material = GenericMaterial(
    density=7850,
    constitutive_law=UserDefined(
        steel_const_law_strain, steel_const_law_stress
    ),
    name='Custom steel',
)
concrete_material = GenericMaterial(
    density=2400,
    constitutive_law=UserDefined(
        concrete_const_law_strain, concrete_const_law_stress
    ),
    name='Custom concrete',
)

width = 250 / 2
height = 500 / 2
diameter_reinf = 25
polygon = Polygon(
    [
        (-width / 2, -height / 2),
        (width / 2, -height / 2),
        (width / 2, height / 2),
        (-width / 2, height / 2),
    ]
)
geometry = SurfaceGeometry(poly=polygon, material=concrete_material)
reinforcement_coordinates = ((0, 0),)
for coordinates in reinforcement_coordinates:
    geometry = add_reinforcement(
        geometry, coordinates, diameter_reinf, steel_material
    )

section = BeamSection(geometry)
area_steel = section.gross_properties.area_reinforcement
area_concrete = section.gross_properties.area - area_steel

maximum_steel_force = area_steel * steel_const_law_stress[-1]
force_array = np.linspace(0, 0.999*maximum_steel_force, 1000)
epsilon_tcm_lambda0999 = (
    section.section_calculator.get_axial_strain_according_to_TCM_geeneric(
        force_array=force_array,
        steel_const_law_strain=steel_const_law_strain,
        steel_const_law_stress=steel_const_law_stress,
        concrete_const_law_strain=concrete_const_law_strain,
        concrete_const_law_stress=concrete_const_law_stress,
        bond_slip_array=bond_slip_array,
        bond_tau_array=bond_tau_array,
        lambda_=0.999,
    )
)
epsilon_tcm_lambda05 = (
    section.section_calculator.get_axial_strain_according_to_TCM_geeneric(
        force_array=force_array,
        steel_const_law_strain=steel_const_law_strain,
        steel_const_law_stress=steel_const_law_stress,
        concrete_const_law_strain=concrete_const_law_strain,
        concrete_const_law_stress=concrete_const_law_stress,
        bond_slip_array=bond_slip_array,
        bond_tau_array=bond_tau_array,
        lambda_=0.5,
    )
)
epsilon_tcm_lambda067 = (
    section.section_calculator.get_axial_strain_according_to_TCM_geeneric(
        force_array=force_array,
        steel_const_law_strain=steel_const_law_strain,
        steel_const_law_stress=steel_const_law_stress,
        concrete_const_law_strain=concrete_const_law_strain,
        concrete_const_law_stress=concrete_const_law_stress,
        bond_slip_array=bond_slip_array,
        bond_tau_array=bond_tau_array,
        lambda_=0.67,
    )
)


def get_strain_on_naked_steel(force):
    """Return steel strain for a force carried by the reinforcement alone."""
    if force < 0 or force > maximum_steel_force:
        raise ValueError(
            'Force must be between zero and the naked-steel failure force.'
        )
    steel_stress = force / area_steel
    return float(
        np.interp(
            steel_stress,
            steel_const_law_stress,
            steel_const_law_strain,
        )
    )


strain_naked_steel = np.array(
    [get_strain_on_naked_steel(force) for force in force_array]
)

strain_perfect_bond = np.linspace(
    0,
    min(steel_const_law_strain[-1], concrete_const_law_strain[-1]),
    1000,
)
stress_steel_perfect_bond = np.interp(
    strain_perfect_bond,
    steel_const_law_strain,
    steel_const_law_stress,
)
stress_concrete_perfect_bond = np.interp(
    strain_perfect_bond,
    concrete_const_law_strain,
    concrete_const_law_stress,
)
force_perfect_bond = (
    area_steel * stress_steel_perfect_bond
    + area_concrete * stress_concrete_perfect_bond
)

fig, ax = plt.subplots()
ax.plot(epsilon_tcm_lambda0999, force_array, label=f'TCM, lambda = {0.999}')
ax.plot(epsilon_tcm_lambda05, force_array, label=f'TCM, lambda = {0.5}')
ax.plot(epsilon_tcm_lambda067, force_array, label=f'TCM, lambda = {0.67}')
ax.plot(
    strain_naked_steel,
    force_array,
    '--',
    label='Naked steel',
)
ax.plot(
    strain_perfect_bond,
    force_perfect_bond,
    ':',
    label='Perfect bond',
)
ax.grid()
ax.set_xlabel('Average strain, epsilon [-]')
ax.set_ylabel('Axial force, F [N]')
ax.legend()
ax.set_xlim([0, 0.02])
ax.axhline(
    y=maximum_steel_force,
    color='red',
    linestyle='--',
    label='Maximum possible force (steel failure)',
)
fig.tight_layout()

print("Maximum crack spacing is printed every time section.section_calculator.get_axial_strain_according_to_TCM_geeneric() is called.")
print("It can be disabled in structuralcodes -> sections -> _tcm_generic -> _find_maximum_crack_spacing.")

plt.show()