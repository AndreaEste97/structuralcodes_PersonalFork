"""Example of application of the TCM.
Starts from an already published Structuralcodes example and continues."""

import numpy as np
import matplotlib.pyplot as plt
from shapely import Polygon

from structuralcodes import set_design_code
from structuralcodes.geometry import SurfaceGeometry, add_reinforcement
from structuralcodes.materials.concrete import create_concrete
from structuralcodes.materials.reinforcement import create_reinforcement
from structuralcodes.sections import BeamSection

set_design_code('MC2010')

# Create a concrete and a reinforcement
fck = 45
fyk = 450
ftk = 550
Es = 206000
epsuk = 0.007184466019417476

# These factory functions create concrete and reinforcement materials according
# to the globally set design code
concrete = create_concrete(fck=fck)
reinforcement = create_reinforcement(fyk=fyk, Es=Es, ftk=ftk, epsuk=epsuk)

# Create a rectangular geometry
width = 250
height = 500
polygon = Polygon(
    [
        (-width / 2, -height / 2),
        (width / 2, -height / 2),
        (width / 2, height / 2),
        (-width / 2, height / 2),
    ]
)  # We leverage shapely to create geometries
geometry = SurfaceGeometry(
    poly=polygon, material=concrete
)  # A SurfaceGeometry is a shapely Polygon with an assigned material

# Add reinforcement
diameter_reinf = 25
cover = 50

geometry = add_reinforcement(
    geometry,
    (
        -width / 2 + cover + diameter_reinf / 2,
        -height / 2 + cover + diameter_reinf / 2,
    ),
    diameter_reinf,
    reinforcement,
)  # The add_reinforcement function returns a CompoundGeometry
geometry = add_reinforcement(
    geometry,
    (
        width / 2 - cover - diameter_reinf / 2,
        -height / 2 + cover + diameter_reinf / 2,
    ),
    diameter_reinf,
    reinforcement,
)
geometry = add_reinforcement(
    geometry,
    (
        -width / 2 + cover + diameter_reinf / 2,
        height / 2 - cover - diameter_reinf / 2,
    ),
    diameter_reinf,
    reinforcement,
)
geometry = add_reinforcement(
    geometry,
    (
        width / 2 - cover - diameter_reinf / 2,
        height / 2 - cover - diameter_reinf / 2,
    ),
    diameter_reinf,
    reinforcement,
)

# Create section
section = BeamSection(geometry)

#Fmax = section.section_calculator.calculate_limit_axial_load()
#Fmax_Tensile = Fmax[1]
#print(Fmax_Tensile)




#-----------------------------------------------Applicazione TCM----------------------------------------------------

#Additional iput required for TCM
As=section.gross_properties.area_reinforcement    #Area reinforcement
Ac=section.gross_properties.area-As               #Area concrete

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


#application of the TCM
Fmax_Tensile=As*ftk
F_array=np.linspace(0,Fmax_Tensile,1000)
Eps_array=section.section_calculator.get_axial_strain_according_to_TCM_numeric(force_array=F_array,lambda_=0.67)

#plot
fig, ax = plt.subplots()
ax.plot(Eps_array, F_array, '-k')
ax.grid()
ax.set_xlabel('epsilon$ [-]')
ax.set_ylabel('F$ [N]')

#optional: add naked steel curve on graph, only for comparison
def GetEpsOnSteel(ForceOnSteel):
    #to be written
    return Eps
Strain_NakedSteel=np.array([GetEpsOnSteel(force) for force in F_array])
ax.plot(Strain_NakedSteel, F_array, '-k')

#optional: add bonded curve on graph, only for comparison. To be written.

plt.show()