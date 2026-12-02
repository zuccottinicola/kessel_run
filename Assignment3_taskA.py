import taurex  # type: ignore
from taurex.temperature import Isothermal
import numpy
from taurex.contributions import AbsorptionContribution, CIAContribution
from taurex.chemistry import TaurexChemistry, ConstantGas
from taurex.planet import Planet
from taurex.stellar import BlackbodyStar
from taurex.model import TransmissionModel
import matplotlib.pyplot as plt

#defining profile type as constant in the calculated temperature
profile_type = Isothermal(T=1275)
#defining the pressure profile basic 
atm_min_pressure = 1e-3
atm_max_pressure = 1e6
nlayers = 100
#defining chemistry with random selection
H2O = numpy.random.uniform(1e-8, 1e-2)
CH4 = numpy.random.uniform(1e-8, 1e-2)
CO2 = numpy.random.uniform(1e-8, 1e-2)
CO = numpy.random.uniform(1e-8, 1e-2)
fill_gases = H2O,CH4,CO2,CO

#####
chemistry = TaurexChemistry(fill_gases=['H2', 'He'], ratio=0.17)
#####

chemistry.addGas(ConstantGas('H2O', mix_ratio=H2O))
chemistry.addGas(ConstantGas('CH4', mix_ratio=CH4))
chemistry.addGas(ConstantGas('CO2', mix_ratio=CO2))
chemistry.addGas(ConstantGas('CO', mix_ratio=CO))

########
# Planet
planet = Planet(planet_radius=1.0, planet_mass=1.0)

# Star
star = BlackbodyStar(temperature=5700, radius=1.0)
#######

tm = TransmissionModel(
    planet=planet,
    temperature_profile=profile_type,
    chemistry=chemistry,
    star=star,
    atm_min_pressure=atm_min_pressure,
    atm_max_pressure=atm_max_pressure,
    nlayers=nlayers
)
tm.build()
#######
tm.add_contribution(AbsorptionContribution()
)
tm.add_contribution(CIAContribution(cia_pairs=['H2-H2', 'H2-He']))
########
#######
wngrid, rprs, tau, _ = tm.model()
wlgrid = 10000 / wngrid[::-1]
abs_only_rprs = rprs[::-1]

print(f'Computed {len(wngrid)} spectral points.')
print(f'Wavelength range: {wlgrid.min():.3f} to {wlgrid.max():.3f} um')
#######
plt.figure(figsize=(7, 4))
plt.plot(wlgrid, abs_only_rprs, lw=2, label='Absorption only')
plt.xscale('log')
plt.xlabel('Wavelength (um)')
plt.ylabel('$(R_p/R_s)^2$')
plt.title('Transmission spectrum — absorption only')
plt.legend()
plt.grid(alpha=0.2)

