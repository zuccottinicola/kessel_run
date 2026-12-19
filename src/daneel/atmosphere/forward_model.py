"""Forward model of an exoplanet atmosphere (transmission spectrum) with TauREx."""

# imports
from taurex.cache import OpacityCache, CIACache
from taurex.temperature import Isothermal
from taurex.contributions import AbsorptionContribution, CIAContribution, RayleighContribution
from taurex.chemistry import TaurexChemistry, ConstantGas
from taurex.planet import Planet
from taurex.stellar import BlackbodyStar
from taurex.model import TransmissionModel


class ForwardModel:
    """Transmission spectrum of a planet, built from the YAML parameters."""

    def __init__(self, params):
        """Store the parameters and build the model."""

        # keep params inside the object
        self.params = params

        # two empty boxes, for wavelength and depth
        self.wavelength = None
        self.depth = None

        # call build() and keep the result in self.tm
        self.tm = self.build()

    def build(self):
        """Build the TauREx model: the same steps as Task A."""
        p = self.params

        # opacity paths (before the chemistry)
        OpacityCache().clear_cache()
        OpacityCache().set_opacity_path(p["opacity_path"])
        CIACache().set_cia_path(p["cia_path"])

        # planet, star, temperature
        planet = Planet(planet_radius=p["planet"]["radius"], planet_mass=p["planet"]["mass"])
        star = BlackbodyStar(temperature=p["star"]["temperature"], radius=p["star"]["radius"])
        temperature = Isothermal(T=p["temperature"])

        # chemistry: H2 and He, then the four molecules
        chemistry = TaurexChemistry(fill_gases=p["fill_gases"], ratio=p["he_h2_ratio"])
        chemistry.addGas(ConstantGas('H2O', mix_ratio=p["gases"]["H2O"]))
        chemistry.addGas(ConstantGas('CH4', mix_ratio=p["gases"]["CH4"]))
        chemistry.addGas(ConstantGas('CO2', mix_ratio=p["gases"]["CO2"]))
        chemistry.addGas(ConstantGas('CO', mix_ratio=p["gases"]["CO"]))

        # put everything together
        tm = TransmissionModel(
            planet=planet,
            temperature_profile=temperature,
            chemistry=chemistry,
            star=star,
            atm_min_pressure=p["pressure"]["min"],
            atm_max_pressure=p["pressure"]["max"],
            nlayers=p["pressure"]["nlayers"],
        )

        # what blocks the light
        tm.add_contribution(AbsorptionContribution())
        tm.add_contribution(CIAContribution(cia_pairs=p["cia_pairs"]))
        tm.add_contribution(RayleighContribution())

        # make the model ready, then give it back
        tm.build()
        return tm

    def compute(self):
        """Run the model: wavelength (um) and transit depth (Rp/Rs)^2."""

        # run the model
        wngrid, rprs, tau, _ = self.tm.model()

        # from wavenumber (cm^-1) to wavelength (um), from small to large
        self.wavelength = 10000 / wngrid[::-1]
        self.depth = rprs[::-1]

    def save(self):
        """Save three columns: wavelength (um), (Rp/Rs)^2, error (10 ppm)."""

        with open(self.params["output_file"], "w") as f:
            f.write("wavelength [mu m]\ttransit depth [(Rp/Rs)^2]\tuncertainty\n")
            for i in range(len(self.wavelength)):
                f.write(f"{self.wavelength[i]:.8f}\t{self.depth[i]:.8e}\t1e-5\n")