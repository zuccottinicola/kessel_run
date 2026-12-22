"""Retrieval of a transmission spectrum with TauREx (Nestle)"""
from taurex.data.spectrum.observed import ObservedSpectrum
from taurex.optimizer.nestle import NestleOptimizer
from daneel.atmosphere.forward_model import ForwardModel


class Retrieval:
    """Fit a spectrum: guess the parameters of the atmosphere listed in the YAML."""

    def __init__(self, params):
        """Store the parameters, build the model, read the spectrum."""

        # keep params inside the object
        self.params = params

        # keep the block 'retrieval' in self.r
        self.r = params["retrieval"]

        # build the model with ForwardModel and keep the TauREx model in self.tm, so first we create the forward model and 
        #from it we take the taurex model that is already built 
        self.forward = ForwardModel(params)
        self.tm = self.forward.tm

        # run the model once
        self.tm.model()

        # read the spectrum to fit 
        self.obs = ObservedSpectrum(self.r["spectrum_path"])
        # empty box for the optimizer
        self.opt = None 

    def fit(self):
        """Run the retrieval with Nestle."""
        r = self.r

        #create Nestle with the number of live points of the YAML, keep it in self.opt
        self.opt = NestleOptimizer(num_live_points=r["num_live_points"])

        # give the model and the spectrum
        self.opt.set_model(self.tm)
        self.opt.set_observed(self.obs)

        # for each parameter of the 'fit' block: enable it, set its limits, log mode if asked (as in Task C)
        for name, (low, high, mode) in r["fit"].items():
            self.opt.enable_fit(name)
            self.opt.set_boundary(name, [low, high])
            if mode == "log":
                self.opt.set_mode(name, "log")

        # run the fit
        self.solution = self.opt.fit()

        return self.solution

    def save(self):
        """Save the retrieved spectrum: wavelength (um), (Rp/Rs)^2, error of the data."""

        # best-fit values from Nestle, put back into the model (as in the tutorial)
        for solution, optimized_map, optimized_value, values in self.opt.get_solution():
            self.opt.update_model(optimized_map)

        # model with the best-fit values, binned on the wavelengths of the data
        binner = self.obs.create_binner()
        depth = binner.bin_model(self.tm.model(self.obs.wavenumberGrid))[1]

        # TauREx stores the data from long to short wavelength: reverse
        wavelength = self.obs.wavelengthGrid[::-1]
        depth = depth[::-1]
        error = self.obs.errorBar[::-1]

        # same format 
        with open(self.r["output_file"], "w") as f:
            f.write("wavelength [mu m]\ttransit depth [(Rp/Rs)^2]\tuncertainty\n")
            for i in range(len(wavelength)):
                f.write(f"{wavelength[i]:.8f}\t{depth[i]:.8e}\t{error[i]:.8e}\n")
