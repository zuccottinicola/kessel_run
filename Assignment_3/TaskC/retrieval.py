import glob, os
import numpy as np
import matplotlib.pyplot as plt
import corner

from taurex.cache import CIACache, OpacityCache
from taurex.chemistry import ConstantGas, TaurexChemistry
from taurex.contributions import AbsorptionContribution, CIAContribution, RayleighContribution
from taurex.model import TransmissionModel
from taurex.optimizer.multinest import MultiNestOptimizer
from taurex.planet import Planet
from taurex.stellar import BlackbodyStar
from taurex.temperature import Isothermal
from taurex.data.spectrum.observed import ObservedSpectrum
from mpi4py import MPI
rank = MPI.COMM_WORLD.Get_rank()

# ---- configurazione --------------------------------------------------------
SPEC = "../TaskA/WASP47b_assignment3_taskA_spectrum.dat"
GASES = ["H2O", "CH4", "CO2", "CO"]
N_LIVE, N_BINS = 200, 150

# !!! METTI QUI i valori scritti in WASP47b_assignment3_taskA_parameters.txt
TRUTH = {"H2O": 1e-3, "CH4": 5e-6, "CO2": 1e-6, "CO": 1e-6, "T": 1275.0, "planet_radius": 1.14}

os.makedirs("chains", exist_ok=True)
OpacityCache().clear_cache()
OpacityCache().set_opacity_path("/ca/ext_volume/data/xsecs")
CIACache().set_cia_path("/ca/ext_volume/data/CIA")

# ---- spettro di input rebinnato -------------------------------------------
wl, depth, err = np.loadtxt(SPEC, skiprows=1, unpack=True)
edges = np.geomspace(wl.min(), wl.max() * 1.0001, N_BINS + 1)
idx = np.digitize(wl, edges) - 1
rows = [(wl[idx == i].mean(), depth[idx == i].mean(), err[0])
        for i in range(N_BINS) if np.any(idx == i)]
np.savetxt("chains/input_binned.dat", rows)
obs = ObservedSpectrum("chains/input_binned.dat")

# ---- modello diretto -------------------------------------------------------
chem = TaurexChemistry(fill_gases=["H2", "He"], ratio=0.17)
for g in GASES:
    chem.addGas(ConstantGas(g, mix_ratio=1e-4))
tm = TransmissionModel(
    planet=Planet(planet_radius=1.0, planet_mass=1.11),
    temperature_profile=Isothermal(T=1000),
    chemistry=chem,
    star=BlackbodyStar(temperature=5552, radius=1.14),
    atm_min_pressure=1e-3, atm_max_pressure=1e6, nlayers=60)
tm.add_contribution(AbsorptionContribution())
tm.add_contribution(CIAContribution(cia_pairs=["H2-H2", "H2-He"]))
tm.add_contribution(RayleighContribution())
tm.build()
tm.initialize_profiles()   # fix dell'errore 'nlayers'

# ---- retrieval -------------------------------------------------------------
opt = MultiNestOptimizer(multi_nest_path="chains/", num_live_points=N_LIVE)
opt.set_model(tm)
opt.set_observed(obs)
priors = {"planet_radius": (0.8, 1.6, "linear"), "T": (500.0, 2000.0, "linear"),
          **{g: (1e-9, 1e-1, "log") for g in GASES}}
for n, (lo_, hi_, mode) in priors.items():
    opt.enable_fit(n)
    opt.set_boundary(n, [lo_, hi_])
    if mode == "log":
        opt.set_mode(n, "log")
opt.compile_params()
names = list(opt.fit_names)
opt.fit()
MPI.COMM_WORLD.Barrier()
if rank == 0:

    # ---- risultati -------------------------------------------------------------
    f = max(glob.glob("chains/**/*post_equal_weights.dat", recursive=True), key=os.path.getmtime)
    samples = np.loadtxt(f)[:, :len(names)]          # abbondanze già in log10
    truth = np.array([np.log10(TRUTH[n]) if n in GASES else TRUTH[n] for n in names])
    labels = [f"log10 {n}" if n in GASES else n for n in names]
    lo, med, hi = np.percentile(samples, [16, 50, 84], axis=0)

    with open("assignment3_taskC.txt", "w") as fh:
        fh.write("parameter\tinput\tretrieved\tsigma_minus\tsigma_plus\n")
        for i, lab in enumerate(labels):
            fh.write(f"{lab}\t{truth[i]:.4f}\t{med[i]:.4f}\t{med[i]-lo[i]:.4f}\t{hi[i]-med[i]:.4f}\n")
    print(open("assignment3_taskC.txt").read())

    # posterior
    fig = corner.corner(samples, labels=labels, truths=truth,
                        quantiles=[0.16, 0.5, 0.84], show_titles=True)
    fig.savefig("assignment3_taskC_posterior.png", dpi=120)

    # spettro retrieved vs input
    opt.update_model(med)
    wng, rprs, _, _ = tm.model()
    wl_m, dep_m = 10000 / wng[::-1], rprs[::-1]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True,
                                gridspec_kw={"height_ratios": [3, 1]})
    a1.plot(wl, depth, lw=1, label="input (Task A)")
    a1.plot(wl_m, dep_m, lw=1, ls="--", label="retrieved")
    a1.set_ylabel(r"$(R_p/R_s)^2$"); a1.legend()
    a2.plot(wl, (np.interp(wl, wl_m, dep_m) - depth) * 1e6, lw=1)
    a2.set_xscale("log"); a2.set_xlabel("Wavelength [um]"); a2.set_ylabel("residuo [ppm]")
    fig.savefig("assignment3_taskC_spectrum.png", dpi=120)

    # scatter input vs retrieved
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (title, keys) in zip(axes, [("log10 abbondanze", GASES), ("T [K]", ["T"]),
                                        ("raggio [R_J]", ["planet_radius"])]):
        for k in keys:
            i = names.index(k)
            ax.errorbar(truth[i], med[i], yerr=[[med[i]-lo[i]], [hi[i]-med[i]]],
                        fmt="o", capsize=3, label=k)
        t0 = truth[names.index(keys[0])]
        ax.axline((t0, t0), slope=1, color="k", ls="--", lw=0.8)
        ax.set_title(title); ax.set_xlabel("input"); ax.set_ylabel("retrieved"); ax.legend()
    fig.tight_layout()
    fig.savefig("assignment3_taskC.png", dpi=120)