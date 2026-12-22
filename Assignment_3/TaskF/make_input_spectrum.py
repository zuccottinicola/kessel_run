"""Input spectrum for Task F: the Task A spectrum averaged in 150 bins (same lines as Task C)."""

import numpy as np

SPEC = "../TaskA/WASP47b_assignment3_taskA_spectrum.dat"
N_BINS = 150

wl, depth, err = np.loadtxt(SPEC, skiprows=1, unpack=True)
edges = np.geomspace(wl.min(), wl.max() * 1.0001, N_BINS + 1)
idx = np.digitize(wl, edges) - 1
rows = [(wl[idx == i].mean(), depth[idx == i].mean(), err[0])
        for i in range(N_BINS) if np.any(idx == i)]
np.savetxt("WASP47b_taskF_input_spectrum.dat", rows)