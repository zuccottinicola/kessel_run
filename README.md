# Daneel — Computational Astrophysics 2026–27

A teaching package for modelling exoplanet transits and building detection
pipelines. The repository contains the course example code, a runnable CLI,
and Sphinx documentation.

Documentation: <https://tiziano1590.github.io/comp_astro_26/>.

## Installation

### Prerequisites

- Python >= 3.10

### Install from source

```bash
git clone https://github.com/tiziano1590/comp_astro_26.git
cd comp_astro_26
pip install .
```

### Development installation

```bash
pip install -e '.[dev,docs]'
```
### Optional dependencies

```bash
pip install '.[cnn]'  # CNN detection
pip install '.[gan]'  # GAN generation
pip install '.[atmo]'  # Atmospheric models (TauREx)
```
## Usage

After installation, you can run daneel from the command line:

```bash
daneel -i <input_file> --transit [--output lightcurve.png]
```

### Command-line options

- `-i, --input`: Input parameter file (required)
- `-t, --transit`: Generate a transit light curve from the YAML input
- `-d, --detection {rf,cnn}`: Run exoplanet detection with the chosen algorithm (`rf` = Random Forest; `cnn` = Convolutional Neural Network)
- `-a, --atmosphere {model,retrieve}`: Run an atmospheric forward model with TauREx (`model`) or a retrieval of an observed spectrum (`retrieve`)
- `-o, --output`: Output path for the transit plot (default: `lc.png`)
  
### Plot the light curve

Plot the transit light curve of the planet defined in a parameters file:

```bash
daneel -i path_to_the_parameters.yaml -t
```

Use `-o name.png` to choose the output file (default: `lc.png`).

### Random Forest detection (Assignment 2, Task G)

Train and test a Random Forest classifier on the TESS light curves:

```bash
daneel -i examples/parameters_taskG.yaml -d rf
```

The YAML file contains the path to the dataset and the Random Forest settings
(number of trees, maximum depth, ...). The dataset `tess_data.csv` is not in the
repository: put it in `../datasets/` and run the command from the repository root.

The command prints the OOB score, the AUC, the accuracy and the confusion matrix,
both at the default threshold (0.5) and at the optimal threshold.

### CNN detection (Assignment 2, Task H)

Train and evaluate a Convolutional Neural Network
on the TESS light curves:

```bash
daneel -i examples/parameters_taskH.yaml -d cnn
```

The YAML file contains the dataset path, the number
of bins and the selected CNN architecture.

```yaml
cnn:
  csv_path: "../datasets/tess_data.csv"   # path to the TESS dataset
  nbins: 1000                             # flux values per light curve
  model: 1                                # CNN architecture: 1, 2 or 3
```

The dataset `tess_data.csv` must be placed in
`../datasets/`. Run the command from the repository root.

Three architectures are available:

- Model 1: original CNN.
- Model 2: CNN with a smaller classification head.
- Model 3: CNN with two convolutional layers.

The detection is implemented by the class `CNNClassifier` in `daneel.detection.classifiers`(methods `fit` and
`evaluate_with_optimal_threshold`), which reuses the functions in `daneel/detection/cnn_classifier.py`. An invalid `model` value stops the
program with a `ValueError`.

The command prints the AUC, accuracy, precision,recall and optimal classification threshold.

The trained model, optimal threshold, confusion matrix, training history and sample light curves are saved in the current working directory.

The CNN (`-d cnn`) needs TensorFlow 

### Atmospheric forward model (Assignment 3, Task E)

Compute the transmission spectrum of a planet with TauREx:

```bash
daneel -i Assignment_3/TaskE/parameters_taskE.yaml -a model
```

The YAML file contains the planet, the star, the atmosphere and the name of the
output file. Before running, change `opacity_path` and `cia_path` to the folders
of your computer.

The output has three columns: wavelength (um), transit depth (Rp/Rs)^2 and
uncertainty (10 ppm). It is saved in the current working directory.

The model is implemented by the class `ForwardModel` in `daneel.atmosphere.forward_model`.

### Atmospheric retrieval (Assignment 3, Task F)

Fit an observed transmission spectrum with TauREx and the Nestle optimizer:

```bash
cd Assignment_3/TaskF
daneel -i parameters_taskF.yaml -a retrieve
```

The YAML file has the same blocks as Task E (they give the starting model),
plus a `retrieval` block with the path of the spectrum to fit, the name of the
output file, the number of live points and the `fit` block: for each parameter
the lower limit, the upper limit and `linear` or `log`.
Before running, change `opacity_path` and `cia_path` to the folders of your computer.

The input spectrum must have three columns: wavelength (um), (Rp/Rs)^2, uncertainty.
The output has the same three columns: the best-fit (MAP) spectrum on the
wavelengths of the data, with the uncertainty of the data.

The retrieval is implemented by the class `Retrieval` in `daneel.atmosphere.retrieval`.

### Examples
```bash
# Plot a transit light curve
daneel -i examples/params.yaml --transit --output lightcurve.png

# Run Random Forest detection on the TESS dataset
daneel -i examples/parameters_taskG.yaml --detection rf

# Run CNN detection on the TESS dataset
daneel -i examples/parameters_taskH.yaml --detection cnn

# Run the atmospheric forward model
daneel -i Assignment_3/TaskE/parameters_taskE.yaml -a model

# Run the atmospheric retrieval (from Assignment_3/TaskF)
daneel -i parameters_taskF.yaml -a retrieve
```
## Input File Format

The input file should be a YAML file containing the necessary parameters for the analysis.

## Development

Run the test suite and style checks with:

```bash
pytest
ruff check .
```

Build the documentation with `make -C docs html`.

## License

This project is licensed under the GNU General Public License v3.0.

## Author

Tiziano Zingales (tiziano.zingales@unipd.it)
