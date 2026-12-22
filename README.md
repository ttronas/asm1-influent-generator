# ASM1 Influent Generator

A Python Module to generate influent data in the Activated Sludge Model 1 (ASM1) format.
This module creates arrays in the format required by the ASM1 model, which is used to simulate the biological processes in wastewater treatment plants. The resulting arrays are resolving to 15 minute time steps and can be used as influent data for the simulation of wastewater treatment plants.


## Getting started

### Installation
Simply install the package with pip:

```bash
pip install asm1-influent-generator
```

Python 3.9 or newer is required.

### Usage
#### Command Line
There are different ways to use the module. The easiest way is to just call it from the command line:

```bash
asm1_influent_generator 1
```
This will generate one array with 50 days of influent data. The resulting array will be saved as a CSV file in the current working directory. Its first line lists the [column names](#output-columns), prefixed with `# `.

#### Python
You can also use the module in your own Python code:

```python
from asm1_influent_generator import ASM1Generator

gen = ASM1Generator()
arr = gen.generate(5)
```

This example will generate one array with 5 samples of 50 days of influent data.
The resulting `numpy` array has the shape `(n_samples, n_timesteps, 22)`: the time, followed by the 21 ASM1 components.

The array itself carries no labels. The names are available as `COLUMN_NAMES`, e.g. to save a labelled CSV file
(this needs `pandas`):

```python
import pandas as pd
from asm1_influent_generator import COLUMN_NAMES, ASM1Generator

arr = ASM1Generator().generate(1)
df = pd.DataFrame(arr[0], columns=COLUMN_NAMES)
df.to_csv("influent_50days.csv", index=False)
```

Each generator returns different data. Use `ASM1Generator(seed=42)` for reproducible results.

If you only request some components, e.g. `gen.generate(1, components=["SNH", "Q"])`, the columns are `time` followed
by these components in the given order.

### Output columns
The columns have the same order and units as the influent files of the BSM2 and [BSM2-Python].

| Index | Name | Description | Unit |
|---|---|---|---|
| 0 | `time` | Time | d |
| 1 | `SI` | Soluble inert organic matter | g(COD)/m³ |
| 2 | `SS` | Readily biodegradable substrate | g(COD)/m³ |
| 3 | `XI` | Particulate inert organic matter | g(COD)/m³ |
| 4 | `XS` | Slowly biodegradable substrate | g(COD)/m³ |
| 5 | `XBH` | Active heterotrophic biomass | g(COD)/m³ |
| 6 | `XBA` | Active autotrophic biomass (always 0) | g(COD)/m³ |
| 7 | `XP` | Particulate products arising from biomass decay (always 0) | g(COD)/m³ |
| 8 | `SO` | Dissolved oxygen (always 0) | g(O₂)/m³ |
| 9 | `SNO` | Nitrate and nitrite (always 0) | g(N)/m³ |
| 10 | `SNH` | Ammonium plus ammonia nitrogen | g(N)/m³ |
| 11 | `SND` | Soluble biodegradable organic nitrogen | g(N)/m³ |
| 12 | `XND` | Particulate biodegradable organic nitrogen | g(N)/m³ |
| 13 | `SALK` | Alkalinity (always 7) | mol(HCO₃⁻)/m³ |
| 14 | `TSS` | Total suspended solids | g(TSS)/m³ |
| 15 | `Q` | Flow rate | m³/d |
| 16 | `TEMP` | Temperature | °C |
| 17-21 | `SD1`, `SD2`, `SD3`, `XD4`, `XD5` | Dummy states (always 0) | - |

The columns marked as constant are constant in the BSM2 influent as well.

### Limitations
The module is currently limited to a 50 day generation period. Also, the time step is fixed to 15 minutes.
This is due to the fact, that the underlying Generative Adversarial Network (GAN) was trained on 50 days of 15 minute time steps.


## The Model

The model is a [DoppelGANger] model, which was trained with [`gretel-synthetics`]. The package only contains the generator network and runs it with `numpy`. It was trained on data from the [IWA Benchmark Simulation Model No. 2 (BSM2) influent dataset](https://iwaponline.com/ebooks/book-pdf/650794/wio9781780401171.pdf) which originally features 609 days of influent data. It was trained for 230.000 epochs.

### Comparison with the BSM2 influent
The cross-correlation matrices show how the components depend on each other in the original BSM2 influent and in the
synthetic data:

![Correlation matrices of the BSM2 influent and of the synthetic data](https://raw.githubusercontent.com/ttronas/asm1-influent-generator/main/docs/assets/images/correlation_matrix.png)

The synthetic data reproduces the overall pattern. The correlations differ by 0.09 on average and by 0.22 at most
(`SND` and `XND`), and tend to be higher than in the original. This is partly because `generate` smooths the data with a
moving average over 18 time steps by default. Components with constant values are not shown. The diagram was created with
`scripts/plot_correlation.py`.

## Credits
The development of this package was done in the context of the [KLÄFFIZIENT] and [KLÄFFIZIENTER] projects. Both projects are funded by the German Federal Ministry for Economic Affairs and Climate Action ([BMWK]) and are part of the 7th and 8th Energy Research Program of the Federal Government.



[`gretel-synthetics`]: https://github.com/gretelai/gretel-synthetics
[BSM2-Python]: https://github.com/fau-evt/bsm2-python
[DoppelGANger]: http://arxiv.org/abs/1909.13403
[KLÄFFIZIENT]: https://www.evt.tf.fau.de/forschung/schwerpunktekarl/ag-energiesysteme/bmwi-projekt-klaeffizient/
[KLÄFFIZIENTER]: https://www.evt.tf.fau.de/forschung/schwerpunktekarl/ag-energiesysteme/bmwk-projekt-klaeffizienter/
[BMWK]: http://bmwk.de/
