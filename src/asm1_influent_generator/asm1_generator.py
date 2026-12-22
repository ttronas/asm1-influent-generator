import os
import warnings
from typing import Optional

import numpy as np

from asm1_influent_generator.dgan import DGANSampler

# The 21 ASM1 components, in the order used by BSM2 / BSM2-Python.
ASM1_COMPONENTS = (
    'SI',
    'SS',
    'XI',
    'XS',
    'XBH',
    'XBA',
    'XP',
    'SO',
    'SNO',
    'SNH',
    'SND',
    'XND',
    'SALK',
    'TSS',
    'Q',
    'TEMP',
    'SD1',
    'SD2',
    'SD3',
    'XD4',
    'XD5',
)

# Column names of the default output of `ASM1Generator.generate`.
COLUMN_NAMES = ('time', *ASM1_COMPONENTS)


class ASM1Generator:
    def __init__(self, model_name: Optional[str] = None, device: str = 'cpu', seed: Optional[int] = None):
        """
        Initializes the ASM1Generator class.

        Parameters
        ----------
        model_name : str
            Model to be used for the generation of influent data, as an `.npz` file. Models trained with
            `gretel-synthetics` can be converted with `scripts/convert_dgan_model.py` of the repository.
        device : str
            Deprecated and without effect, the data is always generated on the CPU.
        seed : int
            Seed to generate reproducible data. By default, each instance generates different data.
        """
        if device != 'cpu':
            warnings.warn('`device` has no effect anymore, using the CPU.', DeprecationWarning, stacklevel=2)
        if model_name is None:
            model_name = 'bsm2_dgan_model_230400iter.npz'

        # Get the current directory
        current_dir = os.path.dirname(os.path.realpath(__file__))

        # Join the current directory with the model name
        model_path = os.path.join(current_dir, model_name)

        self.model = DGANSampler(model_path, seed=seed)

    @classmethod
    def __moving_average(cls, x, w):
        y = np.zeros((x.shape[0], x.shape[1] - w + 1, x.shape[2]))
        for i in range(x.shape[0]):
            for j in range(x.shape[2]):
                y[i, :, j] = np.convolve(x[i, :, j], np.ones(w), 'valid') / w
        return y

    def generate(self, n_samples: int = 1, components: Optional[list[str]] = None, smoothing: int = 18) -> np.ndarray:
        """
        Generates influent data using the specified model.

        Parameters
        ----------
        n_samples : int
            Number of samples to generate.
        components : list
            List of components to generate. If empty, all components will be generated:
            ("SI", "SS", "XI", "XS", "XBH", "XBA", "XP", "SO", "SNO", "SNH", "SND",
             "XND", "SALK", "TSS", "Q", "TEMP", "SD1", "SD2", "SD3", "XD4", "XD5")

        Returns
        -------
        np.ndarray
            Generated influent data. The shape of the array is (n_samples, n_timesteps, n_components + 1).
            The first column is the time in days, followed by the components in the requested order.
            `COLUMN_NAMES` holds the column names for the default case (all components).
        """
        if components is not None:
            components = [c.upper() for c in components]
            for c in components:
                if c not in ASM1_COMPONENTS:
                    msg = f'Component {c} not found in ASM1 components.'
                    raise ValueError(msg)
        else:
            components = list(ASM1_COMPONENTS)
        arr = self.model.generate(n_samples)
        arr = self.__moving_average(arr, smoothing)
        arr_labels = ('SI', 'SS', 'XI', 'XS', 'XBH', 'SNH', 'SND', 'XND', 'SALK', 'TSS', 'Q', 'TEMP')

        const_values = {
            'XBA': 0,
            'XP': 0,
            'SO': 0,
            'SNO': 0,
            'SD1': 0,
            'SD2': 0,
            'SD3': 0,
            'XD4': 0,
            'XD5': 0,
        }

        out = np.zeros((arr.shape[0], arr.shape[1], len(components)))
        for num in range(arr.shape[0]):
            for idx, component in enumerate(components):
                if component in arr_labels:
                    out[num, :, idx] = arr[num, :, arr_labels.index(component)]
                elif component in const_values:
                    out[num, :, idx] = const_values[component]
                else:
                    msg = f'Component {component} not found in ASM1 components.'
                    raise ValueError(msg)

        # Time index is the first column
        timestep = 15 / 60 / 24  # 15 minutes in days
        end_time = arr.shape[1] * timestep
        time_col = np.arange(0, end_time, timestep)
        out = np.insert(out, 0, time_col, axis=2)
        return out
