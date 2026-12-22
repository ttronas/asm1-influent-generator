"""Converts a DGAN model trained with `gretel-synthetics` to the `.npz` format of `asm1_influent_generator.dgan`.

Only the weights of the generator are kept, as the discriminator is only needed for training.
This script needs `torch` and `gretel-synthetics`, the package itself does not. The model file is unpickled, which can
execute arbitrary code, so only convert files from a source you trust.

Usage: python convert_dgan_model.py model.pt model.npz
"""

import sys

import numpy as np
import torch


def convert(source: str, target: str):
    state = torch.load(source, map_location='cpu', weights_only=False)
    config, features = state['config'], state['feature_outputs']
    weights = {name: tensor.numpy() for name, tensor in state['generate_state_dict'].items()}

    supported = (
        not state['attribute_outputs']
        and config['feature_num_layers'] == 1
        and all(
            type(f).__name__ == 'ContinuousOutput'
            and f.normalization.name == 'ZERO_ONE'
            and f.apply_feature_scaling
            and not f.apply_example_scaling
            for f in features
        )
    )
    if not supported:
        msg = 'Only models with one LSTM layer, no attributes and continuous features scaled to [0, 1] are supported.'
        raise ValueError(msg)

    # One linear layer per generated time step and feature. They are merged into a single one.
    layers = [
        f'feature_gen.merger.layers.{step}.generators.{feature}.linear'
        for step in range(config['sample_len'])
        for feature in range(len(features))
    ]
    np.savez_compressed(
        target,
        input_weight=weights['feature_gen.lstm.weight_ih_l0'],
        hidden_weight=weights['feature_gen.lstm.weight_hh_l0'],
        lstm_bias=weights['feature_gen.lstm.bias_ih_l0'] + weights['feature_gen.lstm.bias_hh_l0'],
        output_weight=np.concatenate([weights[f'{layer}.weight'] for layer in layers]),
        output_bias=np.concatenate([weights[f'{layer}.bias'] for layer in layers]),
        feature_min=np.array([f.global_min for f in features], dtype=np.float64),
        feature_max=np.array([f.global_max for f in features], dtype=np.float64),
        lstm_steps=config['max_sequence_len'] // config['sample_len'],
    )


if __name__ == '__main__':
    convert(sys.argv[1], sys.argv[2])
