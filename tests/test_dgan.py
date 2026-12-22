import numpy as np

from asm1_influent_generator import ASM1Generator


def test_matches_original_model():
    """The results equal those of `gretel-synthetics` 0.20.0 with the original model for the same noise"""
    noise = np.random.RandomState(0).standard_normal((1, 480, 10)).astype(np.float32)
    data = ASM1Generator().model.generate_from_noise(noise)
    assert data.shape == (1, 4800, 12)
    first = [18.37, 2.5641, 19.397, 85.87, 11.426, 4.3342, 1.59, 3.2837, 7.0, 87.704, 16360.0, 12.226]
    last = [25.714, 16.056, 52.725, 200.24, 26.352, 11.753, 2.8195, 6.7727, 7.0, 204.38, 14981.0, 12.95]
    np.testing.assert_allclose(data[0, 0], first, rtol=1e-4)
    np.testing.assert_allclose(data[0, -1], last, rtol=1e-4)


def test_seed():
    first, same, other = (ASM1Generator(seed=seed).generate() for seed in (1, 1, 2))
    np.testing.assert_array_equal(first, same)
    assert not np.array_equal(first, other)


def test_samples_differ():
    data = ASM1Generator().generate(2)
    assert not np.array_equal(data[0], data[1])
