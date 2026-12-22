# Changelog

## Version 0.0.7

- Remove the dependencies on gretel-synthetics and torch, which made the installation fail on many systems. The same
  model now runs with numpy only, and the package is about 0.2 MB instead of 43 MB.
- Fix `ASM1Generator()` failing with an `UnpicklingError` on torch 2.6 and newer.
- Require numpy >= 2.0 and typer >= 0.20.
- Add the parameter `seed` to `ASM1Generator` for reproducible data. `torch.manual_seed` has no effect anymore.
- Deprecate the parameter `device` of `ASM1Generator`, which has no effect anymore.
- Custom models have to be converted to `.npz` files with `scripts/convert_dgan_model.py`.
- Add `COLUMN_NAMES` and `ASM1_COMPONENTS`, and document the meaning and unit of each output column.
- Fix the command name in the README.
- Add a comparison of the synthetic data with the BSM2 influent to the README.

## Version 0.0.6

- Just an easy test-project. Should be feature-complete for now.
