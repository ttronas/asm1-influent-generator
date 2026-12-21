# Changelog

## Unreleased

- Fix `ASM1Generator()` failing with an `UnpicklingError` on torch 2.6 and newer.
- Require numpy >= 2.0, torch >= 2.6 and typer >= 0.20, and limit gretel-synthetics to 0.20, as later versions
  cannot be installed alongside them.
- Add `COLUMN_NAMES` and `ASM1_COMPONENTS`, and document the meaning and unit of each output column.
- Fix the command name in the README.

## Version 0.0.6 (development)

- Just an easy test-project. Should be feature-complete for now.
