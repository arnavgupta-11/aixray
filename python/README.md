# aixray (Python)

Python side of [AIXRay](../README.md):

- `aixray-ui` / `python -m aixray.ui` — the local web app. Standard library only.
  It drives the `aixray` binary, which must be built first.
- `aixray.reference` — an independent NumPy implementation of the six schema 1.0
  operations, used by `tests/test_cpu_reference.py` to cross-check the C++ CPU backend.
- `aixray.rng` — a pure-Python port of AIXRay's input generator (bit-identical values).

```bash
pip install ./python            # installs the aixray-ui command
pip install "./python[test]"    # plus numpy and pytest for the cross-check
```
