# Benchmarks

- `baselines/`: committed benchmark results that `scripts/run_benchmarks.sh`
  compares against. Name them `<example>.<backend>.<n>.json` and record them
  on the machine you will compare on; timings from other machines are not
  comparable (the regression report lists differing conditions).
- `results/`: local output of `scripts/run_benchmarks.sh` (ignored by git).

See [docs/benchmarking.md](../docs/benchmarking.md) for the methodology.
