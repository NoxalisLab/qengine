# Contributing

Issues and pull requests are welcome.

- **Bugs:** open an issue with `package/status.sh` output, `QE_DIR/BUILD_INFO`, the relevant lines of
  both ranks' logs (`docker logs qengine`, `WORKER_QE_DIR/log/worker.log`) and the request that fails.
  Remove addresses and keys before posting.
- **Changes to the engine** must keep outputs exact: run `tests/reference_test.py` (and, for changes to
  sampling, drafting or batching, `tests/exactness_test.py` and `tests/seeded_test.py`) on two DGX Spark
  and paste the summary lines in the pull request. A speed claim needs the `bench/speed.py` output of
  the change and of `main`, same machines, same day.
- New behaviour goes behind an environment variable (`QE_*`) until it is measured, and both ranks must
  agree on it: add it to `src/handshake.cuh` if it changes what a rank computes.
- Keep the style of the surrounding code; comments say what is guaranteed and how it was measured.
- By contributing you agree that your contribution is licensed under the Apache License 2.0.
