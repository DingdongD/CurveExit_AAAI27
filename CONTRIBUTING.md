# Contributing

Use a focused branch and pull request. Describe the operator, input scale,
coordinate domain, tie/start policy, expected change, and exact validation
commands. Preserve native method IDs and distinguish source changes from
new benchmark results.

```bash
python -m pip install -r requirements-cpu.txt -r requirements-paper.txt
python scripts/bootstrap.py --cpu-only
python -m pytest -q
python bench/benchmark.py --n 512 --m 64
node --test docs/demo/tests/core.test.mjs
python scripts/check_release.py
```

GPU changes additionally require the matching toolkit, native build and
`tests/test_gpu.py` on actual hardware. Do not report skipped CUDA tests
as GPU validation. Record toolchain/device versions and all repetitions.

For demo changes, regenerate native traces only when their algorithm/data
inputs change. Inspect desktop and mobile layouts; ensure timeline controls,
projections, metrics, error states, and exports still work. No fabricated
speedups or simulated pruning counters.

Third-party imports require an exact upstream revision, verifiable license,
and retained legal notices. Do not strip copyright attribution for anonymity.
Update `THIRD_PARTY.md` if support or license boundaries change.

Do not commit build products, datasets, weights, tokens or personal logs.
Run `python scripts/release_manifest.py --write` after source changes,
review the diff, then verify with `python scripts/release_manifest.py`.

## Automation

GitHub Pages serves `docs/` directly from `main`. Files in `ci-templates/`
are inactive examples. To enable CPU and demo CI, a maintainer with workflow
permissions can move `ci.yml` into `.github/workflows/` and refresh the
manifest. Only use `pages.yml` after switching Pages to GitHub Actions.
