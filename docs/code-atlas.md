# sft-diffusion-rl · Code and operations

[README](../README.md) · [SVG](./code-atlas.svg) · [Git `2c46138f85`](https://github.com/33modeling/sft-diffusion-rl/tree/2c46138f8552cc42f3a23cfecd11fe7bd6184742)

Selected 79 of 79 candidate files. Links open that exact revision. This is a static analysis.

![sft-diffusion-rl · Maintenance review](./code-atlas.svg)

## 01 · Data flow

Each site is independent. Follow the calls to check whether they share the same data.

- **Input** · `parse_args` [`src/sdrl/cli.py:64`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/cli.py#L64) · `read_json` [`src/sdrl/train.py:46`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/train.py#L46)
- **Process** · `process` [`src/sdrl/cli.py:4`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/cli.py#L4) · `updates` [`src/sdrl/train.py:31`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/train.py#L31)
- **Storage** · `write_text` [`src/sdrl/cli.py:110`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/cli.py#L110) · `write_text` [`src/sdrl/v10.py:1063`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/v10.py#L1063)
- **Output** · `print` [`src/sdrl/cli.py:13`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/cli.py#L13) · `print` [`scripts/run.sh:97`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/scripts/run.sh#L97)

## 02 · Call sequence

[`src/sdrl/cli.py:42`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/cli.py#L42) · `main` · Call sites

1. [`ArgumentParser:43`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/cli.py#L43)
2. [`add_argument:44`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/cli.py#L44)
3. [`add_subparsers:46`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/cli.py#L46)
4. [`add_parser:47`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/cli.py#L47)
5. [`parse_args:64`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/cli.py#L64)
6. [`dumps:68`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/cli.py#L68)

Listed in source order. Branches, nesting and asynchronous calls can change runtime order.

## 03 · Change impact

Inspect direct dependents and reachable tests before editing. Totals include transitive dependents.

- **[`src/sdrl/grid.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/grid.py)** · Dependents 41 · [`src/sdrl/analysis.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/analysis.py), [`src/sdrl/cli.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/cli.py), [`src/sdrl/paperdata.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/paperdata.py), [`src/sdrl/postreg.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/postreg.py) …
  - Tests · [`tests/conftest.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/tests/conftest.py), [`tests/paper_fixture.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/tests/paper_fixture.py), [`tests/test_analysis.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/tests/test_analysis.py) …
- **[`src/sdrl/util.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/util.py)** · Dependents 58 · [`src/sdrl/analysis.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/analysis.py), [`src/sdrl/data.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/data.py), [`src/sdrl/grid.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/grid.py), [`src/sdrl/judge.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/judge.py) …
  - Tests · [`tests/conftest.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/tests/conftest.py), [`tests/paper_fixture.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/tests/paper_fixture.py), [`tests/test_analysis.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/tests/test_analysis.py) …
- **[`src/sdrl/__init__.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/__init__.py)** · Dependents 23 · [`tests/paper_fixture.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/tests/paper_fixture.py), [`tests/test_analysis.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/tests/test_analysis.py), [`tests/test_broken_gpu.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/tests/test_broken_gpu.py), [`tests/test_cli.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/tests/test_cli.py) …
  - Tests · [`tests/paper_fixture.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/tests/paper_fixture.py), [`tests/test_analysis.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/tests/test_analysis.py), [`tests/test_broken_gpu.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/tests/test_broken_gpu.py) …
- **[`src/sdrl/judge.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/judge.py)** · Dependents 43 · [`src/sdrl/analysis.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/analysis.py), [`src/sdrl/grid.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/grid.py), [`src/sdrl/pilot.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/pilot.py), [`src/sdrl/postreg.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/postreg.py) …
  - Tests · [`tests/conftest.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/tests/conftest.py), [`tests/paper_fixture.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/tests/paper_fixture.py), [`tests/test_analysis.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/tests/test_analysis.py) …
- **[`src/sdrl/measure.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/measure.py)** · Dependents 43 · [`src/sdrl/grid.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/grid.py), [`src/sdrl/v04.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/v04.py), [`src/sdrl/v05.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/v05.py), [`src/sdrl/v06.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/v06.py) …
  - Tests · [`tests/conftest.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/tests/conftest.py), [`tests/paper_fixture.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/tests/paper_fixture.py), [`tests/test_analysis.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/tests/test_analysis.py) …

## 04 · Architecture

The [structure map](./code-structure.svg) locates modules and declarations.

- **Network** · `fetch` [`src/sdrl/data.py:65`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/data.py#L65)

- [`src/sdrl/cli.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/cli.py) → imports [`src/sdrl/grid.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/grid.py) · imports [`src/sdrl/data.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/data.py) · imports [`src/sdrl/analysis.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/analysis.py)
- [`src/sdrl/train.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/train.py) → imports [`src/sdrl/lora.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/lora.py) · imports [`src/sdrl/diffusion.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/diffusion.py) · imports [`src/sdrl/planned.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/planned.py)
- [`src/sdrl/__main__.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/__main__.py) → imports [`src/sdrl/cli.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/cli.py)
- [`main:42`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/cli.py#L42) → calls [`status_text:37`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/cli.py#L37) · calls [`visible_gpus:26`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/cli.py#L26) · calls [`say:148`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/cli.py#L148)

## 05 · Repository references

No displayable direct references in sampled code, configuration or README.

## 06 · Storage and schema

No CREATE TABLE declarations found in scope. An ORM or external database may still exist.

- **Storage** · `write_text` [`src/sdrl/cli.py:110`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/cli.py#L110) · `write_text` [`src/sdrl/v10.py:1063`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/v10.py#L1063)

## 07 · Build and release

No recognized build or release configuration. See the [README](../README.md) for manual steps.

## 08 · Keeping this map current

The owner’s local updater checks new default branch commits and refreshes diagrams when inputs change. Manual edits to managed sections or a branch change stop automatic publication.

## 09 · Test evidence

38 candidate test files · 28 files directly referenced from tests. Static references do not measure execution or coverage.

Line coverage unknown. No usable coverage-summary.json at the root or in coverage/.

[`tests/conftest.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/tests/conftest.py), [`tests/paper_fixture.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/tests/paper_fixture.py), [`tests/test_analysis.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/tests/test_analysis.py), [`tests/test_broken_gpu.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/tests/test_broken_gpu.py), [`tests/test_cli.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/tests/test_cli.py), [`tests/test_diffusion_loss.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/tests/test_diffusion_loss.py), [`tests/test_e2e_tiny.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/tests/test_e2e_tiny.py), [`tests/test_figure_export.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/tests/test_figure_export.py) …

- [`tests/conftest.py:100`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/tests/conftest.py#L100) → [`src/sdrl/util.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/util.py)
- [`tests/conftest.py:102`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/tests/conftest.py#L102) → [`src/sdrl/data.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/data.py)
- [`tests/conftest.py:127`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/tests/conftest.py#L127) → [`src/sdrl/grid.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/grid.py)
- [`tests/test_cli.py:14`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/tests/test_cli.py#L14) → [`src/sdrl/cli.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/cli.py)
- [`tests/test_cli.py:29`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/tests/test_cli.py#L29) → [`src/sdrl/data.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/data.py)
- [`tests/test_cli.py:30`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/tests/test_cli.py#L30) → [`src/sdrl/grid.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/grid.py)

## 10 · Maintenance review

1 reference cycles (strongly connected groups) · 0 byte-identical file groups of at least 1 KiB.

- Cycle · [`src/sdrl/analysis.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/analysis.py), [`src/sdrl/grid.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/grid.py), [`src/sdrl/paperdata.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/paperdata.py), [`src/sdrl/postreg.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/postreg.py), [`src/sdrl/status.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/status.py), [`src/sdrl/v03.py`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/v03.py) …

Of 929 named Python and JS/TS functions, 17 exceed 80 lines and 65 score above 15. The heuristic adds conditionals, loops, exception branches and logical expressions to a starting value of one.

- Length · [`text:521`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/paperdata.py#L521) (176) · [`task_model:203`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/status.py#L203) (156) · [`_run_queue:948`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/grid.py#L948) (152)
- Branch score · [`task_model:203`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/status.py#L203) (80) · [`text:1505`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/v10.py#L1505) (67) · [`text:521`](https://github.com/33modeling/sft-diffusion-rl/blob/2c46138f8552cc42f3a23cfecd11fe7bd6184742/src/sdrl/paperdata.py#L521) (62)
