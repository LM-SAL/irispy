# Agent notes

Conventions you cannot read off the code. Install, test and docs commands live in `README.rst`, `tox.ini` and `pytest.ini`; the last section holds the rules for this repository.

## Lean changes

- Make the smallest change that fully solves the task: every caller, test and doc it touches, and nothing nobody asked for (options, abstractions, code "for later").
- Reuse before writing: search this package first, then its installed dependencies. A fix that belongs in a library upstream is proposed there, and the pull request says so.
- Deleting code beats adding it; code you move keeps its validation and error handling.
- Comments give the why in one line.

## Before a commit

- `prek run --files <changed files>` (or `pre-commit` with the same arguments) and the tests of every subpackage you touched pass.
- A bug fix comes with a test that fails before the fix and passes after it.
- A new public function or option comes with at least one test.

## Tests

- Tests live beside their code in `<subpackage>/tests/test_*.py` and test behavior users see.
- Every warning is an error. Fix the cause of a new warning; when the warning is expected, filter it at the narrowest scope, with a comment saying why: on the test (`@pytest.mark.filterwarnings("ignore:<message>:<Category>")`), on its file (`pytestmark = pytest.mark.filterwarnings(...)`), or in `pytest.ini` when many files hit it.
- Examples in docstrings and `.rst` files run as doctests.

## Docs

- Docstrings and docs are as short as the reader needs: a summary line, the parameters, and the behavior the code does not show. They say what the code does and what the user needs; how it works something out, where a rule came from, why a dependency exists and what is planned go in code comments or the pull request.
- The docs build is nitpicky and fails on warnings. Single backticks make a cross-reference that must resolve (`int`, `astropy.units.Quantity`, a public object of this package); parameter names, literals and file names take double backticks.

## Commits and pull requests

- Branch from `main`, and keep the branch current by rebasing on `main`, then `git push --force-with-lease`.
- Each commit is one focused piece of work.
- Commit and pull request titles are one sentence in the imperative that says what changed and, when it is not obvious, why: `Pass only the fitted samples to np.spacing in the float32 rounding test, as it warns about NaN on Windows`.
- A change users can see gets a towncrier fragment, with a type from `changelog/README.rst`: one or two full sentences for users. Its number is the pull request's, so it is added once the pull request is open.

## Before a pull request

- Review your own diff: every caller of a changed function still works, the tests asked for above exist, and the diff holds no debug output, personal paths or unrelated changes.
- Open the pull request when the branch is ready to merge: the checks before a commit and the whole test run pass locally.
- The description has four headed parts:
  - **What changed**
  - **Why**, linking the issue or pull request when one exists
  - **How it was verified**: the commands run and their results
  - **Needs a person**: each item from the list below that the change touches, or "none"
- Then watch CI, and reproduce a failed job locally with the same `tox -e <job>`.

## A person decides

An agent proposes these and lists them under **Needs a person**; a person makes the call:

- default values, scientific constants, thresholds and line lists, each with a citation or a data file
- physics or algorithm choices
- public API: names, signatures and return values of public functions
- names and formats of files written to disk, which people's analysis code reads
- dependency versions in `pyproject.toml`
- anything that deletes or overwrites data
- releases: tags, publishing and release metadata

## irispy

- `irispy` is the import package; the distribution is `irispy-lmsal`. `irispy/_version.py`, `docs/api/` and `docs/generated/` are generated.
- The remote is GitHub (`gh`), and pull requests are squash-merged. Fragments are `changelog/<PR>.<type>.rst`, with a counter for several of one type (`123.feature.1.rst`); a pull request without one gets the `No Changelog Entry Needed` label.
- A pull request that changes only the text of the docs has `[ci skip]` at the start of its title and the `No Changelog Entry Needed` label. A change to an example's code keeps its CI.
- Handle only real Level 2 data: guards, fixtures and code paths cover files that occur in the archive.
- Slicing and indexing behave like plain `ndcube`.
- A cleaning or analysis step is a function that returns a new cube, in the module for its topic, such as `irispy/dust.py`. A cube method is only for what needs the class.
- What only calls astropy, ndcube or sunpy is a recipe in the docs. Quick-look and GUI tools belong in glue-solar.
- A procedure that has not been validated is a gallery example on data that shows its effect, not a function.
- Before 1.0.0, public API changes break outright: remove or rename, with a `breaking` fragment that says how to migrate, and no aliases or deprecation warnings. From 1.0.0, deprecate in a minor version first where a warning is possible, with a `deprecation` fragment that says how to migrate, and make the breaking change only in a new major version. The public API is defined in `docs/reference/index.rst`.
- Tests cover the workflows irispy supports; an unsupported one gets no xfail test. Pickling a cube is unsupported: pass arrays across process boundaries. ASDF is the planned save format.
- Test agreement with SolarSoft using saved IDL output so the tests can run without IDL. For new comparisons, store the output, its generator (`make_idl_references.pro`) and an `overview.txt` describing the inputs together in a subfolder of `irispy/data/test/`.
- Mark data downloads `@pytest.mark.remote_data` and other network tests `@pytest.mark.online`. Visual output is tested with the `figure_test` helper.
- Examples use irispy's cube classes. A change to an example, or to code an example calls, runs the gallery before and after and compares every figure. The figure hash library is made on Linux by CircleCI, so figure tests fail on macOS; that is not a bug.
- Docs prose is in short paragraphs, each placed where a reader would look for it. A new point gets its own entry rather than a longer existing one.
- Terms have one spelling: Level 2, slit-jaw, spectral window, sit-and-stare, OBS ID (the keyword is `OBSID`), Å, arcsec, DN, co-align, field of view, NaN, cutout, dataset, wavelength axis, SolarSoft.
- Use “pixel” for one element of a cube and “spectrum” for the intensities across wavelengths at one position and time. Both the spectrograph and the slit-jaw imager take exposures. A frame is one slit-jaw image. Use “passband” for IRIS, “channel” for AIA and “uncertainty” for measurements and fitted parameters.
- Gallery examples say "we" in the present tense, docs pages say "you", and docstrings and comments name no person.
