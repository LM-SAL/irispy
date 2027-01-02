**************************
Contributing to ``irispy``
**************************

You can contribute to ``irispy`` by suggesting changes, reporting bugs, writing code or reviewing pull requests.

Suggestions and bug reports
===========================

Open an issue on our `issue tracker`_ to suggest a change or report a bug.
For a bug, include a short example we can run, what you expected and what happened.
If you are unsure whether you found a bug, email ``nabil.freij@gmail.com``.

Contributing code
=================

Before starting a large change, check the `issue tracker`_ for related work and discuss your plans there.

These guides can help you get started with `git`_ and `GitHub`_.

* `SunPy Newcomers Guide`_
* `GitHub guide`_
* `git guide`_

Follow the SunPy guides using the ``irispy`` repository.
For more detail, see the `sunpy Developers Guide`_.

To contribute code, you first need to install the development version of ``irispy``.
To find out how, see :ref:`irispy-dev-install`.

Use US English in documentation, comments, and internal names.
Cite scientific references using the :doc:`bibliography` roles so they link to the bibliography.

Running the tests
=================

``pytest`` runs the tests that need no network and the doctests of the documentation, and treats warnings as errors.
``pytest --remote-data=any`` also runs the tests that download data.

Some tests compare irispy with saved SolarSoft results.
To compare Mg II features and nonthermal velocities with a local IDL installation, install SolarSoft's IRIS and Hinode/EIS packages and set ``idl_home`` and ``ssw_home`` under ``[hissw]`` in ``~/.hissw/hisswrc``.
Run ``pytest -k live_idl`` for just these comparisons.
Each test has a 180-second timeout and skips if IDL is unavailable.

To test an installed copy as CI does, run ``tox -e py315`` for Python 3.15, or use ``py313`` or ``py314`` for Python 3.13 or 3.14.
With the ``tox-uv`` plugin installed, ``tox -e py313-oldestdeps`` tests the minimum versions of irispy's direct dependencies on Python 3.13.

Figure tests
------------

The tests decorated with ``figure_test`` (in ``irispy.tests.helpers``) render a Matplotlib figure and compare its hash with the library in ``irispy/tests/``.
``pytest.ini`` deselects them by default with ``-m "not mpl_image_compare"``.
The Linux ``py313-figure`` tox environment generates ``figure_hashes_mpl_3112_ft_2143_astropy_803.json``.
It pins Matplotlib 3.11.2 (which bundles FreeType 2.14.3) and astropy 8.0.3 because the hashes depend on these versions and the platform.
The same versions on macOS or Windows render slightly differently and fail the hash comparison, so compare figures on Linux or read the image comparison page that CircleCI makes.

CircleCI runs ``py313-figure`` on pull requests.
A status check from the Giles bot links to the comparison page, which shows the baseline, the new figure and their difference for every failure.
On ``main`` CircleCI also uploads the new figures and the hash library to the public repository `LM-SAL/figure-test-images <https://github.com/LM-SAL/figure-test-images>`__.
The tox environment downloads the baseline images from there, so you can run it without any secret.

To run the figure tests on Linux:

.. code-block:: bash

    $ tox -e py313-figure

The run downloads the remote data the figure tests use and writes the comparison page to ``.tmp/py313-figure/figure_test_images/fig_comparison.html``.
After an intended change to a figure, regenerate the library in that environment and commit it:

.. code-block:: bash

    $ tox -e py313-figure -- --mpl-generate-hash-library=$PWD/irispy/tests/figure_hashes_mpl_3112_ft_2143_astropy_803.json

Releasing
=========

To make a release, tag a commit on ``main``. CI then builds and publishes it.

#. Preview the changelog with ``towncrier build --draft --version X.Y.Z``.
   Then run ``towncrier build --version X.Y.Z``, which moves the fragments into ``CHANGELOG.rst``, and merge that change through a pull request.
#. Tag the merge commit ``vX.Y.Z`` (``vX.Y.ZbN`` or ``vX.Y.ZrcN`` for a pre-release) and push the tag.
   Do not tag a post-release such as ``v0.9.1post1``: the CI workflow ignores ``*dev*``, ``*pre*`` and ``*post*`` tags, so nothing would reach PyPI.
   To fix something after a release, even in the documentation, make a new patch release.
#. The tag starts the CI workflow, which runs the tests and builds the documentation.
   Its ``build_dists`` job builds the sdist and the wheel and tests the installed wheel.
   The ``publish`` job then uploads both to PyPI through the ``pypi`` environment with trusted publishing.
   Watch the run and check the release on `PyPI <https://pypi.org/project/irispy-lmsal/>`__.
#. Publish a GitHub release from the tag, with the changelog section as its notes.
   The Zenodo integration archives it under the concept DOI `10.5281/zenodo.10443678 <https://doi.org/10.5281/zenodo.10443678>`__.
   Check that the new version appears with the right version number and authors.
#. Read the Docs builds the tag automatically.
   Check that the new version is active, that ``stable`` points to it and that the changelog page shows the release.
#. The conda-forge bot opens a pull request on the ``irispy-lmsal`` feedstock once the release is on PyPI.
   Before merging it, check the recipe's run requirements and minimum Python version against ``dependencies`` and ``requires-python`` in ``pyproject.toml``.

.. _issue tracker: https://github.com/LM-SAL/irispy/issues
.. _SunPy Newcomers Guide: http://docs.sunpy.org/en/latest/dev_guide/newcomers.html
.. _GitHub: https://github.com/
.. _git: https://git-scm.com/
.. _GitHub guide: https://github.com/git-guides
.. _git guide: https://git-scm.com/book/en/v2/Getting-Started-Git-Basics
.. _sunpy Developers Guide: http://docs.sunpy.org/en/latest/dev_guide
.. _SunPy chat room: https://app.element.io/#/room/#sunpy:openastronomy.org
