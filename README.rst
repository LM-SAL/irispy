======
irispy
======

``irispy`` is a library that provides the tools to read in and analyze data from the Interface Region Imaging Spectrograph (IRIS).

.. image:: https://raw.githubusercontent.com/LM-SAL/irispy/refs/heads/main/iris_full.jpg
  :width: 400
  :align: center
  :alt: Image of the IRIS spacecraft

IRIS is a NASA-funded Small Explorer that uses a high-frame-rate ultraviolet imaging spectrometer to observe the Sun.
For more information, see the instrument paper, which is available `online for free <https://www.lmsal.com/iris_science/doc?cmd=dcur&proj_num=IS0196&file_type=pdf>`__.

`The data is publicly available <https://iris.lmsal.com/data.html>`__.

Install it with ``pip install irispy-lmsal`` or ``conda install -c conda-forge irispy-lmsal``.
This example reads a folder with the files of one observation and plots its 1330 Å slit-jaw images:

.. code-block:: python

    import astropy.units as u
    from irispy.io import read_observation

    obs = read_observation("20211001_060925_3683602040")
    raster = obs["raster"]
    sji = obs["SJI_1330"]
    sji.plot(clip_interval=(1, 99.5) * u.percent)

`Documentation is hosted on Read the Docs <https://irispy.readthedocs.io/en/stable/>`__.

.. warning::

    The package name on PyPI and conda-forge is ``irispy-lmsal``, to avoid name clashes with other packages.
    The package is imported as ``irispy`` and is referred to as ``irispy`` in the documentation.

Citing irispy
-------------

If you use ``irispy`` in your work, cite the Zenodo record of the version you used.
Every release is archived on Zenodo, and `10.5281/zenodo.10443678 <https://doi.org/10.5281/zenodo.10443678>`__ resolves to the latest version and lists all of them.

Usage of Generative AI
----------------------

We expect authentic engagement in our community.
Be wary of posting output from large language models or similar generative AI as comments on GitHub or any other platform, as such comments tend to be formulaic and low‑quality content.
**Do not post the output from Large Language Models or similar generative AI as code, issues or comments on GitHub or any other platform.**
If you use generative AI tools as an aid in developing code or documentation changes, ensure that you fully understand the proposed changes and can explain why they are the correct approach and an improvement to the current state.
For more information see our documentation on fair and appropriate `AI usage <https://docs.sunpy.org/en/latest/dev_guide/contents/ai_usage.html>`__.

Contributing
------------

We love contributions! irispy is open source, built on open source, and we'd love to have you hang out in our community.

**Imposter syndrome disclaimer**: We want your help. No, really.

There may be a little voice inside your head that is telling you that you're not ready to be an open source contributor; that your skills aren't nearly good enough to contribute.
What could you possibly offer a project like this one?

We assure you - the little voice in your head is wrong.
If you can write code at all, you can contribute code to open source.
Contributing to open source projects is a fantastic way to advance one's coding skills.
Writing perfect code isn't the measure of a good developer (that would disqualify all of us!); it's trying to create something, making mistakes, and learning from those mistakes.
That's how we all improve, and we are happy to help others learn.

Being an open source contributor doesn't just mean writing code, either.
You can help out by writing documentation, tests, or even giving feedback about the project (and yes - that includes giving feedback about the contribution process).
Some of these contributions may be the most valuable to the project as a whole, because you're coming to the project with fresh eyes, so you can see the errors and assumptions that seasoned contributors have glossed over.

Note: This disclaimer was originally written by
`Adrienne Lowe <https://github.com/adriennefriend>`__ for a
`PyCon talk <https://www.youtube.com/watch?v=6Uj746j9Heo>`__, and was adapted by
irispy-lmsal based on its use in the README file for the
`MetPy project <https://github.com/Unidata/MetPy>`__.
