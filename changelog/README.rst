=========
Changelog
=========

.. note::

    This README was adapted from the pytest changelog readme under the terms of the MIT license.

This directory contains "news fragments": short files of **ReST**-formatted text that is added to the next ``CHANGELOG``.

Users read the ``CHANGELOG``, so write this description for them and do not describe internal changes that are only relevant to the developers.

Use full sentences with correct case and punctuation, for example:

.. code-block:: rst

    Added ``irispy.utils.moments.average_window``, which averages a spectrogram cube over a wavelength window.

Name APIs as ``double-backtick`` literals, not Sphinx links, so that an entry still builds after the API it names is removed.
Describe only what changed for users since the last release: a fix or change to something not yet released belongs in the fragment that added it, ``breaking`` and ``removal`` are only for released APIs, and tests, CI and other changes users never see need no entry.

Name each file ``<PULL REQUEST>.<TYPE>[.<COUNTER>].rst``, where ``<PULL REQUEST>`` is a pull request number, ``<COUNTER>`` is an optional number if a pull request needs several entries of the same type, and ``<TYPE>`` is one of:

* ``breaking``: A change that requires users to change code and is not backwards compatible. (Not to be used for removal of deprecated features.)
* ``feature``: New user-facing features and any new behavior.
* ``bugfix``: A fix for a reported bug.
* ``doc``: Documentation addition or improvement, like rewording an entire section or adding missing docs.
* ``deprecation``: Feature deprecation.
* ``removal``: Feature removal.
* ``trivial``: A packaging change users can see, such as the package metadata or the files in the wheel.

For example: ``123.feature.rst``, ``456.bugfix.rst``.

If you are unsure which type to use, ask in your pull request.

The ``towncrier`` tool automatically reflows your text, so it works best if you stick to a single paragraph, but multiple sentences are OK.
To preview how your change looks in the final release notes, install ``towncrier`` and run ``towncrier build --draft``.
