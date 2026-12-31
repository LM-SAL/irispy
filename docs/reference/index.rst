.. _irispy_api:

*************
API Reference
*************

.. toctree::
   :maxdepth: 2

   io
   net
   meta
   sji
   spectrograph
   mosaic
   analysis
   obsid
   sample

What can change between versions
================================

From version 1.0.0, ``irispy`` follows `semantic versioning <https://semver.org/>`__.
The public API is everything that this reference describes, and the metadata keys that the tutorial or the gallery uses.
A change that breaks code that uses the public API is made only in a new major version, such as 2.0.0.
Where possible, an earlier minor version warns you when your code uses what will change.
The :ref:`changelog <irispy_changelog>` says how to update your code.

A new minor version, such as 1.1.0, can need newer versions of Python and other packages.
Attributes and methods that ``irispy`` inherits from ``ndcube``, such as ``axis_world_coords``, can change with the version of ``ndcube``.
A bug fix or new calibration data can change calculated values in any version, and the changelog then says which ones.

Everything else can change in any version, for example names that start with an underscore, ``irispy.data.test``, other metadata keys and the text of errors and warnings.
