.. _irispy-line-catalog:

**************************
IRIS spectral line catalog
**************************

``irispy`` includes a catalog of the atomic lines in the three IRIS spectrograph passbands, taken from the NIST Atomic Spectra Database and CHIANTI.
For lines in CHIANTI, it also gives the predicted strength in a few reference solar atmospheres.
Query it with `irispy.lines.get_lines`.

These are the five strongest predicted FUV2 lines in the quiet Sun with coronal abundances:

.. code-block:: python

    >>> import astropy.units as u
    >>> from irispy.lines import get_lines

    >>> fuv2 = get_lines([1389, 1407] * u.angstrom, region="quiet_sun", abundance="coronal")
    >>> for line in fuv2[:5]:
    ...     print(f"{line['ion']:6} {line['wavelength'].value:8.2f} {line['strength_quiet_sun_coronal']:5.2f}  {line['wavelength_source']}")
    Si IV   1393.76  1.00  observed
    Si IV   1402.77  0.50  observed
    O IV    1401.16  0.29  ritz
    O IV    1404.81  0.08  chianti
    O IV    1399.78  0.07  chianti

Wavelengths are in vacuum.
Above 2000 Å most line lists give air wavelengths, which for Mg II are 0.82 Å (88 km/s) shorter (`Morton 2000 <https://doi.org/10.1086/317349>`__).
To find the window that holds a line, compare its wavelength with ``raster[window][0].meta.wavelength_range`` for each window.
A wavelength range can be given in any spectral unit, and both ends are included.
Without ``region`` and ``abundance``, lines come in wavelength order.
With them, lines are sorted by passband (FUV1, FUV2, then NUV) and, within each passband, from strongest to weakest.
The result then has the published lines, even weak ones.
It also has other lines from stage III and higher (at least doubly ionized atoms) with at least 2% of the strength of the strongest such line in the passband.
Pass ``min_strength=0`` to get every line. In each passband, the lines without a predicted strength come last.
``published_only=True`` returns only the :ref:`published IRIS lines <published-lines>`.
To keep one :ref:`category <line-categories>`, filter on the ``category`` column, as in ``lines[lines["category"] == "cool_metal"]``.
For several categories, use `numpy.isin`, as in ``lines[np.isin(lines["category"], ["flare", "coronal"])]``.

The :ref:`gallery example <sphx_glr_generated_gallery_how_to_06_identify_lines.py>` marks candidate lines on an observation.

Passbands
---------

The catalog covers the passbands in Table 2 of :cite:t:`depontieu2014`: FUV1 1331.7--1358.4 Å, FUV2 1389.0--1407.0 Å, and NUV 2782.7--2835.1 Å.
FUV2 data extend down to about 1380.7 Å, but lines below 1389 Å are not in the catalog.

Columns
-------

* ``wavelength`` is NIST's observed or Ritz wavelength, whichever has the smaller uncertainty, as recorded in ``wavelength_source``.
  Both are kept in ``observed_wavelength`` and ``ritz_wavelength``.
  To choose between them, an observed wavelength without an uncertainty counts as uncertain by 0.1 Å.
  NIST notes that `Ritz wavelengths are usually more accurate in the vacuum ultraviolet <https://physics.nist.gov/PhysRefData/ASD/Html/lineshelp.html>`__.
* Lines that are only in CHIANTI have ``wavelength_source="chianti"``.
  ``wavelength_is_theoretical`` marks the ones computed from theoretical energy levels, which can be less accurate: see `CHIANTI's wavelength conventions <https://db.chiantidatabase.org/o/o_4.html>`__.
  Published lines that are in neither database have the wavelength of their reference and ``wavelength_source="literature"``.
* ``lower`` and ``upper`` give the configuration, term, and J of each level.
  ``lower_energy`` and ``upper_energy`` are in cm\ :sup:`-1`.
* ``nist_intensity`` is NIST's laboratory intensity. It depends on the light source, so intensities from different sources cannot be compared.
* ``strength_<region>_<abundance>`` are the eight :ref:`predicted strengths <line-strengths>`, NaN where CHIANTI has no prediction.
* ``strength_caveat`` is set for neutral and singly ionized ions, whose strengths are rough (see :ref:`line-limitations`).
* ``log_t_max`` is the log\ :sub:`10` temperature in K at which the ion's equilibrium fraction peaks.
* ``category`` is the ion's :ref:`category <line-categories>`.
* ``reference`` is the citation key of a :ref:`published IRIS line <published-lines>`, and empty for all other lines.

The table's ``meta`` records the NIST and CHIANTI versions, the NIST queries, and the model settings used to build it.

.. _published-lines:

Published IRIS lines
--------------------

``published_only=True`` returns these lines, which the references identify in IRIS spectra.
Other lines in the catalog can also be important, such as the Si II and Fe II blends near Fe XXI in flares :cite:p:`young2015`.

======== ========== ===========================
Ion      Wavelength Reference
======== ========== ===========================
C II     1334.53    :cite:t:`depontieu2014`
C II     1335.66    :cite:t:`rathore2015`
C II     1335.71    :cite:t:`depontieu2014`
Fe XII   1349.40    :cite:t:`depontieu2014`
Cl I     1351.66    :cite:t:`itn38`
Fe XXI   1354.08    :cite:t:`depontieu2014`
C I      1354.29    :cite:t:`young2015`
Mn XVIII 1355.01    :cite:t:`depontieu2021`
O I      1355.60    :cite:t:`depontieu2014`
C I      1355.85    :cite:t:`lin2017`
Fe II    1392.82    :cite:t:`wulser2018`
Ni II    1393.33    :cite:t:`itn38`
Si IV    1393.76    :cite:t:`depontieu2014`
O IV     1399.78    :cite:t:`depontieu2014`
O IV     1401.16    :cite:t:`depontieu2014`
Si IV    1402.77    :cite:t:`depontieu2014`
O IV     1404.81    :cite:t:`polito2016`
S IV     1404.81    :cite:t:`polito2016`
S IV     1406.01    :cite:t:`polito2016`
Mg II    2791.60    :cite:t:`pereira2015`
Mg II    2796.35    :cite:t:`depontieu2014`
Mg II    2798.75    :cite:t:`pereira2015`
Mg II    2798.82    :cite:t:`pereira2015`
Ni I     2799.47    :cite:t:`wulser2018`
Mg II    2803.53    :cite:t:`depontieu2014`
======== ========== ===========================

O IV 1399.78, O IV 1404.81, and Mn XVIII are not in NIST, so their wavelengths are from CHIANTI.
Fe II 1392.82 and Ni II 1393.33 are in neither database, so their wavelengths are from the references in the table.

.. _irispy-default-rest-wavelength:

Default rest wavelength
-----------------------

For Doppler velocities, irispy uses ``cube.meta.rest_wavelength`` if the spectrum covers it.
If a crop excludes this wavelength, the default depends on which :ref:`published lines <published-lines>` remain.

* With one line, irispy uses its rest wavelength.
* For a blend spanning at most 0.1 Å, irispy uses the line with the highest :ref:`predicted quiet-Sun strength <line-strengths>` in ``strength_quiet_sun_coronal``.
  For example, the C II pair uses 1335.7079 Å even if the observed peak is closer to 1335.6626 Å.
* With no published lines, irispy uses the rest wavelength of the window.
* If the lines span more than 0.1 Å, functions that need a velocity raise `ValueError` unless you specify the reference.

`~irispy.fitting.make_fit_maps` does not use this default.
It uses the wavelength of the line that a component is named after, or ``rest_wavelength`` if you pass it.

Pass a positive, finite scalar ``rest_wavelength`` to select a line explicitly.
For example, a crop from 1393.1 to 1393.5 Å contains Ni II at 1393.33 Å.
To measure the blue wing of Si IV instead, pass ``rest_wavelength=1393.76 * u.AA``.

If you only need the intensity, use `~irispy.moments.calculate_intensity` with ``method="sum"``.
It takes a wavelength range and needs no rest wavelength.
To plot the entire wavelength range without a velocity axis, use ``plot_rgb(cube, velocity_range=None, rest_wavelength=False)``.

.. _line-strengths:

Predicted strengths
-------------------

Each strength is the optically thin intensity

.. math::

   I = \frac{1}{4\pi}\int G(T, n_e)\,\mathrm{DEM}(T)\,\mathrm{d}T,

where :math:`\mathrm{DEM}(T)=n_e n_H\,\mathrm{d}h/\mathrm{d}T` and the contribution function :math:`G` comes from `fiasco <https://fiasco.readthedocs.io>`__ with CHIANTI 11.0.2 atomic data.
Strengths are divided by the strongest stage III or higher line in the same passband and model, so Si IV 1393.76 is 1 in FUV2.

* **DEM:** CHIANTI's quiet-Sun and active-region DEMs from `Vernazza and Reeves (1978) <https://doi.org/10.1086/190539>`__, and its flare DEM from the 1973 August 9 flare of `Dere and Cook (1979) <https://doi.org/10.1086/157013>`__.
* **Density:** a constant electron pressure of :math:`n_e T = 3\times10^{15}` K cm\ :sup:`-3`.
  ``flare_1e16`` uses the flare DEM at :math:`10^{16}` K cm\ :sup:`-3`.
* **Ionization:** CHIANTI's equilibrium ionization fractions, which depend on temperature only.
  CHIANTI 11's density-dependent and charge-transfer models, which can change strong UV lines by factors of two to five :cite:p:`dufresne2024`, are not used.
* **Abundances:** ``photospheric`` is `Asplund, Amarsi, and Grevesse (2021) <https://doi.org/10.1051/0004-6361/202140445>`__.
  ``coronal`` is the same set with low first-ionization-potential elements such as Mg, Si, and Fe raised by 0.5 dex.

.. _line-limitations:

Limitations
-----------

Each region name selects a fixed reference atmosphere, which is not fitted to your observation.
Use the strengths to compare the integrated emission of lines within one passband and model. They are not peak intensities or count rates.
Before you identify a line, check it against the observed spectrum and published identifications.

* **Neutral and singly ionized ions:** the optically thin model does not work for them.
  For the quiet Sun and active regions, it predicts Mg II k to be more than 10\ :sup:`6` times stronger than the strongest NUV coronal line. For active regions, it also predicts Cr II to be stronger than Si IV.
  For this reason, ranked queries keep only the published lines of these ions by default.
  Mg II h and k and C II need optically thick radiative transfer :cite:p:`leenaarts2013,rathore_carlsson2015`, and O I 1355.6 depends on recombination and charge exchange with hydrogen :cite:p:`lin2015`.
* **Opacity and equilibrium:** Si IV can become optically thick in flares :cite:p:`kerr2019`, and dynamic plasma can be out of ionization equilibrium.
* **Density:** at :math:`10^5` K the ``flare`` model has :math:`n_e=3\times10^{10}` cm\ :sup:`-3` and ``flare_1e16`` has :math:`n_e=10^{11}` cm\ :sup:`-3`, but a flare ribbon observed with IRIS had about :math:`10^{13}` cm\ :sup:`-3`.
  A higher density changes the intensities and ratios of O IV and S IV :cite:p:`polito2016`.
* **DEMs:** they are averages from the 1970s, derived with older coronal abundances, and are least certain at low temperatures.
  The same DEM is used with both abundance sets, so the two strengths show the effect of the abundance but not the accuracy of the prediction.
* **Not modeled:** absorption, photoexcitation, sunspots, and molecular lines such as H\ :sub:`2` and CO.

.. _line-categories:

Categories
----------

A category describes an ion. It does not say where or how a particular line forms.
The temperature boundaries follow :cite:t:`tian2017,depontieu2021` and use ``log_t_max``:

* ``flare``: :math:`T_\mathrm{max} \geq 10` MK, such as Fe XXI.
* ``coronal``: :math:`0.8 \leq T_\mathrm{max} < 10` MK, such as Fe XII :cite:p:`testa2016` and Mn XVIII.
* ``transition_region``: :math:`0.02 \leq T_\mathrm{max} < 0.8` MK, such as Si IV, O IV, and S IV.
* ``chromospheric``: Mg II, C II, O I, C I, and Cl I, following their IRIS formation studies :cite:p:`leenaarts2013,rathore_carlsson2015,lin2015,lin2017,itn38`.
* ``cool_metal``: other neutral and singly ionized metals from lithium to zinc, such as Si II, Fe I, and Fe II.
  These include photospheric absorption lines and chromospheric emission, such as the blends near Fe XXI in flares :cite:p:`young2015`.

Other lines, such as laboratory lines of heavy elements, have an empty category.
