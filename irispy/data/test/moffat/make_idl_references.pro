; Creates the IDL reference table for the Moffat test in irispy/utils/tests/test_fitting.py (see overview.txt).
; Needs SolarSoft with this path:
;   !path = expand_path('+~/ssw/iris/idl') + ':' + expand_path('+~/ssw/gen/idl') + ':' + !path
; Run it in the directory holding iris_l2_20130902_182935_4000005156_raster_t000_r00000_moffat_test.fits.

; The shortest string that reads back as the same double, which is how astropy writes floats.
function shortest, value
  compile_opt idl2
  ; A double has up to 17 significant digits, which for a width below 0.1 A are more than 17 decimals.
  for n = 1, 20 do begin
    s = string(double(value), format='(F0.' + strtrim(n, 2) + ')')
    if double(s) eq double(value) then return, s
  endfor
end

pro make_idl_references
  compile_opt idl2
  file = 'iris_l2_20130902_182935_4000005156_raster_t000_r00000_moffat_test.fits'
  ; readfits applies BSCALE and BZERO: (wavelength, slit row) in DN.
  spec = readfits(file, hdr, exten_no=1, /silent)
  wave = fxpar(hdr, 'CRVAL1') + (dindgen(fxpar(hdr, 'NAXIS1')) + 1d - fxpar(hdr, 'CRPIX1')) * fxpar(hdr, 'CDELT1')
  openw, lun, 'iris_mpfitpeak_moffat.ecsv', /get_lun
  printf, lun, format='(A)', [ $
    '# %ECSV 1.0', '# ---', '# datatype:', $
    '# - {name: row, datatype: int64}', $
    '# - {name: amplitude, datatype: float64}', $
    '# - {name: center, unit: Angstrom, datatype: float64}', $
    '# - {name: gamma, unit: Angstrom, datatype: float64}', $
    '# - {name: alpha, datatype: float64}', $
    '# - {name: background, datatype: float64}', $
    '# - {name: chisq, datatype: float64}', $
    '# - {name: status, datatype: int64}', $
    '# meta: !!omap', '# - comments:', $
    "#   - 'iris_mpfitpeak(wavelength, spectrum, a, /moffat, nterms=5, bestnorm=chisq, status=status) (IDL 9.3,'", $
    "#   - 'SSW 2026-11-18) on each slit row of " + file + ":'", $
    "#   - 'a[0] to a[4] as amplitude, center, gamma, alpha and background, amplitude and background in DN.'", $
    '# schema: astropy-2.0', 'row amplitude center gamma alpha background chisq status']
  for row = 0, (size(spec, /dimensions))[1] - 1 do begin
    ; Unweighted, from the routine's own starting values.
    yfit = iris_mpfitpeak(wave, double(spec[*, row]), a, /moffat, nterms=5, bestnorm=chisq, status=status, /quiet)
    printf, lun, row, shortest(a[0]), shortest(a[1]), shortest(a[2]), shortest(a[3]), shortest(a[4]), $
      shortest(chisq), status, format='(I0, 6(" ", A), " ", I0)'
  endfor
  free_lun, lun
end
