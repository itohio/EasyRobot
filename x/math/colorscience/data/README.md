# Data files

## CIE_xyz_1964_10deg.csv

The CIE 1964 colour-matching functions (x̄₁₀, ȳ₁₀, z̄₁₀), 10 degree observer, 1 nm steps, 360-830 nm.

- Source: CIE dataset DOI [10.25039/CIE.DS.sqksu2n5](https://doi.org/10.25039/CIE.DS.sqksu2n5), file
  https://files.cie.co.at/Publications-datasets/CIE_xyz_1964_10deg.csv (original source: ISO/CIE 11664-1:2019, Table 2).
- Fetched 2026-12-25 (10:56 UTC). The CIE file has md5 `6140e032f9326d88c5a0959b29b4d8f3` and sha256
  `1b27fd4e8ca1167b47c3a6aee3aafe56abc57eae51fa20032cb83704224a27dc`, as its metadata states
  (https://files.cie.co.at/Publications-datasets/CIE_xyz_1964_10deg.csv_metadata.json).
- Licence: Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/), as the
  metadata states. Copyright: CIE 2019, International Commission on Illumination (CIE), Vienna, AT.
- Changes: none to the values. The CIE file uses CRLF line endings; this copy uses LF (checked: identical after removing the CRs).
- z̄₁₀ is defined by the CIE for 360-559 nm only: the CIE file writes `NaN` for 560-830 nm (271 rows) and its metadata says
  `"wavelength_last": 559` for `zbar_10(lambda)` and `"extrapolationMethod": "zero"`. The loader reads those `NaN` as 0 (`data_loader.go`).

Because of ShareAlike, this file stays under CC BY-SA 4.0 (see [THIRD_PARTY_NOTICES.md](../../../../THIRD_PARTY_NOTICES.md)).

## CIE_xyz_1931_2deg.csv

The CIE 1931 colour-matching functions (x̄, ȳ, z̄), 2 degree observer, 1 nm steps, 360-830 nm.

- Source: CIE dataset DOI [10.25039/CIE.DS.xvudnb9b](https://doi.org/10.25039/CIE.DS.xvudnb9b), file
  https://files.cie.co.at/Publications-datasets/CIE_xyz_1931_2deg.csv (original source: CIE 018:2019, Table 6).
- Licence: Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/), as the
  dataset's metadata states. Copyright: CIE 2019, International Commission on Illumination (CIE), Vienna, AT.
- Changes: none to the values. The CIE file uses CRLF line endings; this copy uses LF and has one empty line at the end (checked: the rows are identical).

Because of ShareAlike, this file stays under CC BY-SA 4.0 (see [THIRD_PARTY_NOTICES.md](../../../../THIRD_PARTY_NOTICES.md)).

## CIE_std_illum_A_1nm.csv

The CIE standard illuminant A, relative spectral power, 1 nm steps, 300-830 nm.

- Source: CIE dataset DOI [10.25039/CIE.DS.8jsxjrsn](https://doi.org/10.25039/CIE.DS.8jsxjrsn), file
  https://files.cie.co.at/Publications-datasets/CIE_std_illum_A_1nm.csv (original source: CIE 015:2018, equation 4.1; the dataset's v2 metadata names ISO/CIE 11664-2:2022, Table A.1).
- Licence: Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/), as the
  dataset's metadata states. Copyright: CIE 2018, International Commission on Illumination (CIE), Vienna, AT.
- Changes: none to the values. The CIE file uses CRLF line endings; this copy uses LF and has one empty line at the end (checked: the rows are identical).

Because of ShareAlike, this file stays under CC BY-SA 4.0 (see [THIRD_PARTY_NOTICES.md](../../../../THIRD_PARTY_NOTICES.md)).

## CIE_std_illum_D50.csv

The CIE standard illuminant D50, relative spectral power, 1 nm steps, 300-830 nm.

- Source: CIE dataset DOI [10.25039/CIE.DS.etgmuqt5](https://doi.org/10.25039/CIE.DS.etgmuqt5), file
  https://files.cie.co.at/Publications-datasets/CIE_std_illum_D50.csv (original source: ISO/CIE 11664-2:2022, Table B.1).
- Licence: Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/), as the
  dataset's metadata states. Copyright: CIE 2022, International Commission on Illumination (CIE), Vienna, AT.
- Changes: the CIE file uses CRLF line endings; this copy uses LF and has one empty line at the end. One value differs from the CIE file: at 453 nm this copy has 87.2567 and the CIE file has 88.2567. A correction is asked separately.

Because of ShareAlike, this file stays under CC BY-SA 4.0 (see [THIRD_PARTY_NOTICES.md](../../../../THIRD_PARTY_NOTICES.md)).

## CIE_std_illum_D65.csv

The CIE standard illuminant D65, relative spectral power, 1 nm steps, 300-830 nm.

- Source: CIE dataset DOI [10.25039/CIE.DS.hjfjmt59](https://doi.org/10.25039/CIE.DS.hjfjmt59), file
  https://files.cie.co.at/Publications-datasets/CIE_std_illum_D65.csv (original source: ISO/CIE 11664-2:2022, Table B.1).
- Licence: Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/), as the
  dataset's metadata states. Copyright: CIE 2019, International Commission on Illumination (CIE), Vienna, AT.
- Changes: none to the values. The CIE file uses CRLF line endings; this copy uses LF and has one empty line at the end (checked: the rows are identical).

Because of ShareAlike, this file stays under CC BY-SA 4.0 (see [THIRD_PARTY_NOTICES.md](../../../../THIRD_PARTY_NOTICES.md)).
