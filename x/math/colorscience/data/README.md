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
