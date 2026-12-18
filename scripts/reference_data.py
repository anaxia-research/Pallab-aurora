"""Reference 1s ionisation energies (eV) used for comparison.

EXP holds gas-phase values measured by X-ray photoelectron spectroscopy:
  N 1s pyridine: Bakke, Chen and Jolly, J. Electron Spectrosc. Relat. Phenom. 20, 333 (1980).
  N 1s and C 1s of pyrimidine and pyrazine: XPS values of Alvarez Ruiz, Coreno and Kivimaki
    quoted in Vall-llosera et al., J. Chem. Phys. 128, 044316 (2008), Tables I and II (uncertainty 0.2 eV).
  C 1s pyridine, site resolved: Mendolicchio et al., J. Chem. Phys. 151, 124105 (2019), 0-0 lines.
EXP_EELS holds values quoted in the same compilation that come from electron-energy-loss
(absorption-edge) studies rather than photoelectron spectra: pyridazine from Hannay et al.,
J. Chem. Phys. 110, 5600 (1999); 1,3,5-triazine from Apen et al., J. Phys. Chem. 97, 6859 (1993).
They are shown for completeness and are not used in any error statistics.
"""
EXP = {
    ('pyridine', 'N1'): 404.9,
    ('pyrimidine', 'N1'): 405.2,
    ('pyrazine', 'N1'): 405.6,
    ('pyridine', 'C2'): 291.17,
    ('pyridine', 'C3'): 290.51,
    ('pyridine', 'C4'): 290.81,
    ('pyrimidine', 'C2'): 292.4,
    ('pyrimidine', 'C4'): 292.0,
    ('pyrimidine', 'C5'): 291.1,
    ('pyrazine', 'C2'): 291.7,
}
EXP_EELS = {
    ('pyridazine', 'N1'): 404.88,
    ('pyridazine', 'C3'): 291.4,
    ('pyridazine', 'C4'): 290.7,
    ('triazine', 'N1'): 404.9,
    ('triazine', 'C2'): 290.6,
}
# Delta-KS N 1s values (BE88 exchange, PD86 correlation, +0.3 eV relativistic) printed next to the data in
# Vall-llosera et al. (2008), Table I.
VALLLLOSERA_DKS_N = {'pyridine': 404.47, 'pyrimidine': 404.96, 'pyridazine': 405.44,
                     'pyrazine': 405.20, 'triazine': 405.50}
# Relativistic Dirac-Hartree-Fock Delta-SCF (Bagus et al., J. Chem. Phys. 162, 084111 (2025) for
# pyridine; J. Chem. Phys. 164, 114703 (2026), Table I, for pyrimidine and pyrazine; carbon sites of
# pyrimidine assigned by their energy order).
BAGUS_DHF = {
    ('pyridine', 'N1'): 404.48, ('pyridine', 'C3'): 290.68, ('pyridine', 'C4'): 291.21,
    ('pyridine', 'C2'): 291.59,
    ('pyrimidine', 'N1'): 404.9, ('pyrimidine', 'C5'): 291.0, ('pyrimidine', 'C4'): 292.5,
    ('pyrimidine', 'C2'): 292.9,
    ('pyrazine', 'N1'): 405.4, ('pyrazine', 'C2'): 291.9,
}
BAGUS_DHF_PYRIDINE = {s: v for (m, s), v in BAGUS_DHF.items() if m == 'pyridine'}
# Thin film of pyridine (Bagus et al. 2025): N 1s 400.18 eV, C 1s main peak 286.27 eV, separation 113.91 eV
FILM_PYRIDINE_N_MINUS_C = 113.91
# Gaussian width (FWHM, eV) Bagus et al. (2026) used to compare theory with the film spectra
FILM_GAUSSIAN_FWHM = 1.2
