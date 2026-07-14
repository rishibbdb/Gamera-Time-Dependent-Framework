"""
Shared pulsar spin-down physics for leptonic PWN SED modeling.

Physics ported 1:1 from the original `Leptons` base class /
`pwn_emission_twozone` in clean_model.py (approach 1) -- this file only
changes how the physics is packaged, not any of the math, unit
conventions, or GAMERA call sequence.
"""
import numpy as np
import gappa as gp
from scipy.io import readsav
import rad_field_richard_tuffs.RADIATION_To_GAMERA as RADIATION_To_GAMERA

# approach 1 defines its own yr_to_sec rather than using gp.yr_to_sec --
# matched exactly here so calculate_t0/calculate_true_age give identical
# numbers to approach 1, not numbers that drift if GAMERA's constant
# differs even slightly.
yr_to_sec = 365.25 * 24 * 3600
sec_to_yr = 1.0 / yr_to_sec


class PulsarSpinDown:
    """
    Vacuum dipole spin-down history: luminosity(t) and B-field(t), t in
    YEARS throughout. Matches approach 1's convention exactly: the
    resulting t/twindow values are passed to GAMERA's SetAge/SetLuminosity
    as-is, with no further seconds conversion. This is not a unit bug
    introduced here -- it mirrors pwn_emission_twozone precisely.
    """

    def __init__(self, known_properties: dict, b_now: float, P0: float, theta: float):
        self.longi = float(known_properties["longi"])
        self.lati = float(known_properties["lati"])
        self.distance = float(known_properties["distance"])

        self.e_dot = float(known_properties["e_dot"])
        self.char_age = float(known_properties["char_age"])
        self.P = float(known_properties["P"])
        self.P_dot = float(known_properties["P_dot"])
        self.br_ind = float(known_properties["br_ind"])
        self.ebreak = known_properties.get("ebreak")
        self.alpha0 = known_properties.get("alpha0")

        self.b_now = b_now
        self.P0 = P0
        self.theta = theta

        self._rad_fields_cache = None

    def load_rad_fields(self, tuffs_isrf_file: str):
        if self._rad_fields_cache is None:
            earth_from_gc = 8.5e3  # pc
            fa = gp.Astro()
            coord = fa.GetCartesian([self.longi, self.lati, self.distance], [0, earth_from_gc, 0])
            distance_from_gc = np.sqrt(coord[0] ** 2 + coord[1] ** 2)
            cord_z = abs(coord[2])
            self._rad_fields_cache = RADIATION_To_GAMERA.get_radiation_field(
                readsav(tuffs_isrf_file), distance_from_gc, cord_z
            )
        return self._rad_fields_cache

    def calculate_t0(self):
        return (self.P0 ** (self.br_ind - 1) * self.P ** (2 - self.br_ind)
                / ((self.br_ind - 1) * self.P_dot)) * sec_to_yr

    def calculate_true_age(self):
        return ((self.P / ((self.br_ind - 1) * self.P_dot))
                * (1 - (self.P0 / self.P) ** (self.br_ind - 1))) * sec_to_yr

    def calculate_br_ind_power_factor(self):
        return (self.br_ind + 1) / (self.br_ind - 1)

    def calculate_l0(self):
        return self.e_dot * (1 + self.calculate_true_age() / self.calculate_t0()) ** self.calculate_br_ind_power_factor()

    def calculate_b0(self):
        return self.b_now * (1 + (self.calculate_true_age() / self.calculate_t0()) ** 0.5)

    def luminosity(self, t_yr):
        return self.theta * self.calculate_l0() / (
            (1 + t_yr / self.calculate_t0()) ** self.calculate_br_ind_power_factor()
        )

    def bfield(self, t_yr):
        return self.calculate_b0() / (1 + (t_yr / self.calculate_t0()) ** 0.5)


def injection_spectrum_pwn(e_erg, alpha, ecut_log10_tev):
    """
    Exponential-cutoff power-law electron injection spectrum, in erg.
    Normalized to 1 erg/s total (fp.SetLuminosity supplies the absolute
    scale). This normalization was present in approach 1's
    Leptons.injection_spectrum_pwn -- omitting it (as the prior version
    of this file did) silently changes the absolute flux of every SED.
    """
    ecut = np.power(10, ecut_log10_tev) * gp.TeV_to_erg
    e0 = 1.0 * gp.TeV_to_erg
    pwl = (e_erg / e0) ** -alpha
    spec = pwl * np.exp(-e_erg / ecut)

    fu = gp.Utils()
    norm = fu.Integrate(list(zip(e_erg, e_erg * spec)))
    spec = spec / norm
    return list(zip(e_erg, spec))