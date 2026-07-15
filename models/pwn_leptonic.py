"""
Generalized N-zone leptonic PWN model -- same physics as
pwn_emission_twozone (approach 1 / clean_model.py), generalized to any
number of zones and driven by config instead of hardcoded per-zone
classes and hardcoded parameter counts.

Everything GAMERA-facing (time grid in years, injection spectrum
normalization, zone slicing logic, electron/photon energy grids, absence
of any FastIteration/PreciseIteration toggle or solver_ebins argument)
is copied verbatim from approach 1. The only things that changed are:
fixed zone count -> config-driven zone list, and hardcoded
a,b,c,d,e,f parameter unpacking -> generic param_names iteration.
"""
import numpy as np
import gappa as gp

from models.pwn_base import PulsarSpinDown, injection_spectrum_pwn


def _log(verbose, msg):
    if verbose:
        print(msg, flush=True)


class PWNLeptonicModel:

    SHARED_PARAMS = ["b_now", "P0", "theta", "ecut", "alpha"]

    def __init__(self, config: dict):
        self.config = config
        self.known_properties = config["known_properties"]
        self.particle_bins = config.get("particle_bins", 200)
        self.zones = config["zones"]
        self.fit_parameters = config["fit_parameters"]
        self.radiation_cfg = config.get("radiation", {})
        self.tuffs_isrf_file = self.radiation_cfg.get("tuffs_isrf_file")
        self.verbose_gamera = config.get("verbose_gamera", False)
        self.time_grid_log10_max_yr = config.get("time_grid_log10_max_yr", 5)
        # approach 1's time grid: a single global np.logspace(0, 5, n) in
        # years, shared across zones within a call.
        self.time_grid_bins_fit = config.get("time_grid_bins_fit", 20000)
        self.time_grid_bins_plot = config.get("time_grid_bins_plot", 200)

        self._density = float(config["density"])
        self.param_names = list(self.SHARED_PARAMS)
        for zone in self.zones[:-1]:
            tf_param = zone.get("time_frac_param")
            if tf_param and tf_param not in self.param_names:
                self.param_names.append(tf_param)

        for name in self.param_names:
            if name not in self.fit_parameters:
                raise ValueError(f"fit_parameters config missing entry for '{name}'")

        self._values = {name: self.fit_parameters[name][0] for name in self.param_names}
        self._spin_down = None

    # ---------------- parameter handling ----------------

    def scale(self, name):
        return self.fit_parameters[name][3]

    def bounds(self, name):
        return self.fit_parameters[name][1], self.fit_parameters[name][2]

    def initial_scaled_vector(self):
        return [self.fit_parameters[name][0] * self.scale(name) for name in self.param_names]

    def bounds_scaled(self):
        lo = [self.bounds(n)[0] * self.scale(n) for n in self.param_names]
        hi = [self.bounds(n)[1] * self.scale(n) for n in self.param_names]
        return lo, hi

    def set_params_from_scaled(self, scaled_pars):
        for name, val in zip(self.param_names, scaled_pars):
            self._values[name] = val / self.scale(name)

        if self._spin_down is None:
            self._spin_down = PulsarSpinDown(
                self.known_properties,
                b_now=self._values["b_now"],
                P0=self._values["P0"],
                theta=self._values["theta"],
            )
        else:
            self._spin_down.b_now = self._values["b_now"]
            self._spin_down.P0 = self._values["P0"]
            self._spin_down.theta = self._values["theta"]

    @property
    def density(self):
        return self._density

    @property
    def ecut(self):
        return self._values["ecut"]

    @property
    def alpha(self):
        return self._values["alpha"]

    def time_frac_for_zone(self, zone):
        if "time_frac_param" in zone:
            return self._values[zone["time_frac_param"]]
        return zone["time_frac"]

    # ---------------- GAMERA machinery (== approach 1, verbatim) ----------------

    def _setup_particles(self, fp, e_sed, t_yr, twindow_yr, reverse, zone_name=""):
        v = self.verbose_gamera
        tag = f"[{zone_name}]"
        sd = self._spin_down
        lum_t = sd.luminosity(t_yr)
        bf_t = sd.bfield(t_yr)

        if reverse:
            recent_time_yr = sd.calculate_true_age() - twindow_yr
            mask = t_yr > recent_time_yr
            t_recent_yr = t_yr[mask] - recent_time_yr
            lum_recent = lum_t[mask]
            bf_recent = bf_t[mask]
            _log(v, f"{tag} reverse window: true_age={sd.calculate_true_age():.3e}yr, "
                     f"twindow={twindow_yr:.3e}yr, n_points_in_window={t_recent_yr.size} "
                     f"(sliced from global n_bins={len(t_yr)} grid)")
            if t_recent_yr[0] > 0:
                t_recent_yr = np.insert(t_recent_yr, 0, 0.0)
                lum_recent = np.insert(lum_recent, 0, sd.luminosity(recent_time_yr))
                bf_recent = np.insert(bf_recent, 0, sd.bfield(recent_time_yr))
        else:
            recent_time_yr = twindow_yr
            mask = t_yr <= recent_time_yr + 100
            t_recent_yr = t_yr[t_yr <= recent_time_yr]
            t_recent_yr = np.append(t_recent_yr, recent_time_yr + 100)
            lum_recent = lum_t[mask]
            bf_recent = bf_t[mask]
            _log(v, f"{tag} full-history window: twindow={twindow_yr:.3e}yr, "
                     f"n_points_in_window={t_recent_yr.size} (sliced from global n_bins={len(t_yr)} grid)")

        # approach 1 passes these arrays and twindow in YEARS directly to
        # SetLuminosity/SetBField/SetAge -- no seconds conversion.
        # Preserved exactly.
        _log(v, f"{tag} fp.AddThermalTargetPhotons (CMB)...")
        fp.AddThermalTargetPhotons(2.7, 0.25 * gp.eV_to_erg)

        if self.tuffs_isrf_file:
            _log(v, f"{tag} fp.AddArbitraryTargetPhotons <- load_rad_fields...")
            fp.AddArbitraryTargetPhotons(sd.load_rad_fields(self.tuffs_isrf_file))
            _log(v, f"{tag} ...ISRF loaded/added")

        _log(v, f"{tag} fp.SetCustomInjectionSpectrum (n_bins={len(e_sed)})...")
        fp.SetCustomInjectionSpectrum(e_sed)

        _log(v, f"{tag} fp.SetLuminosity / fp.SetBField (n_points={len(t_recent_yr)})...")
        fp.SetLuminosity(list(zip(t_recent_yr, lum_recent)))
        fp.SetBField(list(zip(t_recent_yr, bf_recent)))

        _log(v, f"{tag} fp.SetAmbientDensity({self.density:.3e}) / fp.SetAge({twindow_yr:.3e}yr)...")
        fp.SetAmbientDensity(self.density)
        fp.SetAge(twindow_yr)

        _log(v, f"{tag} fp.CalculateElectronSpectrum()...")
        fp.CalculateElectronSpectrum()
        _log(v, f"{tag} ...CalculateElectronSpectrum() done")
        return fp

    def _setup_radiation(self, fr, fp, sp, e_photon, zone_name=""):
        v = self.verbose_gamera
        tag = f"[{zone_name}]"
        _log(v, f"{tag} fr.SetElectrons (n_bins={len(sp)})...")
        fr.SetElectrons(sp)
        fr.SetAmbientDensity(self.density)
        fr.SetBField(fp.GetBField())
        fr.AddArbitraryTargetPhotons(fp.GetTargetPhotons())
        fr.SetDistance(float(self.known_properties["distance"]))
        _log(v, f"{tag} fr.CalculateDifferentialPhotonSpectrum (n_energies={len(e_photon)})...")
        fr.CalculateDifferentialPhotonSpectrum(list(e_photon))
        _log(v, f"{tag} ...CalculateDifferentialPhotonSpectrum() done")
        return fr

    def _model_zone_sed(self, t_yr, e_electron, e_photon, time_frac, reverse, zone_name=""):
        v = self.verbose_gamera
        tag = f"[{zone_name}]"
        _log(v, f"{tag} ---- starting zone (reverse={reverse}, time_frac={time_frac:.4g}) ----")

        e_sed = injection_spectrum_pwn(e_electron, self.alpha, self.ecut)
        twindow_yr = self._spin_down.calculate_true_age() * time_frac

        fp = gp.Particles()
        if not v:
            fp.ToggleQuietMode()  # suppress GAMERA's own console output unless verbose_gamera is on

        self._setup_particles(fp, e_sed, t_yr, twindow_yr, reverse, zone_name=zone_name)
        sp = np.array(fp.GetParticleSpectrum())

        fr = gp.Radiation()
        if not v:
            fr.ToggleQuietMode()

        self._setup_radiation(fr, fp, sp, e_photon, zone_name=zone_name)
        model_sed = np.array(fr.GetTotalSED())
        _log(v, f"{tag} ---- zone done ----")
        return model_sed, fp, fr

    # ---------------- fitting interface ----------------

    def fit_model(self, e_photon_per_zone, scaled_pars):
        """
        e_photon_per_zone: list of energy arrays (erg), one per zone, in
        the same order as self.zones. Returns a list of SED flux arrays.
        """
        self.set_params_from_scaled(scaled_pars)
        t_yr = np.logspace(0, self.time_grid_log10_max_yr, self.time_grid_bins_fit)
        e_electron = np.logspace(
            np.log10(gp.m_e / gp.TeV_to_erg), 4, self.particle_bins
        ) * gp.TeV_to_erg

        seds = []
        for zone, e_photon in zip(self.zones, e_photon_per_zone):
            time_frac = self.time_frac_for_zone(zone)
            sed, _, _ = self._model_zone_sed(
                t_yr, e_electron, e_photon, time_frac, zone.get("reverse", False),
                zone_name=zone["name"],
            )
            seds.append(sed[:, 1])
        return seds

    def get_sed(self, scaled_pars, bins=200):
        """Full-resolution SED per zone, for plotting (not fitting)."""
        self.set_params_from_scaled(scaled_pars)
        t_yr = np.logspace(0, self.time_grid_log10_max_yr, self.time_grid_bins_plot)
        e_photon = np.logspace(-6, 15, bins) * gp.eV_to_erg
        e_electron = np.logspace(
            np.log10(gp.m_e / gp.TeV_to_erg), 4, bins
        ) * gp.TeV_to_erg

        results = []
        for zone in self.zones:
            time_frac = self.time_frac_for_zone(zone)
            sed, fp, fr = self._model_zone_sed(
                t_yr, e_electron, e_photon, time_frac, zone.get("reverse", False),
                zone_name=zone["name"],
            )
            results.append({"zone": zone["name"], "sed": sed, "particles": fp, "radiation": fr})
        return results

    # ---------------- emcee hooks ----------------

    def log_prior(self, scaled_pars):
        lo, hi = self.bounds_scaled()
        for val, l, h in zip(scaled_pars, lo, hi):
            if not (l < val < h):
                return -np.inf
        return 0.0

    def log_likelihood(self, scaled_pars, x_per_zone, y_per_zone, yerr_per_zone):
        model_seds = self.fit_model(x_per_zone, scaled_pars)
        total = 0.0
        for model, y, yerr in zip(model_seds, y_per_zone, yerr_per_zone):
            sigma2 = yerr ** 2
            total += -0.5 * np.sum((y - model) ** 2 / sigma2 + np.log(sigma2))
        return total

    def log_prob(self, scaled_pars, x_per_zone, y_per_zone, yerr_per_zone):
        lp = self.log_prior(scaled_pars)
        if not np.isfinite(lp):
            return -np.inf
        return lp + self.log_likelihood(scaled_pars, x_per_zone, y_per_zone, yerr_per_zone)