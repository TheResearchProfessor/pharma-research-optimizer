"""Small explicit unit registry; incompatible dimensions are rejected."""

import numpy as np

# dimension, scale to reference unit, additive offset after scaling
UNITS = {
    "m": ("length", 1.0, 0.0),
    "cm": ("length", 0.01, 0.0),
    "mm": ("length", 0.001, 0.0),
    "um": ("length", 1e-6, 0.0),
    "nm": ("length", 1e-9, 0.0),
    "kg": ("mass", 1.0, 0.0),
    "g": ("mass", 0.001, 0.0),
    "mg": ("mass", 1e-6, 0.0),
    "ug": ("mass", 1e-9, 0.0),
    "ng": ("mass", 1e-12, 0.0),
    "s": ("time", 1.0, 0.0),
    "min": ("time", 60.0, 0.0),
    "h": ("time", 3600.0, 0.0),
    "day": ("time", 86400.0, 0.0),
    "m3": ("volume", 1.0, 0.0),
    "L": ("volume", 0.001, 0.0),
    "mL": ("volume", 1e-6, 0.0),
    "uL": ("volume", 1e-9, 0.0),
    "Pa": ("pressure", 1.0, 0.0),
    "kPa": ("pressure", 1000.0, 0.0),
    "MPa": ("pressure", 1e6, 0.0),
    "bar": ("pressure", 1e5, 0.0),
    "J": ("energy", 1.0, 0.0),
    "kJ": ("energy", 1000.0, 0.0),
    "N": ("force", 1.0, 0.0),
    "mN": ("force", 0.001, 0.0),
    "mol": ("amount", 1.0, 0.0),
    "mmol": ("amount", 0.001, 0.0),
    "umol": ("amount", 1e-6, 0.0),
    "Hz": ("frequency", 1.0, 0.0),
    "kHz": ("frequency", 1000.0, 0.0),
    "K": ("temperature", 1.0, 0.0),
    "degC": ("temperature", 1.0, 273.15),
    "degF": ("temperature", 5 / 9, 273.15 - 32 * 5 / 9),
    "g/L": ("mass_concentration", 1.0, 0.0),
    "mg/mL": ("mass_concentration", 1.0, 0.0),
    "mg/L": ("mass_concentration", 0.001, 0.0),
    "ug/mL": ("mass_concentration", 0.001, 0.0),
    "mol/L": ("molar_concentration", 1.0, 0.0),
    "mmol/L": ("molar_concentration", 0.001, 0.0),
    "umol/L": ("molar_concentration", 1e-6, 0.0),
}


def convert(values, source, target, *, temperature_difference=False):
    """Convert finite scalars/arrays. Temperatures are absolute unless specified.

    Labels are case-sensitive. No implicit molar/mass, density, frequency/angular
    frequency or compound-expression conversions are attempted.
    """
    if source not in UNITS or target not in UNITS:
        raise ValueError("Unknown unit; choose an exact label from UNITS")
    ds, scale_s, offset_s = UNITS[source]
    dt, scale_t, offset_t = UNITS[target]
    if ds != dt:
        raise ValueError("Cannot convert between incompatible dimensions")
    if temperature_difference and ds != "temperature":
        raise ValueError("temperature_difference applies only to temperature units")
    x = np.asarray(values, dtype=float)
    if not x.size or not np.isfinite(x).all():
        raise ValueError("Values must be nonempty and finite")
    if temperature_difference:
        offset_s = offset_t = 0.0
    base = x * scale_s + offset_s
    if ds == "temperature" and not temperature_difference and np.any(base < -1e-10):
        raise ValueError("Absolute temperature cannot be below zero kelvin")
    result = (base - offset_t) / scale_t
    if not np.isfinite(result).all():
        raise ValueError("Unit conversion overflow")
    return float(result) if result.ndim == 0 else result
