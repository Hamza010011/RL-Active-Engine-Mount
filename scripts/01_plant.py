"""Plant checks and the stability limit of the normalised step size versus engine speed."""
import numpy as np
from dataclasses import replace
from common import *
from mount import plant
from mount.analysis import floquet_limit, stability_limit

rpm = np.arange(1000.0, 4801.0, 100.0)
f = np.array([1000, 2000, 3000, 3400]) / 60.0
eig = np.linalg.eigvals(plant.continuous(CFG)[0])
osc = eig[eig.imag > 1]
out = dict(rpm=rpm, modes_undamped_hz=plant.undamped_modes(CFG),
           modes_natural_hz=np.sort(np.abs(osc)) / (2 * np.pi), modes_osc_hz=np.sort(osc.imag) / (2 * np.pi),
           zeta=np.sort(-osc.real / np.abs(osc))[::-1],
           f_hz=f, S_gain=np.abs(plant.secondary_path(CFG, f)), S_phase_deg=np.degrees(np.angle(plant.secondary_path(CFG, f))),
           S2_gain=np.abs(plant.secondary_path(CFG, 2 * f)),
           T1=np.abs(plant.passive_transmissibility(CFG, f)), T2=np.abs(plant.passive_transmissibility(CFG, 2 * f)),
           limit=stability_limit(CFG, rpm), limit_si=stability_limit(replace(CFG, bm=50.0), rpm, mus=np.geomspace(2e-5, 0.2, 61)))
e50 = np.linalg.eigvals(plant.continuous(replace(CFG, bm=50.0))[0])
out["zeta_si"] = float(min(-e50[e50.imag > 1].real / np.abs(e50[e50.imag > 1])))
out["limit_bm6000"] = stability_limit(replace(CFG, bm=6000.0), [1000.0, 3400.0], mus=np.geomspace(1e-3, 1.0, 40))
for sc in ((0.7, 0.7), (0.7, 1.3), (1.3, 0.7), (1.3, 1.3)):
    out["limit_m%.1f_k%.1f" % sc] = stability_limit(CFG, rpm, m_scale=sc[0], k_scale=sc[1])
fl_rpm = np.array([r for r in range(1000, 4801, 100) if (CFG.fs * 60) % r == 0], float)   # integer samples per revolution
out["floquet_rpm"], out["floquet_limit"] = fl_rpm, np.array([floquet_limit(CFG, r) for r in fl_rpm])
save_json("plant.json", out)
print("natural [Hz]", out["modes_natural_hz"], "damped [Hz]", out["modes_osc_hz"], "damping ratios", out["zeta"])
print("Floquet limits:", dict(zip(fl_rpm.astype(int), np.round(out["floquet_limit"], 5))))
print("stability limit: bm=600 %.2e..%.2e   bm=50 %.2e..%.2e" % (out["limit"].min(), out["limit"].max(), out["limit_si"].min(), out["limit_si"].max()))
