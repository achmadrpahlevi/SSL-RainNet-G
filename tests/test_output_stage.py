"""The learnable output stage (output_stage.py) and its wiring in model and training."""
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from model_fixtures import GRID, forward_inputs, seeded_model  # noqa: E402
from output_stage import STAGE_PARAMS, OutputStage  # noqa: E402
from train_g import (  # noqa: E402
    GColabConfig, _make_mcfg, build_model_from_ckpt, check_resume_config, model_config_dict,
    run_config_dict,
)

H, W = 30, 40


class FakeRBF:
    """Regular km grid like GaugeRBF: rows 2.22 km (north up), columns 1.78 km."""
    LAT_KM, _lat_mid, _lon_mid = 111.0, -36.8, 174.8
    _lon_km = 111.0 * math.cos(math.radians(-36.8))

    def __init__(self):
        lat = torch.tensor([-36.8 + (H / 2 - r) * 2.22 / 111.0 for r in range(H)])
        lon = torch.tensor([174.8 + (c - W / 2) * 1.78 / self._lon_km for c in range(W)])
        self.lat = lat
        self.lon = lon
        self.lat2d_km = ((lat - self._lat_mid) * self.LAT_KM)[:, None].expand(H, W).contiguous()
        self.lon2d_km = ((lon - self._lon_mid) * self._lon_km)[None, :].expand(H, W).contiguous()

    def latlon(self, r, c):
        return [float(self.lat[r]), float(self.lon[c])]


RBF = FakeRBF()


def inputs(n_gauges=12, rain=1.0, imerg_z=0.0, gauge_mm=1.0):
    g = torch.Generator().manual_seed(0)
    m_log = torch.log1p(torch.full((1, 1, H, W), rain) + 0.1 * torch.rand(1, 1, H, W, generator=g))
    conf = torch.zeros(1, 1, H, W)
    x_gpm = torch.full((1, 1, H, W), imerg_z)
    pos = [(5 + (i % 4) * 5, 5 + (i // 4) * 8) for i in range(n_gauges)]
    latlon = torch.tensor([[RBF.latlon(r, c) for r, c in pos]]) if n_gauges else torch.zeros(1, 0, 2)
    mm = torch.full((1, n_gauges), gauge_mm)
    mask = torch.ones(1, n_gauges, dtype=torch.bool)
    return m_log, conf, x_gpm, latlon, mm, mask, pos


class OutputStageTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.stage = OutputStage(gpm_log_mean=0.0752, gpm_log_std=0.2873)

    def test_parameters_start_at_their_start_values(self):
        v = self.stage.values()
        for name, (lo, hi, start) in STAGE_PARAMS.items():
            self.assertAlmostEqual(float(v[name]), start, places=3, msg=name)
            self.assertTrue(lo <= float(v[name]) <= hi)

    def test_no_gauges_gives_blurred_m(self):
        m_log, conf, x_gpm, latlon, mm, mask, _ = inputs(n_gauges=0, rain=2.0)
        out = self.stage(m_log, conf, x_gpm, latlon, mm, mask, RBF)
        f = torch.expm1(out["rain"])
        self.assertTrue(torch.isfinite(f).all())
        torch.testing.assert_close(f, self.stage._blur(torch.expm1(m_log), self.stage.values()["sigma_bg"],
                                                       (2.22, 1.78)), rtol=1e-4, atol=1e-4)
        self.assertEqual(float(out["k"][0]), 1.0)

    def test_close_to_m_at_a_supplied_gauge(self):
        m_log, conf, x_gpm, latlon, mm, mask, pos = inputs(rain=2.0, gauge_mm=2.0)
        f = torch.expm1(self.stage(m_log, conf, x_gpm, latlon, mm, mask, RBF)["rain"])
        m = torch.expm1(m_log)
        r, c = pos[0]
        self.assertLess(abs(float(f[0, 0, r, c] - m[0, 0, r, c])), 0.1)

    def test_k_is_one_without_a_clear_over_estimate(self):
        m_log, conf, x_gpm, latlon, mm, mask, _ = inputs(imerg_z=0.0, gauge_mm=1.0)   # IMERG ~0.08 mm
        self.assertEqual(float(self.stage(m_log, conf, x_gpm, latlon, mm, mask, RBF)["k"][0]), 1.0)

    def test_over_estimate_hour_compresses_with_k_min_floor(self):
        # IMERG z 8 -> about 9 mm/h at every gauge, gauges 1 mm/h: k_raw ~ 0.11 -> k_eff = k_min 0.3
        m_log, conf, x_gpm, latlon, mm, mask, _ = inputs(imerg_z=8.0, gauge_mm=1.0)
        k = float(self.stage(m_log, conf, x_gpm, latlon, mm, mask, RBF)["k"][0])
        self.assertAlmostEqual(k, 0.3, places=3)

    def test_gradients_reach_the_parameters(self):
        m_log, conf, x_gpm, latlon, mm, mask, _ = inputs(imerg_z=8.0, gauge_mm=1.0)
        m_log.requires_grad_(True)
        out = self.stage(m_log, conf, x_gpm, latlon, mm, mask, RBF)
        torch.expm1(out["rain"]).sum().backward()
        for name in ("sigma_bg", "length", "r_near", "tau_near", "k_min"):
            self.assertIsNotNone(self.stage.raw[name].grad, name)
            self.assertNotEqual(float(self.stage.raw[name].grad), 0.0, name)
        self.assertIsNotNone(m_log.grad)

    def test_all_gauges_hidden_gives_finite_gradients(self):
        """Smoke run: gauge-dropout samples have gauges but none supplied; the infinite distance
        to the nearest supplied gauge must not turn the near-zone gradient into NaN."""
        m_log, conf, x_gpm, latlon, mm, mask, _ = inputs()
        mask = torch.zeros_like(mask)
        m_log.requires_grad_(True)
        out = self.stage(m_log, conf, x_gpm, latlon, mm, mask, RBF)
        torch.expm1(out["rain"]).sum().backward()
        for name, p in self.stage.raw.items():
            self.assertTrue(p.grad is None or bool(torch.isfinite(p.grad).all()), name)
        self.assertTrue(bool(torch.isfinite(m_log.grad).all()))

    def test_half_inputs_give_float32_output(self):
        m_log, conf, x_gpm, latlon, mm, mask, _ = inputs()
        out = self.stage(m_log.half(), conf.half(), x_gpm.half(), latlon, mm.half(), mask, RBF)
        self.assertEqual(out["rain"].dtype, torch.float32)
        self.assertTrue(torch.isfinite(out["rain"]).all())


class ModelStageTests(unittest.TestCase):
    def test_model_without_the_stage_keeps_its_forward_pin(self):
        """The network map M on the fixed input (value recorded for this seed and input)."""
        model = seeded_model(output_stage=False)
        self.assertIsNone(model.output_stage)
        with torch.no_grad():
            out = model(*forward_inputs())
        self.assertAlmostEqual(out["rain"].double().sum().item(), 2002.3219726264433, delta=1e-3)
        self.assertNotIn("rain_m", out)

    def test_default_model_returns_both_maps(self):
        model = seeded_model()
        with torch.no_grad():
            out = model(*forward_inputs())
        self.assertEqual(sorted(k for k in out if k.startswith(("rain", "stage"))),
                         ["rain", "rain_m", "stage_k", "stage_values"])
        self.assertEqual(out["rain"].shape, out["rain_m"].shape)
        self.assertFalse(torch.equal(out["rain"], out["rain_m"]))

    def test_default_model_keeps_its_forward_pin(self):
        """F (the model's output) and M on the fixed input (values recorded for this seed and input)."""
        with torch.no_grad():
            out = seeded_model()(*forward_inputs())
        self.assertAlmostEqual(out["rain"].double().sum().item(), 2224.132846901659, delta=1e-3)
        self.assertAlmostEqual(out["rain"][0, 0, 50, 56].item(), 0.19987812638282776, delta=1e-6)
        self.assertAlmostEqual(out["rain_m"].double().sum().item(), 2002.3219726264433, delta=1e-3)


STATS = {"gpm_mean": np.array([0.0752]), "gpm_std": np.array([0.2873]),
         "gauge_log_mean_by_fold": np.array([0.07]), "gauge_log_std_by_fold": np.array([0.28])}
DATA_CONFIG = {"GPM_SCALE": 0.5, "gpm_mean": 0.0752, "gpm_std": 0.2873}


class TrainConfigTests(unittest.TestCase):
    def test_switch_reaches_model_and_checkpoint_records(self):
        cfg = GColabConfig()
        self.assertTrue(_make_mcfg(cfg).OUTPUT_STAGE)
        self.assertEqual(model_config_dict(cfg)["OUTPUT_STAGE"], True)
        self.assertEqual(run_config_dict(cfg)["OUTPUT_STAGE"], True)
        off = GColabConfig(OUTPUT_STAGE=False)
        self.assertFalse(_make_mcfg(off).OUTPUT_STAGE)
        self.assertEqual(model_config_dict(off)["OUTPUT_STAGE"], False)

    def test_stage_learning_rate_and_alpha_start(self):
        self.assertEqual(GColabConfig().STAGE_LR, 1e-3)
        self.assertEqual(STAGE_PARAMS["alpha"][2], 0.9)

    def test_resume_refuses_switching_the_stage(self):
        with self.assertRaises(RuntimeError):
            check_resume_config({"run_config": run_config_dict(GColabConfig())}, GColabConfig(OUTPUT_STAGE=False))

    def test_build_from_checkpoint_rebuilds_the_stage(self):
        cfg = GColabConfig()
        cfg.GRID_COORDS_PATH = str(GRID)
        model = seeded_model()
        with torch.no_grad():                            # trained-looking value, not the initial one
            model.output_stage.raw["length"].fill_(0.123)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "stage.ckpt"
            torch.save({"model": model.state_dict(), "data_config": DATA_CONFIG,
                        "model_config": {"EXPERT_LOG_FLOOR": 0.0, "OUTPUT_STAGE": True}}, path)
            rebuilt = build_model_from_ckpt(cfg, STATS, 0, path)
        self.assertIsNotNone(rebuilt.output_stage)
        torch.testing.assert_close(rebuilt.output_stage.raw["length"], model.output_stage.raw["length"])

    def test_checkpoint_without_the_stage_rebuilds_without_it(self):
        """The ablation variant without the output stage records no OUTPUT_STAGE key."""
        cfg = GColabConfig()
        cfg.GRID_COORDS_PATH = str(GRID)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "no_stage.ckpt"
            torch.save({"model": seeded_model(output_stage=False).state_dict(), "data_config": DATA_CONFIG,
                        "model_config": {"EXPERT_LOG_FLOOR": 0.0}}, path)
            self.assertIsNone(build_model_from_ckpt(cfg, STATS, 0, path).output_stage)


if __name__ == "__main__":
    unittest.main()
