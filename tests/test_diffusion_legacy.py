"""旧采样的去重规则；真实 GPU 等价测试由显式环境变量启用。"""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from src.models.diffusion.legacy import (
    _greedy_mapping, encode_original_gt, load_legacy_svr, sample_candidates,
)


class LegacyDeduplicationTests(unittest.TestCase):
    def test_greedy_duplicates_compare_retained_faces_only(self):
        # 0≈1、1≈2、0≉2：旧规则保留 0 和 2，不做传递聚类。
        values = torch.tensor([0.0, 0.006, 0.012, 0.020])
        distance = (values[:, None] - values[None, :]).abs()
        keep, mapping = _greedy_mapping(distance, 0.01)
        self.assertEqual(keep.tolist(), [0, 2])
        self.assertEqual(mapping.tolist(), [0, 0, 1, 1])

    def test_threshold_equality_is_not_duplicate(self):
        keep, mapping = _greedy_mapping(torch.tensor([[0.0, 0.01], [0.01, 0.0]]), 0.01)
        self.assertEqual(keep.tolist(), [0, 1])
        self.assertEqual(mapping.tolist(), [0, 1])


class OriginalGTEncodingTests(unittest.TestCase):
    def test_mean_std_and_native_encoder_inputs(self):
        class FakeEncoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(()))
                self.face_feature_dim = 32
                self.gaussian_proj = torch.nn.Identity()

            def encode(self, batch, is_test):
                self.batch = batch
                self.grad_enabled = torch.is_grad_enabled()
                posterior = torch.zeros((2, 32, 2), device=self.anchor.device)
                posterior[:, :, 0] = torch.arange(32)
                posterior[:, :, 1] = 2 * np.log(2)
                return {"face_features": posterior.reshape(2, 64)}

        encoder = FakeEncoder().eval()
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "data.npz"
            np.savez(source, sample_points_faces=np.zeros((2, 16, 16, 6)),
                     sample_points_lines=np.zeros((3, 16, 6)),
                     edge_face_connectivity=np.array([[0, 0, 0], [1, 0, 1], [2, 1, 0]]))
            statistics = encode_original_gt(SimpleNamespace(ae_model=encoder), source)
        np.testing.assert_array_equal(statistics[:, :32], np.broadcast_to(np.arange(32), (2, 32)))
        np.testing.assert_allclose(statistics[:, 32:], 2.0)
        self.assertEqual(statistics.dtype, np.float32)
        self.assertEqual(encoder.batch["edge_face_connectivity"].tolist(), [[1, 0, 1], [2, 1, 0]])
        self.assertEqual(encoder.batch["face_counts"].tolist(), [2])
        self.assertFalse(encoder.batch["attn_mask"].any())
        self.assertFalse(encoder.grad_enabled)


@unittest.skipUnless(os.environ.get("IMG2BREP_LEGACY_TEST_CHECKPOINT"), "Explicit original checkpoint required.")
class LegacyNativeSamplingTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("IMG2BREP_LEGACY_TEST_GT"), "Explicit original GT required.")
    def test_original_gt_matches_native_posterior(self):
        torch.set_num_threads(1)
        model, _ = load_legacy_svr(os.environ["IMG2BREP_LEGACY_TEST_CHECKPOINT"], "cuda:0")
        captured = {}
        hook = model.ae_model.gaussian_proj.register_forward_pre_hook(
            lambda module, inputs: captured.__setitem__("features", inputs[0]),
        )
        cpu_rng = torch.random.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state()
        try:
            encoded = encode_original_gt(model, os.environ["IMG2BREP_LEGACY_TEST_GT"])
        finally:
            hook.remove()
        self.assertTrue(torch.equal(cpu_rng, torch.random.get_rng_state()))
        self.assertTrue(torch.equal(cuda_rng, torch.cuda.get_rng_state()))
        with torch.no_grad():
            mean, _, native = model.ae_model.sample(captured["features"], True)
        np.testing.assert_array_equal(encoded, native.cpu().numpy())
        np.testing.assert_array_equal(encoded[:, :32], mean.cpu().numpy())
        self.assertEqual(encoded.shape[1], 64)
        self.assertTrue(np.isfinite(encoded).all())
        self.assertTrue((encoded[:, 32:] > 0).all())

    @unittest.skipUnless(os.environ.get("IMG2BREP_DPO_TEST_REFERENCE"), "Archived per-CAD output required.")
    def test_same_seed_matches_archived_dpo_output(self):
        from src.models.diffusion.image_loading import load_image_view, svr_image_transform
        from src.models.diffusion.legacy import load_preference_svr

        device = torch.device("cuda:0")
        torch.set_num_threads(2)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        model, _ = load_preference_svr(os.environ["IMG2BREP_LEGACY_TEST_CHECKPOINT"],
                                      os.environ["IMG2BREP_DPO_TEST_CHECKPOINT"], device)
        ref = Path(os.environ["IMG2BREP_DPO_TEST_REFERENCE"])
        seed = json.loads((ref / "inference.json").read_text())["seed"]
        image_path = Path(os.environ["IMG2BREP_LEGACY_TEST_IMAGE"])
        image = svr_image_transform()(load_image_view(image_path, "svr_imgs", 0, read_single_view=True))
        cpu_rng, cuda_rng = torch.random.get_rng_state(), torch.cuda.get_rng_state(device)
        result = sample_candidates(model, image[None], [seed])[0]
        self.assertTrue(torch.equal(cpu_rng, torch.random.get_rng_state()))
        self.assertTrue(torch.equal(cuda_rng, torch.cuda.get_rng_state(device)))
        np.testing.assert_array_equal(result["latent"].numpy(), np.load(ref / "latent.npy"))
        with np.load(ref / "data.npz") as expected:
            self.assertEqual(set(result["raw"]), set(expected.files))
            for name in expected.files:
                np.testing.assert_array_equal(result["raw"][name], expected[name], err_msg=name)
