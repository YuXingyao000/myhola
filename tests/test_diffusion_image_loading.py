"""CPU 回归：首视图读取、显式回退。"""

from __future__ import annotations

import io
import zipfile

import numpy as np
import pytest

from src.models.diffusion import image_loading


def write_npz_member(path, images, *, version=(1, 0), compression=zipfile.ZIP_DEFLATED):
    content = io.BytesIO()
    np.lib.format.write_array(content, images, version=version, allow_pickle=False)
    with zipfile.ZipFile(path, "w", compression=compression) as archive:
        archive.writestr("svr_imgs.npy", content.getvalue())


@pytest.mark.parametrize("version", [(1, 0), (2, 0)])
@pytest.mark.parametrize("compression", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_first_view_is_exact_and_does_not_load_the_full_array(tmp_path, monkeypatch, version, compression):
    images = np.random.default_rng(17).integers(0, 256, (24, 31, 37, 3), dtype=np.uint8)
    path = tmp_path / "imgs.npz"
    write_npz_member(path, images, version=version, compression=compression)

    def reject_full_load(*args, **kwargs):
        raise AssertionError("the first-view fast path must not load the full array")

    monkeypatch.setattr(image_loading.np, "load", reject_full_load)
    actual = image_loading.load_image_view(path, "svr_imgs", 0, read_single_view=True)
    np.testing.assert_array_equal(actual, images[0])
    assert actual.flags.owndata and actual.flags.writeable
    assert actual.nbytes == images[0].nbytes


@pytest.mark.parametrize("rotation_id", [0, 7, 23])
def test_disabled_or_later_view_uses_existing_numpy_reader(tmp_path, monkeypatch, rotation_id):
    images = np.arange(24 * 7 * 9 * 3, dtype=np.uint8).reshape(24, 7, 9, 3)
    path = tmp_path / "imgs.npz"
    write_npz_member(path, images)

    def reject_first_view(*args, **kwargs):
        raise AssertionError("later views and the default path must use np.load")

    monkeypatch.setattr(image_loading, "_read_first_image", reject_first_view)
    actual = image_loading.load_image_view(path, "svr_imgs", rotation_id, read_single_view=rotation_id != 0)
    np.testing.assert_array_equal(actual, images[rotation_id])


@pytest.mark.parametrize("layout", ["fortran", "float32", "rank3", "npy_v3"])
def test_unsupported_layout_warns_and_preserves_numpy_result(tmp_path, layout):
    images = np.arange(24 * 7 * 9 * 3, dtype=np.uint8).reshape(24, 7, 9, 3)
    version = (1, 0)
    if layout == "fortran":
        images = np.asfortranarray(images)
    elif layout == "float32":
        images = images.astype(np.float32) / 255
    elif layout == "rank3":
        images = images[..., 0]
    elif layout == "npy_v3":
        version = (3, 0)
    path = tmp_path / "imgs.npz"
    write_npz_member(path, images, version=version)
    with pytest.warns(RuntimeWarning, match="falls back to np.load"):
        actual = image_loading.load_image_view(path, "svr_imgs", 0, read_single_view=True)
    np.testing.assert_array_equal(actual, images[0])


@pytest.mark.parametrize("corruption", ["header", "payload", "zip"])
def test_corrupt_input_is_not_silently_retried(tmp_path, monkeypatch, corruption):
    path = tmp_path / "imgs.npz"
    content = io.BytesIO()
    np.lib.format.write_array(content, np.zeros((24, 7, 9, 3), dtype=np.uint8), allow_pickle=False)
    data = content.getvalue()
    if corruption == "header":
        data = b"badNPY" + data[6:]
    elif corruption == "payload":
        data = data[:-1]
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("svr_imgs.npy", data)
    if corruption == "zip":
        path.write_bytes(path.read_bytes()[:-30])

    def reject_retry(*args, **kwargs):
        raise AssertionError("corrupt input must propagate its original read error")

    monkeypatch.setattr(image_loading.np, "load", reject_retry)
    with pytest.raises((ValueError, zipfile.BadZipFile)):
        image_loading.load_image_view(path, "svr_imgs", 0, read_single_view=True)
