"""Hardware-independent checks of the optional DirectML adapter and resume guard."""

import hashlib
import json

import numpy as np
import pytest
import torch

from scrollread import cli, directml, nets


class Mirror:
    """A session that returns a specified plane, sensitive to flipping the depth order."""

    def __init__(self, invalid=False):
        self.calls = 0
        self.invalid = invalid

    def run(self, names, inputs):
        assert names == ["ink"]
        x = inputs["planes"]
        assert x.flags.c_contiguous
        self.calls += 1
        return [x[:, 0] * (np.nan if self.invalid else 1)]


def test_each_orientation_preserves_depth_and_inverts():
    x = np.arange(3 * 7 * 7).reshape(1, 3, 7, 7)
    seen = set()
    for i in range(8):
        y = directml.orient(x, i)
        seen.add(y.tobytes())
        assert y[0, 0].max() == 48
        np.testing.assert_array_equal(directml.orient(y, i, back=True), x)
    assert len(seen) == 8


@pytest.mark.parametrize("views", [1, 8])
def test_adapter_preserves_intensities(monkeypatch, views):
    monkeypatch.setattr(nets, "SIDE", 7)
    session = Mirror()
    monkeypatch.setattr(directml, "create", lambda *args: session)
    reader = directml.Reader(None, views=views)
    raw = torch.arange(17 * 7 * 7).byte().view(1, 17, 7, 7).transpose(2, 3)
    table = torch.arange(256).view(1, 256).float() / 255
    torch.testing.assert_close(reader(raw, table), raw[:, 0].float() / 255)
    assert session.calls == views
    with pytest.raises(ValueError):
        reader(raw.float(), table)
    with pytest.raises(ValueError):
        reader(raw, table[:, :-1])
    with pytest.raises(ValueError):
        reader(raw[:, 1:], table)
    with pytest.raises(ValueError):
        directml.predict(Mirror(True), raw.numpy().astype("f") / 255)
    with pytest.raises(ValueError):
        directml.Reader(None, views=4)


def test_runtime_registration_and_fallback(monkeypatch):
    import sys
    from types import SimpleNamespace

    class Options:
        def add_session_config_entry(self, option, value):
            assert (option, value) == ("session.disable_cpu_ep_fallback", "1")

    providers = [directml.PROVIDER, "CPUExecutionProvider"]
    state = {}

    class Session:
        def __init__(self, model, sess_options, providers):
            assert model == b"fake"
            assert not sess_options.enable_mem_pattern
            assert providers == [(directml.PROVIDER, {"device_id": "0"})]

        def disable_fallback(self):
            state["disabled"] = True

        def get_providers(self):
            return providers

    fake = SimpleNamespace(
        get_available_providers=lambda: [directml.PROVIDER, "CPUExecutionProvider"],
        SessionOptions=Options, ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL=0), InferenceSession=Session,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)
    monkeypatch.setattr(directml, "export", lambda path: b"fake")
    assert directml.create(None).get_providers()[0] == directml.PROVIDER
    assert state["disabled"]
    providers.reverse()
    with pytest.raises(RuntimeError, match="DirectML first"):
        directml.create(None)
    with pytest.raises(ValueError, match="nonnegative"):
        directml.create(None, -1)
    fake.get_available_providers = lambda: ["CPUExecutionProvider"]
    with pytest.raises(RuntimeError, match="Missing DirectML"):
        directml.create(None)


def test_guard_checkpoints(monkeypatch, tmp_path):
    path = tmp_path / "test.pth"
    path.write_bytes(b"fixture")
    with pytest.raises(ValueError, match="expects"):
        directml.checked_weights(path)
    monkeypatch.setitem(directml.NETWORKS, "test", ("", hashlib.sha256(b"fixture").hexdigest()))
    assert directml.checked_weights(path) == path
    path.write_bytes(b"modified")
    with pytest.raises(ValueError, match="digest"):
        directml.checked_weights(path)


def test_do_not_mix_backends_or_view_counts(tmp_path):
    classic = {"scroll": "example"}
    one = {**classic, "directml": dict(views=1, adapter=0)}
    eight = {**classic, "directml": dict(views=8, adapter=0)}
    for a, b in [(classic, one), (one, eight), (eight, classic)]:
        (tmp_path / "about.json").write_text(json.dumps(a))
        cli.same_reading(tmp_path, a)
        with pytest.raises(SystemExit, match="directml"):
            cli.same_reading(tmp_path, b)


def test_command_options(monkeypatch, tmp_path):
    scan = tmp_path / "example.json"
    scan.write_text(json.dumps({"example": dict(scan="local", um=9.362, level=0, spiral=1)}))
    args = ["read", str(scan), str(tmp_path), str(tmp_path / "out")]
    seen = []
    monkeypatch.setattr(cli, "read_all", lambda asked: seen.append(asked))
    cli.main([*args, "--device", "directml", "--dml-views", "8"])
    assert seen[-1].dml_views == 8 and seen[-1].dml_adapter == 0 and seen[-1].processes == 0
    cli.main([*args, "--device", "directml"])
    assert seen[-1].dml_views == 1
    for wrong in (
        ["--device", "directml", "--batch", "2"],
        ["--device", "directml", "--dml-adapter", "-1"],
        ["--device", "cpu", "--dml-views", "1"],
    ):
        with pytest.raises(SystemExit):
            cli.main([*args, *wrong])
    assert len(seen) == 2
