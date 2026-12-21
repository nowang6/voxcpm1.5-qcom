"""录制入口必须显式传入生成种子，避免原仓重新随机采样。"""

import runpy
import sys
from types import SimpleNamespace
from unittest.mock import Mock

from tools.record_mock import FIXTURE_SEED, LOCAL_MAIN


def test_recording_passes_manifest_seed(tmp_path, monkeypatch):
    model = Mock()
    model.tts_model.sample_rate = 44100
    model.generate_streaming.return_value = iter(())
    voxcpm = SimpleNamespace(VoxCPM=SimpleNamespace(from_pretrained=Mock(return_value=model)))
    monkeypatch.setitem(sys.modules, "voxcpm", voxcpm)
    monkeypatch.chdir(tmp_path)

    runpy.run_path(str(LOCAL_MAIN), run_name="__main__")

    model.generate_streaming.assert_called_once()
    assert model.generate_streaming.call_args.kwargs["seed"] == FIXTURE_SEED == 20260920
