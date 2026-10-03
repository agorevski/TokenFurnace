from src.engines.base import EngineConfig
from src.engines.llama_cpp import LlamaCppEngine, per_slot_context, total_context_for_slots


HELP = """
-sm, --split-mode {none,layer,row,tensor}
--cache-prompt, --no-cache-prompt
--cache-ram N
--cache-reuse N
--metrics
--slots, --no-slots
--ui, --webui, --no-ui, --no-webui
--slot-save-path PATH
--spec-draft-n-max N
--spec-draft-n-min N
--spec-draft-ngl, -ngld N
--spec-draft-device, -devd DEV
--spec-draft-model, -md FNAME
"""


def test_context_helpers():
    assert total_context_for_slots(4096, 4) == 16384
    assert per_slot_context(16384, 4) == 4096


def test_llama_command_tensor_split_and_cache(monkeypatch):
    eng = LlamaCppEngine(server_bin="llama-server")
    monkeypatch.setattr(eng, "_help", lambda: HELP)
    cfg = EngineConfig(
        engine="llama.cpp",
        gpus=[2, 3],
        ctx_size=16384,
        batch_size=1024,
        ubatch_size=256,
        split_mode="tensor",
        tensor_split=[1, 1],
        parallel=4,
        cont_batching=False,
        prefix_cache=False,
        port=18123,
        env={"SLOT_SAVE_PATH": "results/dev/slots"},
    )
    cmd = eng.server_command(cfg, "model.gguf")
    assert cmd[:3] == ["llama-server", "-m", "model.gguf"]
    assert cmd[cmd.index("--split-mode") + 1] == "tensor"
    assert cmd[cmd.index("-ts") + 1] == "1,1"
    assert cmd[cmd.index("-c") + 1] == "16384"
    assert "-nocb" in cmd
    assert "--no-cache-prompt" in cmd
    assert cmd[cmd.index("--cache-ram") + 1] == "0"
    assert "--metrics" in cmd and "--slots" in cmd and "--no-webui" in cmd
    assert cmd[cmd.index("--slot-save-path") + 1] == "results/dev/slots"


def test_llama_command_draft(monkeypatch):
    eng = LlamaCppEngine(server_bin="llama-server")
    monkeypatch.setattr(eng, "_help", lambda: HELP)
    cfg = EngineConfig(engine="llama.cpp", gpus=[3], draft_model="draft.gguf", env={"DRAFT_MAX": "6", "DRAFT_MIN": "2", "DRAFT_DEVICE": "0"})
    cmd = eng.server_command(cfg, "model.gguf")
    assert cmd[cmd.index("-md") + 1] == "draft.gguf"
    assert cmd[cmd.index("--spec-draft-n-max") + 1] == "6"
    assert cmd[cmd.index("--spec-draft-n-min") + 1] == "2"
    assert cmd[cmd.index("-devd") + 1] == "0"
