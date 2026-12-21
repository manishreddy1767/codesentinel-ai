import sys

import pytest

from backend.ml.models.gnn_config import GNNConfig
from backend.ml.training import rtx4050 as presets
from backend.ml.training.train import parse_training_args


@pytest.mark.parametrize("name", ["codebert", "graphcodebert", "gatv2", "rgcn", "hybrid-gatv2", "hybrid-rgcn"])
def test_profile_matches_trainer(name, monkeypatch):
    options, env = presets.profile(name)
    args = parse_training_args(presets.arguments(options))
    assert args.architecture == name.split("-")[0]
    assert args.seed == 42 and env["PYTHONHASHSEED"] == "42"
    assert args.loss == "bce" and args.pos_weight is None
    assert args.monitor == "pr_auc" and args.patience == 2
    stable = name in ("gatv2", "hybrid-rgcn")
    assert args.grad_accum > 1 and args.batch_size * args.grad_accum == (32 if stable else 16)
    assert args.amp_dtype == ("bf16" if stable else "fp16")
    assert args.bucket_lengths == (name == "hybrid-rgcn")
    assert args.chunk_micro_batch == (4 if args.bucket_lengths else 1)
    if stable:
        assert args.checkpoint_dir.name == "bf16"
        assert args.eval_batch_size == args.batch_size
        assert (args.batch_size, args.lr) == ((16, 3e-5) if name == "gatv2" else (4, 5e-6))
    assert not args.pin_memory and args.num_workers == 0
    assert not args.no_amp and env["CODESENTINEL_AMP"] == "1"
    assert not args.no_grad_checkpointing and env["CODESENTINEL_GRAD_CKPT"] == "1"
    assert name in args.checkpoint_dir.parts and "final_evaluation" not in str(options)
    if args.architecture == "hybrid":
        assert args.hybrid_gnn == name.split("-")[1]
    if args.graph_dir:
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        settings = GNNConfig.from_env()
        settings.validate_graph_schema(add_reverse=args.add_reverse)
        assert args.embedding_cache.name == "development" and args.add_reverse
        assert args.max_nodes >= 512 and args.max_edges >= 4096
    if "chunked-dir" in options:
        assert args.chunked_dir.parent.name == "development"
        assert args.model == f"microsoft/{args.chunked_dir.name}-base"


def test_release_blocks_training(monkeypatch):
    from backend.ml.training import freeze

    assert freeze.MANIFEST.is_file()
    monkeypatch.setattr(sys, "argv", ["rtx4050", "gatv2", "--run"])
    with pytest.raises(RuntimeError, match="training is frozen"):
        presets.main()


def test_preview_and_resume_guard(monkeypatch, tmp_path, synthetic_training_workspace):
    calls = []
    monkeypatch.setattr(presets, "ROOT", tmp_path)
    monkeypatch.setattr(presets, "check_inputs", lambda options: None)
    monkeypatch.setattr(presets.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    monkeypatch.setattr(sys, "argv", ["rtx4050", "gatv2"])
    presets.main()
    assert not calls
    sys.argv.append("--run")
    presets.main()
    directory, = tmp_path.rglob("profile.json")
    directory.with_name("latest_checkpoint.pt").touch()
    with pytest.raises(SystemExit):
        presets.main()
    sys.argv.append("--resume")
    presets.main()
    assert "--resume" in calls[-1]
    directory.write_text("{}")
    with pytest.raises(SystemExit):
        presets.main()
