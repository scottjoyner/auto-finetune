"""Dataset restore must never copy a version back into its own source tree."""
from pathlib import Path

from src import dataset_version as version
from src.config import Config


def _dataset(tmp_path: Path) -> Path:
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "train.jsonl").write_text('{"messages":[]}\n')
    (dataset / "metadata.json").write_text("{}")
    return dataset


def test_restore_rejects_target_inside_or_equal_to_source(tmp_path):
    dataset = _dataset(tmp_path)
    v = version.DatasetVersioner(str(tmp_path / "versions"))
    ver = v.create_version(str(dataset), "toy")

    # A nested target would make rglob() walk the files it just copied.
    assert v.restore(ver.version_id, str(dataset / "restored")) is False
    assert not (dataset / "restored").exists()
    # Restoring onto the source itself is the same self-copy problem.
    assert v.restore(ver.version_id, str(dataset)) is False
    assert sorted(p.name for p in dataset.iterdir()) == ["metadata.json", "train.jsonl"]

    # A target outside the source still restores the unchanged bytes.
    output = tmp_path / "new-home"
    assert v.restore(ver.version_id, str(output)) is True
    assert (output / "train.jsonl").read_bytes() == (dataset / "train.jsonl").read_bytes()
    assert (output / "metadata.json").read_bytes() == (dataset / "metadata.json").read_bytes()


def test_restore_rejects_changed_source(tmp_path):
    dataset = _dataset(tmp_path)
    v = version.DatasetVersioner(str(tmp_path / "versions"))
    ver = v.create_version(str(dataset), "toy")
    (dataset / "train.jsonl").write_text("modified\n")

    assert v.restore(ver.version_id, str(tmp_path / "other")) is False
    assert not (tmp_path / "other").exists()


def test_cli_restore_targets_analysis_dir_not_dataset_source(tmp_path):
    dataset = _dataset(tmp_path)
    cfg = Config(raw={"paths": {
        "analysis_dir": str(tmp_path / "analysis"),
        "dataset_dir": str(dataset),
    }})
    assert version.main(cfg, ["cli", "dataset-version-create", "--label=toy"]) == 0

    versioner = version.DatasetVersioner(str(tmp_path / "analysis" / "dataset-versions"))
    ver = versioner.get_latest()
    assert ver is not None
    assert version.main(cfg, ["cli", "dataset-version-restore",
                              f"--v2={ver.version_id}"]) == 0

    restored = tmp_path / "analysis" / "restored-datasets" / f"restored-{ver.version_id}"
    assert (restored / "train.jsonl").exists()
    assert not (dataset / f"restored-{ver.version_id}").exists()
