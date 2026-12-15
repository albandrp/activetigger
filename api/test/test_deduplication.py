from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from task_manager.tasks import compute_deduplication as task_module
from task_manager.tasks.compute_deduplication import (
    DEDUPLICATION_FILE,
    RUN_TMP_DIR,
    ComputeDeduplication,
    ComputeDeduplicationTaskInput,
    similarity_matrix,
)

from activetigger.config import config
from activetigger.errors import InvalidInputError
from activetigger.imagemodels import ImageModels, deduplication_groups
from activetigger.project import Project


def _matrix(vectors: dict[str, tuple[str, list[float]]]) -> pd.DataFrame:
    """Similarity matrix of L2-normalised vectors {id: (dataset, vector)}"""
    emb = pd.DataFrame(
        [np.asarray(v, dtype=np.float32) / np.linalg.norm(v) for _, v in vectors.values()],
        index=list(vectors),
    )
    datasets = pd.Series({k: d for k, (d, _) in vectors.items()})
    return similarity_matrix(emb, datasets)


def test_similarity_matrix_layout():
    m = _matrix({"a": ("train", [1, 0]), "b": ("test", [1, 0]), "c": ("valid", [0, 1])})
    assert list(m.columns) == ["a", "b", "c"]
    assert list(m.index.get_level_values("dataset")) == ["train", "test", "valid"]
    assert m.loc[("a", "train"), "b"] == 1.0
    assert abs(m.loc[("a", "train"), "c"]) < 1e-6


def test_groups_only_link_train_to_eval_and_chain():
    m = _matrix(
        {
            # t1 ~ e1 ~ t2: one group through the eval image
            "t1": ("train", [1, 0, 0]),
            "t2": ("train", [0.9, 0.1, 0]),
            "e1": ("test", [0.95, 0.05, 0]),
            # two train images alike but no eval image: no group
            "t3": ("train", [0, 0, 1]),
            "t4": ("train", [0, 0.05, 1]),
            # unrelated eval image
            "e2": ("valid", [0, 1, 0]),
        }
    )
    groups, n_images = deduplication_groups(m, threshold=0.9)
    assert n_images == {"train": 4, "test": 1, "valid": 1}
    assert len(groups) == 1
    members = [(x.id, x.dataset) for x in groups[0].members]
    # train first, then valid, then test
    assert members == [("t1", "train"), ("t2", "train"), ("e1", "test")]
    sims = groups[0].similarities
    assert len(sims) == 3 and all(len(r) == 3 for r in sims)
    assert sims[0][0] == 1.0
    assert groups[0].max_similarity == max(sims[0][2], sims[1][2])


def test_threshold_changes_groups():
    m = _matrix({"t": ("train", [1, 0]), "e": ("test", [0.8, 0.6])})
    assert len(deduplication_groups(m, threshold=0.75)[0]) == 1
    assert deduplication_groups(m, threshold=0.85)[0] == []


def test_large_group_keeps_first_row_only():
    vectors = {f"t{i}": ("train", [1, 0.001 * i]) for i in range(5)}
    vectors["e"] = ("test", [1, 0])
    groups, _ = deduplication_groups(_matrix(vectors), threshold=0.9, max_group_full=3)
    assert len(groups) == 1
    assert len(groups[0].similarities) == 1
    assert len(groups[0].similarities[0]) == 6


# ---------------------------------------------------------------------------
# Scan task and ImageModels, with SSCD stubbed
# ---------------------------------------------------------------------------

VECTORS = {
    "t1": [1.0, 0.0],
    "t2": [0.0, 1.0],
    "e1": [0.99, 0.14],  # duplicate of t1
    "e2": [-1.0, 0.0],
}


def _project_dir(tmp_path: Path) -> Path:
    for file, ids in [(config.train_file, ["t1", "t2"]), (config.test_file, ["e1", "e2"])]:
        pd.DataFrame({"text": [f"/img/{i}.jpg" for i in ids]}, index=ids).to_parquet(
            tmp_path / file
        )
    return tmp_path


def _fake_encode(paths, *args, **kwargs):
    ids = [str(i) for i in paths.index]
    emb = np.array([VECTORS[i] for i in ids], dtype=np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    return pd.DataFrame(emb, index=pd.Index(ids, name="id_internal"))


@pytest.fixture
def scanned(tmp_path, monkeypatch):
    monkeypatch.setattr(task_module, "encode_sscd", _fake_encode)
    monkeypatch.setattr(task_module, "ensure_sscd_weights", lambda p: p / "w.pt")
    path = _project_dir(tmp_path)
    inputs = ComputeDeduplicationTaskInput(
        user="u",
        project_slug="p",
        path_deduplication=path / "image" / "deduplication",
        path_data=path,
        path_models=path,
    )
    ComputeDeduplication("task1", inputs, lambda: False, lambda *a, **k: None).run()
    return path


def test_scan_writes_the_matrix_and_cleans_its_run(scanned):
    folder = scanned / "image" / "deduplication"
    assert folder.joinpath(DEDUPLICATION_FILE).exists()
    assert not folder.joinpath(RUN_TMP_DIR).exists()
    m = pd.read_parquet(folder / DEDUPLICATION_FILE)
    assert m.shape == (4, 4)
    assert dict(zip(m.index.get_level_values(0), m.index.get_level_values(1))) == {
        "t1": "train",
        "t2": "train",
        "e1": "test",
        "e2": "test",
    }


def _imagemodels(path: Path, scheme_params: dict) -> ImageModels:
    im = ImageModels.__new__(ImageModels)
    im.project_slug = "p"
    im.path = path / "image"
    im.path_deduplication = im.path / "deduplication"
    im._deduplication_cache = None
    im.models_service = MagicMock()
    im.models_service.model_exists.return_value = True
    im.projects_service = MagicMock()
    im.projects_service.get_scheme_params.side_effect = lambda p, s: scheme_params.get(s, {})

    def update(p, s, key, value):
        scheme_params.setdefault(s, {})[key] = value

    im.projects_service.update_scheme_params.side_effect = update
    im.projects_service.available_schemes.return_value = [{"name": s} for s in scheme_params]
    return im


def test_groups_from_the_stored_scan(scanned):
    im = _imagemodels(scanned, {})
    groups, n_images = im.get_deduplication_groups(0.6)
    assert n_images == {"train": 2, "test": 2}
    assert [[m.id for m in g.members] for g in groups] == [["t1", "e1"]]
    assert im.get_deduplication_groups(0.995)[0] == []


def test_clear_removes_the_scan_and_keeps_thresholds(scanned):
    params = {"s1": {"deduplication": {"threshold": 0.6}}}
    im = _imagemodels(scanned, params)
    im.clear_deduplication()
    assert params["s1"]["deduplication"] == {"threshold": 0.6}
    assert not im.deduplication_available()
    assert not (scanned / "image" / "deduplication" / DEDUPLICATION_FILE).exists()


def _project(im: ImageModels, labels: dict[str, str | None]) -> Project:
    """Project with stubbed schemes: one multiclass scheme "s" with `labels`"""
    project = Project.__new__(Project)
    project.imagemodels = im
    project.params = SimpleNamespace(project_slug="p")
    project._state_cache = None
    index = pd.DataFrame(
        {"dataset": ["train", "train", "test", "test"]}, index=["t1", "t2", "e1", "e2"]
    )
    project.data = SimpleNamespace(index=index)
    scheme_labels = ["a"]

    def add_label(label, scheme, user):
        scheme_labels.append(label)

    def delete_label(label, scheme, user):
        scheme_labels.remove(label)
        for k, v in labels.items():
            if v == label:
                labels[k] = None

    def add_annotations(dataset, user_name, project_slug, scheme, elements, selection):
        for e in elements:
            labels[e["element_id"]] = e["annotation"]

    project.schemes = SimpleNamespace(
        available=lambda: {"s": SimpleNamespace(kind="multiclass", labels=scheme_labels)},
        exists_label=lambda scheme, label: label in scheme_labels,
        get_scheme_data=lambda scheme: pd.DataFrame({"labels": pd.Series(labels, dtype=object)}),
        add_label=add_label,
        delete_label=delete_label,
        cache=SimpleNamespace(content={}),
    )
    project.db_manager = SimpleNamespace(
        projects_service=SimpleNamespace(add_annotations=add_annotations)
    )
    return project


def test_validate_is_one_shot_until_the_label_is_deleted(scanned):
    params: dict = {}
    labels: dict[str, str | None] = {"t1": "a", "t2": None, "e1": "a", "e2": None}
    project = _project(_imagemodels(scanned, params), labels)
    label = Project.EXCLUDED_LABEL
    assert label == "exclude_for_deduplication"

    # never grouped: no groups yet
    state = project.get_deduplication("s")
    assert (state.threshold, state.locked, state.groups) == (None, False, [])
    with pytest.raises(InvalidInputError):
        project.validate_deduplication("s", ["e1"], "u")

    # the threshold can change freely before validating
    project.set_deduplication_threshold("s", 0.9)
    project.set_deduplication_threshold("s", 0.6)
    assert [g.members[1].id for g in project.get_deduplication("s").groups] == ["e1"]

    assert project.validate_deduplication("s", ["e1", "unknown"], "u") == ["e1"]
    assert labels["e1"] == label
    state = project.get_deduplication("s")
    assert (state.locked, state.excluded, state.threshold) == (True, ["e1"], 0.6)

    # one-shot: no new threshold, no second validation
    with pytest.raises(InvalidInputError):
        project.set_deduplication_threshold("s", 0.9)
    with pytest.raises(InvalidInputError):
        project.validate_deduplication("s", ["e2"], "u")

    # the image gets another label in Annotate: still deduplicated
    labels["e1"] = "a"
    assert project.get_deduplication("s").locked is True

    # the label is deleted: a new deduplication is possible
    project.schemes.delete_label(label, "s", "u")
    assert project.get_deduplication("s").locked is False
    project.set_deduplication_threshold("s", 0.9)
    assert project.get_deduplication("s").threshold == 0.9
