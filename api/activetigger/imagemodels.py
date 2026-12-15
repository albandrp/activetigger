import json
import os
import shutil
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Tuple, cast

import numpy as np
import pandas as pd
from fastapi.responses import FileResponse
from pandas import DataFrame
from task_manager.tasks.compute_deduplication import (
    DEDUPLICATION_FILE,
    PARAMS_FILE,
    RUN_TMP_DIR,
    ComputeDeduplicationTaskInput,
)
from task_manager.tasks.compute_deduplication_task import ComputeDeduplicationTask
from task_manager.tasks.predict_image_task import (
    PredictImageTask,
    PredictImageTaskInputs,
)
from task_manager.tasks.train_image_task import TrainImageTask, TrainImageTaskInputs

import activetigger.functions as functions
from activetigger.config import config
from activetigger.datamodels import (
    DeduplicationGroupModel,
    DeduplicationMemberModel,
    DeduplicationStateModel,
    ImageModelsProjectStateModel,
    LMComputingOutModel,
    LMParametersModel,
    LMStatusModel,
    ModelInformationsModel,
    ModelScoresModel,
    StaticFileModel,
    TaskComputing,
    TrainingState,
)
from activetigger.db.languagemodels import ModelsService
from activetigger.db.manager import DatabaseManager
from activetigger.errors import AlreadyExistsError, NotFoundError
from activetigger.functions import get_model_metrics
from activetigger.task_registry import TaskRegistry


class ImageModels:
    """
    Module to manage fine-tuned image-classification models for image projects.

    Mirrors LanguageModels but operates on image paths (the `text` column of
    an image-project scheme dataframe holds the absolute path on disk) and
    delegates training/prediction to TrainImage / PredictImage. Works with
    any HuggingFace AutoModelForImageClassification (ViT, ConvNeXt,
    EfficientNet, Swin, BEiT, ...).
    """

    project_slug: str
    path: Path
    task_registry: TaskRegistry
    models_service: ModelsService
    db_manager: DatabaseManager
    base_models: list[dict[str, Any]]
    params_default: LMParametersModel
    cache_predictions: dict[str, Tuple[datetime, pd.DataFrame]]

    def __init__(
        self,
        project_slug: str,
        path: Path,
        task_registry: TaskRegistry,
        db_manager: DatabaseManager,
        list_models: str | None = None,
        path_models: Path | None = None,
    ) -> None:
        self.params_default = LMParametersModel(
            batchsize=16,
            gradacc=8,
            epochs=10,
            lrate=1e-4,
            wdecay=1e-4,
            best=True,
            eval=10,
            gpu=True,
            adapt=False,
        )
        self.project_slug = project_slug
        self.task_registry = task_registry
        self.models_service = db_manager.language_models_service
        self.projects_service = db_manager.projects_service
        self.path: Path = Path(path).joinpath("image").absolute()
        # near-duplicate scan of the project (SSCD weights go in the shared models folder)
        self.path_data = Path(path)
        self.path_models = Path(path_models) if path_models is not None else self.path
        self.path_deduplication = self.path.joinpath("deduplication")
        self._deduplication_cache: tuple[float, pd.DataFrame] | None = None
        self.cache_predictions = {}
        self._loss_cache: dict[str, Tuple[float, dict | None]] = {}
        self._loss_cache_interval: float = 5

        if list_models is not None and Path(list_models).exists():
            self.base_models = cast(
                list[dict[str, Any]], pd.read_csv(list_models).to_dict(orient="records")
            )
        else:
            # Fallback list when no CSV is found. Mirror the main image_models.csv.
            self.base_models = [
                {
                    "name": "google/vit-large-patch16-384",
                    "priority": 10,
                    "comment": "ViT-Large (304M) at 384px — default",
                    "parameters": 304,
                    "image_size": 384,
                }
            ]

        # exist_ok handles the TOCTOU race when two requests load the same
        # project concurrently (both pass the exists() check, only one wins).
        os.makedirs(self.path, exist_ok=True)

    def available(self) -> dict[str, dict[str, LMStatusModel]]:
        """
        Return available models
        """
        models = self.models_service.available_models(self.project_slug, "image")
        r: dict = {}
        for m in models:
            if m.scheme not in r:
                r[m.scheme] = {}
            r[m.scheme][m.name] = LMStatusModel(
                predicted=m.parameters.get("predicted", False),
                predicted_all=m.parameters.get("predicted_all", False),
                tested=m.parameters.get("tested", False),
                predicted_external=m.parameters.get("predicted_external", False),
                name=m.name,
                time=m.time,
                exclude_labels=m.parameters.get("exclude_labels", []),
            )
        return r

    def exists(self, name: str) -> bool:
        """
        Test if the model exist
        """
        return self.models_service.model_exists(self.project_slug, name)

    def training(self) -> dict[str, LMComputingOutModel]:
        """
        Return models in training
        """
        return {
            e.user: LMComputingOutModel(
                name=e.inputs.model_name,
                status=e.inputs.status,
                progress=self.task_registry.task_progress(e.id),
                loss=self.get_loss(e.inputs.model_name),
                epochs=e.inputs.params.epochs
                if isinstance(e.inputs, TrainImageTaskInputs)
                else None,
            )
            for e in cast(
                list[TaskComputing[TrainImageTaskInputs | PredictImageTaskInputs]],
                self.task_registry.project_computing_tasks(
                    self.project_slug, kinds=["train_image", "predict_image"]
                ),
            )
        }

    def estimate_memory_use(self, model: str, kind: str = "train", batchsize: int = 16) -> int:
        """
        Rough GPU memory estimate (GB) for image-classification fine-tuning
        / prediction.
        """
        if kind == "train":
            if "large" in model and "384" in model:
                return max(12, int(0.75 * batchsize + 8))
            return max(6, int(0.4 * batchsize + 4))
        if kind == "predict":
            return 4
        return 0

    def start_training_task(
        self,
        name: str,
        project: str,
        user: str,
        scheme: str,
        df: DataFrame,
        training_kind: str,
        scheme_labels: list[str],
        col_text: str,
        col_label: str,
        params: LMParametersModel,
        base_model: str = "google/vit-large-patch16-384",
        test_size: float = 0.2,
        num_min_annotations: int = 10,
        loss: str = "cross_entropy",
        class_balance: bool = False,
        class_min_freq: int = 1,
        exclude_labels: list[str] | None = None,
        fp16: bool = True,
    ) -> str:
        """
        create a training task
        """
        if len(df.dropna()) < num_min_annotations:
            raise Exception(f"Less than {num_min_annotations} elements annotated")

        datetime.now(timezone.utc)
        model_name = name

        if self.models_service.model_exists(project, model_name):
            raise AlreadyExistsError("A model with this name already exists")

        if config.cpu_only:
            params.gpu = False

        if params.gpu:
            mem = functions.get_gpu_memory_info()
            if (
                self.estimate_memory_use(base_model, kind="train", batchsize=int(params.batchsize))
                > mem.available_memory
            ):
                raise Exception(
                    "Not enough GPU memory available. Reduce batch size or use gradient accumulation."
                )

        if training_kind not in ["multilabel", "multiclass"]:
            raise Exception("training_kind must be multilabel or multiclass")

        # write df on disk on a temporary file read by the worker
        path_df = self.path.joinpath("train_image_" + uuid.uuid4().hex + ".parquet")
        df.to_parquet(path_df)

        # queue celery task
        inputs = TrainImageTaskInputs(
            user=user,
            path=self.path,
            path_df=path_df,
            project_slug=project,
            model_name=model_name,
            training_kind=training_kind,
            scheme=scheme,
            scheme_labels=scheme_labels,
            col_label=col_label,
            col_text=col_text,
            base_model=base_model,
            params=params,
            test_size=test_size,
            loss=loss,
            class_balance=class_balance,
            class_min_freq=class_min_freq,
            fp16=fp16,
            exclude_labels=exclude_labels or [],
        )
        del df

        return self.task_registry.start_task(TrainImageTask.name, inputs)

    def start_predicting_task(
        self,
        project_slug: str,
        name: str,
        user: str,
        df: DataFrame | None,
        dataset: str,
        training_kind: str,
        scheme_labels: list[str],
        col_label: str | None = None,
        batch_size: int = 32,
        statistics: list | None = None,
        path_data: Path | None = None,
        path_train: Path | None = None,
        path_valid: Path | None = None,
        path_test: Path | None = None,
    ) -> str:
        """
        create a prediction task with a model
        """

        if not (self.path.joinpath(name)).exists():
            raise NotFoundError("The model does not exist")

        if df is None and dataset != "all":
            raise Exception("Dataframe is required for this dataset")

        file_name = f"predict_{dataset}.parquet"

        # write df on disk on a temporary file read by the worker
        path_df = None
        if df is not None:
            path_df = self.path.joinpath(name, "predict_image_" + uuid.uuid4().hex + ".parquet")
            df.to_parquet(path_df)

        # queue celery task
        inputs = PredictImageTaskInputs(
            user=user,
            path=self.path.joinpath(name),
            path_df=path_df,
            project_slug=project_slug,
            model_name=name,
            dataset=dataset,
            training_kind=training_kind,
            scheme_labels=scheme_labels,
            col_text="text",
            col_label=col_label,
            col_id_external="id_external",
            col_datasets="dataset",
            basemodel=self.get_base_model(name),
            file_name=file_name,
            batch=batch_size,
            statistics=statistics,
            path_data=path_data,
            path_train=path_train,
            path_valid=path_valid,
            path_test=path_test,
        )

        del df
        return self.task_registry.start_task(PredictImageTask.name, inputs)

    def delete(self, name: str) -> None:
        """
        Delete a model
        """
        if not self.models_service.delete_model(self.project_slug, name):
            raise NotFoundError("Model does not exist")
        try:
            if name and name != "":
                shutil.rmtree(self.path.joinpath(name))
                archive = (
                    Path(config.data_path)
                    / "projects"
                    / "static"
                    / self.project_slug
                    / f"{name}.tar.gz"
                )
                if archive.exists():
                    os.remove(archive)
        except Exception as e:
            raise Exception(f"Problem to delete model files : {e}")

    def rename(self, former_name: str, new_name: str) -> None:
        """
        Rename model
        """
        model = self.models_service.get_model(self.project_slug, former_name)
        if model is None:
            raise NotFoundError("Model does not exist")
        if (Path(model.path) / "status.log").exists():
            raise Exception("Model is currently computing")
        self.models_service.rename_model(self.project_slug, former_name, new_name)
        model_path = Path(model.path)
        new_path = model_path.parent / model_path.name.replace(former_name, new_name)
        os.rename(model_path, new_path)
        # exported archive follows the model name
        static = Path(config.data_path) / "projects" / "static" / self.project_slug
        if (static / f"{former_name}.tar.gz").exists():
            os.rename(static / f"{former_name}.tar.gz", static / f"{new_name}.tar.gz")

    def add_prediction(self, task_computing: TaskComputing[PredictImageTaskInputs]) -> None:
        if task_computing.inputs.dataset == "annotable":
            self.models_service.set_model_params(
                self.project_slug, task_computing.inputs.model_name, "predicted", True
            )
        if task_computing.inputs.dataset == "all":
            self.models_service.set_model_params(
                self.project_slug, task_computing.inputs.model_name, "predicted_all", True
            )
        print("Image prediction finished")

    def add_training(self, task_computing: TaskComputing[TrainImageTaskInputs]) -> None:
        """
        Persist completed image-classification model events.
        """
        self.models_service.add_model(
            kind="image",
            name=task_computing.inputs.model_name,
            user=task_computing.user,
            project=self.project_slug,
            scheme=task_computing.inputs.scheme or "default",
            params=task_computing.inputs.params.model_dump(),
            path=str(self.path.joinpath(task_computing.inputs.model_name)),
            status="trained",
        )
        self.models_service.set_model_params(
            self.project_slug,
            task_computing.inputs.model_name,
            "compressed",
            True,
        )
        print("Image model trained")

    def export_prediction(
        self,
        name: str,
        file_name: str = "predict.parquet",
        format: str = "parquet",
        col_id: str | None = None,
        labels: list[str] | None = None,
    ) -> FileResponse:
        """
        Export prediction, optionally restricted to rows predicted with one of `labels`
        """
        path = self.path.joinpath(name).joinpath(file_name)
        if not path.exists():
            raise FileNotFoundError(
                f"The file {file_name} does not exist for this model, please run prediction again."
            )
        if format not in ("parquet", "csv", "xlsx"):
            raise Exception("Format not supported")

        df = pd.read_parquet(path)
        # the text column holds the server path of the image: export the file name only
        if "text" in df.columns:
            df["text"] = df["text"].map(lambda p: Path(str(p)).name)
            df.rename(columns={"text": "image"}, inplace=True)
        if col_id is not None and "id_external" in df.columns:
            target_col = col_id.removeprefix("dataset_")
            df.rename(columns={"id_external": target_col}, inplace=True)
            df = df[[target_col] + [c for c in df.columns if c != target_col]]
        if labels:
            df = functions.filter_prediction_labels(df, labels)
        return functions.serve_temp_export(
            df, format, f"{Path(file_name).stem}.{format}", self.path.joinpath(name)
        )

    def export_image(self, name: str) -> StaticFileModel:
        """
        export model
        """
        file = f"{config.data_path}/projects/static/{self.project_slug}/{name}.tar.gz"
        if not Path(file).exists():
            raise NotFoundError("file does not exist")
        return StaticFileModel(
            name=f"{name}.tar.gz",
            path=f"{self.project_slug}/{name}.tar.gz",
        )

    def get_labels(self, model_name: str) -> list:
        with open(self.path.joinpath(model_name).joinpath("config.json"), "r") as f:
            r = json.load(f)
        return list(r["id2label"].values())

    def get_loss(self, model_name) -> dict | None:
        now = time.time()
        if model_name in self._loss_cache:
            cached_time, cached_loss = self._loss_cache[model_name]
            if (now - cached_time) < self._loss_cache_interval:
                return cached_loss
        try:
            with open(self.path.joinpath(model_name).joinpath("log_history.txt"), "r") as f:
                log = json.load(f)
            loss = pd.DataFrame(
                [
                    [
                        log[2 * i]["epoch"],
                        log[2 * i]["loss"],
                        log[2 * i + 1]["eval_loss"],
                    ]
                    for i in range(0, int((len(log)) / 2))
                ],
                columns=["epoch", "val_loss", "val_eval_loss"],
            ).to_json()
            result = json.loads(loss)
        except Exception:
            result = None
        self._loss_cache[model_name] = (now, result)
        return result

    def get_parameters(self, model_name) -> dict | None:
        path = self.path.joinpath(model_name).joinpath("parameters.json")
        if not path.exists():
            return None
        with open(path, "r") as f:
            return json.load(f)

    def get_informations(self, model_name) -> ModelInformationsModel:
        if not self.exists(model_name):
            raise NotFoundError(f"The model {model_name} does not exist")
        metrics = get_model_metrics(self.path.joinpath(model_name))
        if metrics is None:
            metrics = {}
        for key in metrics:
            if "training_kind" not in metrics[key]:
                metrics[key]["training_kind"] = "multiclass"
        return ModelInformationsModel(
            params=self.get_parameters(model_name),
            loss=self.get_loss(model_name),
            scores=ModelScoresModel(
                train_scores=metrics.get("train", None),
                internalvalid_scores=metrics.get("trainvalid", None),
                valid_scores=metrics.get("valid", None),
                test_scores=metrics.get("test", None),
                outofsample_scores=metrics.get("outofsample", None),
            ),
        )

    def get_base_model(self, model_name) -> str:
        with open(self.path.joinpath(model_name).joinpath("parameters.json"), "r") as f:
            data = json.load(f)
            if "base_model" in data:
                return data["base_model"]
            raise ValueError("No base_model found in parameters.json.")

    def get_eval_ids(self, model_name: str) -> list[str]:
        path = self.path.joinpath(model_name).joinpath("test_dataset_eval.csv")
        if not path.exists():
            raise FileNotFoundError("Evaluation ids file does not exist")
        return [str(i) for i in pd.read_csv(path, index_col=0).index]

    def get_train_ids(self, model_name: str) -> list[str]:
        path = self.path.joinpath(model_name).joinpath("train_dataset_eval.csv")
        if not path.exists():
            raise FileNotFoundError("Training ids file does not exist")
        return [str(i) for i in pd.read_csv(path, index_col=0).index]

    def get_prediction(self, model_name: str, cache_time: int = 120) -> pd.DataFrame:
        for key in list(self.cache_predictions.keys()):
            timestamp, _ = self.cache_predictions[key]
            if (datetime.now(timezone.utc) - timestamp).total_seconds() > cache_time:
                del self.cache_predictions[key]
        if model_name in self.cache_predictions:
            _, cached_df = self.cache_predictions[model_name]
            return cached_df
        path = self.path.joinpath(model_name).joinpath("predict_annotable.parquet")
        if not path.exists():
            raise FileNotFoundError("Prediction file does not exist")
        df = pd.read_parquet(path)
        self.cache_predictions[model_name] = (datetime.now(timezone.utc), df)
        return df

    def state(self) -> ImageModelsProjectStateModel:
        return ImageModelsProjectStateModel(
            options=self.base_models,
            available=self.available(),
            training=self.training(),
            base_parameters=self.params_default,
            deduplication=self.deduplication_state(),
        )

    # ------------------------------------------------------------------
    # Deduplication: near-duplicate images across train and test/valid
    #
    # The database (models table, kind="deduplication") is the source of
    # truth: a row is inserted only once a scan has completed. The SSCD
    # similarity matrix stays on disk in deduplication.parquet. There is one
    # scan per project; each scheme groups the images at its own threshold,
    # stored with its lock in the scheme params (so renaming or duplicating a
    # scheme keeps them, deleting it removes them).
    # ------------------------------------------------------------------

    DEDUPLICATION_NAME = "_deduplication"
    DEDUPLICATION_KIND = "deduplication"
    # groups larger than this only get the similarities to their first member
    MAX_GROUP_FOR_FULL_SIMILARITIES = 200

    def start_compute_deduplication(self, user: str) -> str:
        """
        Scan the project: SSCD embedding of every image and similarity matrix
        """
        if len(self.deduplication_training()) > 0:
            raise ValueError("A deduplication scan is already running.")
        inputs = ComputeDeduplicationTaskInput(
            user=user,
            project_slug=self.project_slug,
            path_deduplication=self.path_deduplication,
            path_data=self.path_data,
            path_models=self.path_models,
        )
        return self.task_registry.start_task(ComputeDeduplicationTask.name, inputs)

    def add_deduplication(
        self, computing_task: TaskComputing[ComputeDeduplicationTaskInput]
    ) -> None:
        """
        Register a completed scan in the database (called once the task has
        completed). The params.json written by the task becomes the row's
        parameters.
        """
        try:
            with open(self.path_deduplication.joinpath(PARAMS_FILE)) as f:
                params = json.load(f)
        except (OSError, json.JSONDecodeError):
            params = {}
        if self.models_service.model_exists(self.project_slug, self.DEDUPLICATION_NAME):
            self.models_service.delete_model(self.project_slug, self.DEDUPLICATION_NAME)
        self.models_service.add_model(
            kind=self.DEDUPLICATION_KIND,
            project=self.project_slug,
            name=self.DEDUPLICATION_NAME,
            user=computing_task.user,
            status="trained",
            scheme=None,
            params=params,
            path=str(self.path_deduplication),
        )
        self._deduplication_cache = None

    def deduplication_training(self) -> dict[str, TrainingState]:
        """
        Scan in progress
        """
        return {
            e.user: TrainingState(
                {
                    "name": self.DEDUPLICATION_NAME,
                    "status": "training",
                    "progress": self.task_registry.task_progress(e.id),
                }
            )
            for e in self.task_registry.project_computing_tasks(
                self.project_slug, kinds=[ComputeDeduplicationTask.name]
            )
        }

    def deduplication_available(self) -> bool:
        """
        A completed scan exists
        """
        return (
            self.models_service.model_exists(self.project_slug, self.DEDUPLICATION_NAME)
            and self.path_deduplication.joinpath(DEDUPLICATION_FILE).exists()
        )

    def deduplication_state(self) -> DeduplicationStateModel:
        return DeduplicationStateModel(
            available=self.deduplication_available(),
            training=self.deduplication_training(),
        )

    def clear_deduplication(self) -> None:
        """
        Delete the scan (the datasets changed): the project has to be scanned
        again. Schemes already deduplicated keep their label
        exclude_for_deduplication.
        """
        if self.models_service.model_exists(self.project_slug, self.DEDUPLICATION_NAME):
            self.models_service.delete_model(self.project_slug, self.DEDUPLICATION_NAME)
        for name in [DEDUPLICATION_FILE, PARAMS_FILE]:
            self.path_deduplication.joinpath(name).unlink(missing_ok=True)
        self._deduplication_cache = None

    def clean_failed_deduplication(self, task_id: str) -> None:
        """
        A scan killed before its own cleanup must not leave its run directory,
        but a run this task did not create must be kept
        """
        path_run = self.path_deduplication.joinpath(RUN_TMP_DIR)
        owner = path_run.joinpath(".task_id")
        if owner.exists() and owner.read_text().strip() == task_id:
            shutil.rmtree(path_run)

    def get_scheme_deduplication(self, scheme: str) -> dict[str, Any]:
        """
        Threshold of a scheme ({} if never grouped)
        """
        params = self.projects_service.get_scheme_params(self.project_slug, scheme)
        return dict(params.get("deduplication") or {})

    def set_scheme_deduplication(self, scheme: str, threshold: float) -> None:
        self.projects_service.update_scheme_params(
            self.project_slug, scheme, "deduplication", {"threshold": threshold}
        )

    def _load_deduplication_matrix(self) -> pd.DataFrame:
        """
        Similarity matrix of the scan, cached until the file changes
        """
        path = self.path_deduplication.joinpath(DEDUPLICATION_FILE)
        if not self.deduplication_available():
            raise NotFoundError("The project has not been scanned for duplicates.")
        mtime = path.stat().st_mtime
        if self._deduplication_cache is None or self._deduplication_cache[0] != mtime:
            self._deduplication_cache = (mtime, pd.read_parquet(path))
        return self._deduplication_cache[1]

    def get_deduplication_groups(
        self, threshold: float
    ) -> tuple[list[DeduplicationGroupModel], dict[str, int]]:
        """
        Groups of near-duplicate images at a threshold, from the stored
        similarity matrix (no SSCD run).
        - every (train, test/valid) pair with similarity >= threshold is an edge
        - groups are the connected components, so chains A~B~C end up together
        Returns the groups (by decreasing max similarity) and the number of
        images per dataset.
        """
        matrix = self._load_deduplication_matrix()
        return deduplication_groups(matrix, threshold, self.MAX_GROUP_FOR_FULL_SIMILARITIES)


DATASET_ORDER = {"train": 0, "valid": 1, "test": 2}


def deduplication_groups(
    matrix: pd.DataFrame, threshold: float, max_group_full: int = 200
) -> tuple[list[DeduplicationGroupModel], dict[str, int]]:
    """
    Connected components of the graph of (train, test/valid) pairs whose
    similarity is >= threshold. `matrix` rows are indexed by
    (id_internal, dataset) and its columns by id_internal, in the same order.
    """
    ids = [str(i) for i in matrix.index.get_level_values("id_internal")]
    datasets = [str(d) for d in matrix.index.get_level_values("dataset")]
    n_images: dict[str, int] = {}
    for d in datasets:
        n_images[d] = n_images.get(d, 0) + 1
    sims = matrix.to_numpy(dtype=np.float32)
    is_train = np.array([d == "train" for d in datasets], dtype=bool)
    train_pos = np.flatnonzero(is_train)
    eval_pos = np.flatnonzero(~is_train)
    if len(train_pos) == 0 or len(eval_pos) == 0:
        return [], n_images

    # edges train <-> test/valid
    rows, cols = np.nonzero(sims[np.ix_(train_pos, eval_pos)] >= threshold)
    edges = list(zip(train_pos[rows].tolist(), eval_pos[cols].tolist()))

    parent: dict[int, int] = {}

    def find(x: int) -> int:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    components: dict[int, list[int]] = {}
    for node in parent:
        components.setdefault(find(node), []).append(node)
    max_sim: dict[int, float] = {}
    for a, b in edges:
        root = find(a)
        max_sim[root] = max(max_sim.get(root, -1.0), float(sims[a, b]))

    raw = []
    for root, nodes in components.items():
        nodes = sorted(nodes, key=lambda n: (DATASET_ORDER.get(datasets[n], 9), ids[n]))
        ref = nodes if len(nodes) <= max_group_full else nodes[:1]
        group_sims = np.round(sims[np.ix_(ref, nodes)].astype(float), 3).tolist()
        raw.append((round(max_sim[root], 3), nodes, group_sims))
    raw.sort(key=lambda g: (-g[0], ids[g[1][0]]))

    groups = [
        DeduplicationGroupModel(
            group_id=group_id,
            members=[
                DeduplicationMemberModel(id=ids[n], dataset=datasets[n])  # ty: ignore[invalid-argument-type]
                for n in nodes
            ],
            max_similarity=similarity,
            similarities=group_sims,
        )
        for group_id, (similarity, nodes, group_sims) in enumerate(raw)
    ]
    return groups, n_images
