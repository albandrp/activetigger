"""
Near-duplicate detection between the train set and the test/valid sets of an
image project.

Rationale :
- Load the images of the train, valid and test sets
- Compute an SSCD embedding for every image (Self-Supervised Copy Detection,
  Pizzi et al. 2022, Meta AI), L2-normalised so dot product == cosine similarity
- Compute the similarity matrix between all the images
- Save it in deduplication.parquet: grouping at a threshold is then instant
  (see ImageModels.get_deduplication_groups) and never needs a new SSCD run

SSCD is trained to recognise copies of the same image even after cropping,
resizing or recolouring. Ordinary nearest neighbours sit around 0.2, so a
threshold between 0.45 and 0.9 separates duplicates from look-alikes.
"""

import gc
import json
import math
import shutil
import urllib.request
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from activetigger.config import config
from activetigger.datamodels import EventsDict
from activetigger.functions import get_device, release_device_memory
from activetigger.monitoring import TaskTimer
from celery.exceptions import TaskRevokedError

from task_manager.active_tigger_task import UpdateProgressMethod
from task_manager.task_input import TaskInputs

SSCD_URL = "https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt"
SSCD_FILENAME = "sscd_disc_mixup.torchscript.pt"
SSCD_MODEL_NAME = "sscd_disc_mixup"
# SSCD authors' preprocessing: short side to 288
SSCD_RESIZE = 288

DEDUPLICATION_FILE = "deduplication.parquet"
PARAMS_FILE = "params.json"
# ownership marker: the API only removes a failed run it can match to this task
RUN_OWNER_FILE = ".task_id"
# the run is written here, then moved in place of the stored one when complete
RUN_TMP_DIR = "run_tmp"


class ComputeDeduplicationTaskInput(TaskInputs[str]):
    path_deduplication: Path
    path_data: Path
    path_models: Path
    batch_size: int = 32


def ensure_sscd_weights(path_models: Path) -> Path:
    """
    Download the SSCD TorchScript weights once into the shared models folder.
    Written to a temp file then renamed so a concurrent/aborted download never
    leaves a truncated file behind.
    """
    target_dir = path_models.joinpath("sscd")
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir.joinpath(SSCD_FILENAME)
    if target.exists() and target.stat().st_size > 0:
        return target
    tmp = target.with_suffix(f".part{np.random.randint(1_000_000)}")
    try:
        print(f"Downloading SSCD weights to {target}", flush=True)
        with urllib.request.urlopen(SSCD_URL, timeout=300) as resp, open(tmp, "wb") as out:
            while True:
                buf = resp.read(1 << 20)
                if not buf:
                    break
                out.write(buf)
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    return target


def encode_sscd(
    paths: pd.Series,
    weights_path: Path,
    update_progress: UpdateProgressMethod,
    progress_range: tuple[float, float] = (0.0, 100.0),
    batch_size: int = 32,
    is_aborted: Callable[[], bool] | None = None,
) -> pd.DataFrame:
    """
    L2-normalised SSCD embeddings. `paths` is indexed by id_internal, values
    are image paths. Unreadable images are skipped (absent from the result).
    """
    try:
        import torch  # type: ignore[import]
        import torchvision.transforms as T  # type: ignore[import]
        from PIL import Image  # type: ignore[import]
    except ImportError as e:
        raise ImportError("Deduplication requires torch, torchvision and pillow") from e

    device = get_device()
    tf = T.Compose(
        [
            T.Resize(SSCD_RESIZE),
            T.CenterCrop(SSCD_RESIZE),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    model = None
    try:
        model = torch.jit.load(str(weights_path), map_location="cpu").to(device).eval()
        ids = list(paths.index)
        files = list(paths.values)
        n = len(files)
        total_batches = max(1, math.ceil(n / batch_size))
        lo, hi = progress_range
        kept_ids: list[str] = []
        vectors: list[np.ndarray] = []
        with torch.no_grad():
            for i, start in enumerate(range(0, n, batch_size), 1):
                if is_aborted is not None and is_aborted():
                    raise TaskRevokedError()
                tensors = []
                for id_, p in zip(
                    ids[start : start + batch_size], files[start : start + batch_size]
                ):
                    try:
                        with Image.open(p) as im:
                            tensors.append(tf(im.convert("RGB")))
                        kept_ids.append(str(id_))
                    except Exception as ex:
                        print(f"Skip image {p}: {ex}")
                if tensors:
                    feats = model(torch.stack(tensors).to(device))
                    feats = torch.nn.functional.normalize(feats.float(), dim=-1)
                    vectors.append(feats.cpu().numpy())
                update_progress(lo + (hi - lo) * i / total_batches, "Embedding images")
        emb = np.vstack(vectors) if vectors else np.zeros((0, 512), dtype=np.float32)
        return pd.DataFrame(emb, index=pd.Index(kept_ids, name="id_internal"))
    finally:
        if model is not None:
            del model
        gc.collect()
        release_device_memory()


def similarity_matrix(embeddings: pd.DataFrame, datasets: pd.Series) -> pd.DataFrame:
    """
    Cosine similarity between all the images (embeddings are L2-normalised).
    Rows are indexed by (id_internal, dataset), columns by id_internal.
    """
    emb = embeddings.to_numpy(dtype=np.float32)
    sims = np.clip(emb @ emb.T, -1.0, 1.0).astype(np.float32)
    ids = [str(i) for i in embeddings.index]
    index = pd.MultiIndex.from_arrays(
        [ids, [str(datasets[i]) for i in embeddings.index]], names=["id_internal", "dataset"]
    )
    return pd.DataFrame(sims, index=index, columns=ids)


class ComputeDeduplication:
    """
    Compute the SSCD similarity matrix of an image project.

    One scan per project: the result is shared by all the schemes, each
    scheme then groups the images at its own threshold.
    """

    def __init__(
        self,
        unique_id: str,
        inputs: ComputeDeduplicationTaskInput,
        is_aborted: Callable[[], bool],
        update_progress: UpdateProgressMethod,
    ):
        self.unique_id = unique_id
        self.is_aborted = is_aborted
        self.update_progress = update_progress
        self.path_data = inputs.path_data
        self.path_models = inputs.path_models
        self.batch_size = inputs.batch_size
        self.timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")

        self.path_deduplication = inputs.path_deduplication
        self.path_deduplication.mkdir(parents=True, exist_ok=True)

        # claim the run directory atomically: two scans cannot run at once
        self.path_run = self.path_deduplication.joinpath(RUN_TMP_DIR)
        try:
            self.path_run.mkdir()
        except FileExistsError:
            raise ValueError("A deduplication scan is already running.") from None
        self.path_run.joinpath(RUN_OWNER_FILE).write_text(self.unique_id)

    def __stop_process_opportunity(self):
        """stop process by the user"""
        if self.is_aborted():
            raise TaskRevokedError()

    def __load_data(self) -> pd.DataFrame:
        """
        Image paths (text column) and dataset of the train, valid and test sets
        """
        frames = []
        for dataset, file in [
            ("train", config.train_file),
            ("valid", config.valid_file),
            ("test", config.test_file),
        ]:
            path = self.path_data.joinpath(file)
            if path.is_file():
                df = pd.read_parquet(path, columns=["text"])
                df["dataset"] = dataset
                frames.append(df)
        df = pd.concat(frames)
        df.index = df.index.astype(str)
        if (df["dataset"] == "train").sum() == 0 or (df["dataset"] != "train").sum() == 0:
            raise ValueError("Deduplication needs a train set and a test or validation set.")
        return df

    def __save(self, matrix: pd.DataFrame, n_images: dict[str, int]) -> None:
        """
        Write the matrix and the parameters, then replace the stored scan
        """
        matrix.to_parquet(self.path_run.joinpath(DEDUPLICATION_FILE))
        with open(self.path_run.joinpath(PARAMS_FILE), "w") as f:
            json.dump(
                {
                    "model": SSCD_MODEL_NAME,
                    "timestamp": self.timestamp,
                    "n_images": n_images,
                    "path_data": str(self.path_data),
                },
                f,
            )
        self.path_run.joinpath(RUN_OWNER_FILE).unlink()
        for name in [DEDUPLICATION_FILE, PARAMS_FILE]:
            self.path_run.joinpath(name).replace(self.path_deduplication.joinpath(name))
        shutil.rmtree(self.path_run)

    def run(self) -> EventsDict:
        """
        Compute the similarity matrix
            - load the image paths
            - compute the SSCD embeddings
            - compute and save the similarity matrix
        """
        task_timer = TaskTimer(compulsory_steps=["setup", "embeddings", "save_files"])
        df = embeddings = matrix = None
        try:
            task_timer.start("setup")
            self.update_progress(1)
            df = self.__load_data()
            weights = ensure_sscd_weights(self.path_models)
            self.update_progress(2, "SSCD weights ready")
            task_timer.stop("setup")

            task_timer.start("embeddings")
            embeddings = encode_sscd(
                df["text"],
                weights,
                self.update_progress,
                progress_range=(2, 95),
                batch_size=self.batch_size,
                is_aborted=self.is_aborted,
            )
            task_timer.stop("embeddings")
            self.__stop_process_opportunity()

            task_timer.start("save_files")
            self.update_progress(96, "Computing similarities")
            matrix = similarity_matrix(embeddings, df["dataset"])
            n_images = {
                str(k): int(v)
                for k, v in matrix.index.get_level_values("dataset").value_counts().items()
            }
            self.__save(matrix, n_images)
            task_timer.stop("save_files")
            self.update_progress(100)

            return EventsDict({"events": task_timer.get_events()})

        except Exception:
            # the stored scan (if any) is left untouched
            if self.path_run.exists():
                shutil.rmtree(self.path_run)
            raise
        finally:
            del df, embeddings, matrix
            gc.collect()
            release_device_memory()
