from activetigger.datamodels import EventsDict

from task_manager.active_tigger_task import AbortableActiveTiggerTask, QueueName
from task_manager.celery import celery_app
from task_manager.task_names import TaskNames
from task_manager.tasks.compute_deduplication import (
    ComputeDeduplication,
    ComputeDeduplicationTaskInput,
)


# Return type must be a dict, a BaseModel would not be serialized by Celery
class ComputeDeduplicationTaskResult(EventsDict):
    project_slug: str


class ComputeDeduplicationTask(AbortableActiveTiggerTask):
    name: TaskNames = "compute_deduplication"
    # SSCD embeddings: GPU task unless CPU_only mode
    queue = QueueName.GPU


@celery_app.task(
    bind=True,
    name=ComputeDeduplicationTask.name,
    queue=ComputeDeduplicationTask.queue,
    base=ComputeDeduplicationTask,
    pydantic=True,
)
def compute_deduplication(
    self: ComputeDeduplicationTask, inputs: ComputeDeduplicationTaskInput
) -> ComputeDeduplicationTaskResult:
    task = ComputeDeduplication(
        self.request.id, inputs, is_aborted=self.is_aborted, update_progress=self.update_progress
    )
    r = task.run()
    return {"events": r["events"], "project_slug": inputs.project_slug}
