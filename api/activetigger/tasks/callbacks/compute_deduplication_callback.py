# use task specification to ensure name and return are in sync with task_manager
from task_manager.tasks.compute_deduplication_task import (
    ComputeDeduplicationTask,
    ComputeDeduplicationTaskResult,
)

# ensure the callback definition is what we expect by using the TaskCallback abstraction
from activetigger.tasks.task_callback import TaskCallback


class ComputeDeduplicationCallback(TaskCallback):
    # task_name is used to identify which callback to execute
    task_name = ComputeDeduplicationTask.name

    # the on_complete method will be executed when a task succeeds
    # it will be executed from the orchestrator allowing using its dependencies (db and all)
    @classmethod
    def on_complete_task_specific(
        cls,
        task_id: str,
        task_result: ComputeDeduplicationTaskResult,
        project_manager,
        computing_task,
    ):
        if project_manager.imagemodels is not None:
            project_manager.imagemodels.add_deduplication(computing_task)

    # a scan killed before its own cleanup must not leave its run directory,
    # but a run this task did not create must be kept
    @classmethod
    def on_failure_task_specific(cls, task_id, task_report, project_manager, computing_task):
        if project_manager is not None and project_manager.imagemodels is not None:
            project_manager.imagemodels.clean_failed_deduplication(task_id)
