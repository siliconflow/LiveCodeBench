""" Utilities for running functions in parallel processes. """

import sys
import resource
import multiprocessing as mp
import queue
import traceback
from enum import Enum
from typing import Callable, Optional, Dict, Any, List, Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed, TimeoutError

import attrs
import tqdm


class FuncTimeoutError(TimeoutError):
    pass


def generate_queue() -> mp.Queue:
    """
    Generates a queue that can be shared amongst processes
    Returns:
        (multiprocessing.Queue): A queue instance
    """
    manager = mp.Manager()
    return manager.Queue()


QueueEmptyException = queue.Empty


def run_func_in_process(
    func: Callable,
    *args,
    _timeout: Optional[int] = None,
    _use_spawn: bool = True,
    **kwargs,
):
    mode = "spawn" if _use_spawn else "fork"
    with ProcessPoolExecutor(
        max_workers=1,
        mp_context=mp.get_context(mode),
    ) as pool:
        future = pool.submit(func, *args, **kwargs)
        try:
            result = future.result(timeout=_timeout)
            return result
        except TimeoutError:
            raise FuncTimeoutError


class TaskRunStatus(Enum):
    SUCCESS = 0
    EXCEPTION = 1
    TIMEOUT = 2
    PROCESS_EXPIRED = 3


@attrs.define(eq=False, repr=False)
class TaskResult:
    status: TaskRunStatus

    result: Optional[Any] = None
    exception_tb: Optional[str] = None
    index: int = -1

    def is_success(self) -> bool:
        return self.status == TaskRunStatus.SUCCESS

    def is_timeout(self) -> bool:
        return self.status == TaskRunStatus.TIMEOUT

    def is_exception(self) -> bool:
        return self.status == TaskRunStatus.EXCEPTION

    def is_process_expired(self) -> bool:
        return self.status == TaskRunStatus.PROCESS_EXPIRED


def initializer(limit):
    """Set maximum amount of memory each worker process can allocate."""
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    resource.setrlimit(resource.RLIMIT_AS, (limit, hard))


def run_tasks_in_parallel_iter(
    func: Callable,
    tasks: List[Any],
    num_workers: int = 2,
    timeout_per_task: Optional[int] = None,
    use_progress_bar: bool = False,
    progress_bar_desc: Optional[str] = None,
    max_tasks_per_worker: Optional[int] = None,
    use_spawn: bool = True,
    max_mem: int = 1024 * 1024 * 1024 * 4,
) -> Iterator[TaskResult]:
    mode = "spawn" if use_spawn else "fork"

    with ProcessPoolExecutor(
        max_workers=num_workers,
        mp_context=mp.get_context(mode),
    ) as pool:
        future_to_idx = {}
        for idx, task in enumerate(tasks):
            future = pool.submit(func, task)
            future_to_idx[future] = idx

        if use_progress_bar:
            pbar = tqdm.tqdm(
                desc=progress_bar_desc,
                total=len(tasks),
                dynamic_ncols=True,
                file=sys.stdout,
            )
        else:
            pbar = None

        succ = timeouts = exceptions = 0

        for future in as_completed(future_to_idx, timeout=timeout_per_task):
            idx = future_to_idx[future]
            try:
                result = future.result()
                yield TaskResult(
                    status=TaskRunStatus.SUCCESS,
                    result=result,
                    index=idx,
                )
                succ += 1
            except TimeoutError:
                yield TaskResult(status=TaskRunStatus.TIMEOUT, index=idx)
                timeouts += 1
            except Exception:
                exception_tb = traceback.format_exc()
                yield TaskResult(
                    status=TaskRunStatus.EXCEPTION,
                    exception_tb=exception_tb,
                    index=idx,
                )
                exceptions += 1

            if pbar is not None:
                pbar.update(1)
                pbar.set_postfix(succ=succ, timeouts=timeouts, exc=exceptions, p_exp=0)
                sys.stdout.flush()
                sys.stderr.flush()


def run_tasks_in_parallel(
    func: Callable,
    tasks: List[Any],
    num_workers: int = 2,
    timeout_per_task: Optional[int] = None,
    use_progress_bar: bool = False,
    progress_bar_desc: Optional[str] = None,
    max_tasks_per_worker: Optional[int] = None,
    use_spawn: bool = True,
) -> List[TaskResult]:
    """
    Args:
        func: The function to run. The function must accept a single argument.
        tasks: A list of tasks i.e. arguments to func.
        num_workers: Maximum number of parallel workers.
        timeout_per_task: The timeout, in seconds, to use per task.
        use_progress_bar: Whether to use a progress bar. Defaults False.
        progress_bar_desc: String to display in the progress bar. Default None.
        max_tasks_per_worker: Maximum number of tasks assigned to a single
        process / worker. None means infinite.
            Use 1 to force a restart.
        use_spawn: The 'spawn' multiprocess context is used. 'fork' otherwise.
    Returns:
        A list of TaskResult objects, one per task.
    """

    task_results: List[TaskResult] = sorted(
        run_tasks_in_parallel_iter(
            func=func,
            tasks=tasks,
            num_workers=num_workers,
            timeout_per_task=timeout_per_task,
            use_progress_bar=use_progress_bar,
            progress_bar_desc=progress_bar_desc,
            max_tasks_per_worker=max_tasks_per_worker,
            use_spawn=use_spawn,
        ),
        key=lambda r: r.index,
    )

    return task_results
