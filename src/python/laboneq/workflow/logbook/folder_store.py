# Copyright 2024 Zurich Instruments AG
# SPDX-License-Identifier: Apache-2.0

"""Implementation of logbook which stores data in a folder."""

from __future__ import annotations

import datetime
import json
import logging
import re
import sys
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, cast

from laboneq.workflow.blocks import Namespace
from laboneq.workflow.recorder import Artifact
from laboneq.workflow.timestamps import local_date_stamp, local_timestamp, utc_now

from . import Logbook, LogbookStore
from .deduplication import DeduplicationCache
from .serializer import SerializationNotSupportedError, SerializeOpener
from .serializer import (
    serialize as default_serialize,
)
from .simple_serializer import NOT_SIMPLE, SimpleType, simple_serialize

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import IO

    from laboneq.workflow import Workflow, WorkflowResult
    from laboneq.workflow.result import TaskResult
    from laboneq.workflow.typing import SimpleDict

_logger = logging.getLogger(__name__)


def _sanitize_filename(filename: str) -> str:
    """Sanitize a filename to make it Windows compatible."""
    return re.sub(r'[_<>:"/|\\?*\x00-\x1f-]+', "-", filename)


class SaveMode(Enum):
    """An enumeration for specifying how task inputs and outputs are saved.

    The modes are:

    - `WARN`: The inputs and outputs are saved when possible. If unsupported
      types which cannot be saved are encountered, a warning message is logged.
    - `RAISE`: The inputs and outputs are always saved. If unsupported types
      which cannot be saved are encountered, an exception is raised.
    - `SKIP`: The task and workflow inputs and outputs are not saved.
    """

    WARN = "WARN"
    RAISE = "RAISE"
    SKIP = "SKIP"


class FolderStore(LogbookStore):
    """A folder-based store that stores workflow results and artifacts in a folder.

    The store produces an log file `.jsonl`, and in some cases external files.
    An external file is generated when an object to be saved is too large to
    fit nicely into the log file, and when it happens, the logfile will have a
    reference pointing into the file the data was saved to.

    For tasks which are marked as not to be saved, their inputs and outputs are
    omitted from logfiles and from generating any external files.

    Arguments:
        folder:
            The root path for the folder store.
        serialize:
            The folder store serializer to use. It defaults to
            `laboneq.workflow.logbook.serializer.serializer`.
        save_mode:
            Controls whether the folder store saves task and workflow inputs
            and outputs and whether a warning is logged or an error is raised
            when an unsupported input or output is encountered.
    """

    def __init__(
        self,
        folder: Path | str,
        serialize: Callable | None = None,
        *,
        save_mode: str | SaveMode = SaveMode.WARN,
    ):
        self._folder = _to_long_path(folder)
        self._folder.mkdir(parents=True, exist_ok=True)
        if serialize is None:
            serialize = default_serialize
        self._serialize = serialize
        self._save_mode = self._convert_save_mode(save_mode)

    def create_logbook(
        self, workflow: Workflow, start_time: datetime.datetime
    ) -> Logbook:
        """Create a new logbook for the given workflow."""
        day = local_date_stamp(start_time)

        if workflow.storage_key:
            log_path_stem = Path(self._folder, day, *workflow.storage_key)
            if not log_path_stem.resolve().is_relative_to(self._folder.resolve()):
                raise ValueError(
                    f"Workflow storage_key {workflow.storage_key!r} escapes the store folder."
                )
            log_path_stem.mkdir(parents=True, exist_ok=True)
        else:
            log_path_stem = Path(self._folder, day)
            log_path_stem.mkdir(parents=False, exist_ok=True)

        assert workflow.name is not None
        folder_name = self._unique_workflow_folder_name(
            workflow.name, start_time, log_path_stem
        )

        return FolderLogbook(
            log_path_stem / folder_name,
            serialize=self._serialize,
            save_mode=self._save_mode,
        )

    def save_mode(self, save_mode: str | SaveMode | None = None) -> SaveMode:
        """Set or retrieve the saving mode.

        Arguments:
            save_mode:
                The new save mode to set or `None` to leave the
                save mode unchanged.

        Returns:
            The set or existing save mode.
        """
        if save_mode is not None:
            self._save_mode = self._convert_save_mode(save_mode)
        return self._save_mode

    def _convert_save_mode(self, save_mode: str | SaveMode):
        if isinstance(save_mode, str):
            save_mode = save_mode.upper()
        return SaveMode(save_mode)

    def _unique_workflow_folder_name(
        self,
        workflow_name: str,
        start_time: datetime.datetime,
        log_path_stem: Path | None = None,
    ) -> str:
        """Generate a unique workflow folder name within the storage folder.

        Arguments:
            workflow_name: The name of the workflow.
            start_time: The start time of the workflow execution.
            log_path_stem: The directory in which to check for uniqueness.
                Defaults to ``self._folder / day``.

        Returns:
            A unique name for the folder.
        """
        day = local_date_stamp(start_time)
        ts = local_timestamp(start_time)
        workflow_name = _sanitize_filename(workflow_name)
        search_dir = log_path_stem if log_path_stem is not None else self._folder / day
        count = 0
        while True:
            if count > 0:
                potential_name = f"{ts}-{workflow_name}-{count}"
            else:
                potential_name = f"{ts}-{workflow_name}"
            if not (search_dir / potential_name).exists():
                return potential_name
            count += 1

    def __eq__(self, other: object):
        if not isinstance(other, type(self)):
            return NotImplemented
        return self._folder == other._folder

    @property
    def folder(self) -> Path:
        return self._folder


class FolderLogbookOpener(SerializeOpener):
    """A serialization file opener for the FolderStore and FolderLogbook.

    Files are opened in the logbook folder with the base filename being
    `{artifact_name}-{suffix}.{ext}`. The dash is omitted if the suffix
    is empty.

    Arguments:
        logbook:
            The logbook files will be opened for.
        artifact_name:
            The name of the artifact being serialized.
        serializer_options:
            The options for the serializer.
    """

    def __init__(
        self,
        logbook: FolderLogbook,
        artifact_name: str,
        serializer_options: SimpleDict,
    ):
        self._logbook = logbook
        self._artifact_name = artifact_name
        self._serializer_options = serializer_options
        self._artifact_files = ArtifactFiles()

    def open(
        self,
        ext: str,
        *,
        encoding: str | None = None,
        suffix: str | None = None,
        description: str | None = None,
        binary: bool = False,
    ) -> IO:
        """Open the requested file in the logbook folder."""
        mode = "wb" if binary else "w"
        suffix = f"-{suffix}" if suffix else ""
        filename = self._logbook._unique_filename(
            f"{self._artifact_name}{suffix}.{ext}",
        )
        path = self._logbook._folder / filename
        self._artifact_files.add(filename, description)
        return path.open(mode=mode, encoding=encoding)

    def options(self) -> dict:
        """Return the serializer options."""
        return self._serializer_options

    def name(self) -> str:
        """Return a name for the object being serialized."""
        return self._artifact_name

    def artifact_files(self) -> ArtifactFiles:
        """Return the list of files that were opened."""
        return self._artifact_files


class ArtifactFiles:
    """A record of files opened for an artifact."""

    def __init__(self):
        self._files = []

    def add(self, filename: str, description: str | None = None) -> None:
        """Add the specified file to the list of opened files."""
        entry = {
            "filename": filename,
        }
        if description is not None:
            entry["description"] = description
        self._files.append(entry)

    def as_dicts(self) -> list[dict[str, str]]:
        """Return a list of dictionaries describing the opened files.

        The returned dictionaries consist of:
        ```python
        {
            "filename": <filename>,
            "description": <description>,
        }
        ```

        The `description` is omitted if none was supplied by the
        serializer.
        """
        return self._files


class FolderLogbook(Logbook):
    """A logbook that stores a workflow's results and artifacts in a folder."""

    def __init__(
        self,
        folder: Path | str,
        serialize: Callable[[object, FolderLogbookOpener], None],
        save_mode: SaveMode,
    ) -> None:
        self._folder = _to_long_path(folder)
        self._folder.mkdir(parents=False, exist_ok=False)
        self._log = Path(self._folder / "log.jsonl")
        self._log.touch(exist_ok=False)
        self._serialize = serialize
        self._save_mode = save_mode
        self._deduplication_cache: DeduplicationCache = DeduplicationCache()

    def _unique_filename(
        self,
        filename: str,
    ) -> str:
        """Generate a unique filename within the workflow folder.

        Arguments:
            filename: The name of the file with its extension.

        Returns:
            A unique name for the file.
        """
        filename = _sanitize_filename(filename)
        filepath = Path(filename)
        stem, suffix = filepath.stem, filepath.suffix

        count = 0
        while True:
            if count > 0:
                potential_name = f"{stem}-{count}{suffix}"
            else:
                potential_name = f"{stem}{suffix}"
            file_path = self._folder / potential_name
            if not file_path.exists():
                return potential_name
            count += 1

    def _append_log(self, data: dict[str, object]) -> None:
        with self._log.open(mode="a", encoding="utf-8") as f:
            json.dump(data, f)
            f.write("\n")

    def _save(self, artifact: Artifact, *, deduplicate=True) -> ArtifactFiles:
        """Store an artifact in one or more files."""
        opts = artifact.options.copy()
        files = (
            cast(
                ArtifactFiles,
                self._deduplication_cache.get_from_object(
                    artifact.obj, artifact.options
                ),
            )
            if deduplicate
            else None
        )
        if files is None:
            opener = FolderLogbookOpener(self, artifact.name, opts)
            self._serialize(artifact.obj, opener)
            files = opener.artifact_files()
            self._deduplication_cache.store_object(
                artifact.obj, artifact.options, files
            )
        return files

    def _save_io(
        self,
        artifact: Artifact,
    ) -> str | list[dict[str, str | bool]]:
        """Save workflow and task inputs and outputs, honouring the specified save_mode."""
        if self._save_mode == SaveMode.SKIP:
            return [{"skipped": True}]
        try:
            ref = self._save(artifact)
        except SerializationNotSupportedError as e:
            if self._save_mode == SaveMode.RAISE:
                raise
            _logger.warning(str(e))
            return [{"error": str(e)}]
        return ref.as_dicts()

    def _save_input(
        self,
        inpt: dict[str, object],
        name_hint: str,
    ) -> dict[str, SimpleType | list[dict[str, str]]]:
        """Store artifacts for task or workflow inputs."""
        input_dict: dict[str, SimpleType | list[dict[str, str]]] = {}
        for k, v in inpt.items():
            simple = simple_serialize(v)
            if simple is not NOT_SIMPLE:
                input_dict[k] = simple
            else:
                input_dict[k] = self._save_io(Artifact(f"{name_hint}.{k}", v))
        return input_dict

    def _save_output(
        self,
        result: object,
        name_hint: str,
    ) -> str | dict[str, SimpleType | list[dict[str, str | bool]]]:
        """Store artifacts for task or workflow results."""
        simple = simple_serialize(result)
        if simple is not NOT_SIMPLE:
            return simple

        if isinstance(result, Namespace):
            # A return block Namespace is equivalent to
            # just its underlying dictionary of values:
            result = vars(result)

        if not isinstance(result, dict):
            return self._save_io(Artifact(f"{name_hint}", result))

        result_dict: dict[str, SimpleType | list[dict[str, str | bool]]] = {}
        for k, v in result.items():
            key = str(k)
            simple = simple_serialize(v)
            if simple is not NOT_SIMPLE:
                result_dict[key] = simple
            else:
                result_dict[key] = self._save_io(
                    Artifact(f"{name_hint}.{key}", v),
                )
        return result_dict

    @staticmethod
    def _unwrap_index(index: tuple) -> list[str]:
        return [str(idx) for idx in index]

    def _create_name_hint(self, obj: WorkflowResult | TaskResult) -> str:
        if obj.index:
            return "-".join([obj.name, *self._unwrap_index(obj.index)])
        return obj.name

    def on_start(self, workflow_result: WorkflowResult) -> None:
        """Called when the workflow execution starts."""
        # TODO: Allow workflows to also specify @workflow(save=False)
        self._append_log(
            {
                "event": "start",
                "workflow": workflow_result.name,
                "index": self._unwrap_index(workflow_result.index),
                "time": str(utc_now(workflow_result.start_time)),
                "input": self._save_input(
                    workflow_result.input,
                    name_hint=f"{self._create_name_hint(workflow_result)}.input",
                ),
            },
        )

    def on_end(self, workflow_result: WorkflowResult) -> None:
        """Called when the workflow execution ends."""
        # TODO: Allow workflows to also specify @workflow(save=False)
        self._append_log(
            {
                "event": "end",
                "workflow": workflow_result.name,
                "index": self._unwrap_index(workflow_result.index),
                "time": str(utc_now(workflow_result.end_time)),
                "output": self._save_output(
                    workflow_result.output,
                    name_hint=f"{self._create_name_hint(workflow_result)}.output",
                ),
            },
        )

    def on_error(
        self,
        workflow_result: WorkflowResult,
        error: Exception,
    ) -> None:
        """Called when the workflow raises an exception."""
        self._append_log(
            {
                "event": "error",
                "workflow": workflow_result.name,
                "time": str(utc_now(workflow_result.end_time)),
                "index": self._unwrap_index(workflow_result.index),
                "error": repr(error),
            },
        )

    def on_task_start(
        self,
        task: TaskResult,
    ) -> None:
        """Called when a task begins execution."""
        entry = {
            "event": "task_start",
            "task": task.name,
            "index": self._unwrap_index(task.index),
            "time": str(utc_now(task.start_time)),
        }
        if task.task.save:
            entry["input"] = self._save_input(
                task.input,
                name_hint=f"{self._create_name_hint(task)}.input",
            )
        self._append_log(entry)

    def on_task_end(
        self,
        task: TaskResult,
    ) -> None:
        """Called when a task ends execution."""
        entry = {
            "event": "task_end",
            "task": task.name,
            "index": self._unwrap_index(task.index),
            "time": str(utc_now(task.end_time)),
        }
        if task.task.save:
            entry["output"] = self._save_output(
                task.output,
                name_hint=f"{self._create_name_hint(task)}.output",
            )
        self._append_log(entry)

    def on_task_error(
        self,
        task: TaskResult,
        error: Exception,
    ) -> None:
        """Called when a task raises an exception."""
        self._append_log(
            {
                "event": "task_error",
                "task": task.name,
                "index": self._unwrap_index(task.index),
                "error": repr(error),
                "time": str(utc_now(task.end_time)),
            },
        )

    def comment(self, message: str) -> None:
        """Called to leave a comment."""
        self._append_log(
            {
                "event": "comment",
                "message": message,
                "time": str(utc_now()),
            },
        )

    def log(self, level: int, message: str, *args: object) -> None:
        """Called to leave a log message."""
        self._append_log(
            {
                "event": "log",
                "message": message % args,
                "time": str(utc_now()),
                "level": level,
            },
        )

    def save(
        self,
        artifact: Artifact,
    ) -> None:
        """Called to save an artifact."""
        ref = self._save(artifact, deduplicate=False)
        self._append_log(
            {
                "event": "artifact",
                "time": str(utc_now(artifact.timestamp)),
                "artifact_name": artifact.name,
                "artifact_type": type(artifact.obj).__name__,
                "artifact_metadata": artifact.metadata,
                "artifact_options": artifact.options,
                "artifact_files": ref.as_dicts(),
            },
        )


def _to_long_path(path: Path | str) -> Path:
    r"""Convert the supplied path so that it uses long path names on Windows.

    Prefixing an absolute path on Windows systems with `\\?\` extends the maximum
    path length to ~32767. For network shares, the prefix must be `\\?\UNC\`
    instead. This function resolves the provided path and prepends the
    appropriate prefix.

    For other operating systems, this function converts the input to a Path.
    """
    if sys.platform != "win32":
        return Path(path)

    abs_path = str(Path(path).resolve())

    if abs_path.startswith("\\\\?\\"):
        return Path(path)

    if abs_path.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + abs_path.removeprefix("\\\\"))

    return Path("\\\\?\\" + abs_path)
