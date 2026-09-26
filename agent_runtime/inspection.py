"""Read-only execution inspection API.

This module provides a read-only inspection API for Agent Execution Runtime,
allowing callers to inspect an existing execution and retrieve its current
persisted state, execution metadata, status, recovery state and progress
information.

It establishes the foundation for journal inspection, time-travel debugging and
execution branching without introducing parallel state-management abstractions
or modifying any existing journal/checkpoint/recovery semantics.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from .events import Event, EventType, utc_now_iso
from .exceptions import ExecutionNotFoundError
from .journal import EventJournal
from .recovery import RecoveryInfo
from .state import ExecutionStatus, classify_recovery, detect_incomplete_tools, detect_pending_retries, reconstruct_state, resolve_status
from .storage import SQLiteStore
from .checkpoints import CheckpointStore


__all__ = [
    "InspectionResult",
    "InspectionSummary",
    "ExecutionInspection",
    "inspect_execution",
]


class InspectionSummary:
    """A concise summary of an execution inspection result.

    This is a JSON-serializable representation suitable for logging, caching,
    or transmission. It contains only the essential fields needed to understand
    the execution state without exposing the full detail of the inspection result.
    """

    __slots__ = (
        "execution_id",
        "status",
        "recovery_state",
        "latest_sequence",
        "has_checkpoint",
        "is_terminal",
        "needs_recovery",
        "needs_resolution",
    )

    def __init__(
        self,
        execution_id: str,
        status: str,
        recovery_state: str | None,
        latest_sequence: int,
        has_checkpoint: bool,
        is_terminal: bool,
        needs_recovery: bool,
        needs_resolution: bool,
    ) -> None:
        self.execution_id = execution_id
        self.status = status
        self.recovery_state = recovery_state
        self.latest_sequence = latest_sequence
        self.has_checkpoint = has_checkpoint
        self.is_terminal = is_terminal
        self.needs_recovery = needs_recovery
        self.needs_resolution = needs_resolution

    def to_dict(self) -> dict[str, Any]:
        return {
            "execution_id": self.execution_id,
            "status": self.status,
            "recovery_state": self.recovery_state,
            "latest_sequence": self.latest_sequence,
            "has_checkpoint": self.has_checkpoint,
            "is_terminal": self.is_terminal,
            "needs_recovery": self.needs_recovery,
            "needs_resolution": self.needs_resolution,
        }

    def __repr__(self) -> str:
        return (
            f"InspectionSummary(execution_id={self.execution_id!r}, "
            f"status={self.status!r}, recovery_state={self.recovery_state!r}, "
            f"latest_sequence={self.latest_sequence}, "
            f"has_checkpoint={self.has_checkpoint}, "
            f"is_terminal={self.is_terminal}, "
            f"needs_recovery={self.needs_recovery}, "
            f"needs_resolution={self.needs_resolution!r})"
        )


class InspectionResult:
    """The structured result of reading an execution's persisted state.

    This is a read-only snapshot of an execution's current condition derived
    entirely from the durable journal and checkpoint store. No internal mutable
    objects are exposed; all fields are plain Python types or frozen dataclasses.

    Fields:
        execution_id: The execution's unique identifier.
        status: The current execution status (ExecutionStatus enum).
        recovery_state: What a restarted process should do (RecoveryState enum).
        latest_journal_sequence: The sequence number of the latest persisted event.
        checkpoint: The latest checkpoint if one exists, otherwise None.
        creation_timestamp: When the execution was first created, or None.
        last_update_timestamp: When the execution was last updated, or None.
        creation_sequence: The sequence number at which the execution was created, or None.
        tool_calls: Tuple of ToolCall objects reconstructed from the journal.
        incomplete_tools: Tuple of IncompleteTool objects for open calls.
        pending_retries: Tuple of PendingRetry objects for scheduled but not started retries.
        terminal: True when the execution has reached a final status.
        recovery_required: True when further recovery or reconciliation is required.
    """

    __slots__ = (
        "execution_id",
        "status",
        "recovery_state",
        "latest_journal_sequence",
        "checkpoint",
        "creation_timestamp",
        "last_update_timestamp",
        "creation_sequence",
        "tool_calls",
        "incomplete_tools",
        "pending_retries",
        "terminal",
        "recovery_required",
    )

    def __init__(
        self,
        execution_id: str,
        status: ExecutionStatus,
        recovery_state: str | None,
        latest_journal_sequence: int,
        checkpoint: Any,
        creation_timestamp: str | None,
        last_update_timestamp: str | None,
        creation_sequence: int | None,
        tool_calls: tuple,
        incomplete_tools: tuple,
        pending_retries: tuple,
        terminal: bool,
        recovery_required: bool,
    ) -> None:
        self.execution_id = execution_id
        self.status = status
        self.recovery_state = recovery_state
        self.latest_journal_sequence = latest_journal_sequence
        self.checkpoint = checkpoint
        self.creation_timestamp = creation_timestamp
        self.last_update_timestamp = last_update_timestamp
        self.creation_sequence = creation_sequence
        self.tool_calls = tool_calls
        self.incomplete_tools = incomplete_tools
        self.pending_retries = pending_retries
        self.terminal = terminal
        self.recovery_required = recovery_required

    def to_dict(self) -> dict[str, Any]:
        return {
            "execution_id": self.execution_id,
            "status": str(self.status),
            "recovery_state": self.recovery_state,
            "latest_journal_sequence": self.latest_journal_sequence,
            "checkpoint": (
                None if self.checkpoint is None else {"sequence": self.checkpoint.sequence, "created_at": self.checkpoint.created_at}
            ),
            "creation_timestamp": self.creation_timestamp,
            "last_update_timestamp": self.last_update_timestamp,
            "creation_sequence": self.creation_sequence,
            "tool_calls": [call.to_dict() for call in self.tool_calls],
            "incomplete_tools": [item.to_dict() for item in self.incomplete_tools],
            "pending_retries": [retry.to_dict() for retry in self.pending_retries],
            "terminal": self.terminal,
            "recovery_required": self.recovery_required,
        }

    def __repr__(self) -> str:
        return (
            f"InspectionResult(execution_id={self.execution_id!r}, "
            f"status={self.status!r}, recovery_state={self.recovery_state!r}, "
            f"latest_sequence={self.latest_journal_sequence}, "
            f"terminal={self.terminal}, recovery_required={self.recovery_required!r})"
        )

    @property
    def summary(self) -> InspectionSummary:
        """A concise summary of this inspection result."""
        return InspectionSummary(
            execution_id=self.execution_id,
            status=str(self.status),
            recovery_state=self.recovery_state,
            latest_sequence=self.latest_journal_sequence,
            has_checkpoint=self.checkpoint is not None,
            is_terminal=self.terminal,
            needs_recovery=self.recovery_required,
            needs_resolution=bool(self.recovery_state) and self.recovery_state == "RECOVERY_REQUIRED",
        )


class ExecutionInspection:
    """Internal helper that performs a read-only inspection of an execution.

    This class encapsulates the logic for gathering inspection data from the
    journal and checkpoint store. It never mutates any state, never appends
    journal events, and never changes execution status or recovery state.

    It is safe to call repeatedly on the same execution, and safe to call
    concurrently with execution activity (subject to SQLite's inherent
    concurrency guarantees).
    """

    def __init__(self, journal: EventJournal, checkpoints: CheckpointStore, execution_id: str) -> None:
        self._journal = journal
        self._checkpoints = checkpoints
        self._execution_id = execution_id
        self._events: list | None = None
        self._state = None
        self._recovery_info = None

    @property
    def events(self) -> list:
        """Read the full event history for this execution."""
        if self._events is None:
            self._events = self._journal.get_events(self._execution_id)
        return self._events

    @property
    def last_sequence(self) -> int:
        """The sequence of the latest persisted event, or 0 when there are none."""
        return self._journal.get_last_sequence(self._execution_id)

    @property
    def state(self) -> Any:
        """The reconstructed execution state from the event journal."""
        if self._state is None:
            from .state import reconstruct_state

            self._state = reconstruct_state(self.events)
        return self._state

    @property
    def recovery_info(self) -> RecoveryInfo:
        """Recovery information for this execution."""
        if self._recovery_info is None:
            self._recovery_info = self._build_recovery_info()
        return self._recovery_info

    def _build_recovery_info(self) -> RecoveryInfo:
        """Build a RecoveryInfo from the journal and checkpoint store."""
        last_seq = self.last_sequence
        if last_seq == 0:
            raise ExecutionNotFoundError(f"No journal found for execution {self._execution_id!r}")

        checkpoint = self._checkpoints.get_latest(self._execution_id)

        pending_keys: tuple = ()

        if checkpoint is None:
            from .state import reconstruct_state as _rs

            state = _rs(self.events)
            return RecoveryInfo(
                execution_id=self._execution_id,
                status=self._derive_status(state, pending_keys),
                source="events",
                state=state,
                last_sequence=last_seq,
                events_after_checkpoint=last_seq,
                incomplete_tools=state.incomplete_tools,
                pending_retries=detect_pending_retries(state),
                pending_idempotency=pending_keys,
            )

        if checkpoint.sequence > last_seq:
            from .exceptions import CorruptCheckpointError

            raise CorruptCheckpointError(
                f"Checkpoint {checkpoint.checkpoint_id!r} of execution {self._execution_id!r} "
                f"is at sequence {checkpoint.sequence} but the journal ends at {last_seq}"
            )

        from .recovery import apply_events_from

        tail = self._journal.get_events_from(self._execution_id, checkpoint.sequence)
        state = apply_events_from(checkpoint.state, tail, expected_execution_id=self._execution_id)

        return RecoveryInfo(
            execution_id=self._execution_id,
            status=self._derive_status(state, pending_keys),
            source="checkpoint",
            state=state,
            last_sequence=last_seq,
            checkpoint_sequence=checkpoint.sequence,
            checkpoint_id=checkpoint.checkpoint_id,
            events_after_checkpoint=len(tail),
            incomplete_tools=state.incomplete_tools,
            pending_retries=detect_pending_retries(state),
            pending_idempotency=pending_keys,
        )

    def _derive_status(self, state: Any, pending_keys: tuple) -> ExecutionStatus:
        """Derive the execution status from the reconstructed state."""
        from .state import resolve_status as _rs

        base = _rs(state)
        # Upgrade with pending idempotency keys if the base is RUNNING
        if base is ExecutionStatus.RUNNING and pending_keys:
            return ExecutionStatus.RECOVERY_REQUIRED
        return base

    def build_result(self) -> InspectionResult:
        """Build the full InspectionResult from all gathered data."""
        # Ensure we have the data we need
        _ = self.events  # ensure events are loaded
        _ = self.state  # ensure state is loaded
        _ = self.recovery_info  # ensure recovery info is loaded

        # Get timestamps from events
        creation_timestamp: str | None = None
        last_update_timestamp: str | None = None
        creation_sequence: int | None = None

        if self.events:
            first_event = self.events[0]
            creation_timestamp = first_event.timestamp
            creation_sequence = first_event.sequence

            last_event = self.events[-1]
            last_update_timestamp = last_event.timestamp

        # Get the latest checkpoint
        checkpoint = self._checkpoints.get_latest(self._execution_id)

        # Derive recovery state
        recovery_state = self.recovery_info.recovery_state

        # Determine terminal status
        from .state import ExecutionStatus as ES

        terminal = self.status in (ES.COMPLETED, ES.FAILED, ES.CANCELLED)

        # Determine if recovery is required
        recovery_required = (
            self.recovery_info.needs_resolution
            or self.recovery_info.needs_idempotency_resolution
            or bool(self.recovery_info.incomplete_tools)
            or bool(self.recovery_info.pending_retries)
        )

        return InspectionResult(
            execution_id=self._execution_id,
            status=self.status,
            recovery_state=recovery_state,
            latest_journal_sequence=self.last_sequence,
            checkpoint=checkpoint,
            creation_timestamp=creation_timestamp,
            last_update_timestamp=last_update_timestamp,
            creation_sequence=creation_sequence,
            tool_calls=self.recovery_info.state.tool_calls,
            incomplete_tools=self.recovery_info.incomplete_tools,
            pending_retries=self.recovery_info.pending_retries,
            terminal=terminal,
            recovery_required=recovery_required,
        )

    @property
    def status(self) -> ExecutionStatus:
        """The current execution status."""
        return self.recovery_info.status

    @property
    def needs_recovery(self) -> bool:
        """Whether execution recovery or reconciliation is required."""
        return self.recovery_info.needs_resolution


def inspect_execution(
    execution_id: str,
    *,
    journal: EventJournal | None = None,
    checkpoints: CheckpointStore | None = None,
    store: SQLiteStore | None = None,
) -> InspectionResult:
    """Inspect an execution by its execution ID and return a read-only inspection result.

    This is the public API entry point. It retrieves the current persisted state
    of an execution including its status, recovery state, journal sequence,
    checkpoint information, tool calls, and whether recovery or reconciliation
    is required.

    The inspection is read-only: it never appends journal events, never changes
    execution status, never modifies checkpoints, never executes tools, never
    triggers retries, and never changes recovery state.

    Args:
        execution_id: The execution identifier (``exec_...``) to inspect.
        journal: An optional EventJournal instance. If not provided, one will
            be created from the store.
        checkpoints: An optional CheckpointStore instance. If not provided, one
            will be created from the store.
        store: An optional SQLiteStore instance. If not provided, a default one
            will be created (using ``agent.db").

    Returns:
        An InspectionResult containing the execution's current persisted state.

    Raises:
        ExecutionNotFoundError: When no execution exists with the given ID.
        CorruptCheckpointError: When a checkpoint cannot be read back.
        StorageError: When database access fails.
    """
    # Use provided store or create a default one
    if store is not None:
        journal = EventJournal(store) if journal is None else journal
        checkpoints = CheckpointStore(store) if checkpoints is None else checkpoints
    elif journal is not None:
        checkpoints = CheckpointStore(journal.store) if checkpoints is None else checkpoints
    else:
        from .runtime import Runtime

        runtime = Runtime()
        journal = runtime.journal
        checkpoints = runtime.checkpoints

    # Try to build the inspection
    inspector = ExecutionInspection(journal, checkpoints, execution_id)

    # This will raise ExecutionNotFoundError if the execution has no events
    return inspector.build_result()
