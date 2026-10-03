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

from dataclasses import dataclass
from typing import Any

from .checkpoints import CheckpointStore
from .events import Event
from .exceptions import ExecutionNotFoundError
from .journal import EventJournal
from .recovery import RecoveryInfo
from .state import (
    ExecutionStatus,
    HistoricalState,
    detect_pending_retries,
)
from .storage import SQLiteStore

__all__ = [
    "ExecutionInspection",
    "HistoricalInspectionResult",
    "InspectionResult",
    "InspectionSummary",
    "inspect_checkpoint",
    "inspect_execution",
    "inspect_tool_call",
    "inspect_tool_calls",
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

    # ---------------------------------------------------------------------
    # Tool call inspection
    # ---------------------------------------------------------------------

    def get_tool_calls(
        self,
        *,
        tool_name: str | None = None,
        status: ExecutionStatus | str | None = None,
    ) -> tuple:
        """Retrieve tool calls for this execution, optionally filtered.

        Args:
            tool_name: Optional tool name to filter by.
            status: Optional execution status to filter by (matches the call's
                final status, e.g. COMPLETED, FAILED, TIMED_OUT, CANCELLED).

        Returns:
            Tuple of ToolCall objects matching the filters.
        """
        calls = self._get_all_tool_calls()
        filtered = []

        for call in calls:
            # Filter by tool name
            if tool_name is not None and call.tool != tool_name:
                continue
            # Filter by status
            if status is not None:
                # Match against the call's final status
                call_status = call.status
                if isinstance(status, str):
                    if call_status != ExecutionStatus(status):
                        continue
                elif call_status != status:
                    continue
            filtered.append(call)

        return tuple(filtered)

    def _get_all_tool_calls(self) -> tuple:
        """Retrieve all tool calls from the execution state."""
        return self.state.tool_calls

    def get_tool_call(self, tool_call_id: str) -> Any:
        """Retrieve a single tool call by its identifier.

        Args:
            tool_call_id: The call_id of the tool call to retrieve.

        Returns:
            The ToolCall object with the matching call_id.

        Raises:
            ValueError: When no tool call with the given ID exists.
        """
        for call in self.state.tool_calls:
            if call.call_id == tool_call_id:
                return call
        raise ValueError(f"No tool call with call_id {tool_call_id!r} found for execution {self._execution_id!r}")

    def identify_successful_calls(self) -> tuple:
        """Identify successful tool calls.

        Returns:
            Tuple of ToolCall objects whose final status is COMPLETED.
        """
        return self.get_tool_calls(status=ExecutionStatus.COMPLETED)

    def identify_failed_calls(self) -> tuple:
        """Identify failed tool calls.

        Returns:
            Tuple of ToolCall objects whose final status is FAILED.
        """
        return self.get_tool_calls(status=ExecutionStatus.FAILED)

    def identify_incomplete_calls(self) -> tuple:
        """Identify incomplete or unresolved tool calls.

        Returns:
            Tuple of ToolCall objects that have no recorded outcome
            (REQUESTED or STARTED status).
        """
        incomplete: list = []
        for call in self.state.tool_calls:
            if call.status.is_incomplete:
                incomplete.append(call)
        return tuple(incomplete)

    def identify_calls_with_pending_retries(self) -> tuple:
        """Identify calls that have pending retries.

        Returns:
            Tuple of ToolCall objects that have a pending_retry set.
        """
        pending: list = []
        for call in self.state.tool_calls:
            if call.pending_retry is not None:
                pending.append(call)
        return tuple(pending)

    # ---------------------------------------------------------------------
    # Retry history inspection
    # ---------------------------------------------------------------------

    def get_retry_history(self, tool_call_id: str) -> tuple:
        """Expose retry information for an individual tool call.

        Include:
            - Number of attempts.
            - Retryable failures.
            - Retry scheduling information.
            - Backoff information where persisted.
            - Final outcome.
            - Whether another attempt is pending.

        Args:
            tool_call_id: The call_id of the tool call.

        Returns:
            Tuple of PendingRetry objects for scheduled but not started retries,
            or empty tuple if no retries are pending.

        Raises:
            ValueError: When no tool call with the given ID exists.
        """
        call = self.get_tool_call(tool_call_id)
        return call.pending_retry if call.pending_retry is not None else ()

    def get_attempt_count(self, tool_call_id: str) -> int:
        """Get the number of attempts made for a tool call.

        Args:
            tool_call_id: The call_id of the tool call.

        Returns:
            The number of attempts made.

        Raises:
            ValueError: When no tool call with the given ID exists.
        """
        call = self.get_tool_call(tool_call_id)
        return call.attempt_count

    def get_call_status(self, tool_call_id: str) -> ExecutionStatus:
        """Get the current status of a tool call.

        Args:
            tool_call_id: The call_id of the tool call.

        Returns:
            The ToolCallStatus of the call.

        Raises:
            ValueError: When no tool call with the given ID exists.
        """
        call = self.get_tool_call(tool_call_id)
        return call.status

    def get_attempts(self, tool_call_id: str) -> tuple:
        """Get the attempt history for a tool call.

        Args:
            tool_call_id: The call_id of the tool call.

        Returns:
            Tuple of ToolAttempt objects for this call.

        Raises:
            ValueError: When no tool call with the given ID exists.
        """
        call = self.get_tool_call(tool_call_id)
        return call.attempts

    def get_attempt(self, tool_call_id: str, attempt_number: int) -> Any:
        """Get a specific attempt record for a tool call.

        Args:
            tool_call_id: The call_id of the tool call.
            attempt_number: The attempt number to retrieve (1-based).

        Returns:
            The ToolAttempt object for the given attempt number, or None.

        Raises:
            ValueError: When no tool call with the given ID exists.
        """
        call = self.get_tool_call(tool_call_id)
        return call.attempt_record(attempt_number)

    # ---------------------------------------------------------------------
    # Checkpoint inspection
    # ---------------------------------------------------------------------

    def get_latest_checkpoint(self) -> Any | None:
        """Retrieve the latest checkpoint for this execution.

        Returns:
            The Checkpoint object if one exists, otherwise None.
        """
        return self._checkpoints.get_latest(self._execution_id)

    def get_checkpoint_metadata(self, checkpoint: Any | None = None) -> dict[str, Any] | None:
        """Retrieve checkpoint metadata.

        Args:
            checkpoint: Optional Checkpoint object. If not provided, the latest
                checkpoint for this execution is used.

        Returns:
            Dictionary with checkpoint metadata (sequence, created_at), or None
            if no checkpoint exists.
        """
        if checkpoint is None:
            checkpoint = self.get_latest_checkpoint()
        if checkpoint is None:
            return None
        return {
            "checkpoint_id": checkpoint.checkpoint_id,
            "execution_id": checkpoint.execution_id,
            "sequence": checkpoint.sequence,
            "created_at": checkpoint.created_at,
        }

    def get_checkpoint_sequence(self, checkpoint: Any | None = None) -> int:
        """Retrieve the checkpoint sequence number.

        Args:
            checkpoint: Optional Checkpoint object. If not provided, the latest
                checkpoint for this execution is used.

        Returns:
            The sequence number of the checkpoint, or 0 if no checkpoint exists.
        """
        if checkpoint is None:
            checkpoint = self.get_latest_checkpoint()
        if checkpoint is None:
            return 0
        return checkpoint.sequence

    def get_checkpoint_creation_timestamp(self, checkpoint: Any | None = None) -> str | None:
        """Inspect checkpoint creation timestamp.

        Args:
            checkpoint: Optional Checkpoint object. If not provided, the latest
                checkpoint for this execution is used.

        Returns:
            The creation timestamp string, or None if no checkpoint exists.
        """
        if checkpoint is None:
            checkpoint = self.get_latest_checkpoint()
        if checkpoint is None:
            return None
        return checkpoint.created_at

    def validate_checkpoint_integrity(self, checkpoint: Any | None = None) -> bool:
        """Validate checkpoint integrity using existing mechanisms.

        Args:
            checkpoint: Optional Checkpoint object. If not provided, the latest
                checkpoint for this execution is used.

        Returns:
            True if the checkpoint is valid, False otherwise.
        """
        try:
            if checkpoint is None:
                checkpoint = self.get_latest_checkpoint()
            if checkpoint is None:
                return False
            # Just verify we can access the basic fields
            _ = checkpoint.checkpoint_id
            _ = checkpoint.execution_id
            _ = checkpoint.sequence
            _ = checkpoint.created_at
            _ = checkpoint.state
            return True
        except Exception:
            return False

    def is_checkpoint_older_than_journal(self, checkpoint: Any | None = None) -> bool:
        """Identify whether the checkpoint is older than the latest journal event.

        Args:
            checkpoint: Optional Checkpoint object. If not provided, the latest
                checkpoint for this execution is used.

        Returns:
            True if the checkpoint sequence is less than the latest journal
            sequence, False otherwise (or if no checkpoint exists).
        """
        if checkpoint is None:
            checkpoint = self.get_latest_checkpoint()
        if checkpoint is None:
            # No checkpoint means the whole journal is the source
            return False
        last_seq = self.last_sequence
        if last_seq <= 0:
            return False
        return checkpoint.sequence < last_seq

    # ---------------------------------------------------------------------
    # Public API methods for ExecutionInspection
    # ---------------------------------------------------------------------

    def get_all_tool_calls(self) -> tuple:
        """Retrieve all tool calls for this execution.

        Returns:
            Tuple of ToolCall objects.
        """
        return self._get_all_tool_calls()

    def get_tool_calls_by_name(self, tool_name: str) -> tuple:
        """Retrieve tool calls filtered by tool name.

        Args:
            tool_name: The tool name to filter by.

        Returns:
            Tuple of ToolCall objects matching the tool name.
        """
        return self.get_tool_calls(tool_name=tool_name)

    def get_tool_calls_by_status(self, status: ExecutionStatus | str) -> tuple:
        """Retrieve tool calls filtered by execution status.

        Args:
            status: The execution status to filter by.

        Returns:
            Tuple of ToolCall objects matching the status.
        """
        return self.get_tool_calls(status=status)

    # ---------------------------------------------------------------------
    # Checkpoint inspection
    # ---------------------------------------------------------------------

    def get_latest_checkpoint(self) -> Any | None:
        """Retrieve the latest checkpoint for this execution.

        Returns:
            The Checkpoint object if one exists, otherwise None.
        """
        return self._checkpoints.get_latest(self._execution_id)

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


def inspect_tool_calls(
    execution_id: str,
    *,
    tool_name: str | None = None,
    status: ExecutionStatus | str | None = None,
) -> tuple:
    """Inspect tool calls belonging to an execution.

    Read-only API to retrieve tool calls from an execution, with filtering
    by tool name and/or execution status.

    Args:
        execution_id: The execution identifier (``exec_...``) to inspect.
        tool_name: Optional tool name to filter by.
        status: Optional execution status to filter by.

    Returns:
        Tuple of ToolCall objects matching the filters.

    Raises:
        ExecutionNotFoundError: When no execution exists with the given ID.
    """
    from .runtime import Runtime

    runtime = Runtime()
    journal = runtime.journal
    checkpoints = runtime.checkpoints

    # Try to build the inspection
    inspector = ExecutionInspection(journal, checkpoints, execution_id)

    # This will raise ExecutionNotFoundError if the execution has no events
    return inspector.get_tool_calls(tool_name=tool_name, status=status)


def inspect_tool_call(
    execution_id: str,
    tool_call_id: str,
) -> Any:
    """Inspect an individual tool call by its identifier.

    Read-only API to retrieve a single tool call from an execution's history.

    Args:
        execution_id: The execution identifier (``exec_...``) to inspect.
        tool_call_id: The call_id of the tool call to retrieve.

    Returns:
        The ToolCall object with the matching call_id.

    Raises:
        ExecutionNotFoundError: When no execution exists with the given ID.
        ValueError: When no tool call with the given ID exists.
    """
    from .runtime import Runtime

    runtime = Runtime()
    journal = runtime.journal
    checkpoints = runtime.checkpoints

    # Try to build the inspection
    inspector = ExecutionInspection(journal, checkpoints, execution_id)

    # This will raise ValueError if the tool call is not found
    return inspector.get_tool_call(tool_call_id)


def inspect_checkpoint(
    execution_id: str,
) -> dict[str, Any] | None:
    """Inspect checkpoint for an execution.

    Read-only API to retrieve checkpoint metadata for an execution.

    Args:
        execution_id: The execution identifier (``exec_...``) to inspect.

    Returns:
        Dictionary with checkpoint metadata, or None if no checkpoint exists.

    Raises:
        ExecutionNotFoundError: When no execution exists with the given ID.
    """
    from .runtime import Runtime

    runtime = Runtime()
    journal = runtime.journal
    checkpoints = runtime.checkpoints

    # Try to build the inspection
    inspector = ExecutionInspection(journal, checkpoints, execution_id)

    # Get the latest checkpoint
    checkpoint = inspector.get_latest_checkpoint()

    if checkpoint is None:
        return None

    return {
        "checkpoint_id": checkpoint.checkpoint_id,
        "execution_id": checkpoint.execution_id,
        "sequence": checkpoint.sequence,
        "created_at": checkpoint.created_at,
    }


@dataclass(frozen=True, slots=True)
class HistoricalInspectionResult:
    """Immutable result of historical state inspection at a specific sequence.

    Represents the execution state at a specific point in journal history,
    as reconstructed from the event journal using the M6.1 reconstruction
    engine. All fields are plain Python types or frozen dataclasses for safe
    serialization and read-only access.

    Attributes:
        execution_id: The execution identifier.
        requested_sequence: The journal sequence number that was requested.
        historical_state: The :class:`HistoricalState` representing the state
            after all events up to and including the requested sequence have been applied.
        event_at_sequence: The event at the requested sequence, if present; otherwise ``None``.
        previous_event: The event immediately before the requested sequence, if any.
        next_event: The event immediately after the requested sequence, if any.
        sequence_corresponds_to_event: ``True`` when the requested sequence
            corresponds to an actual event in the journal.
    """

    execution_id: str
    requested_sequence: int
    historical_state: HistoricalState
    event_at_sequence: Event | None = None
    previous_event: Event | None = None
    next_event: Event | None = None
    sequence_corresponds_to_event: bool = False

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialize the historical inspection result."""
        return {
            "execution_id": self.execution_id,
            "requested_sequence": self.requested_sequence,
            "historical_state": self.historical_state.to_dict(),
            "event_at_sequence": (
                self.event_at_sequence.to_dict() if self.event_at_sequence else None
            ),
            "previous_event": (
                self.previous_event.to_dict() if self.previous_event else None
            ),
            "next_event": (
                self.next_event.to_dict() if self.next_event else None
            ),
            "sequence_corresponds_to_event": self.sequence_corresponds_to_event,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "HistoricalInspectionResult":
        """Rebuild a :class:`HistoricalInspectionResult` from ``to_dict()`` output."""
        return cls(
            execution_id=data["execution_id"],
            requested_sequence=int(data["requested_sequence"]),
            historical_state=HistoricalState.from_dict(data["historical_state"]),
            event_at_sequence=(
                Event.from_dict(data["event_at_sequence"])
                if data.get("event_at_sequence") is not None
                else None
            ),
            previous_event=(
                Event.from_dict(data["previous_event"])
                if data.get("previous_event") is not None
                else None
            ),
            next_event=(
                Event.from_dict(data["next_event"])
                if data.get("next_event") is not None
                else None
            ),
            sequence_corresponds_to_event=data.get("sequence_corresponds_to_event", False),
        )
