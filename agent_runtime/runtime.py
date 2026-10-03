"""The public entry point: :class:`Runtime`.

    runtime = Runtime("agent.db")
    execution = runtime.start(goal="Perform some calculations")
    execution.call("add", a=2, b=3)
    execution.checkpoint()
    execution.complete()

After a crash, the same database plus :meth:`Runtime.resume` gives an execution
back, starting from its latest checkpoint instead of from the first event.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from .checkpoints import Checkpoint, CheckpointStore
from .events import Event, EventType, new_id
from .exceptions import EventNotFoundError, ExecutionExistsError
from .execution import Execution
from .idempotency import (
    IdempotencyAction,
    IdempotencyRecord,
    IdempotencyStatus,
    IdempotencyStore,
    StoreIdempotencyGuard,
    unresolved_records,
)
from .inspection import HistoricalInspectionResult, InspectionResult
from .journal import EventJournal
from .recovery import RecoveryInfo, recover_execution
from .replay import ReplayEngine, ReplayResult, ReplayStep
from .retry import RealSleeper, RetryPolicy, Sleeper
from .state import ExecutionState, reconstruct_state
from .storage import DbPath, SQLiteStore
from .tools import Tool, ToolRegistry, tool

__all__ = ["Runtime"]


class Runtime:
    """Owns the SQLite store, the event journal, the checkpoints and the tools."""

    def __init__(
        self,
        db_path: DbPath = "agent.db",
        *,
        tools: Iterable[Tool | Callable[..., Any]] | None = None,
        register_default_tools: bool = True,
        auto_checkpoint: bool = False,
        sleeper: Sleeper | None = None,
    ) -> None:
        """
        Args:
            db_path: SQLite file to run against.
            tools: extra tools to register up front.
            register_default_tools: register the built-in arithmetic tools.
            auto_checkpoint: also snapshot the state at every lifecycle boundary
                (``complete``, ``fail``, ``mark_cancelled``, recovery
                resolutions). Off by default: milestones call
                :meth:`Execution.checkpoint` where they want a snapshot.
            sleeper: how retry backoff waits. Defaults to
                :class:`~agent_runtime.retry.RealSleeper`; pass a
                :class:`~agent_runtime.retry.RecordingSleeper` in a test to
                assert the schedule without spending it.
        """
        self.store = SQLiteStore(db_path)
        self.journal = EventJournal(self.store)
        self.checkpoints = CheckpointStore(self.store)
        #: The durable claim ledger (Milestone 4B): one row per idempotency key,
        #: in the same database as the events, so a claim and the history that
        #: explains it survive a restart together.
        self.idempotency = IdempotencyStore(self.store)
        #: Shared by every execution this runtime hands out.
        self._idempotency_guard = StoreIdempotencyGuard(self.idempotency)
        self.registry = ToolRegistry(tools, register_defaults=register_default_tools)
        self.auto_checkpoint = auto_checkpoint
        #: Shared by every execution this runtime hands out.
        self.sleeper = sleeper if sleeper is not None else RealSleeper()

    # -- tools ---------------------------------------------------------------

    def register_tool(
        self, item: Tool | Callable[..., Any], name: str | None = None
    ) -> Tool:
        """Make a tool callable from executions (``execution.call(name, ...)``)."""
        return self.registry.register(item, name)

    def tool(
        self,
        func: Callable[..., Any] | None = None,
        *,
        name: str | None = None,
        retry_policy: RetryPolicy | None = None,
        timeout: float | None = None,
    ) -> Any:
        """Decorator form of :meth:`register_tool`::

            @runtime.tool
            def greet(name: str): ...

            @runtime.tool(name="shout")
            def greet(name: str): ...

            @runtime.tool(retry_policy=RetryPolicy(max_attempts=3))
            def greet(name: str): ...

            @runtime.tool(timeout=5.0)            # Milestone 4C
            async def slow_tool(): ...

        ``timeout`` is the tool's *default* deadline; a call-level
        ``execution.call("slow_tool", timeout=1.0)`` overrides it. An invalid
        value is reported here, where it was written.
        """
        if func is None:
            def decorator(target: Callable[..., Any]) -> Tool:
                return self.registry.register(
                    tool(target, name=name, retry_policy=retry_policy, timeout=timeout)
                )

            return decorator
        return self.registry.register(
            tool(func, name=name, retry_policy=retry_policy, timeout=timeout)
        )

    # -- executions ----------------------------------------------------------

    def start(self, goal: str, *, execution_id: str | None = None) -> Execution:
        """Begin a new execution and journal ``ExecutionStarted``."""
        execution_id = execution_id or new_id("exec")
        if self.journal.has_execution(execution_id):
            raise ExecutionExistsError(
                f"Execution {execution_id!r} already exists in the journal"
            )
        self.journal.append_event(
            execution_id, EventType.EXECUTION_STARTED, {"goal": goal}
        )
        return self._execution(execution_id)

    def resume(self, execution_id: str) -> Execution:
        """Rebuild an execution from its latest checkpoint and the events after it.

        With a checkpoint the state is read from the snapshot plus only the
        journal tail; without one the whole journal is folded, exactly as in
        Milestone 1. Either way the returned object's state is already loaded, so
        reading it does not replay the history again.

        The resumed execution reports ``RECOVERY_REQUIRED`` when the journal ends
        with a tool call that was started but never resolved. That is a statement
        about ambiguity, not an invitation to retry: nothing is re-run. Use
        :meth:`Execution.recovery_info` to see what is unresolved and
        :meth:`Execution.resolve_recovery` to decide what happens to it.
        """
        info = self.recovery_info(execution_id)
        return self._execution(execution_id, recovered_state=info.state)

    def get_events(self, execution_id: str) -> list[Event]:
        """Raw, sequence-ordered event history for an execution."""
        return self.journal.get_events(execution_id)

    def reconstruct_state(self, execution_id: str) -> ExecutionState:
        """Fold an execution's *entire* journal into its state.

        This is the ground truth a checkpointed recovery is checked against; see
        :meth:`recover_state` for the checkpoint-accelerated version.
        """
        return reconstruct_state(self.journal.get_events(execution_id))

    def recover_state(self, execution_id: str) -> ExecutionState:
        """The current state, from the latest checkpoint plus the events after it."""
        return self.recovery_info(execution_id).state

    def recovery_info(self, execution_id: str) -> RecoveryInfo:
        """What recovery makes of an execution: its state, source and open calls.

        Includes the idempotency keys that execution still holds (Milestone 4B),
        so an unresolved side effect is reported even when the journal itself
        looks clean, and :attr:`~agent_runtime.recovery.RecoveryInfo.recovery_state`
        is the one-line answer to "what should a restart do about this?"
        (Milestone 4C).
        """
        return recover_execution(
            self.journal,
            self.checkpoints,
            execution_id,
            idempotency=self._idempotency_guard,
        )

    def inspect(self, execution_id: str) -> InspectionResult:
        """Inspect an execution by its execution ID and return a read-only inspection result.

        This is a convenience method that wraps :func:`agent_runtime.inspection.inspect_execution`,
        using this runtime's journal and checkpoint store.

        The inspection is read-only: it never appends journal events, never changes
        execution status, never modifies checkpoints, never executes tools, never
        triggers retries, and never changes recovery state.

        Args:
            execution_id: The execution identifier (``exec_...``) to inspect.

        Returns:
            An InspectionResult containing the execution's current persisted state.

        Raises:
            ExecutionNotFoundError: When no execution exists with the given ID.
            CorruptCheckpointError: When a checkpoint cannot be read back.
            StorageError: When database access fails.
        """
        from agent_runtime.inspection import inspect_execution

        return inspect_execution(
            execution_id,
            journal=self.journal,
            checkpoints=self.checkpoints,
            store=self.store,
        )


    def inspect_at(self, execution_id: str, sequence: int) -> HistoricalInspectionResult:
        """Inspect an execution at a specific journal sequence.

        Reconstructs the execution state as it existed after all events up to
        and including the requested sequence number have been applied. This
        is a read-only operation that never modifies the live execution,
        checkpoints, or journal.

        Args:
            execution_id: The execution identifier (``exec_...``) to inspect.
            sequence: The journal sequence number to inspect state at.
                ``0`` returns the initial state (no events applied).
                ``sequence > 0`` reconstructs state after applying all events
                with sequence numbers <= the requested value.

        Returns:
            A :class:`HistoricalInspectionResult` containing the historical
            execution state at the requested sequence, including event context.

        Raises:
            ExecutionNotFoundError: When no execution exists with the given ID.
            ValueError: When the sequence is negative.
            StateReconstructionError: When events cannot be applied.
        """
        from agent_runtime.inspection import HistoricalInspectionResult

        if sequence < 0:
            raise ValueError(
                f"Sequence must be non-negative, got {sequence}"
            )

        # Validate execution ID exists in the journal
        if not self.journal.has_execution(execution_id):
            from .exceptions import ExecutionNotFoundError

            raise ExecutionNotFoundError(
                f"No journal found for execution {execution_id!r}"
            )

        # Get the full event history for this execution
        events = self.journal.get_events(execution_id)

        # Reconstruct historical state at the target sequence using M6.1 engine
        from .state import reconstruct_historical_state

        historical_state = reconstruct_historical_state(
            events, sequence, execution_id=execution_id
        )

        # Get event context
        event_at_sequence: Event | None = None
        previous_event: Event | None = None
        next_event: Event | None = None
        sequence_corresponds_to_event = False

        if sequence > 0:
            # Try to get the event at the requested sequence
            try:
                event_at_sequence = self.journal.get_event(
                    execution_id, sequence
                )
                sequence_corresponds_to_event = True
            except EventNotFoundError:
                # Event not found at this sequence (e.g., sequence beyond last)
                # The reconstructed state will be the same as at last_sequence
                pass

            # Get the previous event (the event immediately before the requested sequence)
            if sequence > 1:
                events_before = self.journal.get_events_before(
                    execution_id, sequence
                )
                if events_before:
                    previous_event = events_before[-1]

            # Get the next event (the event immediately after the requested sequence)
            events_after = self.journal.get_events_after(
                execution_id, sequence
            )
            if events_after:
                next_event = events_after[0]
        elif sequence == 0:
            # Sequence 0: initial state, no events applied
            event_at_sequence = None
            previous_event = None
            next_event = None
            sequence_corresponds_to_event = False
        # If sequence > last_sequence, the state is the same as last_sequence
        # but there is no event at the requested sequence

        return HistoricalInspectionResult(
            execution_id=execution_id,
            requested_sequence=sequence,
            historical_state=historical_state,
            event_at_sequence=event_at_sequence,
            previous_event=previous_event,
            next_event=next_event,
            sequence_corresponds_to_event=sequence_corresponds_to_event,
        )
    def inspect_events(
        self,
        execution_id: str,
        *,
        limit: int = 50,
        offset: int = 0,
        event_type: EventType | str | None = None,
    ) -> list[Event]:
        """Inspect events for an execution with pagination and filtering.

        A read-only operation that retrieves events from the execution's journal,
        supporting pagination, event type filtering, and sequence-based filtering.

        Args:
            execution_id: The execution identifier (``exec_...``) to inspect.
            limit: Maximum number of events to return. Defaults to 50.
            offset: Number of events to skip from the beginning. Defaults to 0.
            event_type: Optional event type to filter by.

        Returns:
            A list of :class:`~agent_runtime.events.Event` objects, ordered by sequence.

        Raises:
            ExecutionNotFoundError: When no execution exists with the given ID.
            ValueError: When limit or offset are invalid (negative or zero).
        """
        if limit <= 0:
            raise ValueError(f"limit must be positive, got {limit}")
        if offset < 0:
            raise ValueError(f"offset must be non-negative, got {offset}")

        journal = self.journal

        # First, check if the execution exists
        if not journal.has_execution(execution_id):
            from .exceptions import ExecutionNotFoundError

            raise ExecutionNotFoundError(
                f"No journal found for execution {execution_id!r}"
            )

        # Build the base query: get all events, then apply pagination
        all_events = journal.get_events(execution_id)

        # Apply event type filter if specified
        if event_type is not None:
            all_events = journal.filter_events(
                execution_id,
                event_type=event_type,
            )

        # Apply pagination
        total = len(all_events)
        if offset >= total:
            return []

        # Apply limit, ensuring we don't go past the end
        limited_events = all_events[offset : offset + limit]

        return limited_events

    def cancel(self, execution_id: str, reason: Any = None) -> Execution:
        """Cancel a running execution from outside it, and journal that fact.

        Milestone 4C's operator entry point -- the same durable decision
        :meth:`Execution.cancel` makes, reachable from a CLI in a different
        process::

            runtime.cancel("exec_123", reason="operator stopped the queue")

        It resumes the execution (so the journal, not this method, decides what
        is cancellable), calls :meth:`Execution.cancel`, and hands the execution
        back so the caller can inspect what it settled.

        A cancelled execution is ``CANCELLED`` afterwards, in this process and
        in every later one. Nothing retries it: a cancellation is a decision,
        and re-deciding it on restart would be the runtime second-guessing the
        application.
        """
        execution = self.resume(execution_id)
        execution.cancel(reason)
        return execution

    def get_checkpoints(self, execution_id: str) -> list[Checkpoint]:
        """Every stored checkpoint of an execution, oldest first."""
        return self.checkpoints.list_for(execution_id)

    def latest_checkpoint(self, execution_id: str) -> Checkpoint | None:
        """The newest stored checkpoint of an execution, if it has one."""
        return self.checkpoints.get_latest(execution_id)

    def list_executions(self) -> list[str]:
        """Every execution id present in the journal."""
        return self.journal.list_execution_ids()

    # -- idempotency ---------------------------------------------------------

    def idempotency_record(self, key: str) -> IdempotencyRecord | None:
        """The stored claim for ``key``, or ``None`` when nothing claimed it.

        This is the read-only view an operator has after a crash: it says what
        the runtime *committed to* doing, never what the outside world did.
        """
        return self.idempotency.get(key)

    def idempotency_records(
        self,
        *,
        execution_id: str | None = None,
        status: IdempotencyStatus | None = None,
    ) -> tuple[IdempotencyRecord, ...]:
        """Every stored claim matching the filters, oldest first."""
        return self.idempotency.list_for(execution_id=execution_id, status=status)

    def pending_idempotency(
        self, execution_id: str | None = None
    ) -> tuple[IdempotencyRecord, ...]:
        """Claims with no recorded outcome -- the ones recovery must not retry."""
        return self.idempotency.pending_for(execution_id)

    def unresolved_idempotency(
        self, execution_id: str | None = None
    ) -> tuple[IdempotencyRecord, ...]:
        """The pending claims that need an explicit decision right now."""
        return unresolved_records(self.pending_idempotency(execution_id))

    def resolve_idempotency(
        self,
        key: str,
        action: IdempotencyAction,
        *,
        result: Any = None,
        error: Any = None,
        note: str | None = None,
    ) -> IdempotencyRecord:
        """Settle a key without going through an :class:`Execution`.

        The same three actions as
        :meth:`Execution.resolve_idempotency`, and the same refusals. The
        difference is the one an operator needs: this does not require the
        execution that holds the claim to be resumed, which is what makes it
        usable from a CLI in a different process. It is still an explicit
        decision -- the runtime never makes one on its own.

        Returns:
            The updated :class:`~agent_runtime.idempotency.IdempotencyRecord`.
        """
        return self._idempotency_guard.resolve(
            key, action, result=result, error=error, note=note
        )

    # -- replay --------------------------------------------------------------

    def replay(
        self,
        execution_id: str,
        *,
        from_sequence: int = 0,
        on_step: Callable[[ReplayStep], None] | None = None,
    ) -> ReplayResult:
        """Replay an execution from its journal, running no tools.

        The replay re-executes the runtime's own logic -- the same
        :meth:`Execution.call` path, the same reducers -- but every tool call is
        answered from the recorded history instead of being executed, so a
        ``create_github_issue`` or a ``send_email`` cannot happen twice.

            result = runtime.replay(execution_id)
            result.matched          # True: the replay agreed with the original
            result.final_state      # == runtime.reconstruct_state(execution_id)

        Args:
            execution_id: The execution to replay.
            from_sequence: Replay only what came after this sequence, starting
                from the state the history has at that point (a stored checkpoint
                if there is one). ``0`` replays the whole execution.

        Returns:
            A :class:`~agent_runtime.replay.ReplayResult` with the replayed state,
            how much was replayed, and whether it matched.

        Raises:
            ExecutionNotFoundError: the execution has no events.
            ReplayMismatchError: the replay diverged from the recorded history,
                or the replayed state differs from the original. The exception
                names the sequence and shows both sides -- a mismatch is never
                reported as a bare ``False``.

        Replay is read-only: the original journal is not modified.
        """
        return self.replay_engine(
            execution_id, from_sequence=from_sequence, on_step=on_step
        ).run()

    def replay_engine(
        self,
        execution_id: str,
        *,
        from_sequence: int = 0,
        on_step: Callable[[ReplayStep], None] | None = None,
    ) -> ReplayEngine:
        """The :class:`~agent_runtime.replay.ReplayEngine` for an execution.

        Use this when you want to drive the replay yourself -- inspect
        ``engine.replay_execution.steps``, replay calls one at a time -- instead
        of taking the single :class:`~agent_runtime.replay.ReplayResult`.

        ``on_step`` is called with each :class:`~agent_runtime.replay.ReplayStep`
        as it is served, which is how the CLI prints progress while the replay runs.
        """
        return ReplayEngine(
            self.journal,
            self.checkpoints,
            execution_id,
            from_sequence=from_sequence,
            on_step=on_step,
        )

    # -- internals -----------------------------------------------------------

    def _execution(
        self, execution_id: str, *, recovered_state: ExecutionState | None = None
    ) -> Execution:
        return Execution(
            self.journal,
            self.registry,
            execution_id,
            checkpoints=self.checkpoints,
            recovered_state=recovered_state,
            auto_checkpoint=self.auto_checkpoint,
            sleeper=self.sleeper,
            idempotency=self._idempotency_guard,
        )

    # -- lifecycle -----------------------------------------------------------

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> Runtime:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"Runtime(db_path={self.store.db_path!r}, tools={self.registry.names()})"
