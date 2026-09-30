"""``agent-runtime`` -- the command line entry point.

    agent-runtime replay <execution-id>
    agent-runtime list
    agent-runtime cancel <execution-id> [--reason TEXT]
    agent-runtime idempotency list
    agent-runtime idempotency show <key>
    agent-runtime idempotency resolve <key> --action retry

``replay`` is the interesting one: it re-runs an execution from its journal and
prints what the replay served, one line per recorded tool call. Nothing is
executed -- every result comes from the journal -- and the original history is
not modified.

``cancel`` is Milestone 4C's operator window. It journals a cancellation for a
running execution from another process, which is durable: the execution stays
``CANCELLED`` afterwards and nothing retries it.

``idempotency`` is the operator's window onto Milestone 4B. After a crash it
shows which keys the runtime committed to and never learned the outcome of, and
it accepts the one thing the runtime refuses to do by itself: an explicit
decision (``retry``, ``mark_completed``, ``mark_failed``).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from typing import Any, TextIO

from .exceptions import (
    AgentRuntimeError,
    CorruptCheckpointError,
    ExecutionNotFoundError,
    ReplayMismatchError,
)
from .idempotency import IDEMPOTENCY_ACTIONS, IdempotencyRecord, IdempotencyStatus
from .inspection import inspect_tool_call
from .replay import ReplayStep
from .runtime import Runtime

__all__ = ["build_parser", "main"]

DEFAULT_DB = "agent.db"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-runtime",
        description="Inspect and deterministically replay agent executions.",
    )
    parser.add_argument(
        "--db",
        default=DEFAULT_DB,
        metavar="PATH",
        help=f"SQLite database to read (default: {DEFAULT_DB})",
    )
    subcommands = parser.add_subparsers(dest="command", required=True)

    replay = subcommands.add_parser(
        "replay",
        help="Replay a recorded execution without executing any tool.",
        description=(
            "Replay an execution from its journal. Tool results are read from the "
            "recorded history rather than produced by running the tools again."
        ),
    )
    replay.add_argument("execution_id", help="Execution id to replay (exec_...)")
    replay.add_argument(
        "--from-sequence",
        type=int,
        default=0,
        metavar="N",
        help=(
            "Replay only what came after sequence N, starting from the state there "
            "(0, the default, replays the whole execution)"
        ),
    )
    replay.add_argument(
        "--json",
        action="store_true",
        help="Print the replay result as JSON instead of a report.",
    )
    replay.set_defaults(handler=_cmd_replay)

    listing = subcommands.add_parser(
        "list", help="List the execution ids present in the journal."
    )
    listing.set_defaults(handler=_cmd_list)

    keys = subcommands.add_parser(
        "idempotency",
        help="Inspect and resolve idempotency keys (Milestone 4B).",
        description=(
            "Show the claims this database holds for side-effecting tools. A "
            "PENDING key is one the runtime committed to and never learned the "
            "outcome of -- it will not run that tool again until you resolve it."
        ),
    )
    key_commands = keys.add_subparsers(dest="idempotency_command", required=True)

    key_list = key_commands.add_parser(
        "list", help="List idempotency records (default: the unresolved ones)."
    )
    key_list.add_argument(
        "--status",
        choices=[str(status) for status in IdempotencyStatus],
        help="Only records in this status (default: PENDING).",
    )
    key_list.add_argument(
        "--all",
        action="store_true",
        help="List every record, not just the PENDING ones.",
    )
    key_list.add_argument(
        "--execution", metavar="ID", help="Only keys claimed by this execution."
    )
    key_list.add_argument(
        "--json", action="store_true", help="Print the records as JSON."
    )
    key_list.set_defaults(handler=_cmd_idempotency_list)

    key_show = key_commands.add_parser("show", help="Show one idempotency record.")
    key_show.add_argument("key", help="The idempotency key to look up.")
    key_show.add_argument(
        "--json", action="store_true", help="Print the record as JSON."
    )
    key_show.set_defaults(handler=_cmd_idempotency_show)

    key_resolve = key_commands.add_parser(
        "resolve",
        help="Settle a key explicitly, after checking what actually happened.",
        description=(
            "retry           allow exactly one more execution of this key\n"
            "mark_completed  record an externally known successful result\n"
            "mark_failed     record a known failure"
        ),
    )
    key_resolve.add_argument("key", help="The idempotency key to settle.")
    key_resolve.add_argument(
        "--action",
        required=True,
        choices=list(IDEMPOTENCY_ACTIONS),
        help="What to record.",
    )
    key_resolve.add_argument(
        "--result",
        metavar="JSON",
        help="The known result for --action mark_completed (JSON).",
    )
    key_resolve.add_argument(
        "--error", metavar="TEXT", help="The known failure for --action mark_failed."
    )
    key_resolve.add_argument(
        "--note", metavar="TEXT", help="A note recorded with the decision."
    )
    key_resolve.set_defaults(handler=_cmd_idempotency_resolve)

    cancel = subcommands.add_parser(
        "cancel",
        help="Cancel a running execution (Milestone 4C).",
        description=(
            "Request cancellation of a running execution and journal it. The "
            "decision is durable: a cancelled execution stays CANCELLED after a "
            "restart, and nothing retries it."
        ),
    )
    cancel.add_argument("execution_id", help="Execution id to cancel (exec_...).")
    cancel.add_argument(
        "--reason", metavar="TEXT", help="Why. Recorded with the cancellation."
    )
    cancel.set_defaults(handler=_cmd_cancel)

    # --- inspect ---
    inspect_cmd = subcommands.add_parser(
        "inspect",
        help="Inspect an execution's current persisted state.",
        description=(
            "Display execution details including status, recovery state, journal "
            "sequence, checkpoint information, tool calls, and recovery "
            "requirements. All data is read from the journal and checkpoint store "
            "without modifying any state."
        ),
    )
    inspect_cmd.add_argument("execution_id", help="Execution id to inspect (exec_...)")
    inspect_cmd.add_argument(
        "--json",
        action="store_true",
        help="Print the inspection result as valid JSON.",
    )
    inspect_cmd.add_argument(
        "--detailed",
        action="store_true",
        help="Show detailed output including tool calls, retry info, and checkpoint details.",
    )
    inspect_cmd.set_defaults(handler=_cmd_inspect)

    # --- events ---
    events_cmd = subcommands.add_parser(
        "events",
        help="Inspect the journal events for an execution.",
        description=(
            "Display events from the execution's journal with pagination and "
            "filtering support. Events are shown in deterministic sequence order."
        ),
    )
    events_cmd.add_argument("execution_id", help="Execution id to inspect (exec_...)")
    events_cmd.add_argument(
        "--limit",
        type=int,
        default=50,
        metavar="N",
        help="Maximum number of events to return (default: 50).",
    )
    events_cmd.add_argument(
        "--offset",
        type=int,
        default=0,
        metavar="N",
        help="Number of events to skip from the beginning (default: 0).",
    )
    events_cmd.add_argument(
        "--type",
        choices=[
            "ExecutionStarted",
            "ExecutionCompleted",
            "ExecutionFailed",
            "ExecutionCancelled",
            "ToolRequested",
            "ToolStarted",
            "ToolCompleted",
            "ToolFailed",
            "ToolRetryScheduled",
            "ToolCancelled",
            "ToolTimedOut",
        ],
        help="Filter by event type.",
    )
    events_cmd.add_argument(
        "--after",
        type=int,
        metavar="N",
        help="Only events after this sequence number.",
    )
    events_cmd.add_argument(
        "--before",
        type=int,
        metavar="N",
        help="Only events before this sequence number.",
    )
    events_cmd.add_argument(
        "--json",
        action="store_true",
        help="Print the events as valid JSON.",
    )
    events_cmd.set_defaults(handler=_cmd_events)

    # --- tools ---
    tools_cmd = subcommands.add_parser(
        "tools",
        help="Inspect tool calls for an execution.",
        description=(
            "Display tool calls from the execution's history with optional "
            "filtering by name and/or status. Each tool call has a stable "
            "call_id across its retries."
        ),
    )
    tools_cmd.add_argument("execution_id", help="Execution id to inspect (exec_...)")
    tools_cmd.add_argument(
        "--name",
        help="Filter by tool name.",
    )
    tools_cmd.add_argument(
        "--status",
        choices=[
            "REQUESTED",
            "STARTED",
            "COMPLETED",
            "FAILED",
            "RETRYING",
            "CANCELLED",
            "TIMED_OUT",
        ],
        help="Filter by tool call status.",
    )
    tools_cmd.add_argument(
        "--json",
        action="store_true",
        help="Print the tool calls as valid JSON.",
    )
    tools_cmd.add_argument(
        "--call",
        help="Inspect a specific tool call by call_id.",
    )
    tools_cmd.set_defaults(handler=_cmd_tools)

    # --- retries ---
    retries_cmd = subcommands.add_parser(
        "retries",
        help="Inspect retry history for a tool call.",
        description=(
            "Display retry information for a specific tool call including "
            "attempt numbers, statuses, failure reasons, retry delays, and "
            "scheduled retry information. Does not trigger any retries."
        ),
    )
    retries_cmd.add_argument("execution_id", help="Execution id (exec_...)")
    retries_cmd.add_argument("tool_call_id", help="Tool call id (call_...)")
    retries_cmd.add_argument(
        "--json",
        action="store_true",
        help="Print the retry history as valid JSON.",
    )
    retries_cmd.set_defaults(handler=_cmd_retries)

    # --- checkpoint ---
    checkpoint_cmd = subcommands.add_parser(
        "checkpoint",
        help="Inspect checkpoint for an execution.",
        description=(
            "Display checkpoint availability and metadata including sequence, "
            "creation timestamp, integrity validation, and whether the checkpoint "
            "is older than the latest journal event. Does not modify checkpoint data."
        ),
    )
    checkpoint_cmd.add_argument("execution_id", help="Execution id to inspect (exec_...)")
    checkpoint_cmd.add_argument(
        "--json",
        action="store_true",
        help="Print the checkpoint info as valid JSON.",
    )
    checkpoint_cmd.set_defaults(handler=_cmd_checkpoint)

    return parser


# -- commands -------------------------------------------------------------


def _cmd_replay(runtime: Runtime, args: argparse.Namespace, out: TextIO) -> int:
    execution_id: str = args.execution_id
    as_json: bool = bool(args.json)

    def report(step: ReplayStep) -> None:
        # A recorded failure is marked as such: it was served from the journal
        # too, just an unsuccessful outcome rather than a result. A call that
        # the journal shows being retried says which attempt finally settled it.
        mark = "✓" if step.succeeded else "✗"
        attempts = f" (attempt {step.attempt}/{step.attempts})" if step.retried else ""
        print(f"  {mark} {step.tool}{attempts}", file=out)

    if as_json:
        # In JSON mode the output has to be nothing but JSON, so the progress
        # report and the banner are suppressed rather than mixed into it.
        on_step = None
    else:
        on_step = report
        print(f"Execution: {execution_id}", file=out)
        print(file=out)
        print("Replaying...", file=out)
        print(file=out)

    try:
        result = runtime.replay(
            execution_id, from_sequence=args.from_sequence, on_step=on_step
        )
    except ReplayMismatchError as exc:
        if as_json:
            print(
                json.dumps(
                    {"execution_id": execution_id, "matched": False, "error": str(exc)},
                    indent=2,
                ),
                file=out,
            )
            return 1
        print("Replay failed", file=out)
        print(file=out)
        _print_mismatch(exc, out)
        return 1

    if as_json:
        print(json.dumps(result.to_dict(), indent=2, default=str), file=out)
        return 0

    print(file=out)
    print("Replay completed", file=out)
    print(file=out)
    print(f"Events replayed: {result.events_replayed}", file=out)
    print(f"Tools replayed: {result.tools_replayed}", file=out)
    if result.retries_replayed:
        # A retried call is still one tool call; the attempts and the backoff it
        # waited are what say so.
        print(
            f"Retries replayed: {result.retries_replayed} "
            f"(delays: {list(result.delays_replayed)})",
            file=out,
        )
    if result.from_sequence:
        print(f"Resumed from sequence: {result.from_sequence}", file=out)
    print(f"State: {result.status}", file=out)
    if result.errors:
        print(file=out)
        print(f"Recorded failures reproduced: {len(result.errors)}", file=out)
        for error in result.errors:
            message = (error.get("error") or {}).get("message", "failed")
            print(f"  ✗ {error['tool']}: {message}", file=out)
    return 0


def _cmd_list(runtime: Runtime, args: argparse.Namespace, out: TextIO) -> int:
    execution_ids = runtime.list_executions()
    if not execution_ids:
        print("No executions in the journal.", file=out)
        return 0
    for execution_id in execution_ids:
        events = runtime.journal.count_events(execution_id)
        state = runtime.reconstruct_state(execution_id)
        checkpoints = runtime.checkpoints.count(execution_id)
        unresolved = len(runtime.unresolved_idempotency(execution_id))
        print(
            f"{execution_id}  {state.status:<18} {events:>4} events  "
            f"{checkpoints} checkpoint(s)"
            + (f"  {unresolved} unresolved key(s)" if unresolved else ""),
            file=out,
        )
    return 0


# -- idempotency -----------------------------------------------------------


def _cmd_idempotency_list(runtime: Runtime, args: argparse.Namespace, out: TextIO) -> int:
    """Show the claims this database holds, unresolved ones first by default."""
    if args.all and args.status is None:
        records = runtime.idempotency_records(execution_id=args.execution)
    else:
        status = args.status or IdempotencyStatus.PENDING
        records = runtime.idempotency_records(execution_id=args.execution, status=status)

    if args.json:
        print(json.dumps([record.to_dict() for record in records], indent=2), file=out)
        return 0

    if not records:
        print("No matching idempotency records.", file=out)
        return 0
    for record in records:
        print(_record_line(record), file=out)
    unresolved = [record for record in records if record.is_unresolved]
    if unresolved:
        print(file=out)
        print(
            f"{len(unresolved)} key(s) need an explicit decision; the runtime will not "
            "run those tools again on its own:",
            file=out,
        )
        for record in unresolved:
            print(
                f"    agent-runtime idempotency resolve {record.idempotency_key} "
                "--action {retry|mark_completed|mark_failed}",
                file=out,
            )
    return 0


def _cmd_idempotency_show(runtime: Runtime, args: argparse.Namespace, out: TextIO) -> int:
    record = runtime.idempotency_record(args.key)
    if record is None:
        print(f"No idempotency record for key {args.key!r}.", file=out)
        return 2
    if args.json:
        print(json.dumps(record.to_dict(), indent=2), file=out)
        return 0
    for key, value in record.to_dict().items():
        print(f"{key}: {value}", file=out)
    return 0


def _cmd_idempotency_resolve(runtime: Runtime, args: argparse.Namespace, out: TextIO) -> int:
    """Record the decision an operator made about one key.

    Nothing here is inferred. The runtime refused to guess whether the side effect
    happened, and this is the caller saying what it found out.
    """
    result = _parse_json_option(args.result, "--result") if args.result else None
    record = runtime.resolve_idempotency(
        args.key,
        args.action,
        result=result,
        error=args.error,
        note=args.note,
    )
    print(f"{record.idempotency_key}: {record.resolution} -> {_record_line(record)}", file=out)
    return 0


def _record_line(record: IdempotencyRecord) -> str:
    """One human-readable line per record, honest about what is unresolved."""
    return (
        f"{record.idempotency_key:<28} {record.status!s:<10} "
        f"attempts={record.attempts}  {record.tool_name}({record.call_id})"
        + (f"  retry authorized x{record.retry_authorized}" if record.retry_authorized else "")
    )


def _cmd_cancel(runtime: Runtime, args: argparse.Namespace, out: TextIO) -> int:
    """Cancel an execution, and report what recovery now makes of it."""
    runtime.cancel(args.execution_id, reason=args.reason)
    info = runtime.recovery_info(args.execution_id)

    print(f"Cancelled {args.execution_id}", file=out)
    if args.reason:
        print(f"  reason     : {args.reason}", file=out)
    print(f"  status     : {info.status}", file=out)
    print(f"  classified : {info.recovery_state}", file=out)
    for call in info.cancelled_calls:
        print(f"  {call}", file=out)
    print(
        "\nA cancelled execution is not resumed, and nothing retries its calls.",
        file=out,
    )
    return 0


def _cmd_events(runtime: Runtime, args: argparse.Namespace, out: TextIO) -> int:
    """Inspect the journal events for an execution."""
    execution_id: str = args.execution_id
    limit: int = args.limit
    offset: int = args.offset
    event_type: str | None = args.type
    after: int | None = args.after
    before: int | None = args.before
    as_json: bool = bool(args.json)

    # Validate pagination parameters
    if limit <= 0:
        print("error: limit must be positive", file=sys.stderr)
        return 2
    if offset < 0:
        print("error: offset must be non-negative", file=sys.stderr)
        return 2

    try:
        events = runtime.inspect_events(
            execution_id,
            limit=limit,
            offset=offset,
            event_type=event_type,
        )
    except ExecutionNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    # Further filter by sequence if --after or --before specified
    if after is not None or before is not None:
        filtered_events = []
        for event in events:
            seq = event.sequence
            if after is not None and seq <= after:
                continue
            if before is not None and seq >= before:
                continue
            filtered_events.append(event)
        events = filtered_events

    if as_json:
        # Output as JSON array
        events_data = []
        for event in events:
            events_data.append({
                "event_id": event.event_id,
                "execution_id": event.execution_id,
                "sequence": event.sequence,
                "event_type": event.event_type,
                "timestamp": event.timestamp,
                "payload": dict(event.payload),
            })
        print(json.dumps(events_data, indent=2), file=out)
        return 0

    # Human-readable output
    print(f"Execution: {execution_id}", file=out)
    print(f"Events: {len(events)} (limit={limit}, offset={offset})", file=out)
    print(file=out)

    for i, event in enumerate(events):
        print(f"  [{i+1}] sequence={event.sequence}", file=out)
        print(f"       type={event.event_type}", file=out)
        print(f"       timestamp={event.timestamp}", file=out)
        print(f"       payload={json.dumps(event.payload, sort_keys=True) if isinstance(event.payload, dict) else event.payload}", file=out)
        print(file=out)

    return 0


def _cmd_inspect(runtime: Runtime, args: argparse.Namespace, out: TextIO) -> int:
    """Inspect an execution's current persisted state."""
    execution_id: str = args.execution_id
    as_json: bool = bool(args.json)
    detailed: bool = bool(args.detailed)

    try:
        result = runtime.inspect(execution_id)
    except ExecutionNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except CorruptCheckpointError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except AgentRuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if as_json:
        data = result.to_dict()
        if detailed:
            calls_data = []
            for call in result.tool_calls:
                calls_data.append(_tool_call_to_dict_detailed(call))
            data["tool_calls"] = calls_data
            data["incomplete_tools"] = [item.to_dict() for item in result.incomplete_tools]
            data["pending_retries"] = [retry.to_dict() for retry in result.pending_retries]
        print(json.dumps(data, indent=2, default=str), file=out)
        return 0

    print(f"Execution ID: {result.execution_id}", file=out)
    print(f"Status: {result.status}", file=out)
    print(f"Recovery State: {result.recovery_state}", file=out)
    print(f"Latest Journal Sequence: {result.latest_journal_sequence}", file=out)
    print(f"Has Checkpoint: {result.checkpoint is not None}", file=out)
    print(f"Creation Timestamp: {result.creation_timestamp}", file=out)
    print(f"Last Update Timestamp: {result.last_update_timestamp}", file=out)
    print(f"Creation Sequence: {result.creation_sequence}", file=out)
    print(f"Terminal: {result.terminal}", file=out)
    print(f"Recovery Required: {result.recovery_required}", file=out)

    summary = result.summary
    print(file=out)
    print("Summary:", file=out)
    print(f"  Status: {summary.status}", file=out)
    print(f"  Recovery State: {summary.recovery_state}", file=out)
    print(f"  Latest Sequence: {summary.latest_sequence}", file=out)
    print(f"  Has Checkpoint: {summary.has_checkpoint}", file=out)
    print(f"  Is Terminal: {summary.is_terminal}", file=out)
    print(f"  Needs Recovery: {summary.needs_recovery}", file=out)
    print(f"  Needs Resolution: {summary.needs_resolution}", file=out)

    if detailed:
        print(file=out)
        print("Tool Calls:", file=out)
        for call in result.tool_calls:
            _print_tool_call_summary(out, call)
        print(file=out)
        print("Incomplete Tools:", file=out)
        if result.incomplete_tools:
            for ic in result.incomplete_tools:
                print(f"  {ic}", file=out)
        else:
            print("  None", file=out)
        print(file=out)
        print("Pending Retries:", file=out)
        if result.pending_retries:
            for pr in result.pending_retries:
                print(f"  {pr}", file=out)
        else:
            print("  None", file=out)
        print(file=out)
        print("Checkpoint:", file=out)
        if result.checkpoint is not None:
            cp = result.checkpoint
            print(f"  Sequence: {cp.sequence}", file=out)
            print(f"  Created At: {cp.created_at}", file=out)
        else:
            print("  None", file=out)

    return 0


def _tool_call_to_dict_detailed(call: Any) -> dict[str, Any]:
    base = call.to_dict()
    base["attempt_count"] = call.attempt_count
    base["attempt"] = call.attempt
    if call.pending_retry is not None:
        base["pending_retry"] = call.pending_retry.to_dict()
    if call.timeout is not None:
        base["timeout"] = call.timeout
        base["timeout_mode"] = call.timeout_mode
    if call.status.name == "TIMED_OUT":
        base["timeout_enforced"] = call.timeout_enforced
    return base


def _print_tool_call_summary(out: TextIO, call: Any) -> None:
    args = ", ".join(f"{k}={v!r}" for k, v in call.arguments.items())
    suffix = f" (attempt {call.attempt})" if call.attempt > 1 else ""
    status_str = str(call.status)
    print(f"  {call.tool}({args}) [{status_str}]{suffix}", file=out)
    if call.result is not None:
        print(f"    result: {call.result}", file=out)
    if call.error:
        message = (call.error or {}).get("message", "failed")
        print(f"    error: {message}", file=out)
    if call.pending_retry is not None:
        print(f"    pending_retry: {call.pending_retry}", file=out)


def _cmd_tools(runtime: Runtime, args: argparse.Namespace, out: TextIO) -> int:
    """Inspect tool calls for an execution."""
    execution_id: str = args.execution_id
    as_json: bool = bool(args.json)
    name: str | None = args.name
    status: str | None = args.status
    call_id: str | None = args.call

    try:
        if call_id is not None:
            # Individual tool call inspection
            result = inspect_tool_call(execution_id, tool_call_id=call_id)
            tool_calls = (result,)
        else:
            # List tool calls with filtering using the runtime's inspector
            inspector = runtime.inspect(execution_id)
            tool_calls = inspector.tool_calls
            # Apply filters if specified
            if name is not None:
                tool_calls = tuple(c for c in tool_calls if c.tool == name)
            if status is not None:
                tool_calls = tuple(c for c in tool_calls if str(c.status) == status)
    except ExecutionNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except AgentRuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if as_json:
        # Output as JSON array
        calls_data = []
        for call in tool_calls:
            calls_data.append(call.to_dict())
        print(json.dumps(calls_data, indent=2), file=out)
        return 0

    # Human-readable output
    print(f"Execution: {execution_id}", file=out)
    print(f"Tool Calls: {len(tool_calls)}", file=out)

    if name:
        print(f"Filter: tool name = {name}", file=out)
    if status:
        print(f"Filter: status = {status}", file=out)

    print(file=out)

    for i, call in enumerate(tool_calls):
        print(f"  [{i+1}] call_id={call.call_id}", file=out)
        print(f"       tool={call.tool}", file=out)
        print(f"       status={call.status}", file=out)
        print(f"       attempt={call.attempt}", file=out)
        print(f"       attempt_count={call.attempt_count}", file=out)
        print(f"       arguments={json.dumps(call.arguments, sort_keys=True) if call.arguments else {}}", file=out)
        if call.result is not None:
            print(f"       result={call.result}", file=out)
        if call.error:
            message = (call.error or {}).get("message", "failed")
            print(f"       error={message}", file=out)
        if call.requested_sequence > 0:
            print(f"       requested_sequence={call.requested_sequence}", file=out)
        if call.started_sequence > 0:
            print(f"       started_sequence={call.started_sequence}", file=out)
        if call.completed_sequence > 0:
            print(f"       completed_sequence={call.completed_sequence}", file=out)
        if call.started_at:
            print(f"       started_at={call.started_at}", file=out)
        if call.pending_retry is not None:
            print(f"       pending_retry={call.pending_retry}", file=out)
        if call.timeout is not None:
            print(f"       timeout={call.timeout}", file=out)
        if call.timeout_mode is not None:
            print(f"       timeout_mode={call.timeout_mode}", file=out)
        if call.idempotency_key is not None:
            print(f"       idempotency_key={call.idempotency_key}", file=out)
        print(file=out)

    return 0


def _cmd_retries(runtime: Runtime, args: argparse.Namespace, out: TextIO) -> int:
    """Inspect retry history for a tool call."""
    execution_id: str = args.execution_id
    tool_call_id: str = args.tool_call_id
    as_json: bool = bool(args.json)

    try:
        # Get the tool call first
        call = inspect_tool_call(execution_id, tool_call_id=tool_call_id)
    except ExecutionNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except AgentRuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    # Get retry history from the call
    attempts = call.attempts
    attempt_count = call.attempt_count

    if as_json:
        # Build comprehensive JSON output
        data = {
            "call_id": call.call_id,
            "tool": call.tool,
            "execution_id": execution_id,
            "total_attempts": attempt_count,
            "attempts": [_attempt_to_dict(a) for a in attempts],
            "pending_retry": call.pending_retry.to_dict() if call.pending_retry is not None else None,
            "status": str(call.status),
        }
        print(json.dumps(data, indent=2, default=str), file=out)
        return 0

    # Human-readable output
    print(f"Execution: {execution_id}", file=out)
    print(f"Tool Call: {call.tool} (call_id={call.call_id})", file=out)
    print(f"Status: {call.status}", file=out)
    print(f"Total Attempts: {attempt_count}", file=out)
    print(file=out)

    # Display attempt history
    print("Attempt History:", file=out)
    for i, attempt in enumerate(attempts, 1):
        status_str = str(attempt.status)
        started_seq = attempt.started_sequence
        completed_seq = attempt.completed_sequence
        result = attempt.result
        error = attempt.error
        message = (error or {}).get("message", "failed") if error else None
        scheduled_retry = attempt.scheduled_retry

        print(f"  Attempt {i}:", file=out)
        print(f"    Status: {status_str}", file=out)
        if started_seq > 0:
            print(f"    Started at sequence: {started_seq}", file=out)
        if completed_seq > 0:
            print(f"    Completed at sequence: {completed_seq}", file=out)
        if result is not None:
            print(f"    Result: {result}", file=out)
        if message:
            print(f"    Failure: {message}", file=out)
        if scheduled_retry is not None:
            print(f"    Scheduled Retry: {scheduled_retry}", file=out)
        print(file=out)

    # Display pending retry info
    if call.pending_retry is not None:
        print("Pending Retry:", file=out)
        pr = call.pending_retry
        print(f"  Attempt: {pr.attempt}", file=out)
        print(f"  Failed Attempt: {pr.failed_attempt}", file=out)
        print(f"  Delay: {pr.delay}s", file=out)
        print(f"  Reason: {pr.reason}", file=out)
        if pr.error:
            message = (pr.error or {}).get("message", "failed")
            print(f"  Error: {message}", file=out)
        print(f"  Sequence: {pr.sequence}", file=out)
    else:
        print("Pending Retry: None", file=out)

    return 0


def _cmd_checkpoint(runtime: Runtime, args: argparse.Namespace, out: TextIO) -> int:
    """Inspect checkpoint for an execution."""
    execution_id: str = args.execution_id
    as_json: bool = bool(args.json)

    try:
        inspector = runtime.inspect(execution_id)
    except ExecutionNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except CorruptCheckpointError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except AgentRuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    checkpoint = inspector.checkpoint

    if as_json:
        if checkpoint is None:
            print(json.dumps({"checkpoint": None}, indent=2), file=out)
        else:
            print(json.dumps({
                "checkpoint_id": checkpoint.checkpoint_id,
                "execution_id": checkpoint.execution_id,
                "sequence": checkpoint.sequence,
                "created_at": checkpoint.created_at,
            }, indent=2), file=out)
        return 0

    # Human-readable output
    print(f"Execution: {execution_id}", file=out)

    if checkpoint is None:
        print("Checkpoint: None (no checkpoint found)", file=out)
    else:
        print("Checkpoint Available: Yes", file=out)
        print(f"Checkpoint Sequence: {checkpoint.sequence}", file=out)
        print(f"Created At: {checkpoint.created_at}", file=out)
        print(f"Checkpoint ID: {checkpoint.checkpoint_id}", file=out)

    return 0


def _attempt_to_dict(attempt: Any) -> dict[str, Any]:
    return {
        "attempt": attempt.attempt,
        "status": str(attempt.status),
        "started_sequence": attempt.started_sequence,
        "completed_sequence": attempt.completed_sequence,
        "started_at": attempt.started_at,
        "result": attempt.result,
        "error": attempt.error,
        "scheduled_retry": attempt.scheduled_retry.to_dict() if attempt.scheduled_retry is not None else None,
    }


# -- mismatch report ------------------------------------------------------


def _print_mismatch(exc: ReplayMismatchError, out: TextIO) -> None:
    """Print the diagnosis: where replay diverged, and what each side said.

    A mismatch is the one case where the most useful thing to show is the
    difference itself -- the sequence it happened at, the arguments the journal
    recorded, and the arguments the replay produced -- so that is what leads.
    """
    if exc.sequence is not None:
        print(f"Sequence: {exc.sequence}", file=out)
    expected_args = _arguments_of(exc.expected)
    if expected_args is not None:
        print(f"Tool: {(exc.expected or {}).get('tool')}", file=out)
        print(file=out)
        print("Expected arguments:", file=out)
        print(f"    {expected_args}", file=out)
        print(file=out)
        print("Received:", file=out)
        print(f"    {_arguments_of(exc.received)}", file=out)
        return

    print(file=out)
    print(f"Reason: {exc}", file=out)
    if exc.original_state is not None and exc.replayed_state is not None:
        print(file=out)
        print("Original state:", file=out)
        print(f"    status = {exc.original_state.status}", file=out)
        print(f"    tool_calls = {len(exc.original_state.tool_calls)}", file=out)
        print(file=out)
        print("Replayed state:", file=out)
        print(f"    status = {exc.replayed_state.status}", file=out)
        print(f"    tool_calls = {len(exc.replayed_state.tool_calls)}", file=out)
        return
    if exc.expected:
        print(f"Expected: {exc.expected}", file=out)
    if exc.received:
        print(f"Received: {exc.received}", file=out)


def _arguments_of(payload: Any) -> str | None:
    """The ``arguments`` of an expected/received payload, as JSON."""
    if not isinstance(payload, dict) or "arguments" not in payload:
        return None
    return json.dumps(payload["arguments"], sort_keys=True)


# -- entry point ----------------------------------------------------------


def main(argv: Sequence[str] | None = None, *, out: TextIO | None = None) -> int:
    """Run the CLI; returns the process exit code.

    ``0`` on a successful replay, ``1`` on a replay mismatch, ``2`` on any other
    runtime error (unknown execution, unreadable database, ...).
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    stream = out if out is not None else sys.stdout

    try:
        with Runtime(args.db) as runtime:
            return int(args.handler(runtime, args, stream))
    except AgentRuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover - module entry point
    raise SystemExit(main())


def _parse_json_option(raw: str, flag: str) -> Any:
    """Parse a JSON string argument, raising AgentRuntimeError on failure."""
    try:
        return json.loads(raw)
    except ValueError as exc:
        raise AgentRuntimeError(f"{flag} must be valid JSON: {exc}") from exc

