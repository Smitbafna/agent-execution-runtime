# Agent Execution Runtime

A durable execution runtime for AI agents. Every tool call is recorded in an
append-only event journal, so an execution that dies mid-flight resumes exactly
where it stopped — and one that already succeeded can be replayed to prove it,
without sending the email twice.

An agent loop is a distributed system wearing a Python costume. It calls APIs,
retries, times out, crashes between two writes, and comes back up in the wrong
place. This runtime makes that loop recoverable and debuggable by treating every
decision as an event you can read back.

Zero runtime dependencies — standard library only, including the SQLite store.
Python 3.12+.

```python
from agent_runtime import Runtime

with Runtime("agent.db") as runtime:
    execution = runtime.start(goal="Welcome the new user")
    execution.call("send_email", to="u@example.com", body="hi",
                   idempotency_key="welcome-123")     # journalled, and claim-guarded
    execution.complete(result="ok")
```

Kill that process anywhere. `runtime.resume(execution.id)` picks it back up, and
if the crash left the outcome of the email unknown, the runtime says so instead
of sending it a second time.

## Features

**Durability** — append-only event journal · persistent execution and tool state ·
checkpoints and state reconstruction · crash recovery and resume

**Reliability** — tool retries with exponential backoff · idempotent side
effects, resolved explicitly · timeouts that actually stop the tool, or say they
cannot · durable, cooperative cancellation

**Debugging** — deterministic replay without re-running any tool · replay
mismatch diagnosis · a CLI to inspect, replay, cancel and settle keys

**Planned** — execution inspection and debugging · time-travel debugging ·
execution branching

## Setup

**Requirements:** Python 3.12+, and `uv` (recommended) or `pip`.

```bash
git clone https://github.com/Smitbafna/agent-execution-runtime.git
cd agent-execution-runtime

uv sync                      # or: pip install -e ".[dev]"
```

Confirm the CLI is on your path:

```bash
agent-runtime --help
```

## Quick start

### Register a tool

A tool is an ordinary function. Decorate it and it becomes callable by name from
any execution this runtime hands out. `add`, `multiply` and `divide` are
registered by default.

```python
from agent_runtime import Runtime

runtime = Runtime("agent.db")       # creates agent.db on first use

@runtime.tool
def search(query: str) -> dict:
    return {"query": query, "hits": 3}
```

### Run an execution

```python
execution = runtime.start(goal="Research the question")

execution.call("search", query="event sourcing")   # -> {'query': ..., 'hits': 3}
execution.call("add", a=2, b=3)                    # -> 5

execution.checkpoint()          # snapshot the state so far
execution.complete(result="ok")

print(execution)                # the live state, human readable
```

Everything it did is now in `agent.db`, and `runtime.get_events(execution.id)`
returns the raw journal behind it.

### Resume after a crash

"Restarting" is just opening the same file again:

```python
with Runtime("agent.db") as runtime:
    execution = runtime.resume(execution.id)
    print(execution.status)     # RUNNING, COMPLETED, or RECOVERY_REQUIRED
```

## Core concepts

| | |
| --- | --- |
| **Execution** | one agent run, `exec_...`, journaled as a stream of events |
| **Tool call** | one `execution.call(...)`, `call_...`, stable across its retries |
| **Attempt** | one invocation of that tool, numbered from 1 |
| **Checkpoint** | a snapshot of state at a journal sequence, written in one transaction |
| **Idempotency key** | a name for an intended side effect, claimed before the effect runs |

State is never stored as mutable truth. It is *derived*, by folding events —
which is why resume, checkpoints and replay always agree with each other.

## What it gives you

The short version of each capability. [`design.md`](design.md) has the
reasoning, the edge cases and the full API tables.

### Recovery and checkpoints

A recovered execution is a consistent checkpoint plus the events durably
persisted after it: `runtime.resume(id)` gives you the state, and
`runtime.reconstruct_state(id)` folds the *entire* journal — the ground truth a
checkpointed recovery is checked against.

If the journal ends with a tool call that was started but never resolved, the
execution reports `RECOVERY_REQUIRED` and the runtime **does not re-run it**.
Retries apply to recorded failures — a `ToolFailed` the runtime wrote itself —
never to a call whose outcome is unknown. That call is yours via
`execution.resolve_recovery(call_id, action)`, and it is journalled so the next
resume does not ask again. `runtime.recovery_info(id)` reports what recovery used
and what a crash left unfinished.

### Deterministic replay

Replay re-executes the runtime's own logic with the tool runner swapped for one
that serves recorded outcomes. No tool runs, no side effect repeats.

```python
result = runtime.replay(execution_id)
assert result.matched
assert result.final_state == execution.state
```

A divergence raises `ReplayMismatchError` — never a bare `False` — carrying the
sequence and both sides of the difference. Its `kind` is stable and
machine-readable: `tool_name`, `arguments`, `sequence`,
`unexpected_tool_call`, `missing_recorded_call`, `missing_recorded_outcome`,
`state`, `journal_mutated`. Pass `from_sequence=N` to replay a suffix, or
`runtime.replay_engine(id)` to drive it a call at a time.

Replay substitutes recorded tool outputs. It does **not** sandbox Python. The
clock, `random`, generated UUIDs, environment variables, network and LLM
responses are external inputs: if one influenced the execution, expose it as a
tool, so its value lands in the journal and replay can serve it back.

### Retries

A logical call keeps one stable `call_id` across several numbered attempts. Every
attempt is journalled; the state reports the final one. Three failures and a
success is a `COMPLETED` call on attempt 3, with both failures still in the
journal in full.

```python
from agent_runtime import PermanentToolError, RetryPolicy, RetryableToolError

@runtime.tool(retry_policy=RetryPolicy(max_attempts=3, initial_delay=0.1))
def fetch_data(url: str):
    if upstream_is_down():
        raise RetryableToolError("503")     # eligible for retry
    if bad_request(url):
        raise PermanentToolError("400")     # never retried
    return download(url)
```

`delay(n) = min(initial_delay * multiplier ** (n - 1), max_delay)`, no jitter.
Only `RetryableToolError` is retried; anything else needs
`retry_on_unknown=True` to opt in. A call-level policy beats the tool's.

`ToolRetryScheduled` is committed *before* the wait, so a process that dies
mid-backoff leaves the decision behind. That is a decision, not an ambiguity, so
recovery surfaces it as `execution.pending_retries` and offers
`execution.continue_pending_retry(call_id)`. Tests never wait either: pass
`RecordingSleeper` and assert the schedule instead.

### Idempotency

A side-effecting tool never runs twice for one idempotency key unless you
explicitly ask, and every key whose outcome the runtime does not know is
reported rather than guessed at.

```python
execution.call("send_email", to=to, body=body, idempotency_key="welcome-123")
execution.call("send_email", to=to, body=body, idempotency_key="welcome-123")
# the second call returns the stored result, and sends nothing
```

A `PENDING` key means the runtime committed to run the effect and never recorded
the outcome. It will not run the tool again on its own — you decide:

```python
execution.resolve_idempotency("welcome-123", action="retry")            # one authorization
execution.resolve_idempotency("welcome-123", action="mark_completed",
                              result={"message_id": "msg-1"})
execution.resolve_idempotency("welcome-123", action="mark_failed", error="smtp 550")
```

`retry` is one authorization, not a standing permission: the record stays `PENDING`
and the next claim consumes it. A key belongs to the **logical call**, so retries
of one call share a single claim.

### Timeouts and cancellation

A timeout stops the tool, or the runtime says it could not. A cancellation is a
decision and is never retried. An ambiguous side effect is reported, never
resolved by a guess.

```python
execution.call("slow_tool", timeout=5.0)     # per call; beats the tool's default
execution.cancel("user pressed stop")       # durable, safe from another thread
```

**A timeout must be enforceable**, and the runtime is explicit about which tools
qualify:

| Tool | Mechanism | Real stop? |
| --- | --- | --- |
| `async def` tool | `asyncio.wait_for` cancels the coroutine | yes |
| `def` declaring `cancel_token` | token flipped at the deadline, then waited for | if it stops, else `enforced=False` |
| `def` with no token | **refused** with `UnsupportedTimeoutError` | it cannot be stopped at all |

Python cannot safely terminate a running thread, so a wrapper that timed the call
and reported a timeout would be claiming a stop that never happened. The refusal
comes *before* `ToolRequested`, so no call id is issued and no key is claimed.

`ToolTimedOut` carries an `enforced` flag — the honest report of what the
runtime could prove. `enforced=False` on a keyed call leaves the key `PENDING`
and the execution `RECOVERY_REQUIRED`, because the effect may have happened.

A cooperative tool opts in by *declaring* a `cancel_token: CancellationToken`
parameter and polling `token.is_cancelled()`; tools that declare none are called
exactly as before. Cancellation also interrupts a pending retry backoff rather
than being noticed after it, and `agent-runtime cancel` makes the same durable
decision from another process.

### The limit, stated plainly

This runtime does **not** provide exactly-once execution of external side
effects. SQLite cannot commit atomically with an HTTP request, so a key left
`PENDING` after a crash may correspond to a request that did happen. That is why
the answer is an explicit decision, never an assumption.

## CLI

```bash
agent-runtime --db agent.db list
agent-runtime replay <execution-id> [--from-sequence N] [--json]
agent-runtime cancel <execution-id> [--reason TEXT]
agent-runtime idempotency list [--all] [--status S] [--execution ID] [--json]
agent-runtime idempotency show <key> [--json]
agent-runtime idempotency resolve <key> --action {retry,mark_completed,mark_failed}
```

`--db` defaults to `agent.db` in the working directory. `replay` executes
nothing and does not modify the original history; exit codes are `0` matched,
`1` mismatch, `2` other runtime error.

## Examples

```bash
python examples/basic_usage.py          # journal, tools, recovery
python examples/checkpoint_recovery.py  # checkpoint, real crash, recovery, decision
python examples/replay.py               # replay without re-running tools, and a mismatch
python examples/retries.py              # attempts, backoff, a crash mid-retry
python examples/idempotency.py          # keys, a crash between claim and outcome
python examples/reliability.py          # timeouts, cancellation and ambiguity
```

Each runs standalone and uses a temporary database unless you pass one.

## Testing

```bash
pip install -e ".[dev]"
python -m pytest
```

The suite kills a real child process with `os._exit` at each crash boundary and
asserts the recovered state equals a full reconstruction. No test waits: they all
inject a `RecordingSleeper`, so the suite runs in seconds.

## License

MIT
