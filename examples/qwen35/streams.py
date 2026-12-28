"""RFC 0017. Lower explicit SSA completion operands to a single owner's device events."""

from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial

import model_ir
import torch
from engine_ir import Engine
from executor import lower
from packed_model import require
from rules import MLIR


def streamed(model, store, *, text=None):
    if text is None:
        text = (MLIR / "streams.mlir").read_text().replace(model_ir.PACKED, model.contract)
    engine = Engine(model, text, store=store)
    require(isinstance(engine._run, StreamStep), "expected stream entry")
    return engine


@dataclass(eq=False, frozen=True)
class Event:
    generation: int
    producer: str
    stream: str
    handle: object


class Flight:
    """One submission. Event identity is local and linear, never a stream name alone."""

    def __init__(self, generation, streams, log):
        self.generation, self.streams, self.log = generation, streams, log
        self.events = []
        self.completed = False

    def enqueue(self, site, lane, dependency, action, *args):
        require(not self.completed and len(self.events) < 3, "consumed submission")
        require(site == ("acquire", "invoke", "stage")[len(self.events)], "out of order producer")
        require(dependency is (self.events[-1] if self.events else None), "missing or stale event")
        stream = self.streams[lane]
        wait = "caller" if not dependency else "fifo" if lane == dependency.stream else "event"
        if stream is not None:
            if wait == "caller":
                # Weight initialization and the last host step may be on the calling stream.
                stream.wait_stream(torch.cuda.current_stream(stream.device))
            elif wait == "event":
                stream.wait_event(dependency.handle)
        with torch.cuda.stream(stream) if stream is not None else nullcontext():
            values = action(*args)
            handle = None if stream is None else stream.record_event()
        event = Event(self.generation, site, lane, handle)
        self.events.append(event)
        self.log.append((site, lane, wait, dependency.producer if dependency else None))
        return (*values, event) if isinstance(values, tuple) else (values, event)

    def complete(self, event):
        require(not self.completed, "duplicate completion")
        require(len(self.events) == 3 and event is self.events[-1], "foreign or stale completion")
        if event.handle is not None:
            event.handle.synchronize()
            require(all(e.handle.query() for e in self.events), "unconfirmed device event")
        self.completed = True
        self.log.append(("await", "host", "complete", event.producer))


class StreamStep:
    """The usual Plan calls this lowered @step. Only the host can consume finished deltas."""

    def __init__(self, module, engine, lanes, adapters):
        self.engine = engine
        device = engine.model.device
        self.streams = {
            key: torch.cuda.Stream(device=device) if device.type == "cuda" else None
            for key in sorted(set(lanes.values()))
        }
        self.generation = 0
        self.active = None
        for site, lane in lanes.items():
            key = "host." + site
            action = self._stage if site == "stage" else adapters[key]
            adapters[key] = partial(self._enqueue, site, lane, action)
        adapters["host.await"] = self._await
        self.execute = lower(module, "step", adapters)

    def _enqueue(self, site, lane, action, *args):
        if site == "acquire":
            return self.active.enqueue(site, lane, None, action, *args)
        return self.active.enqueue(site, lane, args[-1], action, *args[:-1])

    def _stage(self, writes):
        batch, pending = self.engine._objects[writes]
        self.engine._record["updates"] = [tuple(t.shape) for t in pending]
        return self.engine._put((batch, batch._prepare(pending)))

    def _await(self, pending, event):
        self.active.complete(event)
        require(self.active.completed, "missing host completion")
        batch, _ = self.engine._objects[pending]
        batch._ready = True
        return pending

    def _drain(self):
        for stream in self.streams.values():
            if stream is not None:
                stream.synchronize()

    def __call__(self, *args, **options):
        e = self.engine
        require(self.active is None and not e.store._poisoned, "unavailable stream owner")
        self.generation += 1
        log = e._record["dependencies"] = []
        e._record["generation"] = self.generation
        self.active = Flight(self.generation, self.streams, log)
        try:
            return self.execute(*args, **options)
        except BaseException:
            # A failing action may already have launched work without recording an event.
            # Drain before Engine's ExitStack can release the batch or private pages.
            try:
                self._drain()
                log.append(("abort", "host", "drained", None))
            except BaseException:
                e.store._poisoned = True
                e.store._quarantine = (self.active, tuple(e._objects))
                log.append(("abort", "host", "quarantined", None))
                raise
            raise
        finally:
            self.active = None
