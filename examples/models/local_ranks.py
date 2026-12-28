"""Bounded CPU rendezvous on private socket pairs. No listening port or process group."""

import json
import math
import multiprocessing as mp
import os
import socket
import struct
import time
import uuid
from contextlib import contextmanager

import torch
from distribution import DistributedPlan, require
from rank_ops import compute
from safetensors.torch import load, save
from state_ir import View

MAX_HEADER, MAX_DATA = 4096, 64 << 20


def remaining(deadline):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError("rank deadline")
    return seconds


def send(channel, header, tensors, deadline):
    meta = json.dumps(header, allow_nan=False).encode()
    body = save({k: v.contiguous() for k, v in tensors.items()}) if tensors else b""
    require(len(meta) <= MAX_HEADER and len(body) <= MAX_DATA, "oversized rank message")
    channel.settimeout(remaining(deadline))
    channel.sendall(struct.pack("!II", len(meta), len(body)) + meta + body)


def receive(channel, deadline):
    def read(n):
        data = bytearray()
        while len(data) < n:
            channel.settimeout(remaining(deadline))
            chunk = channel.recv(n - len(data))
            if not chunk:
                raise EOFError("rank disconnected")
            data.extend(chunk)
        return bytes(data)

    n, m = struct.unpack("!II", read(8))
    require(0 < n <= MAX_HEADER and m <= MAX_DATA, "invalid rank header")
    return json.loads(read(n)), load(read(m)) if m else {}


def version(view):
    require(
        isinstance(view, View) and isinstance(view.seq, str) and view.seq,
        "missing request",
    )
    values = [view.epoch, view.version, view.length]
    require(
        all(type(x) is int and x >= 0 for x in values) and view.epoch > 0,
        "bad request version",
    )
    return [view.seq, *values]


@torch.inference_mode()
def serve(channel, session, name, text, rank):
    """A rank can only receive its own projection of the globally verified order."""
    with channel:
        torch.set_num_threads(1)
        layout = DistributedPlan(name, text).layout
        address = [session, name, layout.digest, rank]
        send(channel, [address, os.getpid()], {}, time.monotonic() + 30)
        stages = [(i, p.site) for i, p in enumerate(layout.phases) if rank in p.ranks]
        serial = 0
        try:
            while True:
                serial += 1
                request = None
                for i, site in [*stages, (-1, "fence")]:
                    deadline = time.monotonic() + 180
                    header, values = receive(channel, deadline)
                    if request is None:
                        request = version(View(*header[2]))
                    require(
                        header == [address, serial, request, i],
                        "unexpected rank command",
                    )
                    if i < 0:
                        require(not values, "unexpected fence data")
                        result = {}
                    else:
                        result = compute(site, layout.bounds(rank), values)
                    send(channel, header, result, deadline)
                    del values, result
        except (EOFError, ConnectionError):
            return
        except (ValueError, KeyError, TypeError, IndexError, RuntimeError) as exc:
            # No tensor contents, paths or exception text in the control protocol.
            send(
                channel,
                [address, "error", type(exc).__name__],
                {},
                time.monotonic() + 1,
            )


class LocalRanks:
    """Only the owner may submit. Failure discards this team and all outstanding frames."""

    def __init__(self, plan, *, simulate=False):
        self.layout, self.text, self.simulate = plan.layout, plan.text, simulate
        self.session = uuid.uuid4().hex
        self.channels, self.processes, self.exits = {}, {}, {}
        self.active = self.closed = self.started = False
        self.serial = 0
        self.history = []

    def address(self, rank):
        return [self.session, self.layout.name, self.layout.digest, rank]

    def __enter__(self):
        require(not self.started and not self.closed, "consumed team")
        self.started = True
        if self.simulate:
            return self
        try:
            ctx = mp.get_context("spawn")
            deadline = time.monotonic() + 60
            for rank in self.layout.group:
                parent, child = socket.socketpair(socket.AF_UNIX)
                self.channels[rank] = parent
                with child:
                    process = ctx.Process(
                        target=serve,
                        args=(child, self.session, self.layout.name, self.text, rank),
                    )
                    process.start()
                    self.processes[rank] = process
            require(
                len({os.getpid(), *(p.pid for p in self.processes.values())}) == 3,
                "rank identity",
            )
            for rank, process in self.processes.items():
                header, data = receive(self.channels[rank], deadline)
                require(
                    header == [self.address(rank), process.pid] and not data,
                    "rank preflight mismatch",
                )
            return self
        except BaseException:
            self.close()
            raise

    def close(self):
        for channel in self.channels.values():
            channel.close()
        for process in self.processes.values():
            process.join(2)
            if process.is_alive():
                process.terminate()
                process.join(2)
            if process.is_alive():
                process.kill()
                process.join(2)
        require(
            all(p.exitcode is not None for p in self.processes.values()),
            "unconfirmed rank exit",
        )
        self.exits = {rank: p.exitcode for rank, p in self.processes.items()}
        for process in self.processes.values():
            process.close()
        self.processes.clear()
        self.closed = True

    def __exit__(self, *exc):
        if not self.closed:
            self.close()

    @contextmanager
    def attempt(self, view, timeout):
        require(
            self.started and not self.closed and not self.active,
            "rank team unavailable",
        )
        require(math.isfinite(timeout) and 0 < timeout <= 120, "invalid deadline")
        self.request = version(view)
        self.deadline = time.monotonic() + timeout
        self.serial += 1
        self.active, self.next, self.outstanding = True, 0, None
        self.history.append(
            {
                "attempt": self.serial,
                "view": self.request,
                "phases": [],
                "fenced": False,
            }
        )
        try:
            yield
            require(
                self.next == len(self.layout.phases) and self.outstanding is None,
                "unfinished attempt",
            )
            # A duplicate final result cannot be mistaken for this separate acknowledgment.
            if not self.simulate:
                for rank in self.layout.group:
                    send(self.channels[rank], self.header(rank, -1), {}, self.deadline)
                for rank in self.layout.group:
                    require(not self.reply(rank, -1), "unexpected fence data")
            remaining(self.deadline)
            self.history[-1]["fenced"] = True
        except BaseException:
            self.close()
            raise
        finally:
            self.active, self.outstanding = False, None

    def header(self, rank, index):
        return [self.address(rank), self.serial, self.request, index]

    def reply(self, rank, index):
        header, data = receive(self.channels[rank], self.deadline)
        if header[:2] == [self.address(rank), "error"]:
            raise RuntimeError(f"rank {rank} failed with {header[2]}")
        require(
            header == self.header(rank, index),
            "duplicate, stale or misrouted rank response",
        )
        return data

    def post(self, index, inputs):
        require(
            self.active and self.outstanding is None and index == self.next,
            "out-of-order submission",
        )
        phase = self.layout.phases[index]
        require(tuple(inputs) == phase.ranks, "participant mismatch before submit")
        self.outstanding = inputs
        if not self.simulate:
            for rank, values in inputs.items():
                send(self.channels[rank], self.header(rank, index), values, self.deadline)

    def wait(self, index):
        require(
            self.active and self.outstanding is not None and index == self.next,
            "unmatched wait",
        )
        phase = self.layout.phases[index]
        replies = {}
        for rank in phase.ranks:
            remaining(self.deadline)
            if self.simulate:
                replies[rank] = compute(phase.site, self.layout.bounds(rank), self.outstanding[rank])
            else:
                replies[rank] = self.reply(rank, index)
        self.history[-1]["phases"].append(
            {
                "order": index,
                "site": phase.site,
                "exchange": phase.exchange,
                "packet": phase.packet,
                "rank_results": [
                    {
                        "rank": r,
                        "bounds": self.layout.bounds(r),
                        "inputs": {k: list(t.shape) for k, t in sorted(self.outstanding[r].items())},
                        "tensors": {k: list(t.shape) for k, t in sorted(values.items())},
                    }
                    for r, values in replies.items()
                ],
            }
        )
        self.next += 1
        self.outstanding = None
        return replies
