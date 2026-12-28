"""Trusted, non-MLIR acceptance oracle. No candidate code is invoked by this module."""

from dataclasses import dataclass

import torch
from packed_model import require
from state_ir import View


@dataclass(frozen=True, eq=False)
class Ticket:
    view: View
    tokens: tuple[int, ...]
    first: int
    can_replay: bool
    replay: bool = False


@dataclass(frozen=True)
class Proposal:
    ticket: Ticket
    accepted: int
    publish: bool
    replay: int
    end: int
    emit: bool
    next_input: int | None


def verify(ticket, item, scores, proposal, cancelled):
    """Require the exact longest prefix, not merely some legal length or plausible token."""
    require(type(proposal) is Proposal and proposal.ticket is ticket, "missing or stale trial evidence")
    require(item.tokens == ticket.tokens and item.view is ticket.view, "wrong trial owner or input")
    k = len(ticket.tokens)
    require(
        scores.size(0) == (1 if ticket.replay else k) and torch.isfinite(scores).all().item(),
        "invalid target scores",
    )
    target = [ticket.first, *scores.argmax(dim=-1).tolist()]
    # Replay already has a verified token slice. Its last row is the correction distribution.
    a = k if ticket.replay else next((i for i, x in enumerate(ticket.tokens) if x != target[i]), k)
    usable = not cancelled and (a in (0, k) or ticket.can_replay)
    replay = a if usable and 0 < a < k else 0
    expected = Proposal(
        ticket,
        a,
        usable and a == k,
        replay,
        ticket.view.length + (a if usable else 0),
        usable,
        target[-1] if usable and a == k else ticket.first if usable and a == 0 else None,
    )
    require(
        type(proposal.accepted) is int
        and type(proposal.publish) is bool
        and type(proposal.replay) is int
        and type(proposal.end) is int
        and type(proposal.emit) is bool
        and type(proposal.next_input) is type(expected.next_input)
        and proposal == expected,
        "greedy decision does not match target or recovery capability",
    )
    return expected.end if expected.publish else None
