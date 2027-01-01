from __future__ import annotations

from threading import RLock

import torch

from .codec import (
    ASSISTANT_ID,
    BOS_ID,
    END_MESSAGE_ID,
    EOS_ID,
    USER_ID,
    ByteCodec,
)
from .generate import generate_reply
from .model import PACRillLM, RillState


class RillSession:
    """One subject's private recurrent dialogue state over shared model weights."""

    def __init__(
        self,
        model: PACRillLM,
        seed: int = 17,
        max_new_bytes: int = 160,
        temperature: float = 0.8,
        top_k: int = 24,
    ) -> None:
        self.model = model
        self.seed = seed
        self.max_new_bytes = max_new_bytes
        self.temperature = temperature
        self.top_k = top_k
        self.state: RillState | None = None
        self.turn = 0
        self.started = False
        self._lock = RLock()

    def reset(self) -> None:
        with self._lock:
            self.state = None
            self.turn = 0
            self.started = False

    def state_dict(self) -> dict[str, object]:
        with self._lock:
            return {
                "turn": self.turn,
                "started": self.started,
                "seed": self.seed,
                "state": None if self.state is None else [value.detach().cpu() for value in self.state],
            }

    def load_state_dict(self, values: dict[str, object]) -> None:
        with self._lock:
            state_values = values.get("state")
            if state_values is None:
                self.state = None
            else:
                if not isinstance(state_values, list) or len(state_values) != 4:
                    raise ValueError("Invalid saved PAC-Rill session state")
                candidate = RillState(*(value.to(self.model.byte.weight.device, dtype=self.model.byte.weight.dtype) for value in state_values))
                self.model._validate_state(candidate, 1)
                if not all(torch.isfinite(value).all() for value in candidate):
                    raise ValueError("Saved PAC-Rill session state contains non-finite values")
                self.state = candidate
            self.turn = int(values.get("turn", 0))
            self.started = bool(values.get("started", self.state is not None))

    def respond(self, user_text: str) -> str:
        if not isinstance(user_text, str):
            raise TypeError("user_text must be a string")
        with self._lock:
            prefix = [] if self.started else [BOS_ID]
            prefix.extend((USER_ID, *ByteCodec.encode(user_text), END_MESSAGE_ID, ASSISTANT_ID))
            result = generate_reply(
                self.model,
                prefix,
                state=self.state,
                max_new_bytes=self.max_new_bytes,
                temperature=self.temperature,
                top_k=self.top_k,
                seed=self.seed + self.turn,
            )
            self.turn += 1
            if result.stop_token == EOS_ID:
                self.state = None
                self.started = False
            else:
                self.state = result.state
                self.started = True
            return result.output.decode("utf-8", errors="strict")


class RillSessionPool:
    """Owns isolated language states for a fixed set of PAC subjects."""

    def __init__(self, model: PACRillLM, max_subjects: int = 5, seed: int = 17) -> None:
        if max_subjects < 1:
            raise ValueError("max_subjects must be positive")
        self.model = model
        self.max_subjects = max_subjects
        self.seed = seed
        self._sessions: dict[str, RillSession] = {}
        self._lock = RLock()

    def get(self, subject_id: str) -> RillSession:
        if not isinstance(subject_id, str) or not subject_id.strip():
            raise ValueError("subject_id must be a non-empty string")
        with self._lock:
            existing = self._sessions.get(subject_id)
            if existing is not None:
                return existing
            if len(self._sessions) >= self.max_subjects:
                raise RuntimeError("The configured PAC subject limit has been reached")
            session = RillSession(self.model, seed=self.seed + len(self._sessions))
            self._sessions[subject_id] = session
            return session

    def respond(self, subject_id: str, user_text: str) -> str:
        return self.get(subject_id).respond(user_text)

    def reset(self, subject_id: str) -> None:
        with self._lock:
            session = self._sessions.get(subject_id)
        if session is not None:
            session.reset()

    def remove(self, subject_id: str) -> None:
        with self._lock:
            session = self._sessions.pop(subject_id, None)
            if session is not None:
                session.reset()

    def subject_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._sessions.keys())
