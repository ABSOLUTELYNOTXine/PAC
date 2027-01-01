from __future__ import annotations

import hashlib
from threading import RLock

import torch

from .codec import ASSISTANT_ID, BOS_ID, END_MESSAGE_ID, EOS_ID, SYSTEM_ID, USER_ID, ByteCodec
from .generate import MAX_NEW_BYTES_LIMIT, generate_reply
from .model import PACRillLM, RillState
from .text_policy import validate_pac_ascii


def model_fingerprint(model: PACRillLM) -> str:
    digest = hashlib.sha256()
    digest.update(repr(model.config_dict).encode("utf-8"))
    for name, value in sorted(model.state_dict().items()):
        tensor = value.detach().to("cpu").contiguous().reshape(-1)
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(repr(tuple(value.shape)).encode("ascii"))
        digest.update(bytes(tensor.view(torch.uint8).tolist()))
    return digest.hexdigest()


class RillSession:
    """One subject's private speech state over shared immutable model weights."""

    def __init__(
        self,
        model: PACRillLM,
        seed: int = 17,
        max_new_bytes: int = 160,
        temperature: float = 0.8,
        top_k: int = 24,
    ) -> None:
        if (
            not isinstance(max_new_bytes, int)
            or isinstance(max_new_bytes, bool)
            or not 1 <= max_new_bytes <= MAX_NEW_BYTES_LIMIT
        ):
            raise ValueError(
                f"max_new_bytes must be an integer between 1 and {MAX_NEW_BYTES_LIMIT}"
            )
        if not isinstance(temperature, (int, float)) or not torch.isfinite(torch.tensor(float(temperature))):
            raise ValueError("temperature must be finite")
        if temperature < 0:
            raise ValueError("temperature cannot be negative")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise TypeError("seed must be an integer")
        self.model = model
        self._model_fingerprint = model_fingerprint(model)
        self.seed = int(seed)
        self.max_new_bytes = int(max_new_bytes)
        self.temperature = float(temperature)
        self.top_k = int(top_k)
        self.state: RillState | None = None
        self.turn = 0
        self.started = False
        self._lock = RLock()

    def _assert_model_unchanged(self) -> None:
        if model_fingerprint(self.model) != self._model_fingerprint:
            self.state = None
            self.started = False
            raise RuntimeError(
                "PAC-Rill weights changed while this subject session was active; "
                "create a new session for the new model version"
            )

    def reset(self) -> None:
        with self._lock:
            self.state = None
            self.turn = 0
            self.started = False

    def state_dict(self) -> dict[str, object]:
        with self._lock:
            self._assert_model_unchanged()
            return {
                "format": "pac-rill-session-v3",
                "model_fingerprint": self._model_fingerprint,
                "turn": self.turn,
                "started": self.started,
                "seed": self.seed,
                "generation": {
                    "max_new_bytes": self.max_new_bytes,
                    "temperature": self.temperature,
                    "top_k": self.top_k,
                },
                "state": None
                if self.state is None
                else [value.detach().cpu().clone() for value in self.state],
            }

    def load_state_dict(self, values: dict[str, object]) -> None:
        if not isinstance(values, dict) or values.get("format") != "pac-rill-session-v3":
            raise ValueError("Unsupported PAC-Rill session checkpoint")
        with self._lock:
            self._assert_model_unchanged()
            if values.get("model_fingerprint") != self._model_fingerprint:
                raise ValueError("Session state belongs to different model weights or configuration")
            turn = int(values.get("turn", 0))
            seed = int(values.get("seed", self.seed))
            started = bool(values.get("started", False))
            generation = values.get("generation")
            expected_generation = {
                "max_new_bytes": self.max_new_bytes,
                "temperature": self.temperature,
                "top_k": self.top_k,
            }
            if generation != expected_generation:
                raise ValueError("Generation settings differ from the saved subject session")
            state_values = values.get("state")
            if turn < 0:
                raise ValueError("Saved session turn cannot be negative")
            if state_values is None:
                candidate = None
            else:
                if (
                    not isinstance(state_values, list)
                    or len(state_values) != 4
                    or not all(isinstance(value, torch.Tensor) for value in state_values)
                ):
                    raise ValueError("Invalid saved PAC-Rill session state")
                candidate = RillState(
                    *(
                        value.to(
                            self.model.byte.weight.device,
                            dtype=self.model.byte.weight.dtype,
                        )
                        for value in state_values
                    )
                )
                self.model._validate_state(candidate, 1)
                if not all(bool(torch.isfinite(value).all()) for value in candidate):
                    raise ValueError("Saved PAC-Rill session state contains non-finite values")
            if started != (candidate is not None):
                raise ValueError("Saved session started flag and recurrent state disagree")
            self.state = candidate
            self.turn = turn
            self.seed = seed
            self.started = started

    def render(
        self,
        speech_intent: str,
        user_text: str | None = None,
        world_context: str | None = None,
    ) -> str:
        """Verbalize an authoritative communicative intent selected by PAC's cognitive core."""
        if not isinstance(speech_intent, str) or not speech_intent.strip():
            raise ValueError("speech_intent must be a non-empty string")
        if user_text is not None and not isinstance(user_text, str):
            raise TypeError("user_text must be a string or None")
        if world_context is not None and not isinstance(world_context, str):
            raise TypeError("world_context must be a string or None")

        validate_pac_ascii(speech_intent, "speech_intent")
        if user_text is not None:
            validate_pac_ascii(user_text, "user_text")
        if world_context is not None:
            validate_pac_ascii(world_context, "world_context")

        with self._lock:
            self._assert_model_unchanged()
            prefix = [] if self.started else [BOS_ID]
            if world_context:
                context = "Authoritative current context: " + world_context
                prefix.extend((SYSTEM_ID, *ByteCodec.encode(context), END_MESSAGE_ID))
            if user_text is not None:
                prefix.extend((USER_ID, *ByteCodec.encode(user_text), END_MESSAGE_ID))
            intent = (
                "Authoritative speech intent from PAC's cognitive core. "
                "Express only this intent naturally. Do not add facts, observations, "
                "memories, promises, or Minecraft actions: "
                + speech_intent
            )
            prefix.extend((SYSTEM_ID, *ByteCodec.encode(intent), END_MESSAGE_ID, ASSISTANT_ID))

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
            return result.output.decode("ascii", errors="strict")


class RillSessionPool:
    """Owns isolated, serializable language states for the configured PAC subjects."""

    def __init__(self, model: PACRillLM, max_subjects: int = 5, seed: int = 17) -> None:
        if max_subjects < 1:
            raise ValueError("max_subjects must be positive")
        self.model = model
        self._model_fingerprint = model_fingerprint(model)
        self.max_subjects = max_subjects
        self.seed = int(seed)
        self._sessions: dict[str, RillSession] = {}
        self._lock = RLock()

    def _assert_model_unchanged(self) -> None:
        if model_fingerprint(self.model) != self._model_fingerprint:
            stale_sessions = list(self._sessions.values())
            self._sessions.clear()
            for session in stale_sessions:
                session.reset()
            raise RuntimeError(
                "PAC-Rill weights changed while this subject pool was active; "
                "create a new pool for the new model version"
            )

    def _subject_seed(self, subject_id: str) -> int:
        digest = hashlib.sha256(subject_id.encode("utf-8")).digest()
        return (self.seed + int.from_bytes(digest[:4], "little")) & 0x7FFFFFFF

    def get(self, subject_id: str) -> RillSession:
        if not isinstance(subject_id, str) or not subject_id.strip():
            raise ValueError("subject_id must be a non-empty string")
        with self._lock:
            self._assert_model_unchanged()
            existing = self._sessions.get(subject_id)
            if existing is not None:
                return existing
            if len(self._sessions) >= self.max_subjects:
                raise RuntimeError("The configured PAC subject limit has been reached")
            session = RillSession(self.model, seed=self._subject_seed(subject_id))
            self._sessions[subject_id] = session
            return session

    def render(
        self,
        subject_id: str,
        speech_intent: str,
        user_text: str | None = None,
        world_context: str | None = None,
    ) -> str:
        return self.get(subject_id).render(
            speech_intent,
            user_text=user_text,
            world_context=world_context,
        )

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

    def state_dict(self) -> dict[str, object]:
        with self._lock:
            self._assert_model_unchanged()
            sessions = {
                subject_id: session.state_dict()
                for subject_id, session in self._sessions.items()
            }
            return {
                "format": "pac-rill-session-pool-v3",
                "model_fingerprint": self._model_fingerprint,
                "max_subjects": self.max_subjects,
                "seed": self.seed,
                "sessions": sessions,
            }

    def load_state_dict(self, values: dict[str, object]) -> None:
        if not isinstance(values, dict) or values.get("format") != "pac-rill-session-pool-v3":
            raise ValueError("Unsupported PAC-Rill session-pool checkpoint")
        with self._lock:
            self._assert_model_unchanged()
        if values.get("model_fingerprint") != self._model_fingerprint:
            raise ValueError("Session pool belongs to different model weights or configuration")
        if int(values.get("seed", self.seed)) != self.seed:
            raise ValueError("Session-pool seed differs from saved state")
        saved_sessions = values.get("sessions")
        if not isinstance(saved_sessions, dict):
            raise ValueError("Invalid saved PAC-Rill subject mapping")
        if len(saved_sessions) > self.max_subjects:
            raise ValueError("Saved subject count exceeds the configured subject limit")

        restored: dict[str, RillSession] = {}
        for subject_id, session_values in saved_sessions.items():
            if not isinstance(subject_id, str) or not subject_id.strip():
                raise ValueError("Saved subject ID is invalid")
            expected_seed = self._subject_seed(subject_id)
            session = RillSession(self.model, seed=expected_seed)
            if not isinstance(session_values, dict):
                raise ValueError("Invalid saved subject session")
            if int(session_values.get("seed", expected_seed)) != expected_seed:
                raise ValueError("Saved subject seed does not match its stable subject identity")
            session.load_state_dict(session_values)
            restored[subject_id] = session

        with self._lock:
            self._sessions = restored
