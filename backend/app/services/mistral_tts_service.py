import asyncio
import base64
import binascii
import hashlib
import json
import math
import time

import httpx

from app.core.app_logger import get_logger
from app.schemas.tts_stt import CLOUD_TTS_VOICES
from app.services.language_helpers import get_iso639

logger = get_logger(__name__)

_BASE_URL = "https://api.mistral.ai/v1"


class MistralTTSService:
    audio_extension = "mp3"
    media_type = "audio/mpeg"

    def __init__(
        self,
        api_key: str,
        model: str,
        voice: str = "female",
        female_voice: str = "gb_jane_neutral",
        male_voice: str = "gb_oliver_neutral",
        timeout: float = 50.0,
    ) -> None:
        for name, value in (
            ("api_key", api_key),
            ("model", model),
            ("female_voice", female_voice),
            ("male_voice", male_voice),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Mistral TTS requires {name}")
        if not isinstance(voice, str) or voice not in CLOUD_TTS_VOICES:
            raise ValueError("Mistral TTS voice must be female or male")
        if (
            not isinstance(timeout, (int, float))
            or isinstance(timeout, bool)
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("Mistral TTS timeout must be finite and positive")
        self._api_key = api_key.strip()
        self.model = model.strip()
        self.voice = voice
        self.female_voice = female_voice.strip()
        self.male_voice = male_voice.strip()
        self.timeout = timeout

    def _resolve_voice(self, voice: str | None) -> str:
        selected = self.voice if voice is None else voice
        if not isinstance(selected, str) or selected not in CLOUD_TTS_VOICES:
            raise ValueError("Mistral TTS voice must be female or male")
        return self.female_voice if selected == "female" else self.male_voice

    @staticmethod
    def _resolve_language(language: str | None) -> str | None:
        if language is None:
            return None
        language = language.strip()
        if not language:
            raise ValueError("Mistral TTS language must not be empty")
        # Mistral Voxtral TTS rejects regional BCP-47 tags (e.g. en-GB, pt-BR) on `language`.
        return get_iso639(language)

    async def health(self) -> None:
        """Check authentication without generating paid audio."""
        timeout = min(self.timeout, 5.0)
        async with asyncio.timeout(timeout):
            async with httpx.AsyncClient() as client:
                response = await client.get(
                    f"{_BASE_URL}/models",
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    timeout=timeout,
                )
                response.raise_for_status()

    def get_cache_key(
        self, text: str, voice: str | None = None, language: str | None = None
    ) -> str:
        base_language = self._resolve_language(language)
        identity = {
            "provider": "mistral",
            "model": self.model,
            "text": text,
            "voice": self._resolve_voice(voice),
            "language": base_language,
            "format": self.audio_extension,
            "mime_type": self.media_type,
        }
        return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    @staticmethod
    def _extract_audio(payload: object) -> bytes:
        if not isinstance(payload, dict):
            raise RuntimeError("Mistral TTS returned a malformed response payload")
        encoded = payload.get("audio_data")
        if not isinstance(encoded, str) or not encoded:
            raise RuntimeError("Mistral TTS returned missing or invalid audio_data")
        try:
            audio = base64.b64decode(encoded, validate=True)
        except ValueError, binascii.Error:
            raise RuntimeError("Mistral TTS returned invalid base64 audio") from None
        if not audio:
            raise RuntimeError("Mistral TTS returned empty audio")
        return audio

    async def synthesize(
        self, text: str, voice: str | None = None, language: str | None = None
    ) -> bytes:
        """Synthesize speech via Mistral Voxtral TTS and return decoded MP3 bytes."""
        resolved_voice = self._resolve_voice(voice)
        base_language = self._resolve_language(language)
        if not text.strip():
            return b""
        payload: dict[str, str] = {
            "model": self.model,
            "input": text,
            "voice_id": resolved_voice,
            "response_format": self.audio_extension,
        }
        if base_language is not None:
            payload["language"] = base_language
        started = time.perf_counter()
        logger.info(
            "[tts-mistral] request_start model=%s voice=%s lang=%s chars=%d",
            self.model,
            resolved_voice,
            base_language,
            len(text),
        )
        async with asyncio.timeout(self.timeout):
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    f"{_BASE_URL}/audio/speech",
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    json=payload,
                    timeout=self.timeout,
                )
                response.raise_for_status()
                try:
                    result = response.json()
                except ValueError:
                    raise RuntimeError("Mistral TTS returned invalid JSON") from None
            audio = self._extract_audio(result)
            # Synchronous decoding cannot receive the asyncio deadline's cancellation.
            if time.perf_counter() - started >= self.timeout:
                raise TimeoutError("Mistral TTS synthesis deadline exceeded")
        logger.info(
            "[tts-mistral] request_ok model=%s voice=%s lang=%s chars=%d bytes=%d ms=%.1f",
            self.model,
            resolved_voice,
            base_language,
            len(text),
            len(audio),
            (time.perf_counter() - started) * 1000,
        )
        return audio
