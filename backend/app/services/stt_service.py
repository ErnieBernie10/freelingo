import io

import httpx
import openai

from app.core.app_logger import get_logger

logger = get_logger(__name__)

_MISTRAL_API_BASE_URL = "https://api.mistral.ai/v1"


class WhisperSTTService:
    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")

    async def health(self) -> None:
        """Raise if Whisper ASR is unreachable or its model is not ready."""
        async with httpx.AsyncClient() as client:
            r = await client.get(f"{self.base_url}/health", timeout=5.0)
            r.raise_for_status()

    async def transcribe(
        self,
        audio_bytes: bytes,
        filename: str = "audio.wav",
        mime_type: str = "audio/wav",
        *,
        language: str,
    ) -> str:
        """Send audio to Whisper ASR and return the transcribed text.

        Compatible with onerahmet/openai-whisper-asr-webservice which exposes
        POST /asr?output=json&language=<code> (not the OpenAI /v1/audio/transcriptions path).
        """
        async with httpx.AsyncClient() as client:
            logger.debug(
                "[stt] POST /asr — %d bytes, filename=%s lang=%s",
                len(audio_bytes),
                filename,
                language,
            )
            response = await client.post(
                f"{self.base_url}/asr",
                params={"output": "json", "language": language, "task": "transcribe"},
                files={"audio_file": (filename, audio_bytes, mime_type)},
                timeout=60.0,
            )
            logger.debug("[stt] Response status: %s", response.status_code)
            response.raise_for_status()
            data = response.json()
            # Response: {"text": "...", ...}
            text = data.get("text", "").strip()
            logger.info("[stt] Transcribed: %r", text)
            return text


class OpenAISTTService:
    def __init__(self, api_key: str, model: str) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("STT_PROVIDER=openai requires OPENAI_STT_MODEL to be set")
        self._client = openai.AsyncOpenAI(api_key=api_key)
        self.model = model.strip()

    async def health(self) -> None:
        """Raise if OpenAI STT is unreachable (lightweight models list call)."""
        await self._client.models.list()

    async def transcribe(
        self,
        audio_bytes: bytes,
        filename: str = "audio.wav",
        mime_type: str = "audio/wav",
        *,
        language: str,
    ) -> str:
        """Transcribe a completed recording in the owning plan's language."""
        audio_file = (filename, io.BytesIO(audio_bytes), mime_type)
        response = await self._client.audio.transcriptions.create(
            model=self.model,
            file=audio_file,
            timeout=60.0,
            languages=[language],
        )
        text = response.text.strip()
        logger.info(
            "[stt-openai] Transcribed model=%s lang=%s: %r",
            self.model,
            language,
            text,
        )
        return text


class MistralSTTService:
    def __init__(self, api_key: str, model: str) -> None:
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("STT_PROVIDER=mistral requires MISTRAL_API_KEY to be set")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("STT_PROVIDER=mistral requires MISTRAL_STT_MODEL to be set")
        self._api_key = api_key.strip()
        self.model = model.strip()

    async def health(self) -> None:
        """Raise if Mistral STT is unreachable or credentials are rejected."""
        async with httpx.AsyncClient() as client:
            response = await client.get(
                f"{_MISTRAL_API_BASE_URL}/models",
                headers={"Authorization": f"Bearer {self._api_key}"},
                timeout=5.0,
            )
            response.raise_for_status()

    async def transcribe(
        self,
        audio_bytes: bytes,
        filename: str = "audio.wav",
        mime_type: str = "audio/wav",
        *,
        language: str,
    ) -> str:
        """Transcribe a completed recording via Mistral Voxtral in the owning plan's language."""
        if not isinstance(language, str) or not language.strip():
            raise ValueError("Mistral STT requires a non-empty ISO 639-1 language code")
        iso_language = language.strip()
        async with httpx.AsyncClient() as client:
            logger.debug(
                "[stt-mistral] POST /audio/transcriptions — model=%s %d bytes, filename=%s lang=%s",
                self.model,
                len(audio_bytes),
                filename,
                iso_language,
            )
            response = await client.post(
                f"{_MISTRAL_API_BASE_URL}/audio/transcriptions",
                headers={"Authorization": f"Bearer {self._api_key}"},
                data={"model": self.model, "language": iso_language},
                files={"file": (filename, audio_bytes, mime_type)},
                timeout=60.0,
            )
            response.raise_for_status()
            data = response.json()
        if not isinstance(data, dict) or not isinstance(data.get("text"), str):
            raise RuntimeError("Mistral STT returned an invalid transcription payload")
        text = data["text"].strip()
        logger.info(
            "[stt-mistral] Transcribed model=%s lang=%s chars=%d",
            self.model,
            iso_language,
            len(text),
        )
        return text
