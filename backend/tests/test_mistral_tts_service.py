"""Unit and integration tests for Mistral Voxtral TTS and full Mistral-only startup."""

import base64
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import select

from app import main as main_module
from app.core.config import settings
from app.data.phrasebook import get_phrasebook_categories
from app.main import app
from app.models.listening import ListeningExercise
from app.models.study_plan import StudyPlan
from app.routers import listening as listening_router
from app.routers import tts as tts_router
from app.schemas.listening import ListeningGenerationResponse
from app.services import listening_service
from app.services import mistral_tts_service as mistral_module
from app.services.llm_adapter import LLMAdapter
from app.services.mistral_tts_service import MistralTTSService
from app.services.stt_service import MistralSTTService
from app.services.tour_audio import get_tour_audio
from app.services.tts_service import get_tts_audio_format
from tests.exercise_redis import GenerationRedis

MODEL = "voxtral-mini-tts-3-1"
MP3_BYTES = b"ID3mistral-test-audio"


@pytest.fixture
def mistral_tts_service(monkeypatch, tmp_path):
    service = MistralTTSService(api_key="test-mistral-key", model=MODEL)
    monkeypatch.setattr(service, "synthesize", AsyncMock(return_value=MP3_BYTES))
    monkeypatch.setattr(settings, "TTS_PROVIDER", "mistral")
    monkeypatch.setattr(settings, "AUDIO_STORAGE_PATH", str(tmp_path))
    monkeypatch.setattr(app.state, "tts_service", service, raising=False)
    monkeypatch.setattr(tts_router, "_PREVIEW_DIR", str(tmp_path / "previews"))
    return service


@pytest.mark.parametrize(
    "overrides",
    [
        {"api_key": ""},
        {"api_key": "   "},
        {"model": ""},
        {"model": "   "},
        {"voice": "gb_jane_neutral"},
        {"female_voice": ""},
        {"male_voice": "   "},
        {"timeout": 0},
        {"timeout": -1},
        {"timeout": float("nan")},
        {"timeout": float("inf")},
        {"timeout": True},
    ],
)
def test_mistral_tts_rejects_invalid_configuration(overrides) -> None:
    with pytest.raises(ValueError, match="Mistral TTS"):
        MistralTTSService(**{"api_key": "test-key", "model": MODEL, **overrides})


async def test_mistral_tts_skips_blank_text(monkeypatch) -> None:
    post = AsyncMock()
    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    service = MistralTTSService(api_key="test-key", model=MODEL)
    assert await service.synthesize("  \n ") == b""
    post.assert_not_awaited()


@pytest.mark.parametrize(
    ("language", "expected_base"),
    [
        ("en-GB", "en"),
        ("en-US", "en"),
        ("pt-BR", "pt"),
        ("pt-PT", "pt"),
        ("zh-CN", "zh"),
        ("zh-Hans", "zh"),
        ("zh-Hant", "zh"),
        ("fr-FR", "fr"),
        ("tr", "tr"),
        (None, None),
    ],
)
async def test_mistral_tts_sends_base_language_and_decodes_base64_mp3(
    monkeypatch, caplog, language, expected_base
) -> None:
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["authorization"] = request.headers["Authorization"]
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"audio_data": base64.b64encode(MP3_BYTES).decode()},
        )

    client_class = httpx.AsyncClient
    monkeypatch.setattr(
        mistral_module.httpx,
        "AsyncClient",
        lambda: client_class(transport=httpx.MockTransport(handler)),
    )
    service = MistralTTSService(
        api_key="test-mistral-key",
        model=MODEL,
        voice="male",
        female_voice="gb_jane_neutral",
        male_voice="gb_oliver_neutral",
    )

    with caplog.at_level("INFO"):
        audio = await service.synthesize("Secret phrase.", language=language)

    assert audio == MP3_BYTES
    assert get_tts_audio_format(service) == ("mp3", "audio/mpeg")
    assert captured["url"] == "https://api.mistral.ai/v1/audio/speech"
    assert captured["authorization"] == "Bearer test-mistral-key"
    expected_body = {
        "model": MODEL,
        "input": "Secret phrase.",
        "voice_id": "gb_oliver_neutral",
        "response_format": "mp3",
    }
    if expected_base is not None:
        expected_body["language"] = expected_base
    assert captured["body"] == expected_body
    assert "voice_locale" not in captured["body"]
    assert "Secret phrase." not in caplog.text
    assert "test-mistral-key" not in caplog.text


@pytest.mark.parametrize("language", ["", "   "])
async def test_mistral_tts_rejects_empty_language(language) -> None:
    service = MistralTTSService(api_key="test-key", model=MODEL)
    with pytest.raises(ValueError, match="language"):
        await service.synthesize("Hello.", language=language)


@pytest.mark.parametrize("voice", ["nova", "gb_jane_neutral", "unknown", ""])
async def test_mistral_tts_rejects_non_public_voices(voice) -> None:
    service = MistralTTSService(api_key="test-key", model=MODEL)
    with pytest.raises(ValueError, match="female or male"):
        await service.synthesize("Hello.", voice)
    with pytest.raises(ValueError, match="female or male"):
        service.get_cache_key("Hello.", voice)


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {},
        {"audio_data": ""},
        {"audio_data": "!!!not-base64!!!"},
    ],
)
async def test_mistral_tts_rejects_invalid_audio_response(monkeypatch, payload) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    client_class = httpx.AsyncClient
    monkeypatch.setattr(
        mistral_module.httpx,
        "AsyncClient",
        lambda: client_class(transport=httpx.MockTransport(handler)),
    )
    service = MistralTTSService(api_key="test-key", model=MODEL)

    with pytest.raises(RuntimeError, match="Mistral TTS"):
        await service.synthesize("Hello.", language="en-GB")


async def test_mistral_tts_health_checks_models_endpoint(monkeypatch) -> None:
    url = "https://api.mistral.ai/v1/models"
    response = httpx.Response(200, request=httpx.Request("GET", url))
    get = AsyncMock(return_value=response)
    monkeypatch.setattr(httpx.AsyncClient, "get", get)
    service = MistralTTSService(api_key="test-mistral-key", model=MODEL, timeout=30.0)

    await service.health()

    get.assert_awaited_once_with(
        url,
        headers={"Authorization": "Bearer test-mistral-key"},
        timeout=5.0,
    )


def test_mistral_tts_cache_key_changes_with_identity() -> None:
    service = MistralTTSService(api_key="test-key", model=MODEL)
    original = service.get_cache_key("Bonjour.", "female", "fr-FR")
    assert original == service.get_cache_key("Bonjour.", None, "fr-FR")
    assert original != service.get_cache_key("Bonjour.", "male", "fr-FR")
    assert original != service.get_cache_key("Bonjour.", "female", "en-GB")
    service.female_voice = "fr_marie_neutral"
    assert original != service.get_cache_key("Bonjour.", "female", "fr-FR")


@pytest.mark.parametrize("voice", ["female", "male"])
async def test_mistral_preview_caches_namespaced_mp3(
    client, test_user, mistral_tts_service, tmp_path, voice
) -> None:
    directory = tmp_path / "previews"
    directory.mkdir()
    legacy = directory / f"{voice}.mp3"
    legacy.write_bytes(b"ID3legacy")
    _, headers = test_user

    first = await client.get(f"/api/tts/preview/{voice}", headers=headers)
    second = await client.get(f"/api/tts/preview/{voice}", headers=headers)

    assert first.status_code == second.status_code == 200
    assert first.content == second.content == MP3_BYTES
    assert first.headers["content-type"] == second.headers["content-type"] == "audio/mpeg"
    assert first.headers["cache-control"] == "no-store"
    mistral_tts_service.synthesize.assert_awaited_once_with(
        tts_router._PREVIEW_TEXT, voice, language="en-GB"
    )
    key = mistral_tts_service.get_cache_key(tts_router._PREVIEW_TEXT, voice, "en-GB")
    assert (directory / f"mistral-{voice}-{key}.mp3").read_bytes() == MP3_BYTES
    assert legacy.read_bytes() == b"ID3legacy"


async def test_mistral_tour_and_phrasebook_cache_mp3(
    client, test_user, mistral_tts_service, tmp_path
) -> None:
    _, headers = test_user
    tour_path = await get_tour_audio(
        mistral_tts_service, locale="fr", text="Bonjour.", voice="male"
    )
    assert tour_path.suffix == ".mp3"
    assert tour_path.read_bytes() == MP3_BYTES
    mistral_tts_service.synthesize.assert_awaited_once_with("Bonjour.", "male", language="fr")

    mistral_tts_service.synthesize.reset_mock()
    category = get_phrasebook_categories("es-ES")[0]
    text = category.phrases[0].text
    legacy_key = hashlib.sha256(f"es-ES:{category.id}:0:{text}".encode()).hexdigest()[:16]
    directory = tmp_path / "phrasebook" / "es"
    directory.mkdir(parents=True)
    legacy = directory / f"{legacy_key}.mp3"
    legacy.write_bytes(b"ID3legacy")
    url = f"/api/phrasebook/audio/{category.id}/0?language=es-ES"

    first = await client.get(url, headers=headers)
    second = await client.get(url, headers=headers)

    assert first.status_code == second.status_code == 200
    assert first.content == second.content == MP3_BYTES
    assert first.headers["content-type"] == "audio/mpeg"
    mistral_tts_service.synthesize.assert_awaited_once_with(text, language="es-ES")
    key = mistral_tts_service.get_cache_key(text, language="es-ES")
    assert (directory / f"{key}.mp3").read_bytes() == MP3_BYTES
    assert legacy.read_bytes() == b"ID3legacy"


async def test_mistral_listening_persists_mp3_and_rejects_non_public_voice(
    client, test_user_with_plan, db_session, mistral_tts_service, monkeypatch, tmp_path
) -> None:
    user, headers = test_user_with_plan
    plan = await db_session.scalar(select(StudyPlan).where(StudyPlan.user_id == user.id))
    bad = await client.post("/api/listening/generate", headers=headers, params={"voice": "nova"})
    assert bad.status_code == 400

    parsed = ListeningGenerationResponse(
        topic="A short story",
        text="We went to the park.",
        questions=[
            {
                "index": i,
                "question": "Where?",
                "options": {"A": "Park", "B": "Home"},
                "correct": "A",
            }
            for i in range(5)
        ],
    )
    monkeypatch.setattr(
        listening_service.llm_adapter, "structured_output", AsyncMock(return_value=parsed)
    )
    redis = GenerationRedis()
    monkeypatch.setitem(app.dependency_overrides, listening_router.get_redis, lambda: redis)

    async def generate(level, target_language, service, storage_path, lease, selected_voice):
        await listening_service.generate_and_save_exercise(
            level, target_language, db_session, service, storage_path, selected_voice
        )

    monkeypatch.setattr(listening_router, "_background_generate", AsyncMock(side_effect=generate))

    response = await client.post(
        "/api/listening/generate", headers=headers, params={"voice": "male"}
    )
    assert response.status_code == 202
    mistral_tts_service.synthesize.assert_awaited_once_with(parsed.text, "male", language="en-US")
    exercise = await db_session.scalar(select(ListeningExercise))
    assert exercise.target_language == plan.target_language == "en-US"
    assert Path(exercise.audio_path) == tmp_path / "listening" / f"{exercise.id}.mp3"
    assert Path(exercise.audio_path).read_bytes() == MP3_BYTES


@pytest.mark.parametrize("voice", ["female", "male"])
async def test_public_config_exposes_mistral_default_without_credentials(
    client, mistral_tts_service, monkeypatch, voice
) -> None:
    monkeypatch.setattr(settings, "MISTRAL_TTS_VOICE", voice)
    monkeypatch.setattr(settings, "MISTRAL_API_KEY", "test-private-mistral-key")

    response = await client.get("/api/config")

    assert response.status_code == 200
    body = response.json()
    assert body["tts_provider"] == "mistral"
    assert body["mistral_tts_voice"] == voice
    assert "mistral_api_key" not in body
    assert "mistral_tts_female_voice" not in body
    assert "mistral_tts_male_voice" not in body
    assert "test-private-mistral-key" not in response.text


async def test_full_mistral_only_startup_uses_single_api_key(monkeypatch) -> None:
    migrations = Mock()
    directories = Mock()
    monkeypatch.setattr(main_module, "_run_migrations", migrations)
    monkeypatch.setattr(main_module, "os", SimpleNamespace(makedirs=directories))
    monkeypatch.setattr(settings, "SECRET_KEY", "test-startup-secret-at-least-32-characters")
    monkeypatch.setattr(settings, "REVENUECAT_ENABLED", False)
    monkeypatch.setattr(settings, "LLM_PROVIDER", "mistral")
    monkeypatch.setattr(settings, "TTS_PROVIDER", "mistral")
    monkeypatch.setattr(settings, "STT_PROVIDER", "mistral")
    monkeypatch.setattr(settings, "MISTRAL_API_KEY", "test-shared-mistral-key")
    monkeypatch.setattr(settings, "MISTRAL_MODEL", "mistral-small-latest")
    monkeypatch.setattr(settings, "MISTRAL_TTS_MODEL", "voxtral-mini-tts-3-1")
    monkeypatch.setattr(settings, "MISTRAL_TTS_VOICE", "male")
    monkeypatch.setattr(settings, "MISTRAL_TTS_FEMALE_VOICE", "gb_jane_neutral")
    monkeypatch.setattr(settings, "MISTRAL_TTS_MALE_VOICE", "gb_oliver_neutral")
    monkeypatch.setattr(settings, "MISTRAL_TTS_TIMEOUT_SECONDS", 42.0)
    monkeypatch.setattr(settings, "MISTRAL_STT_MODEL", "voxtral-small-transcribe-3-1")
    monkeypatch.setattr(settings, "OPENAI_API_KEY", "")
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "")
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", "")
    monkeypatch.setattr(settings, "DEEPSEEK_API_KEY", "")
    adapter = LLMAdapter()
    monkeypatch.setattr(main_module, "llm_adapter", adapter)

    application = FastAPI()
    async with main_module.lifespan(application):
        assert adapter.provider == "mistral"
        assert adapter.model == "mistral-small-latest"
        assert isinstance(application.state.tts_service, MistralTTSService)
        assert application.state.tts_service.model == "voxtral-mini-tts-3-1"
        assert application.state.tts_service.voice == "male"
        assert application.state.tts_service.timeout == 42.0
        assert isinstance(application.state.stt_service, MistralSTTService)
        assert application.state.stt_service.model == "voxtral-small-transcribe-3-1"

    migrations.assert_called_once_with()
    assert directories.call_count == 2
