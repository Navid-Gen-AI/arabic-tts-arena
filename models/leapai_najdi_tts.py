"""
Leap AI Najdi TTS — proprietary Arabic TTS by Leap AI, served over an
OpenAI-compatible HTTP API.

The Modal secret `leapai-tts-credentials` provides:
    LEAPAI_API_KEY   — API key issued to the arena
    LEAPAI_BASE_URL  — service base URL, without the /v1 suffix
"""

import io
import os

import modal

from app import LOCAL_MODULES
from models import BaseTTSModel, arena_cls, register_model

# The arena serves audio as-is, and output level varies a few dB between
# models. Normalize to the loudness of the current field (~-18 dBFS RMS) so
# blind A/B votes compare voices rather than playback levels — same treatment
# audar_tts_v1 and coda_v2 apply.
TARGET_RMS_DBFS = -18.0
PEAK_CAP = 0.95

# ---------------------------------------------------------------------------
# 1. Image — lightweight, no GPU needed for API calls
# ---------------------------------------------------------------------------
leapai_najdi_tts_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "requests",
        "numpy",
        "soundfile",
    )
    .add_local_python_source(*LOCAL_MODULES)
)


def _api_error_message(response) -> str:
    """The API's own error text (OpenAI-style or FastAPI-style JSON), shortened."""
    try:
        body = response.json()
        message = body.get("error", {}).get("message") or body.get("detail") or ""
    except ValueError:
        message = response.text
    return str(message)[:200]


# ---------------------------------------------------------------------------
# 2. Register the model
# ---------------------------------------------------------------------------
@register_model
@arena_cls(
    image=leapai_najdi_tts_image,
    # Cheap CPU-only container; stay warm a little longer so cold starts
    # rarely land on a battle — matches coda_v2 / audar_tts_v1.
    scaledown_window=120,
    retries=0,
    secrets=[modal.Secret.from_name("leapai-tts-credentials")],
)
class LeapAINajdiTTSModel(BaseTTSModel):
    """Leap AI Najdi TTS — proprietary Najdi Arabic TTS, served via the Leap AI API."""

    # ── Required class attributes ──────────────────────────────────────────
    model_id = "leapai_najdi_tts"
    display_name = "Leap AI Najdi TTS"
    model_url = "https://leapai.ai"
    gpu = ""            # API-based — the GPU is on Leap AI's side
    open_weight = False

    # ── Lifecycle ──────────────────────────────────────────────────────────
    @modal.enter()
    def load_model(self):
        self.api_key = os.environ["LEAPAI_API_KEY"]
        base_url = os.environ["LEAPAI_BASE_URL"].rstrip("/")
        self.endpoint = f"{base_url}/v1/audio/speech"
        # The endpoint itself stays out of logs and errors: it is private.
        print(f"✅ {self.display_name} ready")

    # ── Core method ────────────────────────────────────────────────────────
    @modal.method()
    def synthesize(self, text: str) -> dict:
        """Generate Arabic speech via the Leap AI API."""
        import numpy as np
        import requests
        import soundfile as sf

        text = text.strip()
        if not text:
            raise ValueError("Input text is empty")

        # Failures are re-raised without the request URL (requests puts it in
        # its messages), since synthesis errors can surface in the arena.
        try:
            response = requests.post(
                self.endpoint,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "auto",
                    "voice": "najdi",
                    "input": text,
                    "response_format": "wav",
                },
                timeout=25,  # under the 30 s arena cap, leaves a safety margin
            )
        except requests.RequestException as e:
            raise RuntimeError(f"{self.display_name} API request failed: {type(e).__name__}") from None
        if response.status_code != 200:
            raise RuntimeError(
                f"{self.display_name} API returned HTTP {response.status_code}: "
                f"{_api_error_message(response)}"
            )

        wav_array, sample_rate = sf.read(io.BytesIO(response.content))
        if not isinstance(wav_array, np.ndarray):
            wav_array = np.array(wav_array, dtype=np.float32)
        if wav_array.ndim > 1:
            wav_array = wav_array.mean(axis=1)

        wav_array = wav_array.astype(np.float64)
        rms = float(np.sqrt(np.mean(wav_array**2))) if wav_array.size else 0.0
        if rms < 1e-4:  # ≈ -80 dBFS — fail loudly rather than serve silence
            raise RuntimeError("API returned empty/silent audio")

        # Loudness normalization (see TARGET_RMS_DBFS above).
        wav_array = wav_array * (10 ** (TARGET_RMS_DBFS / 20.0) / rms)
        peak = float(np.max(np.abs(wav_array)))
        if peak > PEAK_CAP:
            wav_array = wav_array * (PEAK_CAP / peak)

        return self.success_response(
            self.audio_to_base64(wav_array, int(sample_rate)), int(sample_rate)
        )
