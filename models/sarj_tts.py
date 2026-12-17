"""
SARJ TTS — proprietary Saudi (Najdi) Arabic TTS by Sarj AI (Riyadh), served
over an OpenAI-compatible HTTP API (`POST /v1/audio/speech`).

One fixed voice is used for every battle: `ars_male`, Sarj's main curated
Najdi male voice.

The Modal secret `sarj-tts` provides:
    API_KEY   — dedicated, rate-limited API key issued to the arena
    API_URL   — optional, defaults to BASE_URL below (no /v1 suffix)
"""

import io
import os

import modal

from app import LOCAL_MODULES
from models import BaseTTSModel, arena_cls, register_model

BASE_URL = "https://sarj-omni-tts.sarj.ai"
VOICE = "ars_male"

# The arena serves audio as-is, and output level varies a few dB between
# models. Normalize to the loudness of the current field (~-18 dBFS RMS) so
# blind A/B votes compare voices rather than playback levels — same treatment
# audar_tts_v1 and coda_v2 apply.
TARGET_RMS_DBFS = -18.0
PEAK_CAP = 0.95

# ---------------------------------------------------------------------------
# 1. Image — lightweight, no GPU needed for API calls
# ---------------------------------------------------------------------------
sarj_tts_image = (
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
        error = body.get("error")
        message = (error.get("message") if isinstance(error, dict) else error) or body.get("detail") or ""
    except ValueError:
        message = response.text
    return str(message)[:200]


# ---------------------------------------------------------------------------
# 2. Register the model
# ---------------------------------------------------------------------------
@register_model
@arena_cls(
    image=sarj_tts_image,
    # Cheap CPU-only container; stay warm a little longer so cold starts
    # rarely land on a battle — matches coda_v2 / audar_tts_v1.
    scaledown_window=120,
    # No retries — a failed synthesize() should surface immediately.
    retries=0,
    secrets=[modal.Secret.from_name("sarj-tts")],
)
class SarjTTSModel(BaseTTSModel):
    """SARJ TTS — proprietary Saudi Najdi Arabic TTS, served via the Sarj API."""

    # ── Required class attributes ──────────────────────────────────────────
    model_id = "sarj_tts"
    display_name = "SARJ TTS"
    model_url = "https://sarj.ai"
    gpu = ""            # API-based — the GPU is on Sarj's side
    open_weight = False

    # ── Lifecycle ──────────────────────────────────────────────────────────
    @modal.enter()
    def load_model(self):
        self.api_key = os.environ["API_KEY"]
        base_url = os.environ.get("API_URL", BASE_URL).rstrip("/")
        self.endpoint = f"{base_url}/v1/audio/speech"
        print(f"✅ {self.display_name} ready")

    # ── Core method ────────────────────────────────────────────────────────
    @modal.method()
    def synthesize(self, text: str) -> dict:
        """Generate Najdi Arabic speech via the Sarj TTS API."""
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
                    "model": "sarj-tts",
                    "voice": VOICE,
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
