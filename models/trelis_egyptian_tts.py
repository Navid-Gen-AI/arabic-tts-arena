"""Trelis Egyptian Arabic TTS: Cairene Egyptian Arabic text-to-speech, served
through the Trelis Speech API (no local weights or GPU).

Product: https://trelis.com/api/egyptian-arabic-tts/
Docs:    https://api.trelis.com/docs

Setup: the maintainer stores the key as a Modal secret:
    modal secret create trelis-egyptian-tts TRELIS_API_KEY=<key>
"""

import modal
from models import BaseTTSModel, arena_cls, register_model
from app import LOCAL_MODULES

API_URL = "https://api.trelis.com/v1/audio/speech"
MODEL = "egyptian-arabic-tts"
MAX_CHARS = 2000  # limit of the HTTP endpoint

trelis_egyptian_tts_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "requests",
        "numpy",
        "soundfile",
    )
    .add_local_python_source(*LOCAL_MODULES)
)


@register_model
@arena_cls(
    image=trelis_egyptian_tts_image,
    scaledown_window=60,
    retries=0,
    secrets=[modal.Secret.from_name("trelis-egyptian-tts")],
)
class TrelisEgyptianTTSModel(BaseTTSModel):
    """Trelis Egyptian Arabic TTS via the Trelis Speech API, default voice."""

    model_id = "trelis_egyptian_tts"
    display_name = "Trelis Egyptian Arabic TTS"
    model_url = "https://trelis.com/api/egyptian-arabic-tts/"
    gpu = ""
    open_weight = False

    def _request(self, text: str, timeout: int):
        import requests

        return requests.post(
            API_URL,
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": MODEL, "input": text, "response_format": "wav"},
            timeout=timeout,
        )

    @modal.enter()
    def load_model(self):
        import os

        self.api_key = os.environ["TRELIS_API_KEY"]
        # The hosted model scales to zero and takes about a minute to wake. One short request
        # here wakes it during container start, so its start-up is kept out of synthesize()
        # timing in the same way a local model's weight loading is.
        try:
            status = self._request("أهلا", timeout=120).status_code
            print(f"✅ {self.display_name} ready (model: {MODEL}, warm-up HTTP {status})")
        except Exception as e:
            print(f"⚠️ {self.display_name} warm-up failed, continuing: {e}")

    @modal.method()
    def synthesize(self, text: str) -> dict:
        import io

        import numpy as np
        import soundfile as sf

        text = (text or "").strip()
        if not text:
            raise ValueError("Input text is empty")
        if len(text) > MAX_CHARS:
            raise ValueError(f"Input text is longer than {MAX_CHARS} characters")

        response = self._request(text, timeout=120)
        if response.status_code != 200:
            raise RuntimeError(f"Trelis API HTTP {response.status_code}: {response.text[:300]}")

        wav_array, sample_rate = sf.read(io.BytesIO(response.content), dtype="float32")
        if wav_array.ndim > 1:
            wav_array = wav_array.mean(axis=1)
        if wav_array.size == 0:
            raise RuntimeError("Trelis API returned empty audio")

        audio_base64 = self.audio_to_base64(np.asarray(wav_array), sample_rate)
        return self.success_response(audio_base64, sample_rate)
