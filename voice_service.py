
import base64

from sarvamai import SarvamAI

from config import (
    SARVAM_API_KEY,
    STT_MODEL,
    TTS_MODEL,
    TTS_SPEAKER,
    TTS_LANGUAGE
)


client = SarvamAI(
    api_subscription_key=SARVAM_API_KEY
)


def transcribe_audio(audio_file):
    response = client.speech_to_text.transcribe(
        file=audio_file,
        model=STT_MODEL,
        mode="transcribe"
    )

    return response.transcript


def generate_voice(text):
    response = client.text_to_speech.convert(
        text=text[:2000],
        model=TTS_MODEL,
        speaker=TTS_SPEAKER,
        language_code=TTS_LANGUAGE,
        pace=1.0,
        output_audio_codec="wav"
    )

    return base64.b64decode(response.audios[0])
