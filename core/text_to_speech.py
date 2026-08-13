"""Converts text to speech using OpenAI's streaming TTS API and plays it back."""

from openai import AsyncOpenAI
from openai.helpers import LocalAudioPlayer


class TextToSpeech:
    def __init__(
        self,
        client: AsyncOpenAI,
        model: str = "gpt-4o-mini-tts",
        voice: str = "coral",
        instructions: str = "Speak in a clear and friendly tone.",
    ):
        self.client = client
        self.model = model
        self.voice = voice
        self.instructions = instructions
        self.player = LocalAudioPlayer()

    async def speak(self, text: str) -> None:
        async with self.client.audio.speech.with_streaming_response.create(
            model=self.model,
            voice=self.voice,
            input=text,
            instructions=self.instructions,
            response_format="pcm",
        ) as response:
            await self.player.play(response)
