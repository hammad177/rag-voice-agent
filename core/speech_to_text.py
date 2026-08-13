"""Transcribes captured audio to text using Google's free speech recognition API."""

import speech_recognition as sr


class SpeechToText:
    def __init__(self, recognizer: sr.Recognizer):
        self.recognizer = recognizer

    def transcribe(self, audio: sr.AudioData) -> str:
        try:
            return self.recognizer.recognize_google(audio).strip()
        except sr.UnknownValueError:
            return ""
        except sr.RequestError as e:
            raise RuntimeError(f"Google Speech Recognition request failed: {e}")
