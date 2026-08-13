"""Captures microphone audio, auto-stopping after a period of silence."""

import speech_recognition as sr


class AudioRecorder:
    def __init__(self, pause_threshold: float = 2.0):
        self.recognizer = sr.Recognizer()
        self.recognizer.pause_threshold = pause_threshold

    def listen(self) -> sr.AudioData:
        with sr.Microphone() as source:
            self.recognizer.adjust_for_ambient_noise(source)
            print("Listening... (stops automatically after a pause)")
            audio = self.recognizer.listen(source)
        return audio
