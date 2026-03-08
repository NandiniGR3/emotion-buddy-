import speech_recognition as sr
from pydub import AudioSegment

def convert_to_wav(file_path):
    if file_path.endswith('.mp3'):
        sound = AudioSegment.from_mp3(file_path)
        wav_path = file_path.replace('.mp3', '.wav')
        sound.export(wav_path, format="wav")
        return wav_path
    return file_path

def speech_to_text(file_path=None, use_mic=False):
    recognizer = sr.Recognizer()

    if use_mic:
        with sr.Microphone() as source:
            print(" Speak now...")
            audio = recognizer.listen(source)
            print(" Processing...")
            return recognizer.recognize_google(audio)
    else:
        wav_path = convert_to_wav(file_path)
        with sr.AudioFile(wav_path) as source:
            audio = recognizer.record(source)
            return recognizer.recognize_google(audio)
