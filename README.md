# Meeting Transcriber 🎙️

## Overview

Meeting Transcriber is a Windows desktop app that listens to your meetings and turns English speech into text in real time. It works **fully offline by default** — private, no internet needed. Optionally, you can enable **Cloud mode** (Deepgram Nova-3) for faster live captions and speaker-labelled transcripts, and **AI Summary & Q&A** (Google Gemini) to summarize a meeting or answer questions about the transcript.

## Features ✨

- **Live transcript** — press **Start listening** or `Ctrl+Space`. Captures microphone and speaker audio (call audio) and transcribes in real time.
- **Fully offline** — local Whisper models (`tiny.en` for live captions, `base.en` for a more accurate Second Pass), with no audio or text leaving your PC.
- **Word list** — add approved names/terms and corrections (`wrong -> right`), get suggestions, import/export as JSON.
- **History** — meetings with speech auto-save to a local SQLite database. Open, rename, delete, or run **Second Pass** on a saved recording.
- **Cloud mode (optional)** — Deepgram Nova-3 live captions and speaker-labelled Second Pass. Falls back to Offline automatically on errors.
- **AI summary & Q&A (optional)** — Google Gemini writes an overview, key points, decisions, action items and open questions, or answers questions using only the transcript.
- **Export** — copy or save the transcript as `.txt`.

## Tech Stack 🛠️

Python 3.12 · PySide6 · faster-whisper (CTranslate2) · PyAudioWPatch · PyAV · SQLite · Deepgram (optional) · Google Gemini (optional) · PyInstaller + Inno Setup

## How It Works ⚙️

1. **Capture** — records the microphone and speaker loopback (WASAPI), mixes them 50/50, and cuts speech into chunks at natural pauses.
2. **Transcribe** — local Whisper models handle live captions and the accurate Second Pass; Cloud mode streams the same audio to Deepgram.
3. **Save** — transcripts and recordings go to `Documents\MeetingTranscriber`; settings and history live in `%LOCALAPPDATA%\MeetingTranscriber`.
4. **AI (optional)** — the transcript is sent to Gemini only when you press Summarize or Ask.

## Getting Started 🚀

### Requirements

- Windows 10 or 11 (64-bit)
- Python 3.12 (for running from source)
- Optional: Deepgram API key (Cloud mode), Google Gemini API key (AI summary & Q&A)
- For the installer build: PyInstaller and Inno Setup 6

### Run from source

```powershell
git clone https://github.com/Simanjohn/meeting-transcriber.git
cd meeting-transcriber
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

Source runs load the `tiny.en` and `base.en` models from your local Hugging Face cache (`%USERPROFILE%\.cache\huggingface\hub`); the installer bundles both models, so the installed app works offline with no downloads.

<details>
<summary>Build the Windows installer</summary>

```powershell
.\.venv\Scripts\python.exe -m pip install -r packaging\requirements-build.txt
.\packaging\build.ps1
```

Outputs `dist\MeetingTranscriber\` and `dist\installer\MeetingTranscriber-Setup-1.1.0.exe`. Requires Inno Setup 6 — set `$env:ISCC` if `ISCC.exe` is not in a default location.
</details>

### Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

## Privacy & Consent 🔒

- Offline mode is private: no audio or text leaves your PC, and the app has no telemetry.
- Cloud mode sends audio to Deepgram; AI summary & Q&A sends the transcript to Google Gemini. Both are optional and require your own API key.
- API keys are stored encrypted with Windows DPAPI under `%LOCALAPPDATA%\MeetingTranscriber` and are never committed to the repository.
- Tell participants before transcribing, get their agreement before saving recordings, and follow your company policy.

## Conclusion 🎉

Clone it, run it, and explore the code. Feel free to open an issue or suggest improvements. Happy transcribing! 🚀
