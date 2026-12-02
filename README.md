# Real-Time AI Voice Translator

A Streamlit-based real-time voice translation web application powered by the Google Gemini Live API (`gemini-3.5-live-translate-preview`). It supports direct browser microphone recording, audio file upload fallback, live source and translated transcripts, and translated voice playback across 72 languages (including all 22 official Indian languages).

## Key Features

* **Direct Browser Microphone Input (`st.audio_input`)**: Record speech directly in the browser and stream it to the Gemini Live worker without relying on WebRTC media transport.
* **Uploaded Audio Fallback**: Supports `.wav`, `.mp3`, `.m4a`, and `.ogg` files decoded via PyAV and resampled into 16 kHz PCM16 10 ms chunks.
* **72-Language Support**: Includes all 22 official Indian languages plus 50 additional languages, with adjustable speaker output gain.
* **Live Transcript & Metrics**: Real-time UI fragment displaying `16k Chunks Sent`, `Gemini Audio Chunks`, `Transcript Items`, and side-by-side source/translated transcript blocks.
* **Two-Column Dark Slate & Coral UI**: Recording controls on the left, translated audio playback on the right, and custom styling via `.streamlit/config.toml` and CSS.

## Project Structure

```text
Voice_translator/
├── .streamlit/
│   └── config.toml           # Theme configuration (dark slate & coral accents)
├── app.py                    # Streamlit UI, audio decoding/streaming, and playback
├── live_translator_worker.py # Background Gemini Live API session & queue worker
├── audio_utils.py            # 48 kHz to 16 kHz PCM16 resampling and chunking helpers
├── requirements.txt          # Python dependencies
├── .env                      # Local environment variables (ignored by Git)
└── README.md
```

## Setup & Installation

1. **Create and activate a virtual environment**

   Bash
   ```
   python -m venv venv
   # Windows (PowerShell)
   .\venv\Scripts\Activate.ps1

   ```

2. **Install dependencies**

   Bash
   ```
   pip install -r requirements.txt

   ```

3. **Configure your API key** Create a `.env` file in the project root (do **not** commit this file to Git):

   Code snippet
   ```
   GEMINI_API_KEY=your_gemini_api_key_here

   ```

4. **Run the application**

   Bash
   ```
   streamlit run app.py

   ```

## Usage Workflow

1. Select your **Target Language** and adjust **Speaker Output Gain** in the sidebar.
2. In the **Start Recording Audio** panel (left), click the microphone icon to record speech, stop recording, and click **Send Recorded Mic Audio to Translator** (or use the **Fallback: Translate an Uploaded Audio File** expander).
3. Watch **16k Chunks Sent**, **Gemini Audio Chunks**, **Transcript Items**, and **Live Transcript** update.
4. In the **Translated Audio Output** panel (right), click **Play Captured Gemini Audio** to listen to the translated speech from the latest round.