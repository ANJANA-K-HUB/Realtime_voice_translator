import io
import os
from pathlib import Path
import queue
import time

import av
import numpy as np
import streamlit as st

from audio_utils import downsample_48k_to_16k_10ms_chunks
from live_translator_worker import (
    DEFAULT_LIVE_MODEL,
    GeminiLiveTranslatorWorker,
    LANGUAGE_NAMES,
    TranscriptItem,
)


def _load_local_env(override_existing: bool = True) -> str:
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.exists():
        return os.getenv("GEMINI_API_KEY", "").strip()

    for line in env_path.read_text(encoding="utf-8").splitlines():
        cleaned = line.strip()
        if not cleaned or cleaned.startswith("#") or "=" not in cleaned:
            continue
        key, value = cleaned.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and (override_existing or key not in os.environ):
            os.environ[key] = value

    return os.getenv("GEMINI_API_KEY", "").strip()


INDIAN_22_CODES = [
    "as", "bn", "brx", "doi", "gu", "hi", "kn", "ks", "kok", "mai",
    "ml", "mni", "mr", "ne", "or", "pa", "sa", "sat", "sd", "ta", "te", "ur",
]

LANGUAGES: dict[str, str] = {}
for code in INDIAN_22_CODES:
    if code in LANGUAGE_NAMES:
        LANGUAGES[f"{LANGUAGE_NAMES[code]} (Indian Official)"] = code
for code, name in LANGUAGE_NAMES.items():
    if code not in INDIAN_22_CODES:
        LANGUAGES[name] = code


def _build_boosted_gemini_wave(voiced_chunks: list[np.ndarray], gain: float = 2.0) -> np.ndarray | None:
    if not voiced_chunks:
        return None
    combined = np.concatenate(voiced_chunks, axis=1).squeeze(0).astype(np.float32)
    combined = np.nan_to_num(combined, nan=0.0, posinf=0.0, neginf=0.0)
    if combined.size == 0:
        return None

    scaled = combined * gain
    peak = float(np.max(np.abs(scaled)))
    if peak <= 0.0:
        return None
    if peak < 4000.0:
        scaled = scaled * min(12000.0 / peak, 15.0)
    return np.clip(scaled, -32768.0, 32767.0).astype(np.int16)


def _stream_audio_bytes_to_worker(
    file_bytes: bytes,
    worker: GeminiLiveTranslatorWorker,
    progress_bar: st.delta_generator.DeltaGenerator,
) -> int:
    """
    Decodes audio bytes (.wav, .mp3, .m4a, .ogg) into 48 kHz mono PCM16,
    converts to 16 kHz 10ms chunks via audio_utils, and feeds worker.mic_queue.
    """
    resampler = av.AudioResampler(format="s16", layout="mono", rate=48000)
    total_chunks = 0

    with av.open(io.BytesIO(file_bytes)) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            return 0
        stream = audio_streams[0]
        duration_sec = (
            float(stream.duration * stream.time_base)
            if (stream.duration and stream.time_base)
            else 0.0
        )
        start_time = time.monotonic()

        for frame in container.decode(stream):
            resampled_frames = resampler.resample(frame)
            if not isinstance(resampled_frames, list):
                resampled_frames = [resampled_frames]

            for r_frame in resampled_frames:
                pcm_48k = r_frame.to_ndarray()
                chunks_16k = downsample_48k_to_16k_10ms_chunks(pcm_48k, orig_sr=48000)
                for chunk in chunks_16k:
                    worker.enqueue_pcm16_16k_chunk(chunk)
                    total_chunks += 1
                    time.sleep(0.01)

                if duration_sec > 0:
                    elapsed = time.monotonic() - start_time
                    progress_bar.progress(min(elapsed / duration_sec, 1.0))

    progress_bar.progress(1.0)
    return total_chunks


@st.fragment(run_every=0.5)
def render_live_transcript_and_metrics(worker: GeminiLiveTranslatorWorker) -> None:
    history: list[TranscriptItem] = st.session_state.setdefault("transcript_history", [])

    while True:
        try:
            item = worker.transcript_queue.get_nowait()
            history.append(item)
        except queue.Empty:
            break

    col1, col2, col3 = st.columns(3)
    col1.metric("16k Chunks Sent", worker.mic_chunks_sent)
    col2.metric("Gemini Audio Chunks", worker.gemini_audio_chunks_recv)
    col3.metric("Transcript Items", len(history))

    st.subheader("Live Transcript")
    with st.container(height=280, border=True):
        if not history:
            st.caption("Record or upload speech to see the live transcript and translation...")
        else:
            for entry in history[-100:]:
                if entry.role == "source":
                    st.markdown(
                        f'<div class="bubble-source"><div class="lang-tag-amber">● Source Speech</div><div>{entry.text}</div></div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f'<div class="bubble-translation"><div class="lang-tag-coral">● Translated Output</div><div>{entry.text}</div></div>',
                        unsafe_allow_html=True,
                    )


def main() -> None:
    st.set_page_config(page_title="Real-Time AI Voice Translator", layout="wide")

    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(135deg, #151722 0%, #1C1F2E 55%, #231D2B 100%);
            color: #F3F4F6;
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2.5rem;
        }
        [data-testid="stSidebar"] {
            background-color: #1B1E2B;
            border-right: 1px solid rgba(255, 255, 255, 0.08);
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #262938;
            border: 1px solid rgba(255, 255, 255, 0.09);
            border-radius: 16px;
            padding: 10px 14px;
            box-shadow: 0 10px 25px rgba(0, 0, 0, 0.28);
        }
        div[data-testid="stMetric"] {
            background-color: #262938;
            border: 1px solid rgba(255, 255, 255, 0.09);
            border-top: 3px solid #F59E0B;
            border-radius: 14px;
            padding: 12px 16px;
            box-shadow: 0 6px 18px rgba(0, 0, 0, 0.22);
        }
        .stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #F25C3B 0%, #F59E0B 100%);
            border: none;
            color: #FFFFFF;
            font-weight: 600;
            border-radius: 999px;
            padding: 0.55rem 1.2rem;
        }
        .stButton > button[kind="primary"]:hover {
            filter: brightness(1.08);
        }
        .stButton > button:not([kind="primary"]) {
            border-radius: 999px;
            border: 1px solid rgba(255, 255, 255, 0.16);
            color: #F3F4F6;
            background-color: #32364A;
        }
        .stButton > button:not([kind="primary"]):hover {
            border-color: #F25C3B;
            color: #FBBF24;
            background-color: #3B4057;
        }
        .bubble-source {
            background-color: #32364A;
            border-radius: 12px;
            padding: 10px 14px;
            margin: 6px 0;
            color: #F3F4F6;
        }
        .bubble-translation {
            background-color: #2E2B3D;
            border: 1px solid rgba(242, 92, 59, 0.35);
            border-radius: 12px;
            padding: 10px 14px;
            margin: 6px 0;
            color: #FFFFFF;
        }
        .lang-tag-amber {
            color: #FBBF24;
            font-size: 0.78rem;
            font-weight: 600;
            margin-bottom: 3px;
        }
        .lang-tag-coral {
            color: #FB7152;
            font-size: 0.78rem;
            font-weight: 600;
            margin-bottom: 3px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("Real-Time AI Voice Translator")

    api_key = _load_local_env(override_existing=True)
    if not api_key:
        st.error(
            "`GEMINI_API_KEY` was not found in `.env` or environment variables. "
            "Add `GEMINI_API_KEY=your_key` to `.env` and restart Streamlit."
        )
        return

    language_labels = list(LANGUAGES.keys())
    default_index = language_labels.index("Malayalam (Indian Official)")

    with st.sidebar:
        st.header("Translation Settings")
        selected_lang_name = st.selectbox(
            f"Target Language ({len(LANGUAGES)} supported)",
            options=language_labels,
            index=default_index,
        )
        target_lang_code = LANGUAGES[selected_lang_name]
        gain = st.slider(
            "Speaker Output Gain", min_value=0.5, max_value=3.0, value=2.0, step=0.1
        )
        st.caption(f"Model: `{DEFAULT_LIVE_MODEL}`")
        st.caption("Supports all 22 official Indian languages + 50 other languages.")

        st.divider()

        if st.button("Clear Transcript", use_container_width=True):
            st.session_state["transcript_history"] = []

    worker: GeminiLiveTranslatorWorker | None = st.session_state.get("translator_worker")
    active_lang: str | None = st.session_state.get("active_lang_code")

    if worker is None or active_lang != target_lang_code:
        if worker is not None:
            worker.stop()
        worker = GeminiLiveTranslatorWorker(
            api_key=api_key,
            target_language_code=target_lang_code,
            model=DEFAULT_LIVE_MODEL,
            auto_reconnect=True,
        )
        worker.start()
        st.session_state["translator_worker"] = worker
        st.session_state["active_lang_code"] = target_lang_code
        st.session_state.pop("captured_gemini_wave", None)
        st.session_state["show_captured_audio"] = False
    else:
        worker.update_api_key(api_key)

    st.caption(
        f"Target Language: **{selected_lang_name}** — Record and then play the translated audio ."
    )

    left_col, right_col = st.columns([1.15, 1.0], gap="large")

    with left_col:
        with st.container(border=True):
            st.subheader("Start Recording")
            recorded_audio = st.audio_input(
                "Click the mic icon to start recording, then stop when finished",
                key="browser_mic_recorder",
            )

            if recorded_audio is not None and st.button(
                "Send Recorded Mic Audio to Translator",
                type="primary",
                use_container_width=True,
            ):
                worker.clear_round_audio()
                st.session_state.pop("captured_gemini_wave", None)
                st.session_state["show_captured_audio"] = False
                mic_progress = st.progress(0.0)
                with st.spinner("Streaming recorded mic audio to Gemini Live..."):
                    sent_chunks = _stream_audio_bytes_to_worker(
                        recorded_audio.getvalue(), worker=worker, progress_bar=mic_progress
                    )
                st.success(f"Streamed {sent_chunks} recorded mic chunks into the live translator.")
                time.sleep(2.0)
                if worker.last_voiced_gemini_audio:
                    wave = _build_boosted_gemini_wave(
                        list(worker.last_voiced_gemini_audio), gain=gain
                    )
                    if wave is not None:
                        st.session_state["captured_gemini_wave"] = wave
                        st.session_state["show_captured_audio"] = True

    with right_col:
        with st.container(border=True):
            st.subheader("Translated Output")
            st.caption("Generate or replay the translated voice response from the latest round.")

            if st.button(
                "Play Captured Gemini Audio",
                use_container_width=True,
            ):
                if worker.last_voiced_gemini_audio:
                    wave = _build_boosted_gemini_wave(
                        list(worker.last_voiced_gemini_audio), gain=gain
                    )
                    if wave is not None:
                        st.session_state["captured_gemini_wave"] = wave
                    worker.clear_round_audio()

                if "captured_gemini_wave" in st.session_state:
                    st.session_state["show_captured_audio"] = True
                else:
                    st.warning("No new voiced Gemini audio (peak >= 50) was captured in this round.")

            if (
                st.session_state.get("show_captured_audio")
                and "captured_gemini_wave" in st.session_state
            ):
                st.caption("Captured Gemini translated audio (latest round only):")
                st.audio(st.session_state["captured_gemini_wave"], sample_rate=48000)
            else:
                st.info("Translated audio will appear here once a round is processed.")

    with st.expander("Fallback: Translate an Uploaded Audio File (.wav / .mp3 / .m4a / .ogg)"):
        uploaded_file = st.file_uploader(
            "Choose a speech audio file",
            type=["wav", "mp3", "m4a", "ogg"],
            key="fallback_audio_uploader",
        )
        if uploaded_file is not None and st.button("Send Uploaded Audio to Translator"):
            worker.clear_round_audio()
            st.session_state.pop("captured_gemini_wave", None)
            st.session_state["show_captured_audio"] = False
            progress_bar = st.progress(0.0)
            with st.spinner("Streaming audio file to Gemini Live..."):
                sent_chunks = _stream_audio_bytes_to_worker(
                    uploaded_file.getvalue(), worker=worker, progress_bar=progress_bar
                )
            st.success(f"Streamed {sent_chunks} audio chunks into the live translator.")
            time.sleep(2.0)
            if worker.last_voiced_gemini_audio:
                wave = _build_boosted_gemini_wave(list(worker.last_voiced_gemini_audio), gain=gain)
                if wave is not None:
                    st.session_state["captured_gemini_wave"] = wave
                    st.session_state["show_captured_audio"] = True

    if worker.last_error:
        st.warning(
            f"Last session notice: {worker.last_error} (Reconnects: {worker.reconnect_count})"
        )
    else:
        status_text = "Connected to Gemini Live" if worker.is_connected else "Connecting / Idle..."
        st.caption(f"Status: {status_text}")

    render_live_transcript_and_metrics(worker)


if __name__ == "__main__":
    main()