import contextlib
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any


class AudioTranscriber:
    """
    Worker neural isolado para transcrição word-level com Faster-Whisper + Silero VAD,
    persistindo os modelos em /app/data/models/whisper, enriquecendo o initial_prompt
    com o título da live e filtrando alucinações acústicas (no_speech_prob / compression_ratio).
    """

    def __init__(self, data_dir: str, device: str = "auto"):
        self.data_dir = Path(data_dir)
        self.cache_dir = self.data_dir / "cache"
        self.models_dir = self.data_dir / "models" / "whisper"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.device = device
        self._model = None
        self._model_name = None
        self._model_device = None

    def _resolve_device_and_compute(self, device_pref: str) -> tuple[str, str]:
        pref = (device_pref or self.device or "auto").lower().strip()
        if pref == "cuda":
            return "cuda", "float16"
        if pref == "cpu":
            return "cpu", "int8"
        # Auto detection: check CUDA availability via ctranslate2
        with contextlib.suppress(ImportError, RuntimeError, OSError, ValueError):
            import ctranslate2
            if ctranslate2.get_cuda_device_count() > 0:
                return "cuda", "float16"
        return "cpu", "int8"

    @staticmethod
    def _build_safe_prompt(title: str, user_prompt: str) -> str:
        clean = (title or "").strip()
        if clean and clean != "Processamento de Vídeo":
            import re
            clean = re.sub(r'![a-zA-Z0-9_]+', '', clean)
            clean = re.sub(r'//+', ' ', clean)
            clean = re.sub(r'https?://\S+', '', clean)
            clean = re.sub(r'\d{4}-\d{2}-\d{2}.*', '', clean)
            clean = re.sub(r'[^\w\sÁ-ÿ]', ' ', clean)
            words = [w for w in clean.split() if len(w) > 2 and not w.isdigit()]
            keywords = ' '.join(words[:6])
            base_prompt = f"Gameplay, stream em português, {keywords}." if keywords else "Gameplay, stream em português."
        else:
            base_prompt = "Gameplay, stream em português."

        user_p = (user_prompt or "").strip()
        if user_p:
            return f"{base_prompt} {user_p}".strip()
        return base_prompt.strip()

    def preload_model(
        self,
        model_name: str = "base",
        device: str = "auto",
        on_progress: Callable[[float, str], None] = lambda p, m: None,
    ) -> tuple[bool, str]:
        try:
            from faster_whisper import WhisperModel

            dev, compute_type = self._resolve_device_and_compute(device)
            on_progress(45.0, f"Inicializando pesos Faster-Whisper '{model_name}' ({dev}/{compute_type})...")
            try:
                self._model = WhisperModel(
                    model_name,
                    device=dev,
                    compute_type=compute_type,
                    download_root=str(self.models_dir),
                )
            except Exception as exc:  # noqa: BLE001
                print(f"[py-niceclip-ai] Falha ao inicializar com {dev}/{compute_type} ({exc}). Recorrendo a CPU int8...")
                dev, compute_type = "cpu", "int8"
                self._model = WhisperModel(
                    model_name,
                    device=dev,
                    compute_type=compute_type,
                    download_root=str(self.models_dir),
                )
            self._model_name = model_name
            self._model_device = dev
            return True, f"Modelo Faster-Whisper '{model_name}' pronto em {self.models_dir} ({dev}/{compute_type})!"
        except Exception as exc:  # noqa: BLE001
            return False, f"Falha ao carregar modelo '{model_name}': {exc}"

    def transcribe(
        self,
        wav_path: str,
        video_hash: str,
        model_name: str = "base",
        device_pref: str = "auto",
        language: str = "pt",
        vad_filter: bool = True,
        vad_threshold: float = 0.35,
        initial_prompt: str = "",
        video_title: str = "",
        fast_ai_mode: bool = False,
        is_live_chunk: bool = False,
        on_progress: Callable[[float, str], None] = lambda p, m: None,
    ) -> dict[str, Any]:
        # 1. Verifica se já existe transcrição em cache para este hash e modelo (descarta se for mock antigo ou live ao vivo)
        if not is_live_chunk:
            cache_file = self.cache_dir / f"cached_{video_hash}_{model_name}_audio_transcript.json"
            if cache_file.exists():
                with contextlib.suppress(OSError, ValueError, TypeError, KeyError, AttributeError):
                    content_str = cache_file.read_text(encoding="utf-8")
                    if "Olha esse momento insano na live!" in content_str or "PELA AMOR DE DEUS" in content_str:
                        cache_file.unlink(missing_ok=True)
                    else:
                        raw = json.loads(content_str)
                        if raw.get("words") or raw.get("segments"):
                            on_progress(52.0, f"Transcrição word-level em cache carregada ({len(raw.get('words', []))} palavras)!")
                            return self._normalize_payload(raw)

        # 2. Executa Faster-Whisper real (padrão na v4.1: fast_ai_mode=False)
        if not fast_ai_mode and os.path.exists(wav_path):
            try:
                from faster_whisper import WhisperModel

                dev, compute_type = self._resolve_device_and_compute(device_pref)
                on_progress(34.0, f"Carregando Faster-Whisper ({model_name} • {dev}/{compute_type})...")
                if self._model is None or self._model_name != model_name or self._model_device != dev:
                    try:
                        self._model = WhisperModel(
                            model_name,
                            device=dev,
                            compute_type=compute_type,
                            download_root=str(self.models_dir),
                        )
                    except Exception as exc:  # noqa: BLE001
                        print(f"[py-niceclip-ai] Falha ao inicializar com {dev}/{compute_type} ({exc}). Recorrendo a CPU int8...")
                        dev, compute_type = "cpu", "int8"
                        self._model = WhisperModel(
                            model_name,
                            device=dev,
                            compute_type=compute_type,
                            download_root=str(self.models_dir),
                        )
                    self._model_name = model_name
                    self._model_device = dev

                # Enriquecimento contextual seguro sem alucinação de prompt
                context_prompt = self._build_safe_prompt(video_title, initial_prompt)

                tx_kwargs: dict[str, Any] = {
                    "language": None if (language == "auto" or not language) else language,
                    "vad_filter": vad_filter,
                    "word_timestamps": True,
                    "condition_on_previous_text": False,  # Evita loops de repetição em gritos/música
                    "repetition_penalty": 1.15,
                    "no_repeat_ngram_size": 3,
                    "hallucination_silence_threshold": 2.0,
                }
                if vad_filter:
                    tx_kwargs["vad_parameters"] = {
                        "threshold": max(0.1, min(0.9, float(vad_threshold or 0.35))),
                        "min_silence_duration_ms": 500,
                    }
                if context_prompt:
                    tx_kwargs["initial_prompt"] = context_prompt

                segments_gen, info = self._model.transcribe(wav_path, **tx_kwargs)
                duration = float(getattr(info, "duration", 30.0) or 30.0)
                segments: list[dict[str, Any]] = []
                words: list[dict[str, Any]] = []

                for seg in segments_gen:
                    # Filtro anti-alucinação: descarta ruídos, tiros e loops de tokens
                    no_speech = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
                    comp_ratio = float(getattr(seg, "compression_ratio", 1.0) or 1.0)
                    if no_speech > 0.80 or comp_ratio > 2.4:
                        continue

                    seg_text = (seg.text or "").strip()
                    if "Gameplay, stream em português" in seg_text or "Tema da live" in seg_text:
                        continue

                    seg_words = []
                    for w in (seg.words or []):
                        prob = float(getattr(w, "probability", 1.0) or 1.0)
                        if prob < 0.12:
                            continue
                        w_item = {
                            "text": (w.word or "").strip(),
                            "start": round(float(w.start), 3),
                            "end": round(float(w.end), 3),
                            "speaker": "SPEAKER_00",
                        }
                        if w_item["text"]:
                            seg_words.append(w_item)
                            words.append(w_item)
                    if seg_words:
                        segments.append({
                            "start": round(float(seg.start), 3),
                            "end": round(float(seg.end), 3),
                            "text": seg_text,
                            "speaker": "SPEAKER_00",
                            "words": seg_words,
                        })
                    pct = min(56.0, 35.0 + (float(seg.end) / max(1.0, duration)) * 21.0)
                    on_progress(
                        round(pct, 1),
                        f"Faster-Whisper ({model_name}): {int(min(100, (seg.end / max(1.0, duration)) * 100))}% ({len(words)} palavras)...",
                    )

                if words:
                    payload = {
                        "language": language or "pt",
                        "duration": round(duration, 2),
                        "segments": segments,
                        "words": words,
                    }
                    out_file = self.cache_dir / f"cached_{video_hash}_{model_name}_audio_transcript.json"
                    out_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
                    return payload
            except Exception as exc:  # noqa: BLE001
                print(f"[py-niceclip-ai] Erro durante transcrição Faster-Whisper: {exc}")

        # 3. Fallback limpo: se o áudio não possuir fala detectável ou se fast_ai_mode=True, não alucina frases fictícias
        on_progress(50.0, "Finalizando processamento acústico (sem falas detectadas no trecho)...")
        dur = self._estimate_wav_duration(wav_path)
        payload = {
            "language": language or "pt",
            "duration": round(dur, 2),
            "segments": [],
            "words": [],
        }
        return payload

    def _estimate_wav_duration(self, wav_path: str) -> float:
        with contextlib.suppress(OSError, TypeError, ValueError):
            size = os.path.getsize(wav_path)
            if size > 44:
                return max(5.0, round((size - 44) / 32000.0, 2))
        return 30.0

    def _normalize_payload(self, raw: dict[str, Any]) -> dict[str, Any]:
        words = raw.get("words") or []
        segments = raw.get("segments") or []
        if not words and segments:
            for s in segments:
                for w in s.get("words", []):
                    words.append(w)
        dur = float(raw.get("duration") or (words[-1]["end"] if words else 30.0))
        return {
            "language": raw.get("language", "pt"),
            "duration": dur,
            "segments": segments,
            "words": words,
        }
