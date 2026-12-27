import contextlib
import json
import os
import threading
import time
from collections.abc import Callable
from typing import Any

import psycopg2
import redis
from transcriber import AudioTranscriber
from vision import VisionAnalyzer

QUEUE_AI = "niceclip:queue:ai"
QUEUE_CURATE = "niceclip:queue:curate"
CHANNEL_EVENTS = "niceclip:events"


def is_job_cancelled(r_client: redis.Redis, pg_conn, job_id: str) -> bool:
    if not job_id:
        return False
    with contextlib.suppress(redis.RedisError, OSError):
        val = r_client.get(f"niceclip:cancel:{job_id}")
        if val in ("cancel", b"cancel"):
            return True
    try:
        with pg_conn.cursor() as cur:
            cur.execute("SELECT status FROM jobs WHERE job_id = %s;", (job_id,))
            row = cur.fetchone()
            if row and row[0] == "FAILED":
                return True
    except psycopg2.Error:
        with contextlib.suppress(psycopg2.Error):
            pg_conn.rollback()
    return False


def publish_progress(
    r_client: redis.Redis,
    pg_conn,
    job_id: str,
    status: str,
    progress: float,
    stage: str,
    message: str,
    update_db: bool = True,
):
    now = time.time()
    ev = {
        "job_id": job_id,
        "status": status,
        "progress": round(progress, 1),
        "stage": stage,
        "message": message,
        "timestamp": now,
    }
    try:
        r_client.publish(CHANNEL_EVENTS, json.dumps(ev))
    except (redis.RedisError, OSError, TypeError, ValueError) as exc:
        print(f"[py-niceclip-ai] Erro ao publicar evento Redis: {exc}")

    if not update_db or not job_id or job_id.startswith("preload_"):
        return

    try:
        with pg_conn.cursor() as cur:
            cur.execute("SELECT status FROM jobs WHERE job_id = %s;", (job_id,))
            row = cur.fetchone()
            if row and row[0] == "FAILED":
                return
            cur.execute(
                """
                UPDATE jobs
                SET status = %s, progress = %s, stage = %s, message = %s, updated_at = %s
                WHERE job_id = %s;
                """,
                (status, progress, stage, message, now, job_id),
            )
        pg_conn.commit()
    except psycopg2.Error as exc:
        pg_conn.rollback()
        print(f"[py-niceclip-ai] Erro ao atualizar progresso no PostgreSQL: {exc}")


def _make_progress_callback(
    r_client: redis.Redis,
    pg_conn,
    job_id: str,
    status: str,
    stage: str,
    update_db: bool,
) -> Callable[[float, str], None]:
    def _on_progress(pct: float, text: str) -> None:
        publish_progress(r_client, pg_conn, job_id, status, pct, stage, text, update_db=update_db)

    return _on_progress


def connect_postgres(db_url: str):
    while True:
        try:
            conn = psycopg2.connect(db_url)
            print("[py-niceclip-ai] Conectado ao PostgreSQL!")
            return conn
        except (psycopg2.Error, OSError) as exc:
            print(f"[py-niceclip-ai] Aguardando PostgreSQL ({exc})...")
            time.sleep(2)


def load_system_config(pg_conn) -> dict[str, Any]:
    try:
        with pg_conn.cursor() as cur:
            cur.execute("SELECT config_json FROM system_config WHERE id = 1;")
            row = cur.fetchone()
            if row and row[0]:
                if isinstance(row[0], dict):
                    return row[0]
                return json.loads(row[0])
    except (psycopg2.Error, ValueError, TypeError) as exc:
        with contextlib.suppress(psycopg2.Error):
            pg_conn.rollback()
        print(f"[py-niceclip-ai] Aviso ao ler system_config: {exc}")
    return {}


def start_heartbeat(redis_url: str, name: str, interval: float = 5.0, ttl: int = 15):
    """Publica niceclip:heartbeat:<name> com TTL para o painel saber que o worker está vivo.

    Roda em thread daemon própria (com conexão separada) para não depender do loop
    principal, que pode ficar ocupado por minutos durante uma transcrição.
    """
    def _loop():
        client = redis.Redis.from_url(redis_url, socket_timeout=3, socket_connect_timeout=3)
        key = f"niceclip:heartbeat:{name}"
        while True:
            with contextlib.suppress(redis.RedisError, OSError):
                client.set(key, str(time.time()), ex=ttl)
            time.sleep(interval)

    threading.Thread(target=_loop, name=f"heartbeat-{name}", daemon=True).start()


def main():
    data_dir = os.getenv("DATA_DIR", "/app/data")
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    db_url = os.getenv(
        "DATABASE_URL",
        "postgres://niceclip:niceclip_secret@localhost:5432/niceclip_v4?sslmode=disable",
    )
    default_device = os.getenv("COMPUTE_DEVICE", "auto")

    # socket_timeout=30 (muito maior que o timeout=5 do blpop) evita TimeoutError espúrio a cada 5s
    r_client = redis.Redis.from_url(
        redis_url,
        decode_responses=True,
        socket_timeout=30,
        socket_connect_timeout=10,
        socket_keepalive=True,
        health_check_interval=15,
    )
    pg_conn = connect_postgres(db_url)
    start_heartbeat(redis_url, "ai")

    transcriber = AudioTranscriber(data_dir=data_dir, device=default_device)
    vision = VisionAnalyzer(data_dir=data_dir)

    print(f"🐍 py-niceclip-ai v4.1 ouvindo fila Redis {QUEUE_AI} (DataDir: {data_dir})")

    while True:
        try:
            item = r_client.blpop(QUEUE_AI, timeout=5)
            if not item:
                continue
        except (redis.exceptions.TimeoutError, redis.exceptions.ConnectionError):
            time.sleep(1)
            continue
        except (redis.RedisError, OSError) as exc:
            print(f"[py-niceclip-ai] Aviso na leitura da fila Redis: {exc}")
            time.sleep(2)
            continue

        try:
            _, raw_msg = item
            msg = json.loads(raw_msg)
            job_id = msg.get("job_id") or ""
            payload = msg.get("payload") or {}
            action = payload.get("action") or ""

            if pg_conn.closed:
                pg_conn = connect_postgres(db_url)

            sys_cfg = load_system_config(pg_conn)
            whisper_cfg = sys_cfg.get("whisper") or {}
            ingest_cfg = sys_cfg.get("ingest") or {}
            studio_cfg = sys_cfg.get("studio") or {}

            # Ação especial do Onboarding: Pré-carregar / Verificar modelo Faster-Whisper
            if action == "preload_whisper":
                raw_preload = (
                    payload.get("model")
                    or payload.get("whisper_model")
                    or whisper_cfg.get("default_model")
                    or "base"
                )
                raw_preload = str(raw_preload).lower().strip()
                valid_models = {"tiny", "base", "small", "medium", "large-v3-turbo"}
                model_to_load = raw_preload if raw_preload in valid_models else "base"
                dev_pref = payload.get("device") or payload.get("device_preference") or whisper_cfg.get("device_preference") or default_device
                preload_id = job_id or "preload_whisper"
                publish_progress(
                    r_client,
                    pg_conn,
                    preload_id,
                    "TRANSCRIBING",
                    20.0,
                    "Onboarding Whisper",
                    f"Baixando e verificando modelo Faster-Whisper '{model_to_load}' ({dev_pref})...",
                    update_db=False,
                )
                ok, info_msg = transcriber.preload_model(
                    model_name=model_to_load,
                    device=dev_pref,
                    on_progress=_make_progress_callback(
                        r_client, pg_conn, preload_id, "TRANSCRIBING", "Onboarding Whisper", False
                    ),
                )
                publish_progress(
                    r_client,
                    pg_conn,
                    preload_id,
                    "COMPLETED" if ok else "FAILED",
                    100.0 if ok else 0.0,
                    "Onboarding Whisper",
                    info_msg,
                    update_db=False,
                )
                continue

            video_path = payload.get("video_path") or ""
            wav_path = payload.get("wav_path") or ""
            video_hash = payload.get("video_hash") or "default"
            req_data = payload.get("request_data") or {}
            is_live_chunk = bool(payload.get("is_live_chunk", False))
            chunk_index = int(payload.get("chunk_index", 0) or 0)
            time_offset_sec = float(payload.get("time_offset_sec", 0.0) or 0.0)

            if is_job_cancelled(r_client, pg_conn, job_id):
                print(f"[py-niceclip-ai] Job {job_id} cancelado — ignorando bloco #{chunk_index+1}.")
                continue

            print(
                f"[py-niceclip-ai] Processando job {job_id} (hash={video_hash}, live_chunk={is_live_chunk}, offset={time_offset_sec}s)..."
            )

            # 1. Transcrição Faster-Whisper + VAD (lendo modelo/dispositivo do system_config ou request)
            raw_model = (
                payload.get("whisper_model")
                or req_data.get("whisper_model")
                or whisper_cfg.get("default_model")
                or "base"
            )
            raw_model = str(raw_model).lower().strip()
            valid_models = {"tiny", "base", "small", "medium", "large-v3-turbo"}
            whisper_model = raw_model if raw_model in valid_models else "base"

            device_pref = (
                payload.get("device_preference")
                or req_data.get("device_preference")
                or whisper_cfg.get("device_preference")
                or default_device
            )
            lang = whisper_cfg.get("language") or "pt"
            vad_filter = bool(whisper_cfg.get("vad_filter", True))
            vad_threshold = float(whisper_cfg.get("vad_threshold", 0.35) or 0.35)
            initial_prompt = whisper_cfg.get("initial_prompt") or ""
            fast_ai_mode = bool(ingest_cfg.get("fast_ai_mode", False)) or (os.getenv("FAST_AI_MODE", "0") == "1")

            video_title = payload.get("video_title") or ""
            if not video_title:
                try:
                    with pg_conn.cursor() as cur:
                        cur.execute("SELECT video_title FROM jobs WHERE job_id = %s;", (job_id,))
                        r_row = cur.fetchone()
                        if r_row and r_row[0]:
                            video_title = str(r_row[0])
                except psycopg2.Error:
                    with contextlib.suppress(psycopg2.Error):
                        pg_conn.rollback()

            whisper_stage = f"🔴 Bloco #{chunk_index+1} (Whisper)" if is_live_chunk else "Faster-Whisper VAD"
            publish_progress(
                r_client,
                pg_conn,
                job_id,
                "TRANSCRIBING",
                32.0,
                whisper_stage,
                f"Transcrevendo voz com Faster-Whisper ({whisper_model})...",
                update_db=not is_live_chunk,
            )

            transcript = transcriber.transcribe(
                wav_path=wav_path,
                video_hash=video_hash,
                model_name=whisper_model,
                device_pref=device_pref,
                language=lang,
                vad_filter=vad_filter,
                vad_threshold=vad_threshold,
                initial_prompt=initial_prompt,
                video_title=video_title,
                fast_ai_mode=fast_ai_mode,
                is_live_chunk=is_live_chunk,
                on_progress=_make_progress_callback(
                    r_client, pg_conn, job_id, "TRANSCRIBING", whisper_stage, not is_live_chunk
                ),
            )

            if is_live_chunk and is_job_cancelled(r_client, pg_conn, job_id):
                print(f"[py-niceclip-ai] Job {job_id} cancelado após transcrição — descartando bloco #{chunk_index+1}.")
                continue

            # 2. Visão Computacional OpenCV (Facecam estabilizada por mediana + VisualMotionMap)
            detect_fc = req_data.get("detect_facecam")
            if detect_fc is None:
                detect_fc = studio_cfg.get("detect_facecam_default", True)

            vision_stage = f"🔴 Bloco #{chunk_index+1} (OpenCV)" if is_live_chunk else "Visão Computacional OpenCV"
            motion_map, facecam_box = vision.analyze(
                video_path=video_path,
                video_hash=video_hash,
                detect_facecam=bool(detect_fc),
                on_progress=_make_progress_callback(
                    r_client, pg_conn, job_id, "ANALYZING", vision_stage, not is_live_chunk
                ),
            )

            if is_live_chunk and is_job_cancelled(r_client, pg_conn, job_id):
                print(f"[py-niceclip-ai] Job {job_id} cancelado após visão — descartando bloco #{chunk_index+1}.")
                continue

            # 3. Tratamento de persistência
            if is_live_chunk:
                # MODO LIVE: NÃO altera status nem progress da tabela jobs!
                # O status do job pertence ao ingestão (🔴 Monitorando Live Ao Vivo).
                # Apenas grava facecam_box no job se ainda estiver nula
                if facecam_box:
                    try:
                        with pg_conn.cursor() as cur:
                            cur.execute(
                                """
                                UPDATE jobs
                                SET facecam_box = COALESCE(jobs.facecam_box, %s::jsonb),
                                    updated_at = %s
                                WHERE job_id = %s;
                                """,
                                (json.dumps(facecam_box), time.time(), job_id),
                            )
                        pg_conn.commit()
                    except (psycopg2.Error, TypeError, ValueError) as exc:
                        with contextlib.suppress(psycopg2.Error):
                            pg_conn.rollback()
                        print(f"[py-niceclip-ai] Aviso ao salvar facecam_box da live: {exc}")

                publish_progress(
                    r_client,
                    pg_conn,
                    job_id,
                    "ANALYZING",
                    50.0,
                    f"🔴 Bloco #{chunk_index+1} → Curadoria",
                    f"Bloco #{chunk_index+1} analisado! Enviando para o curador viral...",
                    update_db=False,
                )
            else:
                # MODO VOD PADRÃO: Persiste colunas JSONB e atualiza status no PostgreSQL
                now = time.time()
                with pg_conn.cursor() as cur:
                    cur.execute(
                        """
                        UPDATE jobs
                        SET status = %s,
                            progress = %s,
                            stage = %s,
                            message = %s,
                            transcript_segments = %s::jsonb,
                            visual_motion_map = %s::jsonb,
                            facecam_box = COALESCE(%s::jsonb, jobs.facecam_box),
                            updated_at = %s
                        WHERE job_id = %s;
                        """,
                        (
                            "SCORING",
                            74.0,
                            "Curadoria Viral",
                            "Transcrição e visão OpenCV salvas no PostgreSQL! Encaminhando para go-niceclip-curator...",
                            json.dumps(transcript, ensure_ascii=False),
                            json.dumps(motion_map, ensure_ascii=False),
                            json.dumps(facecam_box) if facecam_box else None,
                            now,
                            job_id,
                        ),
                    )
                pg_conn.commit()

                publish_progress(
                    r_client,
                    pg_conn,
                    job_id,
                    "SCORING",
                    74.0,
                    "Fila Curadoria Viral",
                    "Encaminhado para go-niceclip-curator (ViralScorer + LLM)...",
                )

            # 4. Enfileira para go-niceclip-curator (niceclip:queue:curate) incluindo os dados do bloco
            curate_msg = {
                "job_id": job_id,
                "payload": {
                    "job_id": job_id,
                    "video_hash": video_hash,
                    "video_path": video_path,
                    "is_live_chunk": is_live_chunk,
                    "chunk_index": chunk_index,
                    "time_offset_sec": time_offset_sec,
                    "transcript": transcript,
                    "motion_map": motion_map,
                    "facecam_box": facecam_box,
                },
            }
            r_client.rpush(QUEUE_CURATE, json.dumps(curate_msg))
            print(f"[py-niceclip-ai] Job {job_id} encaminhado para {QUEUE_CURATE}!")

        except Exception as exc:  # noqa: BLE001
            print(f"[py-niceclip-ai] Erro ao processar job: {exc}")
            time.sleep(2)


if __name__ == "__main__":
    main()
