import json
import os
import time
import psycopg2
import redis

from transcriber import AudioTranscriber
from vision import VisionAnalyzer

QUEUE_AI = "niceclip:queue:ai"
QUEUE_CURATE = "niceclip:queue:curate"
CHANNEL_EVENTS = "niceclip:events"


def publish_progress(r_client: redis.Redis, pg_conn, job_id: str, status: str, progress: float, stage: str, message: str):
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
    except Exception as exc:
        print(f"[py-niceclip-ai] Erro ao publicar evento Redis: {exc}")

    try:
        with pg_conn.cursor() as cur:
            cur.execute(
                """
                UPDATE jobs
                SET status = %s, progress = %s, stage = %s, message = %s, updated_at = %s
                WHERE job_id = %s;
                """,
                (status, progress, stage, message, now, job_id),
            )
        pg_conn.commit()
    except Exception as exc:
        pg_conn.rollback()
        print(f"[py-niceclip-ai] Erro ao atualizar progresso no PostgreSQL: {exc}")


def connect_postgres(db_url: str):
    while True:
        try:
            conn = psycopg2.connect(db_url)
            print(f"[py-niceclip-ai] Conectado ao PostgreSQL!")
            return conn
        except Exception as exc:
            print(f"[py-niceclip-ai] Aguardando PostgreSQL ({exc})...")
            time.sleep(2)


def main():
    data_dir = os.getenv("DATA_DIR", "/app/data")
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    db_url = os.getenv(
        "DATABASE_URL",
        "postgres://niceclip:niceclip_secret@localhost:5432/niceclip_v4?sslmode=disable",
    )
    device = os.getenv("COMPUTE_DEVICE", "auto")

    r_client = redis.Redis.from_url(redis_url, decode_responses=True)
    pg_conn = connect_postgres(db_url)

    transcriber = AudioTranscriber(data_dir=data_dir, device=device)
    vision = VisionAnalyzer(data_dir=data_dir)

    print(f"🐍 py-niceclip-ai v4.0 ouvindo fila Redis {QUEUE_AI} (DataDir: {data_dir})")

    while True:
        try:
            item = r_client.blpop(QUEUE_AI, timeout=5)
            if not item:
                continue
            _, raw_msg = item
            msg = json.loads(raw_msg)
            job_id = msg.get("job_id") or ""
            payload = msg.get("payload") or {}
            video_path = payload.get("video_path") or ""
            wav_path = payload.get("wav_path") or ""
            video_hash = payload.get("video_hash") or "default"
            req_data = payload.get("request_data") or {}

            print(f"[py-niceclip-ai] Processando job {job_id} (hash={video_hash})...")

            if pg_conn.closed:
                pg_conn = connect_postgres(db_url)

            # 1. Transcrição Faster-Whisper + VAD
            publish_progress(
                r_client,
                pg_conn,
                job_id,
                "TRANSCRIBING",
                32.0,
                "Faster-Whisper VAD",
                "Iniciando transcrição neural word-level...",
            )
            whisper_model = req_data.get("whisper_model") or "base"
            transcript = transcriber.transcribe(
                wav_path=wav_path,
                video_hash=video_hash,
                model_name=whisper_model,
                language="pt",
                on_progress=lambda pct, text: publish_progress(
                    r_client, pg_conn, job_id, "TRANSCRIBING", pct, "Faster-Whisper VAD", text
                ),
            )

            # 2. Visão Computacional OpenCV (Facecam + VisualMotionMap)
            detect_fc = req_data.get("detect_facecam")
            if detect_fc is None:
                detect_fc = True
            motion_map, facecam_box = vision.analyze(
                video_path=video_path,
                video_hash=video_hash,
                detect_facecam=bool(detect_fc),
                on_progress=lambda pct, text: publish_progress(
                    r_client, pg_conn, job_id, "ANALYZING", pct, "Visão Computacional OpenCV", text
                ),
            )

            # 3. Persiste colunas JSONB (transcript_segments, visual_motion_map, facecam_box) no PostgreSQL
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
                        facecam_box = %s::jsonb,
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

            # 4. Enfileira para go-niceclip-curator (niceclip:queue:curate)
            curate_msg = {
                "job_id": job_id,
                "payload": {
                    "job_id": job_id,
                    "video_hash": video_hash,
                },
            }
            r_client.rpush(QUEUE_CURATE, json.dumps(curate_msg))
            print(f"[py-niceclip-ai] Job {job_id} encaminhado para {QUEUE_CURATE}!")

        except Exception as exc:
            print(f"[py-niceclip-ai] Erro no loop principal: {exc}")
            time.sleep(2)


if __name__ == "__main__":
    main()

