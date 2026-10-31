# py-niceclip-ai 🐍

Worker neural isolado em Python para **Transcrição Word-Level (`Faster-Whisper` + `Silero VAD`) e Visão Computacional (`OpenCV` Facecam + `VisualMotionMap`)**.

## Fluxo no Pipeline
1. Consome `niceclip:queue:ai` (alimentado pelo `go-niceclip-ingest`).
2. Executa `AudioTranscriber` sobre o `.wav` 16kHz e `VisionAnalyzer` sobre o `.mp4`.
3. Persiste `transcript_segments`, `visual_motion_map` e `facecam_box` diretamente nas colunas `JSONB` da tabela `jobs` no PostgreSQL.
4. Enfileira o job em `niceclip:queue:curate` para o `go-niceclip-curator`.

