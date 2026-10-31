import json
import os
from pathlib import Path
from typing import Callable, Dict, Any, Optional, Tuple
import cv2
import numpy as np


class VisionAnalyzer:
    """
    Analisador de Visão Computacional com OpenCV:
    1. Calcula o VisualMotionMap (diferença inter-frame normalizada a cada 0.5s).
    2. Detecta a caixa da Facecam (FacecamBox) nos cantos típicos de gameplay 16:9.
    """

    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.cache_dir = self.data_dir / "cache"
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(cascade_path) if os.path.exists(cascade_path) else None

    def analyze(
        self,
        video_path: str,
        video_hash: str,
        detect_facecam: bool = True,
        on_progress: Callable[[float, str], None] = lambda p, m: None,
    ) -> Tuple[Dict[str, Any], Optional[Dict[str, float]]]:
        on_progress(60.0, "Iniciando análise visual OpenCV (Motion Map + Facecam)...")

        if not os.path.exists(video_path):
            return self._default_motion_map(30.0), None

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return self._default_motion_map(30.0), None

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 0 or fps > 240:
            fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)

        window_sec = 0.5
        step_frames = max(1, int(round(fps * window_sec)))
        prev_gray = None
        raw_motions = []
        face_candidates = []

        frame_idx = 0
        max_samples = 240  # limita amostragem para manter execução ultrarrápida
        sample_count = 0

        while sample_count < max_samples:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            small = cv2.resize(frame, (320, 180))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

            if prev_gray is not None:
                diff = cv2.absdiff(gray, prev_gray)
                score = float(np.mean(diff)) / 255.0
                raw_motions.append((round(frame_idx / fps, 2), score))
            else:
                raw_motions.append((0.0, 0.1))

            prev_gray = gray

            if detect_facecam and self.face_cascade is not None and sample_count % 8 == 0:
                faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4, minSize=(18, 18))
                for (fx, fy, fw, fh) in faces:
                    scale_x = width / 320.0
                    scale_y = height / 180.0
                    cam_w = min(width * 0.42, fw * scale_x * 2.4)
                    cam_h = min(height * 0.42, cam_w * 0.75)
                    cam_x = max(0.0, (fx * scale_x) - cam_w * 0.28)
                    cam_y = max(0.0, (fy * scale_y) - cam_h * 0.22)
                    face_candidates.append({
                        "x": round(cam_x, 1),
                        "y": round(cam_y, 1),
                        "width": round(cam_w, 1),
                        "height": round(cam_h, 1),
                    })

            frame_idx += step_frames
            sample_count += 1
            if total_frames > 0 and frame_idx >= total_frames:
                break

        cap.release()

        max_m = max((m for _, m in raw_motions), default=0.01)
        if max_m <= 1e-6:
            max_m = 0.01
        points = [
            {"time": t, "motion": round(min(1.0, m / max_m), 3)}
            for t, m in raw_motions
        ]
        mean_m = round(sum(p["motion"] for p in points) / max(1, len(points)), 3)

        motion_map = {
            "window_sec": window_sec,
            "max_motion": round(max_m, 4),
            "mean_motion": mean_m,
            "points": points,
        }

        motion_path = self.cache_dir / f"cached_{video_hash}_motion.json"
        motion_path.write_text(json.dumps(motion_map, indent=2), encoding="utf-8")

        facecam_box = face_candidates[0] if face_candidates else None
        on_progress(70.0, f"Análise OpenCV concluída ({len(points)} janelas de movimento)!")
        return motion_map, facecam_box

    def _default_motion_map(self, dur: float) -> Dict[str, Any]:
        pts = [{"time": round(i * 0.5, 2), "motion": 0.45} for i in range(int(dur * 2))]
        return {
            "window_sec": 0.5,
            "max_motion": 0.45,
            "mean_motion": 0.45,
            "points": pts,
        }

