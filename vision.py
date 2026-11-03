import json
import os
from pathlib import Path
from typing import Callable, Dict, Any, Optional, Tuple, List
import cv2
import numpy as np


class VisionAnalyzer:
    """
    Analisador de Visão Computacional com OpenCV (v4.1 Full-Timeline):
    1. Analisa 100% da linha do tempo do vídeo (sem truncar aos 2 minutos) com amostragem adaptativa.
    2. Detecta a Facecam nos 4 cantos de stream em alta resolução com CLAHE + Múltiplos Cascades
       (Frontal, Alt2, Perfil) e enquadramento automático proporcional.
    3. Combina Movimento da Tela (Gameplay) + Energia de Reação física dentro da Facecam.
    """

    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.cache_dir = self.data_dir / "cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cascades: List[Tuple[str, cv2.CascadeClassifier]] = []
        for name in [
            "haarcascade_frontalface_default.xml",
            "haarcascade_frontalface_alt2.xml",
            "haarcascade_profileface.xml",
        ]:
            p = getattr(cv2.data, "haarcascades", "") + name
            if os.path.exists(p):
                c = cv2.CascadeClassifier(p)
                if not c.empty():
                    self.cascades.append((name, c))

    def _detect_faces_multiscale(self, gray: np.ndarray, clahe_gray: np.ndarray) -> List[Tuple[int, int, int, int]]:
        found = []
        h, w = gray.shape[:2]
        min_sz = max(24, int(min(w, h) * 0.12))
        max_sz = int(min(w, h) * 0.85)

        for img in [clahe_gray, gray]:
            for name, c in self.cascades:
                dets = c.detectMultiScale(img, scaleFactor=1.12, minNeighbors=4, minSize=(min_sz, min_sz), maxSize=(max_sz, max_sz))
                for (fx, fy, fw, fh) in dets:
                    found.append((int(fx), int(fy), int(fw), int(fh)))
                if "profile" in name:
                    flipped = cv2.flip(img, 1)
                    dets_r = c.detectMultiScale(flipped, scaleFactor=1.12, minNeighbors=4, minSize=(min_sz, min_sz), maxSize=(max_sz, max_sz))
                    for (fx, fy, fw, fh) in dets_r:
                        rx = w - fx - fw
                        found.append((int(rx), int(fy), int(fw), int(fh)))
            if found:
                break
        return found

    def analyze(
        self,
        video_path: str,
        video_hash: str,
        detect_facecam: bool = True,
        on_progress: Callable[[float, str], None] = lambda p, m: None,
    ) -> Tuple[Dict[str, Any], Optional[Dict[str, float]]]:
        on_progress(60.0, "Iniciando análise visual OpenCV em 100% do vídeo (Motion + Reação Facecam)...")

        if not os.path.exists(video_path):
            return self._default_motion_map(30.0), None

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return self._default_motion_map(30.0), None

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 0 or fps > 240:
            fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)

        total_dur = max(10.0, total_frames / fps) if total_frames > 0 else 60.0
        max_samples = 400
        window_sec = max(0.5, round(total_dur / float(max_samples), 2))
        step_frames = max(1, int(round(fps * window_sec)))

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        prev_gray_small = None
        frame_diffs = []
        corner_face_votes: Dict[str, List[Tuple[float, float, float, float]]] = {
            "top_right": [],
            "top_left": [],
            "bottom_right": [],
            "bottom_left": [],
        }

        # Definição das ROIs de cantos para webcams
        cw_start = int(orig_w * 0.58)
        cw_left_end = int(orig_w * 0.42)
        ch_top_end = int(orig_h * 0.48)
        ch_bot_start = int(orig_h * 0.52)

        corners_meta = {
            "top_right": (cw_start, 0, orig_w, ch_top_end),
            "top_left": (0, 0, cw_left_end, ch_top_end),
            "bottom_right": (cw_start, ch_bot_start, orig_w, orig_h),
            "bottom_left": (0, ch_bot_start, cw_left_end, orig_h),
        }

        frame_idx = 0
        sample_count = 0

        while sample_count < max_samples:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            small = cv2.resize(frame, (320, 180))
            gray_small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            t_sec = round(frame_idx / fps, 2)

            if prev_gray_small is not None:
                diff = cv2.absdiff(gray_small, prev_gray_small)
                frame_diffs.append((t_sec, diff))
            else:
                frame_diffs.append((0.0, None))

            prev_gray_small = gray_small

            # A cada 6 amostras (~3s-5s de intervalo), inspeciona os 4 cantos em busca de webcam ativa
            if detect_facecam and sample_count % 6 == 0:
                for c_name, (x1, y1, x2, y2) in corners_meta.items():
                    c_patch = frame[y1:y2, x1:x2]
                    if c_patch.size == 0:
                        continue
                    c_gray = cv2.cvtColor(c_patch, cv2.COLOR_BGR2GRAY)
                    c_eq = clahe.apply(c_gray)
                    dets = self._detect_faces_multiscale(c_gray, c_eq)
                    for (fx, fy, fw, fh) in dets:
                        abs_cx = x1 + fx + (fw * 0.5)
                        abs_cy = y1 + fy + (fh * 0.5)
                        box_w = min(orig_w * 0.32, max(orig_w * 0.18, fw * 2.1))
                        box_h = box_w * 0.72
                        box_x = max(0.0, min(orig_w - box_w, abs_cx - (box_w * 0.5)))
                        box_y = max(0.0, min(orig_h - box_h, abs_cy - (box_h * 0.44)))
                        corner_face_votes[c_name].append((box_x, box_y, box_w, box_h))

            frame_idx += step_frames
            sample_count += 1
            if total_frames > 0 and frame_idx >= total_frames:
                break

        cap.release()

        # Determina a FacecamBox ótima com base no canto mais votado
        facecam_box = None
        cam_roi_small = None

        best_corner = max(corner_face_votes.keys(), key=lambda k: len(corner_face_votes[k]))
        votes = corner_face_votes[best_corner]

        if len(votes) >= 2:
            arr = np.array(votes, dtype=np.float64)
            med = np.median(arr, axis=0)
            facecam_box = {
                "x": round(float(med[0]) / max(1.0, float(orig_w)), 4),
                "y": round(float(med[1]) / max(1.0, float(orig_h)), 4),
                "width": round(float(med[2]) / max(1.0, float(orig_w)), 4),
                "height": round(float(med[3]) / max(1.0, float(orig_h)), 4),
            }
            sx1 = max(0, min(310, int(facecam_box["x"] * 320)))
            sy1 = max(0, min(170, int(facecam_box["y"] * 180)))
            sx2 = max(sx1 + 10, min(320, int((facecam_box["x"] + facecam_box["width"]) * 320)))
            sy2 = max(sy1 + 10, min(180, int((facecam_box["y"] + facecam_box["height"]) * 180)))
            cam_roi_small = (sx1, sy1, sx2, sy2)

        raw_motions = []
        for t_sec, diff in frame_diffs:
            if diff is None:
                raw_motions.append((t_sec, 0.1))
                continue
            screen_score = float(np.mean(diff)) / 255.0
            if cam_roi_small is not None:
                x1, y1, x2, y2 = cam_roi_small
                cam_patch = diff[y1:y2, x1:x2]
                cam_score = float(np.mean(cam_patch)) / 255.0 if cam_patch.size > 0 else screen_score
                combined = (screen_score * 0.55) + (cam_score * 0.45)
            else:
                combined = screen_score
            raw_motions.append((t_sec, combined))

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

        on_progress(70.0, f"Análise OpenCV concluída ({len(points)} janelas, Facecam: {'detectada' if facecam_box else 'não detectada'})!")
        return motion_map, facecam_box

    def _default_motion_map(self, dur: float) -> Dict[str, Any]:
        pts = [{"time": round(i * 0.5, 2), "motion": 0.45} for i in range(int(dur * 2))]
        return {
            "window_sec": 0.5,
            "max_motion": 0.45,
            "mean_motion": 0.45,
            "points": pts,
        }
