"""
Demo de calibration sans interface graphique.
Utilise un flux vidéo (webcam ou webcam virtuelle) pour calibrer le modèle.
"""
import argparse
import copy
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

from eyetrax.calibration.common import compute_grid_points
from eyetrax.gaze import GazeEstimator
from eyetrax.utils.screen import get_screen_size

# --- Contrôle qualité de la calibration -------------------------------------------------------
# Erreur médiane (en fraction de la largeur d'écran) mesurée par validation croisée sur les vidéos
# de calibration : on entraîne sur les 60 % premières images utiles de chaque point et on teste sur
# les 40 % restantes. Seuils calés sur 12 sessions réelles : <= 8 % (~150 px sur 1920) donne une
# lecture exploitable, >= 12 % (~230 px) une lecture inexploitable (lignes de 105 px d'écart).
QUALITY_OK = 0.08
QUALITY_BAD = 0.12
MIN_FRAMES_PER_POINT = 6


def assess_calibration(gaze_estimator, feats, targs, stats, screen_size):
    """Retourne un dict de qualité (verdict ok / warn / bad + raisons) pour la calibration."""
    sw, sh = screen_size
    X = np.array(feats)
    Y = np.array(targs, dtype=float)
    reasons = []
    report = {"screen": [sw, sh], "points": stats}

    low = [s["point"] for s in stats if s["used"] < MIN_FRAMES_PER_POINT]
    if low:
        reasons.append(f"Trop peu d'images exploitables aux points {low} (visage non détecté ou yeux fermés).")

    err_med = err_p90 = None
    if len(X) >= 20:
        keys = [tuple(t) for t in Y.tolist()]
        train = np.zeros(len(X), dtype=bool)
        for key in set(keys):
            idx = [i for i, k in enumerate(keys) if k == key]
            train[idx[: max(1, int(len(idx) * 0.6))]] = True
        if (~train).sum() > 0:
            model = copy.deepcopy(gaze_estimator.model)
            model.train(X[train], Y[train])
            err = np.hypot(*(model.predict(X[~train]) - Y[~train]).T)
            err_med, err_p90 = float(np.median(err)), float(np.percentile(err, 90))

    if err_med is None:
        verdict = "bad"
        reasons.append("Calibration impossible à évaluer : pas assez d'images exploitables.")
    else:
        rel = err_med / sw
        report.update(error_median_px=round(err_med), error_p90_px=round(err_p90), error_median_rel=round(rel, 3))
        if rel >= QUALITY_BAD:
            verdict = "bad"
            reasons.append(f"Erreur de calibration élevée ({err_med:.0f} px, {rel:.0%} de la largeur d'écran) : "
                           "les points de regard ne pourront pas être rattachés aux bonnes lignes.")
        elif rel > QUALITY_OK:
            verdict = "warn"
            reasons.append(f"Erreur de calibration moyenne ({err_med:.0f} px, {rel:.0%} de la largeur d'écran).")
        else:
            verdict = "ok"
    if low and verdict == "ok":
        verdict = "warn"
    report.update(verdict=verdict, reasons=reasons)
    return report


def write_quality(report, video_prefix):
    """Écrit records/<id>/quality_calibration.json (id = nom du dossier des vidéos)."""
    try:
        reading_id = os.path.basename(os.path.dirname(video_prefix))
        out_dir = os.path.join("records", reading_id)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "quality_calibration.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)
    except Exception as e:  # le contrôle qualité ne doit jamais faire échouer la calibration
        print("Impossible d'écrire le rapport de qualité :", e)


def     run_headless_calibration(
        gaze_estimator,
        calibration_points: str = "9p",
        capture_duration: float = 2.0,
        screen_size: tuple = None,
        video_paths: list = None,
):
    """
    Effectue une calibration sans interface graphique.

    Args:
        gaze_estimator: Instance de GazeEstimator
        calibration_points: Type de calibration ("9p", "5p", "center")
        capture_duration: Durée de capture par point (secondes)
        screen_size: Tuple (width, height) de la résolution d'écran
        video_paths: Liste des chemins vers les vidéos de calibration
    """
    sw, sh = get_screen_size() if screen_size is None else screen_size

    # Définir les points de calibration
    if calibration_points == "9p":
        order = [
            (1, 1), (0, 0), (2, 0), (0, 2), (2, 2),
            (1, 0), (0, 1), (2, 1), (1, 2),
        ]
    elif calibration_points == "5p":
        order = [(1, 1), (0, 0), (2, 0), (2, 2), (0, 2)]
    elif calibration_points == "center":
        order = [(1, 1)]  # Point central uniquement
    else:
        raise ValueError(f"Type de calibration inconnu: {calibration_points}")

    pts = compute_grid_points(order, sw, sh)

    res = analyze_from_videos(gaze_estimator, video_paths, pts)
    if res is None:
        return
    feats, targs, stats = res
    if feats:
        gaze_estimator.train(np.array(feats), np.array(targs))
        return assess_calibration(gaze_estimator, feats, targs, stats, (sw, sh))

    return None


def maint():
    parser = argparse.ArgumentParser(
        description="Calibration headless pour EyeTrax via webcam virtuelle"
    )
    parser.add_argument(
        "--video-prefix",
        type=str,
        help="Préfixe du chemin des vidéos (ex: 'uploads/bidule/video' pour video0.webm, video1.webm, ...)"
    )
    parser.add_argument(
        "--calibration",
        choices=["9p", "5p", "center"],
        default="9p",
        help="Type de calibration: 9 points, 5 points, ou centre uniquement"
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=2.0,
        help="Durée de capture par point (secondes)"
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1920,
        help="Largeur de l'écran"
    )
    parser.add_argument(
        "--height",
        type=int,
        default=1080,
        help="Hauteur de l'écran"
    )

    parser.add_argument(
        "--model",
        type=str,
        help="['elastic_net', 'linear_svr', 'ridge', 'svr', 'tiny_mlp']"
    )

    args = parser.parse_args()

    # Construire la liste des chemins vidéo
    num_videos = 9 if args.calibration == "9p" else (5 if args.calibration == "5p" else 1)
    video_paths = [f"{args.video_prefix}{i}.webm" for i in range(num_videos)]

    print(f"Chemins des vidéos générés:")
    for i, path in enumerate(video_paths):
        print(f"  Video {i}: {path}")

    if (args.model == "none"):
        print("Aucun modèle spécifié, utilisation du modèle par défaut.")
        gaze_estimator = GazeEstimator()
    else:
        print("Modèle spécifié:", args.model)
        gaze_estimator = GazeEstimator(model_name=args.model)

    screen_size = (args.width, args.height)

    quality = run_headless_calibration(
        gaze_estimator,
        calibration_points=args.calibration,
        capture_duration=args.duration,
        video_paths=video_paths,
        screen_size=screen_size
    )

    if quality:
        write_quality(quality, args.video_prefix)
        print(f"QUALITE_CALIBRATION: {quality['verdict']} (erreur médiane {quality.get('error_median_px', '?')} px)")
        for r in quality["reasons"]:
            print("  -", r)
        output_file = f"gaze_model.pkl"
        gaze_estimator.save_model(output_file)
        print(f"Modèle sauvegardé: {output_file}")
    else:
        print("Calibration échouée. Aucun modèle sauvegardé.")

def analyze_from_videos(
        gaze_estimator,
        video_paths: list,
        pts,
        skip_frames: int = 30,
):
    """
    Analyze gaze from 5 videos (one per calibration point) without GUI.

    Args:
        gaze_estimator: The gaze estimator object
        video_paths: List of 5 video file paths
        pts: List of 5 calibration points [(x, y), ...]
        skip_frames: Number of initial frames to ignore per video

    Returns:
        Tuple of (features, targets) or None if error
    """
    if len(video_paths) != len(pts):
        raise ValueError(f"Number of videos ({len(video_paths)}) must match number of points ({len(pts)})")

    feats, targs, stats = [], [], []

    for point_index, (video_path, (x, y)) in enumerate(zip(video_paths, pts)):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error: Could not open video {video_path}")
            cap.release()
            return None

        # Skip initial frames
        for _ in range(skip_frames):
            cap.read()

        # Process remaining frames
        total = no_face = blinks = used = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            total += 1
            ft, blink = gaze_estimator.extract_features(frame)
            if ft is None:
                no_face += 1
            elif blink:
                blinks += 1
            else:
                feats.append(ft)
                targs.append([x, y])
                used += 1

        cap.release()
        stats.append({"point": point_index, "frames": total, "no_face": no_face, "blinks": blinks, "used": used})

    return feats, targs, stats


if __name__ == "__main__":
    maint()