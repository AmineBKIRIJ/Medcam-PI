"""MedCam-Pi — Script principal."""
import argparse
import os
import sys
import time
from config import FLASK_HOST, FLASK_PORT, MODALITIES
from acquisition import init_database, load_image, validate_image
from preprocessing import preprocess
from pipeline import CascadePipeline


def run_server():
    """Lance l'interface web Flask."""
    init_database()
    from app import app
    print(f"\n🏥 MedCam-Pi — Interface disponible sur http://{FLASK_HOST}:{FLASK_PORT}")
    print("⚠️  Outil d'aide à la décision uniquement.\n")
    app.run(host=FLASK_HOST, port=FLASK_PORT, debug=False)


def run_analysis(image_path, modality, patient_id="anonymous"):
    """Analyse une image en ligne de commande."""
    init_database()
    print(f"\n🔬 Analyse : {image_path}")
    print(f"   Modalité : {modality}")

    image, metadata = load_image(image_path)
    validate_image(image)

    img_seg = preprocess(image, modality, target="segmentation")
    img_cls = preprocess(image, modality, target="classification")

    pipeline = CascadePipeline(modality)
    results = pipeline.run(img_seg, img_cls, metadata, compute_gradcam_flag=True)

    # Affichage résultats
    print(f"\n{'='*50}")
    print(f"  RÉSULTATS")
    print(f"{'='*50}")
    print(f"  Classification : {results['classification']['class']}")
    print(f"  Confiance      : {results['classification']['confidence']*100:.1f}%")
    print(f"  Incertitude    : {results['classification'].get('uncertainty', 0)*100:.1f}%")
    print(f"  Risque         : {results['risk']['risk_level']}/5 — {results['risk']['risk_label']}")
    m = results['measurements']
    print(f"  Diamètre max   : {m['diameter_max_mm']:.2f} mm")
    print(f"  Volume         : {m['volume_mm3']:.2f} mm³")
    print(f"  Latence totale : {results['timings']['total_ms']:.1f} ms")
    print(f"{'='*50}\n")

    return results


def run_benchmark():
    """Benchmark des performances sur Raspberry Pi 5."""
    import numpy as np
    print("\n⏱️  Benchmark MedCam-Pi")
    print("-" * 40)

    dummy_img = np.random.rand(256, 256, 3).astype(np.float32)
    metadata = {"pixel_spacing": [1.0, 1.0], "slice_thickness": 1.0}

    for modality in MODALITIES:
        pipeline = CascadePipeline(modality)
        times = []
        for _ in range(10):
            t = time.time()
            pipeline.run(dummy_img, dummy_img, metadata)
            times.append((time.time() - t) * 1000)
        print(f"  {modality:<15} : {np.mean(times):.1f} ms (±{np.std(times):.1f})")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MedCam-Pi — Système CAD embarqué")
    subparsers = parser.add_subparsers(dest="command")

    # Serveur web
    subparsers.add_parser("serve", help="Lancer l'interface web")

    # Analyse CLI
    analyze_parser = subparsers.add_parser("analyze", help="Analyser une image")
    analyze_parser.add_argument("image", help="Chemin de l'image")
    analyze_parser.add_argument("--modality", choices=MODALITIES, default="brain_mri")
    analyze_parser.add_argument("--patient_id", default="anonymous")

    # Benchmark
    subparsers.add_parser("benchmark", help="Benchmark des performances")

    args = parser.parse_args()

    if args.command == "serve":
        run_server()
    elif args.command == "analyze":
        run_analysis(args.image, args.modality, args.patient_id)
    elif args.command == "benchmark":
        run_benchmark()
    else:
        parser.print_help()
