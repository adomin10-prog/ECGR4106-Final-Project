#!/usr/bin/env python3

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image


MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


def load_labels(path: Path):
    with path.open("r", encoding="utf-8") as file:
        labels = json.load(file)

    if isinstance(labels, list):
        return labels

    if isinstance(labels, dict):
        try:
            return [labels[str(index)] for index in range(len(labels))]
        except KeyError:
            return [labels[key] for key in sorted(labels)]

    raise TypeError("labels.json must contain a list or dictionary.")


def resize_center_crop(image: Image.Image, crop_size: int = 224) -> Image.Image:
    width, height = image.size
    scale = 256.0 / min(width, height)

    resized_width = round(width * scale)
    resized_height = round(height * scale)

    image = image.resize(
        (resized_width, resized_height),
        Image.Resampling.BILINEAR,
    )

    left = (resized_width - crop_size) // 2
    top = (resized_height - crop_size) // 2

    return image.crop(
        (
            left,
            top,
            left + crop_size,
            top + crop_size,
        )
    )


def preprocess(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB")
    image = resize_center_crop(image)

    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - MEAN) / STD
    array = np.transpose(array, (2, 0, 1))
    array = np.expand_dims(array, axis=0)

    return array.astype(np.float32)


def softmax(logits: np.ndarray) -> np.ndarray:
    logits = logits - np.max(logits)
    exponentials = np.exp(logits)
    return exponentials / np.sum(exponentials)


def create_session(model_path: Path, threads: int):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    return ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def classify_image(session, labels, image: Image.Image, top_k: int):
    input_name = session.get_inputs()[0].name
    tensor = preprocess(image)

    start_time = time.perf_counter()

    output = session.run(
        None,
        {input_name: tensor},
    )[0]

    elapsed = time.perf_counter() - start_time

    logits = np.asarray(output)[0]
    probabilities = softmax(logits)
    top_indices = np.argsort(probabilities)[-top_k:][::-1]

    results = [
        {
            "index": int(index),
            "label": labels[index] if index < len(labels) else str(index),
            "probability": float(probabilities[index]),
        }
        for index in top_indices
    ]

    return results, elapsed


def run_image_mode(args, session, labels):
    image = Image.open(args.image)
    results, elapsed = classify_image(
        session,
        labels,
        image,
        args.top_k,
    )

    print(f"Inference time: {elapsed:.3f} seconds")

    for rank, result in enumerate(results, start=1):
        print(
            f"{rank}. {result['label']} "
            f"({result['probability'] * 100:.2f}%)"
        )


def run_camera_mode(args, session, labels):
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError(
            "Camera mode requires OpenCV. Install it with: "
            "pip install opencv-python-headless"
        ) from error

    camera = cv2.VideoCapture(args.camera)

    if not camera.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}.")

    print("Press q to quit and space to classify the current frame.")

    try:
        while True:
            success, frame = camera.read()

            if not success:
                print("Camera frame capture failed.")
                break

            cv2.imshow("LaSBiRD Camera", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord(" "):
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(rgb_frame)

                results, elapsed = classify_image(
                    session,
                    labels,
                    image,
                    args.top_k,
                )

                print(f"\nInference time: {elapsed:.3f} seconds")

                for rank, result in enumerate(results, start=1):
                    print(
                        f"{rank}. {result['label']} "
                        f"({result['probability'] * 100:.2f}%)"
                    )

    finally:
        camera.release()
        cv2.destroyAllWindows()


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Run LaSBiRD Swin-T ONNX inference on Raspberry Pi."
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=Path("swin_t.onnx"),
    )

    parser.add_argument(
        "--labels",
        type=Path,
        default=Path("labels.json"),
    )

    input_group = parser.add_mutually_exclusive_group(required=True)

    input_group.add_argument(
        "--image",
        type=Path,
        help="Path to an image file.",
    )

    input_group.add_argument(
        "--camera",
        type=int,
        help="USB camera index, usually 0.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=4,
    )

    return parser.parse_args()


def main():
    args = parse_arguments()

    if not args.model.exists():
        raise FileNotFoundError(f"Model not found: {args.model}")

    if not args.labels.exists():
        raise FileNotFoundError(f"Labels not found: {args.labels}")

    if args.image is not None and not args.image.exists():
        raise FileNotFoundError(f"Image not found: {args.image}")

    labels = load_labels(args.labels)
    session = create_session(args.model, args.threads)

    output_size = session.get_outputs()[0].shape[-1]

    if isinstance(output_size, int) and output_size != len(labels):
        raise RuntimeError(
            f"Model outputs {output_size} classes, "
            f"but labels.json contains {len(labels)} labels."
        )

    if args.image is not None:
        run_image_mode(args, session, labels)
    else:
        run_camera_mode(args, session, labels)


if __name__ == "__main__":
    main()
