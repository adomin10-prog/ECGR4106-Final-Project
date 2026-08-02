#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_DIR="${HOME}/LaSBiRD-Pi"
VENV_DIR="${PROJECT_DIR}/.venv"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "============================================================"
echo "LaSBiRD Raspberry Pi CPU Setup"
echo "============================================================"

ARCH="$(uname -m)"

if [[ "${ARCH}" != "aarch64" ]]; then
    echo "ERROR: This setup requires 64-bit Raspberry Pi OS."
    echo "Detected architecture: ${ARCH}"
    echo "Expected: aarch64"
    exit 1
fi

echo "Architecture: ${ARCH}"
echo "Project folder: ${PROJECT_DIR}"
echo

echo "[1/7] Updating package lists..."
sudo apt update

echo
echo "[2/7] Installing system packages..."
sudo apt install -y \
    python3-full \
    python3-venv \
    python3-pip \
    python3-numpy \
    python3-pil \
    python3-opencv \
    libopenblas0 \
    libgomp1 \
    v4l-utils

echo
echo "[3/7] Creating project folder..."
mkdir -p "${PROJECT_DIR}"

find_source_file() {
    local filename="$1"
    local candidate=""

    for candidate in \
        "${SCRIPT_DIR}/${filename}" \
        "$(pwd)/${filename}" \
        "${HOME}/Downloads/${filename}" \
        "${HOME}/${filename}"
    do
        if [[ -f "${candidate}" ]]; then
            printf '%s\n' "${candidate}"
            return 0
        fi
    done

    if [[ -d "${HOME}/Downloads" ]]; then
        candidate="$(
            find "${HOME}/Downloads" \
                -maxdepth 4 \
                -type f \
                -name "${filename}" \
                -print \
                -quit 2>/dev/null || true
        )"

        if [[ -n "${candidate}" ]]; then
            printf '%s\n' "${candidate}"
            return 0
        fi
    fi

    return 1
}

copy_project_file() {
    local filename="$1"
    local destination="${PROJECT_DIR}/${filename}"
    local source=""

    if [[ -f "${destination}" ]]; then
        echo "${filename} is already in the project folder."
        return 0
    fi

    if source="$(find_source_file "${filename}")"; then
        cp "${source}" "${destination}"
        echo "Copied ${filename} from ${source}"
    else
        echo "WARNING: ${filename} was not found."
    fi
}

copy_project_file "swin_t.onnx"
copy_project_file "labels.json"

echo
echo "[4/7] Creating the Python virtual environment..."

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    rm -rf "${VENV_DIR}"
    python3 -m venv --system-site-packages "${VENV_DIR}"
fi

"${VENV_DIR}/bin/python" -m pip install --upgrade pip
"${VENV_DIR}/bin/python" -m pip install --upgrade onnxruntime

echo
echo "[5/7] Creating inference.py..."

cat > "${PROJECT_DIR}/inference.py" <<'PYTHON'
#!/usr/bin/env python3

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image


MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32,
).reshape(1, 1, 3)

STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32,
).reshape(1, 1, 3)


def load_labels(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8") as file:
        labels = json.load(file)

    if isinstance(labels, list):
        return [str(label) for label in labels]

    if isinstance(labels, dict):
        numeric_keys = all(str(key).isdigit() for key in labels)

        if numeric_keys:
            return [
                str(labels[str(index)])
                for index in range(len(labels))
            ]

        return [
            str(labels[key])
            for key in sorted(labels)
        ]

    raise TypeError(
        "labels.json must contain a list or dictionary."
    )


def resize_center_crop(
    image: Image.Image,
    crop_size: int = 224,
) -> Image.Image:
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

    array = np.asarray(
        image,
        dtype=np.float32,
    ) / 255.0

    array = (array - MEAN) / STD
    array = np.transpose(array, (2, 0, 1))
    array = np.expand_dims(array, axis=0)

    return array.astype(np.float32)


def softmax(logits: np.ndarray) -> np.ndarray:
    logits = logits - np.max(logits)
    exponentials = np.exp(logits)
    return exponentials / np.sum(exponentials)


def create_session(
    model_path: Path,
    threads: int,
) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    return ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def classify_image(
    session: ort.InferenceSession,
    labels: list[str],
    image: Image.Image,
    top_k: int,
):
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

    top_k = min(top_k, len(probabilities))
    top_indices = np.argsort(
        probabilities
    )[-top_k:][::-1]

    results = []

    for index in top_indices:
        class_index = int(index)

        label = (
            labels[class_index]
            if class_index < len(labels)
            else str(class_index)
        )

        results.append(
            {
                "index": class_index,
                "label": label,
                "probability": float(
                    probabilities[class_index]
                ),
            }
        )

    return results, elapsed


def print_results(results, elapsed: float) -> None:
    print(f"Inference time: {elapsed:.3f} seconds")

    for rank, result in enumerate(results, start=1):
        print(
            f"{rank}. {result['label']} "
            f"({result['probability'] * 100:.2f}%)"
        )


def run_image_mode(
    args,
    session: ort.InferenceSession,
    labels: list[str],
) -> None:
    with Image.open(args.image) as image:
        results, elapsed = classify_image(
            session,
            labels,
            image,
            args.top_k,
        )

    print_results(results, elapsed)


def run_camera_mode(
    args,
    session: ort.InferenceSession,
    labels: list[str],
) -> None:
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError(
            "Camera mode requires OpenCV."
        ) from error

    camera = cv2.VideoCapture(args.camera)

    if not camera.isOpened():
        raise RuntimeError(
            f"Could not open camera index {args.camera}."
        )

    print(
        "Press SPACE to classify the current frame. "
        "Press Q to quit."
    )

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
                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB,
                )

                image = Image.fromarray(rgb_frame)

                results, elapsed = classify_image(
                    session,
                    labels,
                    image,
                    args.top_k,
                )

                print()
                print_results(results, elapsed)

    finally:
        camera.release()
        cv2.destroyAllWindows()


def parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Run LaSBiRD Swin-T ONNX inference "
            "on Raspberry Pi."
        )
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

    input_group = parser.add_mutually_exclusive_group(
        required=True
    )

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


def main() -> None:
    args = parse_arguments()

    if not args.model.exists():
        raise FileNotFoundError(
            f"Model not found: {args.model}"
        )

    if not args.labels.exists():
        raise FileNotFoundError(
            f"Labels not found: {args.labels}"
        )

    if (
        args.image is not None
        and not args.image.exists()
    ):
        raise FileNotFoundError(
            f"Image not found: {args.image}"
        )

    labels = load_labels(args.labels)

    print("Loading ONNX model...")
    session = create_session(
        args.model,
        args.threads,
    )

    output_size = session.get_outputs()[0].shape[-1]

    if (
        isinstance(output_size, int)
        and output_size != len(labels)
    ):
        raise RuntimeError(
            f"Model outputs {output_size} classes, "
            f"but labels.json contains "
            f"{len(labels)} labels."
        )

    if args.image is not None:
        run_image_mode(args, session, labels)
    else:
        run_camera_mode(args, session, labels)


if __name__ == "__main__":
    main()
PYTHON

chmod +x "${PROJECT_DIR}/inference.py"

echo
echo "[6/7] Creating launcher scripts..."

cat > "${PROJECT_DIR}/run_image.sh" <<'RUNIMAGE'
#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_DIR="${HOME}/LaSBiRD-Pi"

if [[ $# -ne 1 ]]; then
    echo "Usage: $0 /path/to/bird_image.jpg"
    exit 1
fi

cd "${PROJECT_DIR}"
exec "${PROJECT_DIR}/.venv/bin/python" \
    "${PROJECT_DIR}/inference.py" \
    --image "$1"
RUNIMAGE

cat > "${PROJECT_DIR}/run_camera.sh" <<'RUNCAMERA'
#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_DIR="${HOME}/LaSBiRD-Pi"
CAMERA_INDEX="${1:-0}"

cd "${PROJECT_DIR}"
exec "${PROJECT_DIR}/.venv/bin/python" \
    "${PROJECT_DIR}/inference.py" \
    --camera "${CAMERA_INDEX}"
RUNCAMERA

chmod +x \
    "${PROJECT_DIR}/run_image.sh" \
    "${PROJECT_DIR}/run_camera.sh"

echo
echo "[7/7] Verifying installation..."

"${VENV_DIR}/bin/python" - <<'VERIFY'
import platform
import numpy
import onnxruntime
from PIL import Image

print("Python architecture:", platform.machine())
print("NumPy:", numpy.__version__)
print("ONNX Runtime:", onnxruntime.__version__)
print(
    "Execution providers:",
    onnxruntime.get_available_providers(),
)
print("Pillow:", Image.__version__)
VERIFY

echo
echo "============================================================"
echo "SETUP COMPLETE"
echo "============================================================"
echo
echo "Project folder:"
echo "  ${PROJECT_DIR}"
echo

if [[ -f "${PROJECT_DIR}/swin_t.onnx" ]]; then
    echo "Model found:"
    echo "  ${PROJECT_DIR}/swin_t.onnx"
else
    echo "MODEL STILL NEEDED:"
    echo "  Copy swin_t.onnx into ${PROJECT_DIR}"
fi

if [[ -f "${PROJECT_DIR}/labels.json" ]]; then
    echo "Labels found:"
    echo "  ${PROJECT_DIR}/labels.json"
else
    echo "LABELS STILL NEEDED:"
    echo "  Copy labels.json into ${PROJECT_DIR}"
fi

echo
echo "Run an image:"
echo "  ${PROJECT_DIR}/run_image.sh /path/to/bird.jpg"
echo
echo "Run a USB camera:"
echo "  ${PROJECT_DIR}/run_camera.sh 0"
echo
echo "List cameras:"
echo "  v4l2-ctl --list-devices"
echo
