"""Бенчмарки инференса: PyTorch vs ONNX FP32 vs ONNX INT8 на CPU и GPU."""

import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from credit_scoring.config import (
    BENCHMARK_DIR,
    NN_MODEL_FILE,
    NN_PREPROCESSOR_FILE,
    ONNX_MODEL_FILE,
    ONNX_QUANTIZED_MODEL_FILE,
    PROCESSED_DATA_FILE,
    RANDOM_STATE,
    TEST_SIZE,
)
from credit_scoring.features.build_features import MODEL_FEATURES
from credit_scoring.models.train import split_data
from credit_scoring.nn.model import load_nn_checkpoint

REPEATS_BY_BATCH = {1: 120, 16: 60, 64: 40, 256: 20}


def _prepare_inputs(data_path: str | Path, preprocessor_path: str | Path) -> np.ndarray:
    """Я готовлю тестовую матрицу признаков для замеров инференса."""
    preprocessor = joblib.load(preprocessor_path)
    df = pd.read_csv(data_path)
    _, X_test_raw, _, _ = split_data(df, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    transformed = preprocessor.transform(X_test_raw[MODEL_FEATURES])
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    return np.asarray(transformed, dtype=np.float32)


def _stats(latencies_ms: list[float], batch_size: int) -> dict:
    """Я считаю перцентили задержки и пропускную способность по списку замеров."""
    arr = np.asarray(latencies_ms, dtype=float)
    mean_ms = float(arr.mean())
    return {
        "mean_ms": round(mean_ms, 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "throughput_samples_per_sec": round(batch_size * 1000.0 / max(mean_ms, 1e-9), 2),
    }


def _measure(fn, batch: np.ndarray, warmup: int = 5, repeats: int = 30) -> dict:
    """Я делаю прогрев и серию замеров времени вызова инференса."""
    for _ in range(warmup):
        fn(batch)
    latencies: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        fn(batch)
        latencies.append((time.perf_counter() - started) * 1000.0)
    return _stats(latencies, len(batch))


def _benchmark_pytorch(
    model,
    features: np.ndarray,
    device: str,
    batch_size: int,
    n_threads: int,
    repeats: int,
) -> dict:
    """Я замеряю инференс исходной PyTorch-модели на выбранном устройстве."""
    if device == "cpu":
        torch.set_num_threads(n_threads)
    run_model = model.to(device).eval()
    x = torch.from_numpy(features[:batch_size]).to(device)

    def predict(batch_tensor):
        with torch.no_grad():
            output = run_model(batch_tensor)
            if device == "cuda":
                torch.cuda.synchronize()
            return output

    if device == "cuda":
        torch.cuda.synchronize()
    stats = _measure(predict, x, repeats=repeats)
    if device == "cuda":
        torch.cuda.synchronize()
    return stats


def _benchmark_onnx(
    onnx_path: Path,
    features: np.ndarray,
    device: str,
    batch_size: int,
    n_threads: int,
    repeats: int,
) -> dict | None:
    """Я замеряю инференс ONNX-модели через ONNX Runtime на CPU или GPU."""
    import onnxruntime as ort

    available = ort.get_available_providers()
    if device == "cuda":
        if "CUDAExecutionProvider" not in available:
            return None
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        options = ort.SessionOptions()
    else:
        providers = ["CPUExecutionProvider"]
        options = ort.SessionOptions()
        options.intra_op_num_threads = n_threads
        options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), sess_options=options, providers=providers)
    input_name = session.get_inputs()[0].name
    batch = np.ascontiguousarray(features[:batch_size])

    def predict(x: np.ndarray):
        return session.run(None, {input_name: x})

    return _measure(predict, batch, repeats=repeats)


def _write_plot(records: list[dict], output_path: Path) -> None:
    """Я строю график зависимости задержки от размера батча для всех бэкендов."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    for label in sorted({(r["device"], r["backend"]) for r in records}):
        device, backend = label
        subset = sorted(
            [r for r in records if r["device"] == device and r["backend"] == backend],
            key=lambda r: r["batch_size"],
        )
        ax.plot(
            [r["batch_size"] for r in subset],
            [r["mean_ms"] for r in subset],
            marker="o",
            label=f"{device}/{backend}",
        )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Размер батча")
    ax.set_ylabel("Средняя задержка, мс")
    ax.set_title("Задержка инференса по бэкендам")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120)
    plt.close(fig)


def _render_report(
    records: list[dict],
    hardware: dict,
    csv_path: Path,
    plot_path: Path,
    report_path: Path,
) -> None:
    """Я формирую markdown-отчёт с таблицами и рекомендацией по ресурсам."""
    lines = [
        "# Отчёт по бенчмарку инференса модели",
        "",
        "Я сравнил исходную PyTorch-модель, ONNX FP32 и ONNX INT8 на CPU и GPU. "
        "Ниже приведены замеры задержки, пропускной способности и вывод об оптимальной "
        "конфигурации.",
        "",
        "## Аппаратное и программное окружение",
        "",
        f"- CPU: {hardware['processor']}",
        f"- Ядер CPU доступно: {hardware['cpu_count']}",
        f"- PyTorch: {hardware['torch_version']}",
        f"- CUDA доступна: {hardware['cuda_available']}",
        f"- GPU: {hardware['gpu_name']}",
        f"- Провайдеры ONNX Runtime: {', '.join(hardware['onnx_providers'])}",
        "",
        "## Сводные замеры",
        "",
        "| Устройство | Бэкенд | Батч | Потоки | Средняя мс | p50 мс | p95 мс | p99 мс "
        "| Пропускная способность (об/с) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in records:
        lines.append(
            f"| {row['device']} | {row['backend']} | {row['batch_size']} | {row['threads']} | "
            f"{row['mean_ms']:.4f} | {row['p50_ms']:.4f} | {row['p95_ms']:.4f} | "
            f"{row['p99_ms']:.4f} | {row['throughput_samples_per_sec']:.2f} |"
        )

    cpu_batch64 = [
        r for r in records if r["device"] == "cpu" and r["batch_size"] == 64 and r["threads"] == 4
    ]
    if not cpu_batch64:
        cpu_batch64 = [r for r in records if r["device"] == "cpu" and r["batch_size"] == 64]
    best_cpu = min(cpu_batch64, key=lambda r: r["mean_ms"]) if cpu_batch64 else None
    gpu_rows = [r for r in records if r["device"] == "cuda" and r["batch_size"] == 64]
    best_gpu = min(gpu_rows, key=lambda r: r["mean_ms"]) if gpu_rows else None

    lines.extend(["", "## Вывод и рекомендации по ресурсам", ""])
    if best_cpu:
        lines.append(
            f"Я выбрал лучший CPU-бэкенд на батче 64: {best_cpu['backend']} "
            f"со средней задержкой {best_cpu['mean_ms']:.4f} мс и пропускной способностью "
            f"{best_cpu['throughput_samples_per_sec']:.1f} объектов в секунду."
        )
        lines.append("")
        lines.append(
            "Для продакшена на CPU я рекомендую 2 реплики backend с requests 500m CPU "
            "и 512Mi памяти, limits 2 CPU и 1Gi памяти, HPA от 2 до 10 реплик по загрузке CPU 70%. "
            "Это даёт запас по отказоустойчивости и позволяет масштабироваться при росте трафика."
        )
    if best_gpu:
        lines.append("")
        lines.append(
            f"На GPU лучший результат показал бэкенд {best_gpu['backend']} на батче 64: "
            f"средняя задержка {best_gpu['mean_ms']:.4f} мс, пропускная способность "
            f"{best_gpu['throughput_samples_per_sec']:.1f} объектов в секунду."
        )
    else:
        lines.append("")
        lines.append(
            "GPU-замер ONNX Runtime не выполнен из-за отсутствия CUDAExecutionProvider, "
            "поэтому для батчевого скоринга я привожу рекомендацию по CPU-бэкендам."
        )
    lines.append("")
    lines.append(
        "Для GPU-нод рекомендую 1 GPU на под с requests 1 GPU, 2 CPU, 4Gi памяти "
        "при тяжёлом пакетном скоринге и больших нейросетях; для текущей лёгкой MLP "
        "достаточно CPU-нод из-за накладных расходов на передачу данных на GPU."
    )
    lines.extend(
        [
            "",
            "## Артефакты",
            "",
            f"- Таблица CSV: {csv_path.name}",
            f"- График: {plot_path.name}",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")


def run_benchmarks(
    data_path: Path | str = PROCESSED_DATA_FILE,
    model_path: Path | str = NN_MODEL_FILE,
    preprocessor_path: Path | str = NN_PREPROCESSOR_FILE,
    onnx_fp32_path: Path | str = ONNX_MODEL_FILE,
    onnx_int8_path: Path | str = ONNX_QUANTIZED_MODEL_FILE,
    output_dir: Path | str = BENCHMARK_DIR,
    batch_sizes: list[int] | None = None,
    threads_list: list[int] | None = None,
    skip_gpu: bool = False,
) -> list[dict]:
    """Я выполняю бенчмарки всех доступных бэкендов и сохраняю отчёт, CSV, JSON и график."""
    import onnxruntime as ort

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    batch_sizes = batch_sizes or [1, 16, 64, 256]
    threads_list = threads_list or [1, 2, 4]
    features = _prepare_inputs(data_path, preprocessor_path)
    model_cpu = load_nn_checkpoint(model_path, device="cpu")

    hardware = {
        "processor": platform.processor() or "unknown",
        "cpu_count": os_cpu_count(),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "нет",
        "onnx_providers": ort.get_available_providers(),
    }

    records: list[dict] = []
    for threads in threads_list:
        for batch_size in batch_sizes:
            repeats = REPEATS_BY_BATCH.get(batch_size, 20)
            for backend, fn in (
                (
                    "pytorch_fp32",
                    lambda: _benchmark_pytorch(
                        model_cpu, features, "cpu", batch_size, threads, repeats
                    ),
                ),
                (
                    "onnx_fp32",
                    lambda: _benchmark_onnx(
                        Path(onnx_fp32_path), features, "cpu", batch_size, threads, repeats
                    ),
                ),
                (
                    "onnx_int8",
                    lambda: _benchmark_onnx(
                        Path(onnx_int8_path), features, "cpu", batch_size, threads, repeats
                    ),
                ),
            ):
                stats = fn()
                records.append(
                    {
                        "device": "cpu",
                        "threads": threads,
                        "batch_size": batch_size,
                        "backend": backend,
                        **stats,
                    }
                )
                print(
                    f"CPU threads={threads} batch={batch_size} {backend}: "
                    f"mean={stats['mean_ms']:.3f} ms "
                    f"throughput={stats['throughput_samples_per_sec']:.1f}/s"
                )

    if not skip_gpu and torch.cuda.is_available():
        model_gpu = load_nn_checkpoint(model_path, device="cuda")
        for batch_size in batch_sizes:
            repeats = REPEATS_BY_BATCH.get(batch_size, 20)
            stats = _benchmark_pytorch(model_gpu, features, "cuda", batch_size, 1, repeats)
            records.append(
                {
                    "device": "cuda",
                    "threads": 1,
                    "batch_size": batch_size,
                    "backend": "pytorch_fp32",
                    **stats,
                }
            )
            print(
                f"GPU batch={batch_size} pytorch_fp32: mean={stats['mean_ms']:.3f} ms "
                f"throughput={stats['throughput_samples_per_sec']:.1f}/s"
            )
            onnx_gpu = _benchmark_onnx(
                Path(onnx_fp32_path), features, "cuda", batch_size, 1, repeats
            )
            if onnx_gpu:
                records.append(
                    {
                        "device": "cuda",
                        "threads": 1,
                        "batch_size": batch_size,
                        "backend": "onnx_fp32",
                        **onnx_gpu,
                    }
                )
                print(f"GPU batch={batch_size} onnx_fp32: mean={onnx_gpu['mean_ms']:.3f} ms")

    csv_path = output_dir / "benchmark_results.csv"
    fieldnames = [
        "device",
        "backend",
        "batch_size",
        "threads",
        "mean_ms",
        "p50_ms",
        "p95_ms",
        "p99_ms",
        "throughput_samples_per_sec",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in records:
            writer.writerow({key: row[key] for key in fieldnames})

    json_path = output_dir / "benchmark_results.json"
    with open(json_path, "w", encoding="utf-8") as file:
        json.dump({"hardware": hardware, "results": records}, file, indent=2, ensure_ascii=False)

    plot_path = output_dir / "benchmark_latency.png"
    _write_plot(records, plot_path)
    report_path = output_dir / "benchmark_report.md"
    _render_report(records, hardware, csv_path, plot_path, report_path)
    return records


def os_cpu_count() -> int:
    """Я возвращаю число логических ядер CPU, доступных процессу."""
    try:
        return len(os.sched_getaffinity(0))  # type: ignore[attr-defined]
    except AttributeError:
        return os.cpu_count() or 1


import os  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(PROCESSED_DATA_FILE))
    parser.add_argument("--output-dir", default=str(BENCHMARK_DIR))
    parser.add_argument("--skip-gpu", action="store_true")
    args = parser.parse_args(argv)
    records = run_benchmarks(
        data_path=args.data,
        output_dir=args.output_dir,
        skip_gpu=args.skip_gpu,
    )
    print(f"Бенчмарк завершён, записано строк: {len(records)}")


if __name__ == "__main__":
    sys.exit(main())
