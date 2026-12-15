"""Подготовка манифестов canary-развёртывания и Istio VirtualService."""

import argparse
import copy
from pathlib import Path

import yaml


def build_canary_deployment(base_path: Path | str, image: str, name: str = "backend-canary") -> dict:
    """Я создаю манифест отдельного Deployment для canary-версии backend."""
    manifest = yaml.safe_load(Path(base_path).read_text(encoding="utf-8"))
    manifest = copy.deepcopy(manifest)
    manifest["metadata"]["name"] = name
    manifest["spec"]["replicas"] = 1
    manifest["spec"]["selector"]["matchLabels"] = {"app": "backend", "version": "v2"}
    labels = manifest["spec"]["template"]["metadata"]["labels"]
    labels["version"] = "v2"
    for container in manifest["spec"]["template"]["spec"]["containers"]:
        if container.get("name") == "backend":
            container["image"] = image
    return manifest


def build_virtual_service(canary_weight: int, stable_weight: int, namespace: str = "credit-scoring") -> dict:
    """Я создаю VirtualService с весами трафика между stable и canary."""
    return {
        "apiVersion": "networking.istio.io/v1beta1",
        "kind": "VirtualService",
        "metadata": {"name": "credit-scoring-backend", "namespace": namespace},
        "spec": {
            "hosts": ["backend", "credit-scoring-backend"],
            "http": [
                {
                    "route": [
                        {
                            "destination": {"host": "backend", "subset": "v1", "port": {"number": 8000}},
                            "weight": stable_weight,
                        },
                        {
                            "destination": {"host": "backend", "subset": "v2", "port": {"number": 8000}},
                            "weight": canary_weight,
                        },
                    ]
                }
            ],
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="deployment/k8s/base/backend-deployment.yaml")
    parser.add_argument("--image", required=True)
    parser.add_argument("--canary-weight", type=int, required=True)
    parser.add_argument("--output-deployment", default="/tmp/backend-canary.yaml")
    parser.add_argument("--output-virtualservice", default="/tmp/canary-virtualservice.yaml")
    args = parser.parse_args(argv)

    canary_weight = max(0, min(100, args.canary_weight))
    stable_weight = 100 - canary_weight
    deployment = build_canary_deployment(args.base, args.image)
    virtual_service = build_virtual_service(canary_weight, stable_weight)
    Path(args.output_deployment).write_text(
        yaml.safe_dump(deployment, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    Path(args.output_virtualservice).write_text(
        yaml.safe_dump(virtual_service, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    print(f"Canary веса: stable={stable_weight}, canary={canary_weight}")


if __name__ == "__main__":
    main()
