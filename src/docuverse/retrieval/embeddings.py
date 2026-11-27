"""BGE-M3 dense and lexical sparse embeddings from an existing local snapshot."""

import hashlib
import json
import math
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Embedding:
    dense: tuple[float, ...]
    sparse_indices: tuple[int, ...]
    sparse_values: tuple[float, ...]

    def validate(self) -> None:
        if len(self.dense) != 1024 or not all(math.isfinite(v) for v in self.dense):
            raise ValueError("BGE-M3 dense vector must contain 1024 finite values")
        if not any(self.dense):
            raise ValueError("Zero dense vector is invalid for cosine search")
        if len(self.sparse_indices) != len(self.sparse_values):
            raise ValueError("Sparse indices and values differ in length")
        if len(set(self.sparse_indices)) != len(self.sparse_indices):
            raise ValueError("Sparse indices must be unique")
        if any(type(i) is not int or not 0 <= i < 2**32 for i in self.sparse_indices):
            raise ValueError("Sparse indices must be unsigned integers")
        if any(not math.isfinite(v) or v <= 0 for v in self.sparse_values):
            raise ValueError("Sparse weights must be finite and positive")


class LocalBGEM3:
    def __init__(
        self, *, device: str = "cpu", config_path: str | Path | None = None
    ) -> None:
        import yaml

        configured_path = os.environ.get("DOCUVERSE_BGE_M3_PATH")
        if not configured_path:
            raise ValueError(
                "DOCUVERSE_BGE_M3_PATH must identify an existing local snapshot"
            )
        path = Path(configured_path).expanduser()
        if not path.is_absolute():
            raise ValueError("Local model path must be absolute")
        try:
            path = path.resolve(strict=True)
        except OSError:
            raise ValueError("Local model snapshot is unavailable") from None
        if config_path is None:
            config_path = (
                Path(__file__).resolve().parents[3] / "config" / "retrieval.yaml"
            )
        config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))[
            "embedding"
        ]
        if (
            config.get("model_id") != "BAAI/bge-m3"
            or not re.fullmatch(r"[0-9a-f]{40}", str(config.get("revision", "")))
            or config.get("allow_remote_download") is not False
            or config.get("dense_dimension") != 1024
        ):
            raise ValueError("Invalid pinned offline BGE configuration")
        _verify_snapshot(path, config["model_id"], config["revision"])
        # Set before importing either huggingface_hub or transformers.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        from FlagEmbedding import BGEM3FlagModel

        self._model = BGEM3FlagModel(
            str(path), devices=device, use_fp16=device != "cpu", trust_remote_code=False
        )

    def count_tokens(self, text: str) -> int:
        return len(self._model.tokenizer.encode(text, add_special_tokens=True))

    def encode(self, texts: Sequence[str]) -> tuple[Embedding, ...]:
        if not texts:
            return ()
        if any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("Embedding text must be nonempty")
        if any(self.count_tokens(t) > 8192 for t in texts):
            raise ValueError("Embedding input exceeds BGE-M3 token limit")
        result = self._model.encode(
            list(texts),
            batch_size=8,
            max_length=8192,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,
        )
        dense_vectors = result["dense_vecs"]
        sparse_vectors = result["lexical_weights"]
        if len(dense_vectors) != len(texts) or len(sparse_vectors) != len(texts):
            raise ValueError("Embedding result count mismatch")
        embeddings = []
        for dense, sparse in zip(dense_vectors, sparse_vectors, strict=True):
            values = sorted(
                (int(index), float(weight)) for index, weight in sparse.items()
            )
            embedding = Embedding(
                tuple(float(v) for v in dense),
                tuple(i for i, _ in values),
                tuple(v for _, v in values),
            )
            embedding.validate()
            embeddings.append(embedding)
        return tuple(embeddings)


def _verify_snapshot(path: Path, model_id: str, revision: str) -> None:
    manifest_path = path / "bge-manifest.json"
    if not path.is_dir() or not manifest_path.is_file():
        raise ValueError("A local BGE manifest is required")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("model_id") != model_id or manifest.get("revision") != revision:
        raise ValueError("Local model manifest does not match the pinned revision")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("Local model manifest must contain artifact checksums")
    required = {
        "config.json",
        "tokenizer_config.json",
        "sparse_linear.pt",
        "colbert_linear.pt",
    }
    if not required.issubset(files):
        raise ValueError("Required BGE-M3 artifacts are absent from manifest")
    if not {"tokenizer.json", "sentencepiece.bpe.model"}.intersection(files):
        raise ValueError("Local tokenizer artifact is missing")
    if not any(
        name.endswith(".safetensors") or name == "pytorch_model.bin" for name in files
    ):
        raise ValueError("Local model weights are missing")
    for name, expected in files.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or "\\" in name:
            raise ValueError("Unsafe artifact path in local model manifest")
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError("Invalid artifact checksum in local model manifest")
        try:
            artifact = (path / relative).resolve(strict=True)
        except OSError:
            raise ValueError("A local model artifact is missing") from None
        if not artifact.is_relative_to(path) or not artifact.is_file():
            raise ValueError("Local model artifact escapes the snapshot")
        digest = hashlib.sha256()
        with artifact.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError("Local model artifact checksum mismatch")
    # No model/config file may be consumed without a checksum in the manifest.
    extensions = {".json", ".bin", ".safetensors", ".model", ".pt"}
    for artifact in path.rglob("*"):
        if (
            artifact.is_file()
            and artifact != manifest_path
            and artifact.suffix in extensions
            and artifact.relative_to(path).as_posix() not in files
        ):
            raise ValueError("Unmanifested local model artifact")
