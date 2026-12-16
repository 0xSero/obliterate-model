"""Offline regression tests; no credentials, network, or model weights needed."""
import contextlib
import hashlib
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


stub = ModuleType("huggingface_hub")
stub.HfApi = object
spec = importlib.util.spec_from_file_location(
    "uploader", Path(__file__).resolve().parents[1] / "scripts/upload_hf_watchdog.py"
)
uploader = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, {"huggingface_hub": stub}):
    spec.loader.exec_module(uploader)


def remote_file(name, data):
    return SimpleNamespace(
        path=name, size=len(data),
        lfs=SimpleNamespace(sha256=hashlib.sha256(data).hexdigest())
        if name.endswith(".safetensors") else None,
        blob_id=hashlib.sha1(
            f"blob {len(data)}\0".encode() + data
        ).hexdigest(),
    )


class UploadTests(unittest.TestCase):
    def test_missing_hash_metadata_is_not_a_match(self):
        remote = SimpleNamespace(size=3, lfs=None, blob_id=None)
        self.assertFalse(uploader.remote_matches(remote, (3, "sha256", "sha1")))

    def test_size_mismatch_is_not_a_match(self):
        remote = remote_file("config.json", b"old")
        self.assertFalse(uploader.remote_matches(remote, (4, "", remote.blob_id)))

    def run_upload(self, local, remote, stock=None, persist=True):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "model"
            model.mkdir()
            for name, data in local.items():
                (model / name).write_bytes(data)
            argv = ["upload", "--repo-id", "test/model", "--model-dir", str(model)]
            if stock is not None:
                stock_dir = root / "stock"
                stock_dir.mkdir()
                for name, data in stock.items():
                    (stock_dir / name).write_bytes(data)
                argv += ["--stock-dir", str(stock_dir)]
            uploads = []
            remote = dict(remote)

            def batch(repo, directory, patterns, message, **kwargs):
                uploads.extend(patterns)
                if persist:
                    for name in patterns:
                        remote[name] = (Path(directory) / name).read_bytes()
                return True

            api = SimpleNamespace(
                create_repo=lambda **kwargs: None,
                list_repo_tree=lambda *args, **kwargs: [
                    remote_file(name, data) for name, data in remote.items()
                ],
            )
            with patch.object(uploader, "HfApi", return_value=api), \
                    patch.object(uploader, "run_batch", side_effect=batch), \
                    patch.object(sys, "argv", argv), \
                    contextlib.redirect_stdout(io.StringIO()):
                uploader.main()
            return uploads, remote

    def test_replaces_same_name_same_size_changed_files(self):
        local = {"config.json": b"new", "model.safetensors": b"NEW"}
        uploads, remote = self.run_upload(
            local, {"config.json": b"old", "model.safetensors": b"OLD"}
        )
        self.assertCountEqual(uploads, local)
        self.assertEqual(remote, local)

    def test_identical_files_are_skipped(self):
        local = {"config.json": b"same", "model.safetensors": b"same"}
        uploads, _ = self.run_upload(local, local)
        self.assertEqual(uploads, [])

    def test_missing_stock_file_fails(self):
        with self.assertRaises(SystemExit) as result:
            self.run_upload(
                {"config.json": b"{}"}, {},
                stock={"config.json": b"{}", "tokenizer.json": b"{}"},
            )
        self.assertNotEqual(result.exception.code, 0)

    def test_successful_worker_with_stale_remote_fails_audit(self):
        with self.assertRaises(SystemExit):
            self.run_upload(
                {"model.safetensors": b"NEW"},
                {"model.safetensors": b"OLD"}, persist=False,
            )

    def test_missing_remote_file_fails_audit(self):
        with self.assertRaises(SystemExit):
            self.run_upload({"config.json": b"{}"}, {}, persist=False)


if __name__ == "__main__":
    unittest.main()
