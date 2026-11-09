"""실제 얼굴 대신 단색 이미지로 입력 준비 실패·사본 보존을 검증한다."""

from __future__ import annotations

from contextlib import redirect_stderr
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image, UnidentifiedImageError

from tools import prepare_demo_photos as photos


REPO = Path(__file__).resolve().parents[1]


class PrepareDemoPhotosTests(unittest.TestCase):
    def setUp(self):
        # prepare의 실제 출력 제한(results/) 안에 테스트 전용 폴더를 만든다.
        self.temp = tempfile.TemporaryDirectory(prefix="test_prepare_", dir=REPO / "results")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.output = self.root / "output"
        self.write_image("A_기준.png", (80, 40), "red")

    def write_image(self, name, size=(60, 80), color="blue"):
        path = self.source / name
        with Image.new("RGB", size, color=color) as image:
            image.save(path)
        return path

    def source_bytes(self):
        return {p.name: p.read_bytes() for p in self.source.iterdir() if p.is_file()}

    def test_success_retains_complete_output_and_original_bytes(self):
        self.write_image("A_표정.png")
        original = self.source_bytes()
        result = photos.prepare(self.source, self.output)
        self.assertEqual(result["total"], 2)
        self.assertEqual(result["counts"], {"A": 2})
        self.assertTrue((self.output / "manifest.json").is_file())
        self.assertTrue((self.output / "처리설명.txt").is_file())
        self.assertEqual((self.output / "originals/A_기준.png").read_bytes(), original["A_기준.png"])
        self.assertEqual(self.source_bytes(), original)

    def test_corrupt_later_image_removes_partial_output_and_allows_retry(self):
        corrupt = self.source / "A_각도.jpg"
        corrupt.write_bytes(b"not an image")
        original = self.source_bytes()
        with self.assertRaises(UnidentifiedImageError):
            photos.prepare(self.source, self.output)
        self.assertFalse(self.output.exists())
        self.assertEqual(self.source_bytes(), original)
        self.write_image("A_각도.jpg")
        self.assertEqual(photos.prepare(self.source, self.output)["total"], 2)

    def test_subdirectory_creation_failure_removes_new_output(self):
        original_mkdir = Path.mkdir

        def fail_square(path, *args, **kwargs):
            if path == self.output / "square":
                raise OSError("테스트: 하위 폴더 생성 실패")
            return original_mkdir(path, *args, **kwargs)

        with patch.object(Path, "mkdir", fail_square):
            with self.assertRaisesRegex(OSError, "하위 폴더 생성 실패"):
                photos.prepare(self.source, self.output)
        self.assertFalse(self.output.exists())
        self.assertTrue((self.source / "A_기준.png").is_file())

    def test_manifest_write_failure_removes_copies_and_preserves_original(self):
        original = self.source_bytes()
        original_write = Path.write_text

        def fail_manifest(path, *args, **kwargs):
            if path == self.output / "manifest.json":
                raise OSError("테스트: 기록 저장 실패")
            return original_write(path, *args, **kwargs)

        with patch.object(Path, "write_text", fail_manifest):
            with self.assertRaisesRegex(OSError, "기록 저장 실패"):
                photos.prepare(self.source, self.output)
        self.assertFalse(self.output.exists())
        self.assertEqual(self.source_bytes(), original)

    def test_validation_runtime_error_also_removes_new_output(self):
        original = self.source_bytes()

        def damaged_copy(source, destination):
            Path(destination).write_bytes(b"different copy")
            return destination

        with patch.object(photos.shutil, "copyfile", damaged_copy):
            with self.assertRaisesRegex(RuntimeError, "원본 사본 일치 확인 실패"):
                photos.prepare(self.source, self.output)
        self.assertFalse(self.output.exists())
        self.assertEqual(self.source_bytes(), original)

    def test_existing_output_is_never_cleaned_or_overwritten(self):
        self.output.mkdir()
        sentinel = self.output / "keep.txt"
        sentinel.write_text("existing result", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            photos.prepare(self.source, self.output)
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "existing result")

    def test_output_created_by_another_run_at_mkdir_is_not_cleaned(self):
        original_mkdir = Path.mkdir

        def another_run_wins(path, *args, **kwargs):
            if path == self.output:
                original_mkdir(path, *args, **kwargs)
                (path / "keep.txt").write_text("other run", encoding="utf-8")
                raise FileExistsError("테스트: 다른 실행이 먼저 생성")
            return original_mkdir(path, *args, **kwargs)

        with patch.object(Path, "mkdir", another_run_wins):
            with self.assertRaises(FileExistsError):
                photos.prepare(self.source, self.output)
        self.assertEqual((self.output / "keep.txt").read_text(encoding="utf-8"), "other run")

    def test_cleanup_failure_reports_the_remaining_directory(self):
        (self.source / "A_각도.jpg").write_bytes(b"not an image")
        with patch.object(photos.shutil, "rmtree", side_effect=PermissionError("테스트: 정리 권한 없음")):
            with self.assertRaisesRegex(RuntimeError, "자동 정리하지 못했습니다") as context:
                photos.prepare(self.source, self.output)
        self.assertIn(str(self.output), str(context.exception))
        self.assertIsInstance(context.exception.__cause__, UnidentifiedImageError)
        self.assertTrue(self.output.exists())

    def test_cli_corrupt_image_returns_short_error_without_traceback(self):
        (self.source / "A_각도.jpg").write_bytes(b"not an image")
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as context:
                photos.main([str(self.source), str(self.output)])
        self.assertEqual(context.exception.code, 2)
        self.assertIn("사진 준비를 완료하지 못했습니다", stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
