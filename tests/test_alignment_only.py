"""합성 좌표와 빈 배열만으로 정렬 기하·실패 처리를 검증한다."""

from __future__ import annotations

import unittest

import numpy as np

from src.alignment_only import AlignmentError, TEMPLATE_112, align_face_rgb, similarity_transform


def detection_row(points, box=(20, 20, 72, 80), confidence=0.99):
    """모델 실행 없이 YuNet 결과 한 행을 만든다."""
    return np.concatenate([np.asarray(box), np.asarray(points).reshape(-1), [confidence]])


class FakeDetector:
    """미리 정한 좌표만 반환하며 사진 내용을 분석하지 않는다."""

    def __init__(self, responses):
        self.responses = iter(responses)
        self.input_sizes = []

    def setInputSize(self, size):
        self.input_sizes.append(size)

    def detect(self, image):
        return 1, next(self.responses)


class AlignmentOnlyTests(unittest.TestCase):
    """실제 사람 사진과 모델 파일 없이 동작하는 단위 검증."""

    def test_known_rotation_scale_translation_is_recovered(self):
        angle, scale = 0.35, 0.65
        rotation = np.array([[np.cos(angle), -np.sin(angle)],
                             [np.sin(angle), np.cos(angle)]])
        translation = np.array([20.0, -13.0])
        source = (TEMPLATE_112-translation) @ rotation / scale
        expected = np.column_stack([scale*rotation, translation])
        transform = similarity_transform(source)
        np.testing.assert_allclose(transform, expected, atol=1e-12)
        np.testing.assert_allclose(source @ transform[:, :2].T+transform[:, 2], TEMPLATE_112, atol=1e-12)
        np.testing.assert_array_equal(transform, similarity_transform(source))

    def test_degenerate_nonfinite_and_wrong_shape_landmarks_fail(self):
        cases = [np.ones((5, 2)), np.arange(10).reshape(5, 2), np.zeros((4, 2)),
                 np.where(np.arange(10).reshape(5, 2) == 0, np.nan, TEMPLATE_112)]
        for value in cases:
            with self.subTest(value=value):
                with self.assertRaises(AlignmentError):
                    similarity_transform(value)

    def test_identity_transform_preserves_rgb_and_does_not_mutate_input(self):
        image = np.arange(112*112*3, dtype=np.uint8).reshape(112, 112, 3)
        original = image.copy()
        fake = FakeDetector([detection_row(TEMPLATE_112)[None]])
        crop, meta = align_face_rgb(image, fake)
        np.testing.assert_array_equal(crop, original)
        np.testing.assert_array_equal(image, original)
        self.assertEqual(crop.shape, (112, 112, 3))
        self.assertEqual(crop.dtype, np.uint8)
        self.assertTrue(meta["detected"])
        self.assertFalse(meta["retried"])
        self.assertEqual(meta["source_size"], [112, 112])

    def test_resize_coordinates_are_restored_to_original_input(self):
        image = np.zeros((1024, 1024, 3), dtype=np.uint8)
        original_points = TEMPLATE_112 * 4 + np.array([240.0, 200.0])
        detector_points = original_points * (640/1024)
        fake = FakeDetector([detection_row(detector_points, box=(200, 200, 240, 240))[None]])
        _, meta = align_face_rgb(image, fake)
        self.assertEqual(fake.input_sizes, [(640, 640)])
        np.testing.assert_allclose(meta["keypoints"], original_points)

    def test_nearest_box_center_is_chosen_when_multiple_faces_exist(self):
        image = np.zeros((640, 640, 3), dtype=np.uint8)
        central_points = TEMPLATE_112 + np.array([250.0, 240.0])
        near_corner = detection_row(TEMPLATE_112, box=(0, 0, 100, 100))
        near_center = detection_row(central_points, box=(260, 270, 120, 100))
        fake = FakeDetector([np.stack([near_corner, near_center])])
        _, meta = align_face_rgb(image, fake)
        self.assertEqual(meta["face_count"], 2)
        np.testing.assert_allclose(meta["keypoints"], central_points)

    def test_padding_retry_restores_unpadded_coordinates(self):
        image = np.zeros((112, 112, 3), dtype=np.uint8)
        padded_points = TEMPLATE_112 + 28
        fake = FakeDetector([None, detection_row(padded_points, box=(48, 48, 72, 80))[None]])
        _, meta = align_face_rgb(image, fake)
        self.assertEqual(fake.input_sizes, [(112, 112), (168, 168)])
        self.assertTrue(meta["retried"])
        np.testing.assert_allclose(meta["keypoints"], TEMPLATE_112)
        np.testing.assert_allclose(meta["bbox_xywh"], [20, 20, 72, 80])

    def test_final_detection_failure_retains_retry_metadata(self):
        fake = FakeDetector([None, None])
        with self.assertRaises(AlignmentError) as context:
            align_face_rgb(np.zeros((112, 112, 3), dtype=np.uint8), fake)
        self.assertFalse(context.exception.metadata["detected"])
        self.assertTrue(context.exception.metadata["retried"])
        self.assertTrue(context.exception.retried)
        self.assertEqual(context.exception.metadata["face_count"], 0)

    def test_invalid_image_or_detector_output_is_rejected(self):
        for image in (np.zeros((112, 112), dtype=np.uint8), np.zeros((112, 112, 3)),
                      np.zeros((1, 112, 3), dtype=np.uint8)):
            with self.subTest(shape=image.shape):
                with self.assertRaises(AlignmentError):
                    align_face_rgb(image, FakeDetector([]))
        for detections in (np.zeros((1, 14)), np.ones((1, 15))*np.nan,
                           detection_row(TEMPLATE_112, confidence=1.1)[None]):
            with self.subTest(detections=detections):
                with self.assertRaises(AlignmentError):
                    align_face_rgb(np.zeros((112, 112, 3), dtype=np.uint8), FakeDetector([detections]))


if __name__ == "__main__":
    unittest.main()
