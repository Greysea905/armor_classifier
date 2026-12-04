"""Optional Ultralytics adapters for the letterbox64 retraining baseline.

Use model.train(trainer=ArmorClassificationTrainer, imgsz=64, ...), and
model.val(validator=ArmorClassificationValidator, imgsz=64, ...).
Both use the same deterministic transform. Default random augmentations are
replaced, not appended. Keep this module and classifier_preprocess importable
when loading/exporting checkpoints containing the attached transform.
"""
from copy import copy

from ultralytics.models.yolo.classify import ClassificationTrainer, ClassificationValidator

from classifier_preprocess import GrayscaleLetterbox64, LABELS


def _align(dataset, imgsz):
    if imgsz != 64:
        raise ValueError("armor-gray-letterbox64-v1 requires imgsz=64")
    if dataset.base.classes != list(LABELS):
        raise ValueError(f"expected class folders {LABELS}, got {dataset.base.classes}")
    dataset.torch_transforms = GrayscaleLetterbox64()
    return dataset


class ArmorClassificationValidator(ClassificationValidator):
    def build_dataset(self, img_path):
        return _align(super().build_dataset(img_path), self.args.imgsz)


class ArmorClassificationTrainer(ClassificationTrainer):
    def build_dataset(self, img_path, mode="train", batch=None):
        return _align(super().build_dataset(img_path, mode, batch), self.args.imgsz)

    def get_validator(self):
        return ArmorClassificationValidator(
            self.test_loader, self.save_dir, args=copy(self.args), _callbacks=self.callbacks,
        )
