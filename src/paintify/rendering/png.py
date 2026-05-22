import cv2
import numpy as np

from paintify.config import PaintifyConfig
from paintify.pipeline import PaintByNumbersDocument
from paintify.processing.labels import LabelPlacement
from paintify.processing.palette import PaletteEntry
from paintify.rendering.artifacts import OutputArtifact

LABEL_FONT_SCALE = 0.25


class PngPreviewRenderer:
    artifact_name = "preview.png"

    def render(self, config: PaintifyConfig, document: PaintByNumbersDocument) -> OutputArtifact:
        _consume_config(config)
        return OutputArtifact(
            self.artifact_name,
            self._render_png(
                document.color_labels,
                document.region_labels,
                document.palette,
                document.labels,
            ),
        )

    def _render_png(
        self,
        color_labels: np.ndarray,
        region_labels: np.ndarray,
        palette: list[PaletteEntry],
        labels: list[LabelPlacement],
    ) -> bytes:
        height, width = color_labels.shape
        rgb = np.zeros((height, width, 3), dtype=np.uint8)
        for entry in palette:
            rgb[color_labels == entry.index - 1] = entry.rgb
        edges = np.zeros((height, width), dtype=bool)
        edges[:, 1:] |= region_labels[:, 1:] != region_labels[:, :-1]
        edges[1:, :] |= region_labels[1:, :] != region_labels[:-1, :]
        rgb[edges] = (0, 0, 0)
        scale = 6
        image = cv2.resize(
            rgb,
            (width * scale, height * scale),
            interpolation=cv2.INTER_NEAREST,
        )
        for placement in labels:
            text = str(placement.color_index + 1)
            cv2.putText(
                image,
                text,
                (placement.column * scale + 1, placement.row * scale + scale - 1),
                cv2.FONT_HERSHEY_SIMPLEX,
                LABEL_FONT_SCALE,
                (0, 0, 0),
                1,
                cv2.LINE_AA,
            )
        success, encoded = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        if not success:
            raise ValueError("failed to encode PNG preview")
        return encoded.tobytes()


def _consume_config(config: PaintifyConfig) -> None:
    if str(config.input_path):
        return
    raise ValueError("config input path cannot be empty")
