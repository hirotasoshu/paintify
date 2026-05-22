from xml.sax.saxutils import escape

import numpy as np

from paintify.config import PaintifyConfig
from paintify.pipeline import PaintByNumbersDocument
from paintify.processing.labels import LabelPlacement
from paintify.rendering.artifacts import OutputArtifact


class SvgOutlineRenderer:
    artifact_name = "outline.svg"
    scale = 6

    def render(self, config: PaintifyConfig, document: PaintByNumbersDocument) -> OutputArtifact:
        _consume_config(config)
        return OutputArtifact(
            self.artifact_name, self._render_svg(document.region_labels, document.labels)
        )

    def _render_svg(self, region_labels: np.ndarray, labels: list[LabelPlacement]) -> str:
        lines = [
            self._svg_header(region_labels),
            '<rect width="100%" height="100%" fill="white"/>',
            '<g stroke="black" stroke-width="0.08" fill="none" stroke-linecap="square">',
        ]
        lines.extend(self._line_elements(region_labels))
        lines.append("</g>")
        lines.extend(self._label_elements(labels))
        return "\n".join(lines)

    def _svg_header(self, region_labels: np.ndarray) -> str:
        height, width = region_labels.shape
        scaled_width = width * self.scale
        scaled_height = height * self.scale
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{scaled_width}" '
            f'height="{scaled_height}" viewBox="0 0 {width} {height}">'
        )

    def _line_elements(self, region_labels: np.ndarray) -> list[str]:
        return [
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}"/>'
            for x1, y1, x2, y2 in self._boundary_segments(region_labels)
        ]

    def _label_elements(self, labels: list[LabelPlacement]) -> list[str]:
        lines = [
            '<g font-family="Arial, sans-serif" font-size="1.8" '
            'text-anchor="middle" dominant-baseline="central" fill="black">'
        ]
        lines.extend(self._text_element(placement) for placement in labels)
        lines.append("</g></svg>")
        return lines

    @staticmethod
    def _text_element(placement: LabelPlacement) -> str:
        text = escape(str(placement.color_index + 1))
        x_position = placement.column + 0.5
        y_position = placement.row + 0.5
        return f'<text x="{x_position}" y="{y_position}">{text}</text>'

    @staticmethod
    def _boundary_segments(region_labels: np.ndarray) -> list[tuple[int, int, int, int]]:
        height, width = region_labels.shape
        segments: list[tuple[int, int, int, int]] = []
        for row in range(height):
            for column in range(width):
                segments.extend(
                    SvgOutlineRenderer._cell_boundary_segments(
                        region_labels,
                        row,
                        column,
                        width,
                        height,
                    )
                )
        return segments

    @staticmethod
    def _cell_boundary_segments(
        region_labels: np.ndarray,
        row: int,
        column: int,
        width: int,
        height: int,
    ) -> list[tuple[int, int, int, int]]:
        current = int(region_labels[row, column])
        segments: list[tuple[int, int, int, int]] = []
        if column == 0 or int(region_labels[row, column - 1]) != current:
            segments.append((column, row, column, row + 1))
        if row == 0 or int(region_labels[row - 1, column]) != current:
            segments.append((column, row, column + 1, row))
        if column == width - 1:
            segments.append((column + 1, row, column + 1, row + 1))
        if row == height - 1:
            segments.append((column, row + 1, column + 1, row + 1))
        return segments


def _consume_config(config: PaintifyConfig) -> None:
    if str(config.input_path):
        return
    raise ValueError("config input path cannot be empty")
