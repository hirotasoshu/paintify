from dataclasses import dataclass

import cv2
import numpy as np

from paintify.processing.region_table import Region

COORDINATE_CENTER_OFFSET = 2.0


@dataclass(frozen=True)
class LabelPlacement:
    region_id: int
    color_index: int
    column: int
    row: int

    @property
    def x(self) -> int:  # noqa: WPS111 - public artifact coordinates use x/y.
        return self.column

    @property
    def y(self) -> int:  # noqa: WPS111 - public artifact coordinates use x/y.
        return self.row


class DistanceTransformLabelPlacer:
    def place(self, region_labels: np.ndarray, regions: list[Region]) -> list[LabelPlacement]:
        placements: list[LabelPlacement] = []
        image_center = np.array(
            [
                (region_labels.shape[0] - 1) / COORDINATE_CENTER_OFFSET,
                (region_labels.shape[1] - 1) / COORDINATE_CENTER_OFFSET,
            ]
        )
        for region in regions:
            min_x, min_y, max_x, max_y = region.bbox
            mask = region_labels[min_y:max_y, min_x:max_x] == region.id
            distances = self._distance_to_outside(mask)
            max_distance = float(np.max(distances))
            candidates = np.argwhere((distances == max_distance) & mask)
            global_candidates = candidates + np.array([min_y, min_x], dtype=np.int32)
            center_distances = np.linalg.norm(
                global_candidates.astype(float) - image_center, axis=1
            )
            row, column = global_candidates[int(np.argmin(center_distances))]
            placements.append(
                LabelPlacement(
                    region_id=region.id,
                    color_index=region.color_index,
                    column=int(column),
                    row=int(row),
                )
            )
        return placements

    @staticmethod
    def _distance_to_outside(mask: np.ndarray) -> np.ndarray:
        padded = np.pad(mask, 1, constant_values=False)
        distances = cv2.distanceTransform(
            padded.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
        )
        return distances[1:-1, 1:-1]
