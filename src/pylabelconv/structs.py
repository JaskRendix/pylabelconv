from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    x_min: float = Field(ge=0)
    y_min: float = Field(ge=0)
    width: float = Field(gt=0)
    height: float = Field(gt=0)

    def to_coco(self) -> list[float]:
        return [
            round(self.x_min, 2),
            round(self.y_min, 2),
            round(self.width, 2),
            round(self.height, 2),
        ]

    @property
    def area(self) -> float:
        return round(self.width * self.height, 2)


class COCOAnnotation(BaseModel):
    id: int
    image_id: int
    category_id: int
    bbox: list[float]
    area: float
    segmentation: list[list[float]]
    iscrowd: int = 0


class COCOImage(BaseModel):
    id: int
    file_name: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)


class COCOCategory(BaseModel):
    id: int
    name: str
    supercategory: str = "object"


class COCODataset(BaseModel):
    images: list[COCOImage] = []
    annotations: list[COCOAnnotation] = []
    categories: list[COCOCategory] = []
