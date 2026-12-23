from pydantic import BaseModel, Field

N_FEATURES = 30


class PredictRequest(BaseModel):
    features: list[float] = Field(min_length=N_FEATURES, max_length=N_FEATURES)


class PredictResponse(BaseModel):
    label: str
    probability_benign: float
    model_version: str
