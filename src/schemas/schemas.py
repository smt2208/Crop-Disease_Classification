from pydantic import BaseModel, Field
from typing import Literal, Optional


class ImageValidation(BaseModel):
    """Schema for image validation response."""
    decision: Literal["accept", "reject"] = Field(
        description="Whether to accept or reject the image for plant disease classification"
    )
    reason: str = Field(
        description="Brief explanation for the validation decision"
    )


class DiseaseClassification(BaseModel):
    """Schema for disease classification response."""
    plant_type: str = Field(
        description="The type of plant or crop identified"
    )
    classified_disease: str = Field(
        description="The specific disease or condition identified"
    )
    severity: Literal["Mild", "Moderate", "Severe", "Not applicable"] = Field(
        description="Severity level of the condition"
    )
    confidence: float = Field(
        description="Confidence score between 0.0 and 1.0",
        ge=0.0,
        le=1.0
    )


class DiseaseDescription(BaseModel):
    """Schema for disease description response."""
    description: str = Field(
        description="Detailed description of the disease and its symptoms"
    )
    causes: str = Field(
        description="What causes this disease"
    )
    affected_parts: str = Field(
        description="Which parts of the plant are typically affected"
    )


class DiseaseCure(BaseModel):
    """Schema for disease cure/treatment response."""
    cure: str = Field(
        description="Specific treatment and cure recommendations"
    )
    prevention: str = Field(
        description="Prevention measures to avoid the disease"
    )
    timeline: str = Field(
        description="Expected timeline for treatment and recovery"
    )


class ClassificationResponse(BaseModel):
    """Response model for classification results."""
    status: str 
    validation: Optional[str] = None  
    validation_reason: Optional[str] = None
    classified_disease: Optional[str] = None
    description: Optional[str] = None
    cure: Optional[str] = None
    confidence_score: Optional[float] = None
    error_message: Optional[str] = None