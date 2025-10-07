from typing import Dict, Any
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, END
from typing_extensions import TypedDict
from src.schemas.schemas import ImageValidation, DiseaseClassification, DiseaseDescription, DiseaseCure


class WorkflowState(TypedDict):
    """State for the crop disease classification workflow."""
    image_data: str  # Base64 encoded image
    image_format: str  # Image format (jpg, png, etc.)
    validation: str  # Validation result: "accept" or "reject"
    validation_reason: str  # Reason for validation result
    classified_disease: str  # Disease classification result
    description: str  # Detailed disease description
    cure: str  # Treatment and cure recommendations
    confidence_score: float  # Confidence in classification
    error_message: str  # Error message if any


class CropDiseaseWorkflow:
    """LangGraph workflow for crop disease classification."""

    def __init__(self, openai_api_key: str):
        """Initialize the workflow with OpenAI API key."""
        self.llm = ChatOpenAI(
            model="gpt-4.1-2025-04-14",
            api_key=openai_api_key,
            temperature=0.5
        )
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow."""
        workflow = StateGraph(WorkflowState)

        # Add nodes
        workflow.add_node("validate_image", self.validate_image_node)
        workflow.add_node("classify_disease", self.classify_disease_node)
        workflow.add_node("generate_description", self.generate_description_node)
        workflow.add_node("generate_cure", self.generate_cure_node)
        workflow.add_node("reject_image", self.reject_image_node)

        # Add edges
        workflow.add_conditional_edges(
            "validate_image",
            self.validation_router,
            {
                "accept": "classify_disease",
                "reject": "reject_image"
            }
        )
        workflow.add_edge("classify_disease", "generate_description")
        workflow.add_edge("generate_description", "generate_cure")
        workflow.add_edge("generate_cure", END)
        workflow.add_edge("reject_image", END)

        # Set entry point
        workflow.set_entry_point("validate_image")

        return workflow.compile()

    def validate_image_node(self, state: WorkflowState) -> WorkflowState:
        """Validate if the image contains a plant or crop using structured output."""
        try:
            # Create the validation prompt
            validation_prompt = """
            You are an expert plant pathologist. Analyze this image carefully and determine if it shows:
            1. A plant, crop, leaf, fruit, vegetable, or any part of a plant
            2. Clear signs that this is agriculture or plant-related content

            Respond with a structured validation decision:
            - "accept" if the image shows plants, crops, leaves, fruits, vegetables, or plant diseases
            - "reject" if the image shows anything else (animals, people, objects, landscapes without clear plant focus, etc.)

            Provide a brief reason for your decision.
            """

            # Create message with image
            message = HumanMessage(
                content=[
                    {"type": "text", "text": validation_prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/{state['image_format']};base64,{state['image_data']}"
                        }
                    }
                ]
            )

            # Get structured response from GPT-4V
            structured_llm = self.llm.with_structured_output(ImageValidation)
            response = structured_llm.invoke([message])

            # Update state with structured response
            state["validation"] = response.decision
            state["validation_reason"] = response.reason

        except Exception as e:
            state["validation"] = "reject"
            state["validation_reason"] = f"Error during validation: {str(e)}"
            state["error_message"] = str(e)

        return state
    
    def validation_router(self, state: WorkflowState) -> str:
        """Route based on validation result."""
        return state.get("validation", "reject")

    def classify_disease_node(self, state: WorkflowState) -> WorkflowState:
        """Classify the plant disease using GPT-4V with structured output."""
        try:
            classification_prompt = """
            You are an expert plant pathologist. Analyze this plant image and identify:
            1. The type of plant/crop
            2. Any diseases, pests, or health issues visible
            3. The severity of the condition
            4. Your confidence level in the diagnosis (0.0 to 1.0)

            Provide a structured classification of what you observe.
            If the plant appears healthy, state that as the condition.
            If you see disease symptoms, name the specific disease if possible.
            
            IMPORTANT: Use simple, farmer-friendly language in your response. 
            Avoid technical or scientific terms that farmers might not understand.
            """

            message = HumanMessage(
                content=[
                    {"type": "text", "text": classification_prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/{state['image_format']};base64,{state['image_data']}"
                        }
                    }
                ]
            )

            # Get structured response from GPT-4V
            structured_llm = self.llm.with_structured_output(DiseaseClassification)
            response = structured_llm.invoke([message])

            # Store the classified disease
            state["classified_disease"] = response.classified_disease

            # Store confidence score
            state["confidence_score"] = response.confidence

        except Exception as e:
            state["error_message"] = f"Error during classification: {str(e)}"
            state["confidence_score"] = 0.0

        return state
    
    def generate_description_node(self, state: WorkflowState) -> WorkflowState:
        """Generate detailed description of the disease using structured output."""
        try:
            description_prompt = f"""
            Based on the classified disease: {state.get('classified_disease', '')}

            Provide a comprehensive description of this disease including:
            1. Detailed description of the disease and its symptoms
            2. What causes this disease
            3. Which parts of the plant are typically affected

            IMPORTANT: Write your response in very simple language that farmers can easily understand. 
            Avoid technical or scientific terms. Use everyday words and explain everything in a way 
            that someone without scientific education can follow. Think of explaining it to a local farmer.
            """

            message = HumanMessage(content=description_prompt)

            # Get structured response
            structured_llm = self.llm.with_structured_output(DiseaseDescription)
            response = structured_llm.invoke([message])

            # Store the description
            state["description"] = response.description

        except Exception as e:
            state["error_message"] = f"Error generating description: {str(e)}"

        return state

    def generate_cure_node(self, state: WorkflowState) -> WorkflowState:
        """Generate cure and treatment recommendations using structured output."""
        try:
            cure_prompt = f"""
            Based on the classified disease: {state.get('classified_disease', '')}
            And the description: {state.get('description', '')}

            Provide specific treatment and cure recommendations including:
            1. Specific treatment and cure recommendations
            2. Prevention measures to avoid the disease
            3. Expected timeline for treatment and recovery

            IMPORTANT: Write your recommendations in very simple language that farmers can easily understand and follow. 
            Use everyday words, avoid technical terms, and give practical step-by-step instructions. 
            Mention common household items or easily available materials when possible. 
            Think of explaining it to a local farmer who needs clear, actionable advice.
            """

            message = HumanMessage(content=cure_prompt)

            # Get structured response
            structured_llm = self.llm.with_structured_output(DiseaseCure)
            response = structured_llm.invoke([message])

            # Store the cure
            state["cure"] = response.cure

        except Exception as e:
            state["error_message"] = f"Error generating cure: {str(e)}"

        return state

    def reject_image_node(self, state: WorkflowState) -> WorkflowState:
        """Handle rejected images."""
        state["error_message"] = (
            f"Image rejected: {state.get('validation_reason', 'Not a plant/crop image')}. "
            "Please upload an image of a plant, crop, leaf, or agricultural content."
        )
        return state

    def run_workflow(self, image_data: str, image_format: str = "jpg") -> Dict[str, Any]:
        """Run the complete workflow."""
        initial_state: WorkflowState = {
            "image_data": image_data,
            "image_format": image_format,
            "validation": "",
            "validation_reason": "",
            "classified_disease": "",
            "description": "",
            "cure": "",
            "confidence_score": 0.0,
            "error_message": ""
        }

        # Execute the workflow
        final_state = self.graph.invoke(initial_state)
        return final_state