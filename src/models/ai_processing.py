"""Pydantic models for AI processing pipeline

Provides validation for three-stage AI processing:
- Stage 1: Topic extraction and summarization
- Stage 2: Content refinement and atomization
- Stage 3: Vector embedding generation

All models include comprehensive validation and error handling for structured outputs.
"""

from pydantic import BaseModel, Field, validator, ConfigDict
from typing import List, Optional
from datetime import datetime
from enum import Enum


class AIProcessingError(Exception):
    """Exception for AI processing validation errors"""
    pass


class ProcessingStage(str, Enum):
    """AI processing stage enumeration"""
    STAGE_1 = "stage_1"
    STAGE_2 = "stage_2"
    EMBEDDING = "embedding"


class ProcessingStatus(str, Enum):
    """Processing status enumeration"""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class SourceType(str, Enum):
    """Source type for content processing"""
    TRANSCRIPT = "transcript"
    COMMENT = "comment"


class InsightType(str, Enum):
    """Type of atomic insight"""
    QUANTITATIVE = "quantitative"
    QUALITATIVE = "qualitative"


class ConfidenceLevel(str, Enum):
    """Confidence level categories"""
    LOW = "low"          # 1-40
    MEDIUM = "medium"    # 41-70
    HIGH = "high"        # 71-85
    VERY_HIGH = "very_high"  # 86-100


# Stage 1 Models - Topic Extraction and Summarization

class TopicSummary(BaseModel):
    """Individual topic summary from Stage 1 processing"""
    model_config = ConfigDict(extra='forbid')
    
    topic_title: str = Field(..., min_length=5, max_length=100, description="Concise topic title")
    summary_text: str = Field(..., min_length=50, max_length=2000, description="Detailed topic summary")
    source_type: SourceType = Field(..., description="Origin of this topic")
    confidence_score: int = Field(..., ge=1, le=100, description="AI confidence in topic extraction")
    key_phrases: List[str] = Field(..., min_items=1, max_items=10, description="Important phrases from content")
    timestamp_references: Optional[List[str]] = Field(default=None, max_items=5, description="Time references if available")
    
    @validator('topic_title')
    def validate_topic_title(cls, v):
        if not v.strip():
            raise ValueError('Topic title cannot be empty')
        # Remove extra whitespace and ensure proper capitalization
        return ' '.join(word.capitalize() for word in v.strip().split())
    
    @validator('summary_text')
    def validate_summary_text(cls, v):
        if not v.strip():
            raise ValueError('Summary text cannot be empty')
        # Ensure proper sentence ending
        text = v.strip()
        if not text.endswith(('.', '!', '?')):
            text += '.'
        return text
    
    @validator('key_phrases')
    def validate_key_phrases(cls, v):
        if not v:
            raise ValueError('At least one key phrase is required')
        
        # Clean and validate each phrase
        cleaned_phrases = []
        for phrase in v:
            cleaned = phrase.strip().lower()
            if len(cleaned) < 2:
                continue
            if cleaned not in cleaned_phrases:  # Remove duplicates
                cleaned_phrases.append(cleaned)
        
        if not cleaned_phrases:
            raise ValueError('No valid key phrases found')
        
        return cleaned_phrases[:10]  # Limit to 10 phrases
    
    def get_confidence_level(self) -> ConfidenceLevel:
        """Get categorical confidence level"""
        if self.confidence_score <= 40:
            return ConfidenceLevel.LOW
        elif self.confidence_score <= 70:
            return ConfidenceLevel.MEDIUM
        elif self.confidence_score <= 85:
            return ConfidenceLevel.HIGH
        else:
            return ConfidenceLevel.VERY_HIGH


class AIStage1Output(BaseModel):
    """Complete Stage 1 processing output"""
    model_config = ConfigDict(extra='forbid')
    
    video_id: str = Field(..., min_length=11, max_length=11, description="YouTube video ID")
    processing_timestamp: datetime = Field(default_factory=datetime.utcnow, description="When processing occurred")
    model_used: str = Field(..., min_length=1, description="AI model used for processing")
    total_topics_found: int = Field(..., ge=1, description="Number of topics extracted")
    topic_summaries: List[TopicSummary] = Field(..., min_items=1, max_items=50, description="Extracted topic summaries")
    processing_notes: Optional[str] = Field(None, max_length=1000, description="Additional processing notes")
    
    @validator('topic_summaries')
    def validate_topic_summaries(cls, v):
        if not v:
            raise ValueError('At least one topic summary is required')
        
        # Check for topic title uniqueness
        titles = [summary.topic_title.lower() for summary in v]
        if len(titles) != len(set(titles)):
            raise ValueError('Topic titles must be unique within the same video')
        
        return v
    
    @validator('total_topics_found')
    def validate_total_topics(cls, v, values):
        if 'topic_summaries' in values and len(values['topic_summaries']) != v:
            raise ValueError('total_topics_found must match length of topic_summaries')
        return v
    
    def get_average_confidence(self) -> float:
        """Calculate average confidence score across all topics"""
        if not self.topic_summaries:
            return 0.0
        return sum(topic.confidence_score for topic in self.topic_summaries) / len(self.topic_summaries)
    
    def get_topics_by_source(self, source_type: SourceType) -> List[TopicSummary]:
        """Filter topics by source type"""
        return [topic for topic in self.topic_summaries if topic.source_type == source_type]
    
    def get_high_confidence_topics(self, threshold: int = 70) -> List[TopicSummary]:
        """Get topics above confidence threshold"""
        return [topic for topic in self.topic_summaries if topic.confidence_score >= threshold]


# Stage 2 Models - Content Refinement and Atomization

class AtomicInsight(BaseModel):
    """Individual atomic insight from Stage 2 processing"""
    model_config = ConfigDict(extra='forbid')
    
    insight_text: str = Field(..., min_length=10, max_length=500, description="Concise atomic insight")
    insight_type: InsightType = Field(..., description="Type of insight (quantitative/qualitative)")
    confidence_score: int = Field(..., ge=1, le=100, description="AI confidence in insight extraction")
    source_attribution: str = Field(..., min_length=5, max_length=200, description="Reference to source topic")
    numerical_values: Optional[List[float]] = Field(default=None, max_items=10, description="Extracted numbers for quantitative insights")
    units: Optional[str] = Field(None, max_length=50, description="Units for numerical values")
    category_tags: Optional[List[str]] = Field(default=None, max_items=5, description="Categorical tags for insight")
    
    @validator('insight_text')
    def validate_insight_text(cls, v):
        if not v.strip():
            raise ValueError('Insight text cannot be empty')
        
        text = v.strip()
        # Ensure it's a complete sentence
        if not text.endswith(('.', '!', '?')):
            text += '.'
        
        # Check for minimum meaningful content
        word_count = len(text.split())
        if word_count < 3:
            raise ValueError('Insight text must contain at least 3 words')
        
        return text
    
    @validator('numerical_values')
    def validate_numerical_values(cls, v, values):
        if values.get('insight_type') == InsightType.QUANTITATIVE:
            if not v:
                raise ValueError('Quantitative insights must include numerical values')
            # Check for valid numbers
            for num in v:
                if not isinstance(num, (int, float)) or num < 0:
                    raise ValueError('Numerical values must be non-negative numbers')
        return v
    
    @validator('category_tags')
    def validate_category_tags(cls, v):
        if v:
            # Clean and validate tags
            cleaned_tags = []
            for tag in v:
                cleaned = tag.strip().lower()
                if len(cleaned) >= 2 and cleaned not in cleaned_tags:
                    cleaned_tags.append(cleaned)
            return cleaned_tags[:5]  # Limit to 5 tags
        return v
    
    def get_confidence_level(self) -> ConfidenceLevel:
        """Get categorical confidence level"""
        if self.confidence_score <= 40:
            return ConfidenceLevel.LOW
        elif self.confidence_score <= 70:
            return ConfidenceLevel.MEDIUM
        elif self.confidence_score <= 85:
            return ConfidenceLevel.HIGH
        else:
            return ConfidenceLevel.VERY_HIGH
    
    def is_high_value(self, confidence_threshold: int = 70) -> bool:
        """Check if insight meets high-value criteria"""
        return self.confidence_score >= confidence_threshold


class AIStage2Output(BaseModel):
    """Complete Stage 2 processing output"""
    model_config = ConfigDict(extra='forbid')
    
    video_id: str = Field(..., min_length=11, max_length=11, description="YouTube video ID")
    processing_timestamp: datetime = Field(default_factory=datetime.utcnow, description="When processing occurred")
    model_used: str = Field(..., min_length=1, description="AI model used for processing")
    source_summary_count: int = Field(..., ge=1, description="Number of input topic summaries")
    total_insights_generated: int = Field(..., ge=1, description="Total atomic insights created")
    quantitative_insights: List[AtomicInsight] = Field(default_factory=list, description="Quantitative insights")
    qualitative_insights: List[AtomicInsight] = Field(default_factory=list, description="Qualitative insights")
    filtering_notes: Optional[str] = Field(None, max_length=1000, description="Notes on content filtering")
    
    @validator('quantitative_insights')
    def validate_quantitative_insights(cls, v):
        for insight in v:
            if insight.insight_type != InsightType.QUANTITATIVE:
                raise ValueError('All quantitative insights must have insight_type=quantitative')
        return v
    
    @validator('qualitative_insights')
    def validate_qualitative_insights(cls, v):
        for insight in v:
            if insight.insight_type != InsightType.QUALITATIVE:
                raise ValueError('All qualitative insights must have insight_type=qualitative')
        return v
    
    @validator('total_insights_generated')
    def validate_total_insights(cls, v, values):
        quant_count = len(values.get('quantitative_insights', []))
        qual_count = len(values.get('qualitative_insights', []))
        actual_total = quant_count + qual_count
        
        if actual_total != v:
            raise ValueError(f'total_insights_generated ({v}) must match sum of insights ({actual_total})')
        return v
    
    def get_all_insights(self) -> List[AtomicInsight]:
        """Get all insights combined"""
        return self.quantitative_insights + self.qualitative_insights
    
    def get_high_confidence_insights(self, threshold: int = 70) -> List[AtomicInsight]:
        """Get insights above confidence threshold"""
        return [insight for insight in self.get_all_insights() if insight.confidence_score >= threshold]
    
    def get_average_confidence(self) -> float:
        """Calculate average confidence across all insights"""
        all_insights = self.get_all_insights()
        if not all_insights:
            return 0.0
        return sum(insight.confidence_score for insight in all_insights) / len(all_insights)
    
    def get_insights_by_category(self, category: str) -> List[AtomicInsight]:
        """Get insights containing specific category tag"""
        category_lower = category.lower()
        return [
            insight for insight in self.get_all_insights()
            if insight.category_tags and category_lower in insight.category_tags
        ]


# Stage 3 Models - Vector Embedding Generation

class EmbeddingVector(BaseModel):
    """Vector embedding representation"""
    model_config = ConfigDict(extra='forbid')
    
    insight_id: int = Field(..., ge=1, description="Reference to atomic insight")
    vector_data: List[float] = Field(..., min_items=50, max_items=4096, description="Embedding vector values")
    vector_dimension: int = Field(..., ge=50, le=4096, description="Dimension of embedding vector")
    model_used: str = Field(..., min_length=1, description="Embedding model used")
    generation_timestamp: datetime = Field(default_factory=datetime.utcnow, description="When embedding was generated")
    
    @validator('vector_data')
    def validate_vector_data(cls, v, values):
        if len(v) != values.get('vector_dimension', 0):
            raise ValueError('vector_data length must match vector_dimension')
        
        # Check for valid float values
        for val in v:
            if not isinstance(val, (int, float)) or abs(val) > 10.0:
                raise ValueError('Vector values must be reasonable float numbers (-10 to 10)')
        
        return v
    
    def get_vector_norm(self) -> float:
        """Calculate L2 norm of vector"""
        return sum(x * x for x in self.vector_data) ** 0.5


class AIStage3Output(BaseModel):
    """Complete Stage 3 processing output (embeddings)"""
    model_config = ConfigDict(extra='forbid')
    
    video_id: str = Field(..., min_length=11, max_length=11, description="YouTube video ID")
    processing_timestamp: datetime = Field(default_factory=datetime.utcnow, description="When processing occurred")
    embedding_model: str = Field(..., min_length=1, description="Embedding model used")
    total_insights_processed: int = Field(..., ge=1, description="Number of insights processed")
    successful_embeddings: int = Field(..., ge=0, description="Number of successful embeddings")
    failed_embeddings: int = Field(default=0, ge=0, description="Number of failed embeddings")
    embeddings: List[EmbeddingVector] = Field(default_factory=list, description="Generated embeddings")
    processing_errors: Optional[List[str]] = Field(default=None, description="Errors encountered during processing")
    
    @validator('successful_embeddings')
    def validate_successful_embeddings(cls, v, values):
        actual_count = len(values.get('embeddings', []))
        if actual_count != v:
            raise ValueError(f'successful_embeddings ({v}) must match embeddings count ({actual_count})')
        return v
    
    @validator('failed_embeddings')
    def validate_failed_embeddings(cls, v, values):
        total = values.get('total_insights_processed', 0)
        successful = values.get('successful_embeddings', 0)
        expected_failed = total - successful
        
        if v != expected_failed:
            raise ValueError(f'failed_embeddings ({v}) must equal total - successful ({expected_failed})')
        return v
    
    def get_success_rate(self) -> float:
        """Calculate embedding success rate"""
        if self.total_insights_processed == 0:
            return 0.0
        return self.successful_embeddings / self.total_insights_processed
    
    def is_processing_successful(self, minimum_success_rate: float = 0.9) -> bool:
        """Check if processing meets success criteria"""
        return self.get_success_rate() >= minimum_success_rate


# Processing Pipeline Models

class VideoProcessingResult(BaseModel):
    """Complete processing result for a single video"""
    model_config = ConfigDict(extra='forbid')
    
    video_id: str = Field(..., min_length=11, max_length=11, description="YouTube video ID")
    processing_started: datetime = Field(..., description="When processing began")
    processing_completed: Optional[datetime] = Field(None, description="When processing finished")
    stage_1_result: Optional[AIStage1Output] = None
    stage_2_result: Optional[AIStage2Output] = None
    stage_3_result: Optional[AIStage3Output] = None
    current_stage: ProcessingStage = Field(default=ProcessingStage.STAGE_1)
    overall_status: ProcessingStatus = Field(default=ProcessingStatus.PENDING)
    error_messages: List[str] = Field(default_factory=list, description="Errors encountered")
    
    def get_processing_duration(self) -> Optional[float]:
        """Get processing duration in seconds"""
        if self.processing_completed and self.processing_started:
            return (self.processing_completed - self.processing_started).total_seconds()
        return None
    
    def is_stage_complete(self, stage: ProcessingStage) -> bool:
        """Check if a specific stage is complete"""
        if stage == ProcessingStage.STAGE_1:
            return self.stage_1_result is not None
        elif stage == ProcessingStage.STAGE_2:
            return self.stage_2_result is not None
        elif stage == ProcessingStage.EMBEDDING:
            return self.stage_3_result is not None
        return False
    
    def get_total_insights_count(self) -> int:
        """Get total number of insights generated"""
        if self.stage_2_result:
            return self.stage_2_result.total_insights_generated
        return 0
    
    def get_overall_confidence(self) -> float:
        """Get overall confidence score across all stages"""
        confidences = []
        
        if self.stage_1_result:
            confidences.append(self.stage_1_result.get_average_confidence())
        
        if self.stage_2_result:
            confidences.append(self.stage_2_result.get_average_confidence())
        
        if confidences:
            return sum(confidences) / len(confidences)
        return 0.0


class BatchProcessingResult(BaseModel):
    """Results from processing multiple videos"""
    model_config = ConfigDict(extra='forbid')
    
    batch_id: str = Field(..., min_length=1, description="Unique batch identifier")
    processing_started: datetime = Field(..., description="When batch processing began")
    processing_completed: Optional[datetime] = Field(None, description="When batch processing finished")
    total_videos: int = Field(..., ge=1, description="Total videos in batch")
    completed_videos: int = Field(default=0, ge=0, description="Successfully completed videos")
    failed_videos: int = Field(default=0, ge=0, description="Failed videos")
    video_results: List[VideoProcessingResult] = Field(default_factory=list, description="Individual video results")
    
    @validator('completed_videos')
    def validate_completed_videos(cls, v, values):
        if v > values.get('total_videos', 0):
            raise ValueError('completed_videos cannot exceed total_videos')
        return v
    
    @validator('failed_videos')
    def validate_failed_videos(cls, v, values):
        total = values.get('total_videos', 0)
        completed = values.get('completed_videos', 0)
        if v + completed > total:
            raise ValueError('failed_videos + completed_videos cannot exceed total_videos')
        return v
    
    def get_success_rate(self) -> float:
        """Calculate batch success rate"""
        if self.total_videos == 0:
            return 0.0
        return self.completed_videos / self.total_videos
    
    def get_average_processing_time(self) -> Optional[float]:
        """Get average processing time per video in seconds"""
        durations = []
        for result in self.video_results:
            duration = result.get_processing_duration()
            if duration is not None:
                durations.append(duration)
        
        if durations:
            return sum(durations) / len(durations)
        return None
    
    def get_failed_video_ids(self) -> List[str]:
        """Get list of failed video IDs"""
        return [
            result.video_id for result in self.video_results 
            if result.overall_status == ProcessingStatus.FAILED
        ]


# Configuration Models

class AIProcessingConfig(BaseModel):
    """Configuration for AI processing pipeline"""
    model_config = ConfigDict(extra='forbid')
    
    gemini_api_key: str = Field(..., min_length=32, description="Gemini API key")
    stage_1_model: str = Field(default="gemini-2.5-flash", description="Model for stage 1 processing")
    stage_2_model: str = Field(default="gemini-2.5-pro", description="Model for stage 2 processing")
    embedding_model: str = Field(default="text-embedding-004", description="Model for embeddings")
    max_retries: int = Field(default=3, ge=1, le=10, description="Maximum retry attempts")
    retry_delay: float = Field(default=1.0, ge=0.1, le=60.0, description="Retry delay in seconds")
    batch_size: int = Field(default=10, ge=1, le=100, description="Batch processing size")
    confidence_threshold: int = Field(default=70, ge=1, le=100, description="Minimum confidence threshold")
    enable_stage_1: bool = Field(default=True, description="Enable stage 1 processing")
    enable_stage_2: bool = Field(default=True, description="Enable stage 2 processing")
    enable_embeddings: bool = Field(default=True, description="Enable embedding generation")
    
    @validator('gemini_api_key')
    def validate_api_key(cls, v):
        if not v.strip():
            raise ValueError('Gemini API key cannot be empty')
        return v.strip()
    
    def get_enabled_stages(self) -> List[ProcessingStage]:
        """Get list of enabled processing stages"""
        stages = []
        if self.enable_stage_1:
            stages.append(ProcessingStage.STAGE_1)
        if self.enable_stage_2:
            stages.append(ProcessingStage.STAGE_2)
        if self.enable_embeddings:
            stages.append(ProcessingStage.EMBEDDING)
        return stages