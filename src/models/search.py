"""Pydantic models for search functionality

Provides validation for:
- Search requests and parameters
- Search results and ranking
- Hybrid search combining FTS5 and vector similarity
- Query utilities and response formatting
"""

from pydantic import BaseModel, Field, validator, ConfigDict
from typing import List, Optional, Dict, Any
from datetime import datetime
from enum import Enum
from .ai_processing import InsightType, SourceType, ConfidenceLevel


class SearchError(Exception):
    """Exception for search-related errors"""
    pass


class SearchType(str, Enum):
    """Type of search to perform"""
    FULL_TEXT = "full_text"      # FTS5 search
    SEMANTIC = "semantic"        # Vector similarity search
    HYBRID = "hybrid"           # Combined FTS5 + vector search


class SortOrder(str, Enum):
    """Sort order for search results"""
    RELEVANCE = "relevance"     # By search score/similarity
    CONFIDENCE = "confidence"   # By AI confidence score
    DATE = "date"              # By video publication date
    POPULARITY = "popularity"   # By video like count


class SortDirection(str, Enum):
    """Sort direction"""
    DESC = "desc"              # Descending (highest first)
    ASC = "asc"               # Ascending (lowest first)


# Search Request Models

class SearchFilters(BaseModel):
    """Filters for search queries"""
    model_config = ConfigDict(extra='forbid')
    
    insight_type: Optional[InsightType] = Field(None, description="Filter by insight type")
    source_type: Optional[SourceType] = Field(None, description="Filter by source type")
    confidence_min: Optional[int] = Field(None, ge=1, le=100, description="Minimum confidence score")
    confidence_max: Optional[int] = Field(None, ge=1, le=100, description="Maximum confidence score")
    channel_ids: Optional[List[str]] = Field(None, max_items=10, description="Filter by specific channels")
    video_ids: Optional[List[str]] = Field(None, max_items=100, description="Filter by specific videos")
    date_from: Optional[datetime] = Field(None, description="Filter videos published after this date")
    date_to: Optional[datetime] = Field(None, description="Filter videos published before this date")
    has_numerical_values: Optional[bool] = Field(None, description="Filter insights with numerical data")
    category_tags: Optional[List[str]] = Field(None, max_items=5, description="Filter by category tags")
    
    @validator('confidence_max')
    def validate_confidence_range(cls, v, values):
        confidence_min = values.get('confidence_min')
        if confidence_min is not None and v is not None:
            if v < confidence_min:
                raise ValueError('confidence_max must be >= confidence_min')
        return v
    
    @validator('date_to')
    def validate_date_range(cls, v, values):
        date_from = values.get('date_from')
        if date_from is not None and v is not None:
            if v < date_from:
                raise ValueError('date_to must be >= date_from')
        return v
    
    @validator('channel_ids')
    def validate_channel_ids(cls, v):
        if v:
            for channel_id in v:
                if not channel_id.startswith('UC') or len(channel_id) != 24:
                    raise ValueError(f'Invalid channel ID format: {channel_id}')
        return v
    
    @validator('video_ids')
    def validate_video_ids(cls, v):
        if v:
            for video_id in v:
                if len(video_id) != 11:
                    raise ValueError(f'Invalid video ID format: {video_id}')
        return v


class SearchRequest(BaseModel):
    """Search request configuration"""
    model_config = ConfigDict(extra='forbid')
    
    query: str = Field(..., min_length=1, max_length=500, description="Search query text")
    search_type: SearchType = Field(default=SearchType.HYBRID, description="Type of search to perform")
    limit: int = Field(default=20, ge=1, le=1000, description="Maximum number of results")
    offset: int = Field(default=0, ge=0, description="Offset for pagination")
    filters: Optional[SearchFilters] = Field(None, description="Additional search filters")
    sort_by: SortOrder = Field(default=SortOrder.RELEVANCE, description="Sort order for results")
    sort_direction: SortDirection = Field(default=SortDirection.DESC, description="Sort direction")
    include_metadata: bool = Field(default=True, description="Include video metadata in results")
    include_embeddings: bool = Field(default=False, description="Include embedding vectors in results")
    similarity_threshold: Optional[float] = Field(None, ge=0.0, le=1.0, description="Minimum similarity for vector search")
    
    # Hybrid search specific parameters
    text_weight: float = Field(default=0.5, ge=0.0, le=1.0, description="Weight for text search in hybrid mode")
    semantic_weight: float = Field(default=0.5, ge=0.0, le=1.0, description="Weight for semantic search in hybrid mode")
    rrf_constant: int = Field(default=60, ge=1, le=1000, description="RRF constant for rank fusion")
    
    @validator('query')
    def validate_query(cls, v):
        if not v.strip():
            raise ValueError('Search query cannot be empty')
        return v.strip()
    
    @validator('semantic_weight')
    def validate_weights(cls, v, values):
        text_weight = values.get('text_weight', 0.5)
        total_weight = text_weight + v
        if abs(total_weight - 1.0) > 0.001:  # Allow small floating point errors
            raise ValueError('text_weight + semantic_weight must equal 1.0')
        return v
    
    @validator('similarity_threshold')
    def validate_similarity_threshold(cls, v, values):
        search_type = values.get('search_type')
        if search_type in [SearchType.SEMANTIC, SearchType.HYBRID] and v is None:
            return 0.6  # Default threshold for semantic search
        return v


# Search Result Models

# SearchResult will be defined as alias below

class SearchMatch(BaseModel):
    """Individual search result match"""
    model_config = ConfigDict(extra='forbid')
    
    insight_id: int = Field(..., description="Atomic insight ID")
    insight_text: str = Field(..., description="The matching insight text")
    insight_type: InsightType = Field(..., description="Type of insight")
    confidence_score: int = Field(..., ge=1, le=100, description="AI confidence score")
    source_type: SourceType = Field(..., description="Source type of the insight")
    
    # Search relevance scoring
    relevance_score: float = Field(..., ge=0.0, le=1.0, description="Overall relevance score")
    text_score: Optional[float] = Field(None, ge=0.0, le=1.0, description="FTS5 text search score")
    semantic_score: Optional[float] = Field(None, ge=0.0, le=1.0, description="Vector similarity score")
    
    # Source information
    video_id: str = Field(..., description="Source video ID")
    summary_id: int = Field(..., description="Source topic summary ID")
    
    # Optional metadata
    numerical_values: Optional[List[float]] = Field(None, description="Numerical values if quantitative")
    units: Optional[str] = Field(None, description="Units for numerical values")
    category_tags: Optional[List[str]] = Field(None, description="Category tags")
    like_count: Optional[int] = Field(None, description="Like count from source")
    
    # Optional embedding data
    embedding_vector: Optional[List[float]] = Field(None, description="Embedding vector if requested")
    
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
    
    def is_quantitative_with_values(self) -> bool:
        """Check if this is a quantitative insight with numerical data"""
        return (self.insight_type == InsightType.QUANTITATIVE and 
                self.numerical_values is not None and 
                len(self.numerical_values) > 0)


class VideoMetadata(BaseModel):
    """Video metadata for search results"""
    model_config = ConfigDict(extra='forbid')
    
    video_id: str = Field(..., description="YouTube video ID")
    video_title: str = Field(..., description="Video title")
    channel_id: str = Field(..., description="Channel ID")
    channel_name: str = Field(..., description="Channel name")
    published_date: datetime = Field(..., description="Video publication date")
    duration_seconds: int = Field(..., description="Video duration")
    view_count: int = Field(..., description="Video view count")
    like_count: int = Field(..., description="Video like count")
    
    def get_youtube_url(self) -> str:
        """Get YouTube watch URL for the video"""
        return f"https://www.youtube.com/watch?v={self.video_id}"
    
    def get_channel_url(self) -> str:
        """Get YouTube channel URL"""
        return f"https://www.youtube.com/channel/{self.channel_id}"


class SearchResultGroup(BaseModel):
    """Group of search results from the same video"""
    model_config = ConfigDict(extra='forbid')
    
    video_metadata: VideoMetadata = Field(..., description="Video information")
    matches: List[SearchMatch] = Field(..., min_items=1, description="Matching insights from this video")
    total_matches: int = Field(..., ge=1, description="Total matches found in this video")
    average_relevance: float = Field(..., ge=0.0, le=1.0, description="Average relevance score")
    highest_confidence: int = Field(..., ge=1, le=100, description="Highest confidence score in group")
    
    @validator('total_matches')
    def validate_total_matches(cls, v, values):
        matches = values.get('matches', [])
        if len(matches) != v:
            raise ValueError('total_matches must equal length of matches list')
        return v
    
    def get_quantitative_matches(self) -> List[SearchMatch]:
        """Get only quantitative insights from this group"""
        return [match for match in self.matches if match.insight_type == InsightType.QUANTITATIVE]
    
    def get_qualitative_matches(self) -> List[SearchMatch]:
        """Get only qualitative insights from this group"""
        return [match for match in self.matches if match.insight_type == InsightType.QUALITATIVE]
    
    def get_high_confidence_matches(self, threshold: int = 70) -> List[SearchMatch]:
        """Get matches above confidence threshold"""
        return [match for match in self.matches if match.confidence_score >= threshold]


class SearchStats(BaseModel):
    """Statistics about search execution and results"""
    model_config = ConfigDict(extra='forbid')
    
    total_results: int = Field(..., ge=0, description="Total number of matching insights")
    results_returned: int = Field(..., ge=0, description="Number of results in this response")
    search_time_ms: float = Field(..., ge=0.0, description="Search execution time in milliseconds")
    query_processed: str = Field(..., description="Processed/normalized query")
    search_type_used: SearchType = Field(..., description="Actual search type executed")
    
    # Breakdown by type and source
    quantitative_count: int = Field(default=0, ge=0, description="Number of quantitative insights")
    qualitative_count: int = Field(default=0, ge=0, description="Number of qualitative insights")
    transcript_source_count: int = Field(default=0, ge=0, description="Insights from transcripts")
    comment_source_count: int = Field(default=0, ge=0, description="Insights from comments")
    
    # Video coverage
    unique_videos: int = Field(default=0, ge=0, description="Number of unique videos in results")
    unique_channels: int = Field(default=0, ge=0, description="Number of unique channels in results")
    
    @validator('results_returned')
    def validate_results_returned(cls, v, values):
        total = values.get('total_results', 0)
        if v > total:
            raise ValueError('results_returned cannot exceed total_results')
        return v


class HybridSearchResponse(BaseModel):
    """Complete response for hybrid search queries"""
    model_config = ConfigDict(extra='forbid')
    
    request: SearchRequest = Field(..., description="Original search request")
    stats: SearchStats = Field(..., description="Search execution statistics")
    results: List[SearchMatch] = Field(default_factory=list, description="Search results")
    grouped_results: Optional[List[SearchResultGroup]] = Field(None, description="Results grouped by video")
    facets: Optional[Dict[str, Dict[str, int]]] = Field(None, description="Result facets for filtering")
    suggestions: Optional[List[str]] = Field(None, description="Query suggestions")
    
    # Pagination
    has_more: bool = Field(default=False, description="Whether more results are available")
    next_offset: Optional[int] = Field(None, description="Offset for next page")
    
    def get_page_info(self) -> Dict[str, Any]:
        """Get pagination information"""
        return {
            'current_page': (self.request.offset // self.request.limit) + 1,
            'page_size': self.request.limit,
            'total_results': self.stats.total_results,
            'total_pages': (self.stats.total_results + self.request.limit - 1) // self.request.limit,
            'has_next': self.has_more,
            'has_previous': self.request.offset > 0
        }
    
    def get_high_confidence_results(self, threshold: int = 70) -> List[SearchMatch]:
        """Get results above confidence threshold"""
        return [result for result in self.results if result.confidence_score >= threshold]
    
    def get_results_by_type(self, insight_type: InsightType) -> List[SearchMatch]:
        """Get results filtered by insight type"""
        return [result for result in self.results if result.insight_type == insight_type]


# Query Utility Models

class QuerySuggestion(BaseModel):
    """Query suggestion for autocomplete"""
    model_config = ConfigDict(extra='forbid')
    
    suggestion: str = Field(..., min_length=1, max_length=200, description="Suggested query text")
    frequency: int = Field(default=1, ge=1, description="How often this query is used")
    result_count: int = Field(default=0, ge=0, description="Expected number of results")
    category: Optional[str] = Field(None, description="Suggestion category")


class PopularQuery(BaseModel):
    """Popular search query tracking"""
    model_config = ConfigDict(extra='forbid')
    
    query: str = Field(..., min_length=1, max_length=500, description="Search query")
    search_count: int = Field(..., ge=1, description="Number of times searched")
    last_searched: datetime = Field(..., description="Last search timestamp")
    average_results: float = Field(default=0.0, ge=0.0, description="Average number of results")
    success_rate: float = Field(default=1.0, ge=0.0, le=1.0, description="Rate of successful searches")


class SearchAnalytics(BaseModel):
    """Analytics for search system performance"""
    model_config = ConfigDict(extra='forbid')
    
    total_searches: int = Field(default=0, ge=0, description="Total searches performed")
    unique_queries: int = Field(default=0, ge=0, description="Number of unique queries")
    average_response_time_ms: float = Field(default=0.0, ge=0.0, description="Average response time")
    search_type_breakdown: Dict[SearchType, int] = Field(default_factory=dict, description="Usage by search type")
    popular_queries: List[PopularQuery] = Field(default_factory=list, description="Most popular queries")
    zero_result_queries: List[str] = Field(default_factory=list, description="Queries with no results")
    
    def get_search_type_percentages(self) -> Dict[SearchType, float]:
        """Get search type usage as percentages"""
        if self.total_searches == 0:
            return {search_type: 0.0 for search_type in SearchType}
        
        return {
            search_type: (count / self.total_searches) * 100
            for search_type, count in self.search_type_breakdown.items()
        }


# Configuration Models

class SearchConfig(BaseModel):
    """Configuration for search functionality"""
    model_config = ConfigDict(extra='forbid')
    
    # Default search parameters
    default_limit: int = Field(default=20, ge=1, le=1000, description="Default result limit")
    max_limit: int = Field(default=1000, ge=1, le=10000, description="Maximum result limit")
    default_similarity_threshold: float = Field(default=0.6, ge=0.0, le=1.0, description="Default similarity threshold")
    
    # Hybrid search defaults
    default_text_weight: float = Field(default=0.5, ge=0.0, le=1.0, description="Default text search weight")
    default_semantic_weight: float = Field(default=0.5, ge=0.0, le=1.0, description="Default semantic search weight")
    default_rrf_constant: int = Field(default=60, ge=1, le=1000, description="Default RRF constant")
    
    # Performance settings
    search_timeout_seconds: float = Field(default=10.0, ge=1.0, le=300.0, description="Search timeout")
    enable_caching: bool = Field(default=True, description="Enable result caching")
    cache_ttl_seconds: int = Field(default=3600, ge=60, le=86400, description="Cache TTL")
    
    # Feature flags
    enable_query_suggestions: bool = Field(default=True, description="Enable query suggestions")
    enable_faceted_search: bool = Field(default=True, description="Enable faceted search")
    enable_analytics: bool = Field(default=True, description="Enable search analytics")
    enable_grouping: bool = Field(default=True, description="Enable result grouping by video")
    
    @validator('default_semantic_weight')
    def validate_default_weights(cls, v, values):
        text_weight = values.get('default_text_weight', 0.5)
        if abs(text_weight + v - 1.0) > 0.001:
            raise ValueError('default_text_weight + default_semantic_weight must equal 1.0')
        return v


# Compatibility aliases for services
class SearchResult(SearchMatch):
    """Alias for SearchMatch for backwards compatibility"""
    # Additional fields expected by services
    video_title: Optional[str] = Field(None, description="Video title")
    channel_title: Optional[str] = Field(None, description="Channel name")
    search_score: Optional[float] = Field(None, description="Search relevance score")
    search_method: Optional[str] = Field(None, description="Search method used")
    similarity_score: Optional[float] = Field(None, description="Similarity score if semantic")
    fts_rank: Optional[int] = Field(None, description="FTS5 rank if text search")
    vector_rank: Optional[int] = Field(None, description="Vector rank if semantic search")
    source_attribution: Optional[str] = Field(None, description="Source attribution")


class SearchResponse(BaseModel):
    """Search response with results and metadata"""
    model_config = ConfigDict(extra='forbid')
    
    results: List[SearchResult] = Field(default_factory=list, description="Search results")
    total_results: int = Field(default=0, description="Total number of results")
    search_time_seconds: float = Field(default=0.0, description="Search execution time")
    search_method: str = Field(default="unknown", description="Search method used")
    query: str = Field(default="", description="Original query")
    from_cache: bool = Field(default=False, description="Whether result was cached")
    rrf_parameters: Optional[Dict[str, Any]] = Field(None, description="RRF parameters for hybrid search")