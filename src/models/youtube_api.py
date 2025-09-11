"""Pydantic models for YouTube API responses

Provides validation for all YouTube Data API v3 responses including:
- Channel information and metadata
- Video details and statistics
- Comment threads and replies
- Playlist items and video lists
"""

from pydantic import BaseModel, Field, validator, ConfigDict
from typing import List, Optional, Dict, Any
from datetime import datetime
from enum import Enum


class YouTubeAPIError(Exception):
    """Exception for YouTube API validation errors"""
    pass


class PrivacyStatus(str, Enum):
    """YouTube video privacy status"""
    PUBLIC = "public"
    UNLISTED = "unlisted"
    PRIVATE = "private"


class VideoDefinition(str, Enum):
    """YouTube video definition quality"""
    HD = "hd"
    SD = "sd"


class YouTubeThumbnail(BaseModel):
    """YouTube thumbnail information"""
    model_config = ConfigDict(extra='forbid')
    
    url: str = Field(..., description="Thumbnail image URL")
    width: int = Field(..., ge=1, description="Thumbnail width in pixels")
    height: int = Field(..., ge=1, description="Thumbnail height in pixels")


class YouTubeThumbnails(BaseModel):
    """Collection of YouTube thumbnails in different sizes"""
    model_config = ConfigDict(extra='forbid')
    
    default: Optional[YouTubeThumbnail] = None
    medium: Optional[YouTubeThumbnail] = None
    high: Optional[YouTubeThumbnail] = None
    standard: Optional[YouTubeThumbnail] = None
    maxres: Optional[YouTubeThumbnail] = None


class YouTubeChannelSnippet(BaseModel):
    """YouTube channel snippet information"""
    model_config = ConfigDict(extra='forbid')
    
    title: str = Field(..., min_length=1, max_length=100, description="Channel name")
    description: str = Field(default="", max_length=5000, description="Channel description")
    published_at: datetime = Field(..., alias="publishedAt", description="Channel creation date")
    thumbnails: Optional[YouTubeThumbnails] = None
    default_language: Optional[str] = Field(None, alias="defaultLanguage")
    localized: Optional[Dict[str, str]] = None
    
    @validator('title')
    def validate_title(cls, v):
        if not v.strip():
            raise ValueError('Channel title cannot be empty')
        return v.strip()


class YouTubeChannelStatistics(BaseModel):
    """YouTube channel statistics"""
    model_config = ConfigDict(extra='forbid')
    
    view_count: int = Field(default=0, ge=0, alias="viewCount", description="Total channel views")
    subscriber_count: int = Field(default=0, ge=0, alias="subscriberCount", description="Subscriber count")
    video_count: int = Field(default=0, ge=0, alias="videoCount", description="Total videos published")
    hidden_subscriber_count: bool = Field(default=False, alias="hiddenSubscriberCount")


class YouTubeChannelInfo(BaseModel):
    """Complete YouTube channel information"""
    model_config = ConfigDict(extra='forbid')
    
    channel_id: str = Field(..., alias="id", min_length=24, max_length=24, description="YouTube channel ID")
    snippet: YouTubeChannelSnippet
    statistics: Optional[YouTubeChannelStatistics] = None
    
    @validator('channel_id')
    def validate_channel_id(cls, v):
        if not v.startswith('UC'):
            raise ValueError('Channel ID must start with "UC"')
        return v


class YouTubeVideoSnippet(BaseModel):
    """YouTube video snippet information"""
    model_config = ConfigDict(extra='forbid')
    
    published_at: datetime = Field(..., alias="publishedAt", description="Video publish date")
    channel_id: str = Field(..., alias="channelId", min_length=24, max_length=24)
    title: str = Field(..., min_length=1, max_length=300, description="Video title")
    description: str = Field(default="", max_length=5000, description="Video description")
    thumbnails: Optional[YouTubeThumbnails] = None
    channel_title: str = Field(..., alias="channelTitle", min_length=1, max_length=100)
    tags: Optional[List[str]] = None
    category_id: Optional[str] = Field(None, alias="categoryId")
    live_broadcast_content: Optional[str] = Field(None, alias="liveBroadcastContent")
    default_language: Optional[str] = Field(None, alias="defaultLanguage")
    localized: Optional[Dict[str, str]] = None
    
    @validator('title')
    def validate_title(cls, v):
        if not v.strip():
            raise ValueError('Video title cannot be empty')
        return v.strip()
    
    @validator('channel_id')
    def validate_channel_id(cls, v):
        if not v.startswith('UC'):
            raise ValueError('Channel ID must start with "UC"')
        return v


class YouTubeVideoStatistics(BaseModel):
    """YouTube video statistics"""
    model_config = ConfigDict(extra='forbid')
    
    view_count: int = Field(default=0, ge=0, alias="viewCount", description="Video view count")
    like_count: int = Field(default=0, ge=0, alias="likeCount", description="Video like count")
    dislike_count: int = Field(default=0, ge=0, alias="dislikeCount", description="Video dislike count")
    favorite_count: int = Field(default=0, ge=0, alias="favoriteCount")
    comment_count: int = Field(default=0, ge=0, alias="commentCount", description="Video comment count")


class YouTubeVideoContentDetails(BaseModel):
    """YouTube video content details"""
    model_config = ConfigDict(extra='forbid')
    
    duration: str = Field(..., description="Video duration in ISO 8601 format")
    dimension: str = Field(default="2d", description="Video dimension (2d/3d)")
    definition: VideoDefinition = Field(default=VideoDefinition.HD)
    caption: str = Field(default="false", description="Whether captions are available")
    licensed_content: bool = Field(default=False, alias="licensedContent")
    
    @validator('duration')
    def validate_duration(cls, v):
        # Basic ISO 8601 duration validation (PT#M#S format)
        if not v.startswith('PT'):
            raise ValueError('Duration must be in ISO 8601 format (PT...)')
        return v


class YouTubeVideoMetadata(BaseModel):
    """Complete YouTube video metadata"""
    model_config = ConfigDict(extra='forbid')
    
    video_id: str = Field(..., alias="id", min_length=11, max_length=11, description="YouTube video ID")
    snippet: YouTubeVideoSnippet
    statistics: Optional[YouTubeVideoStatistics] = None
    content_details: Optional[YouTubeVideoContentDetails] = Field(None, alias="contentDetails")
    
    @validator('video_id')
    def validate_video_id(cls, v):
        # YouTube video IDs are 11 characters of base64-like encoding
        if len(v) != 11:
            raise ValueError('Video ID must be exactly 11 characters')
        return v
    
    def get_duration_seconds(self) -> int:
        """Convert ISO 8601 duration to seconds"""
        if not self.content_details or not self.content_details.duration:
            return 0
        
        import re
        # Parse PT#H#M#S format
        pattern = r'PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?'
        match = re.match(pattern, self.content_details.duration)
        
        if not match:
            return 0
        
        hours = int(match.group(1) or 0)
        minutes = int(match.group(2) or 0)
        seconds = int(match.group(3) or 0)
        
        return hours * 3600 + minutes * 60 + seconds


class YouTubeCommentSnippet(BaseModel):
    """YouTube comment snippet information"""
    model_config = ConfigDict(extra='forbid')
    
    author_display_name: str = Field(..., alias="authorDisplayName", min_length=1, max_length=100)
    author_profile_image_url: Optional[str] = Field(None, alias="authorProfileImageUrl")
    author_channel_url: Optional[str] = Field(None, alias="authorChannelUrl")
    author_channel_id: Optional[Dict[str, str]] = Field(None, alias="authorChannelId")
    video_id: str = Field(..., alias="videoId", min_length=11, max_length=11)
    text_display: str = Field(..., alias="textDisplay", min_length=1, max_length=10000)
    text_original: str = Field(..., alias="textOriginal", min_length=1, max_length=10000)
    like_count: int = Field(default=0, ge=0, alias="likeCount")
    moderation_status: Optional[str] = Field(None, alias="moderationStatus")
    published_at: datetime = Field(..., alias="publishedAt")
    updated_at: datetime = Field(..., alias="updatedAt")
    
    @validator('author_display_name')
    def validate_author_name(cls, v):
        if not v.strip():
            raise ValueError('Author display name cannot be empty')
        return v.strip()
    
    @validator('text_display', 'text_original')
    def validate_comment_text(cls, v):
        if not v.strip():
            raise ValueError('Comment text cannot be empty')
        return v.strip()


class YouTubeCommentThread(BaseModel):
    """YouTube comment thread (top-level comment)"""
    model_config = ConfigDict(extra='forbid')
    
    comment_id: str = Field(..., alias="id", description="Comment thread ID")
    snippet: YouTubeCommentSnippet
    replies: Optional[Dict[str, Any]] = None  # We'll parse replies separately if needed
    
    def get_top_level_comment(self) -> "YouTubeComment":
        """Extract the top-level comment from the thread"""
        return YouTubeComment(
            comment_id=self.comment_id,
            video_id=self.snippet.video_id,
            author_name=self.snippet.author_display_name,
            comment_text=self.snippet.text_display,
            like_count=self.snippet.like_count,
            published_at=self.snippet.published_at
        )


class YouTubeComment(BaseModel):
    """Simplified YouTube comment model for database storage"""
    model_config = ConfigDict(extra='forbid')
    
    comment_id: str = Field(..., description="Unique comment identifier")
    video_id: str = Field(..., min_length=11, max_length=11, description="Associated video ID")
    author_name: str = Field(..., min_length=1, max_length=100, description="Comment author name")
    comment_text: str = Field(..., min_length=1, max_length=10000, description="Comment content")
    like_count: int = Field(default=0, ge=0, description="Comment like count")
    published_at: datetime = Field(..., description="Comment publication timestamp")
    
    @validator('author_name')
    def validate_author_name(cls, v):
        return v.strip()
    
    @validator('comment_text')
    def validate_comment_text(cls, v):
        return v.strip()


class YouTubePlaylistItem(BaseModel):
    """YouTube playlist item (video in a playlist)"""
    model_config = ConfigDict(extra='forbid')
    
    item_id: str = Field(..., alias="id", description="Playlist item ID")
    snippet: YouTubeVideoSnippet
    content_details: Optional[Dict[str, Any]] = Field(None, alias="contentDetails")
    
    def get_video_id(self) -> str:
        """Extract video ID from playlist item"""
        if self.content_details and 'videoId' in self.content_details:
            return self.content_details['videoId']
        return ""


class YouTubeAPIResponse(BaseModel):
    """Generic YouTube API response wrapper"""
    model_config = ConfigDict(extra='forbid')
    
    kind: str = Field(..., description="YouTube API response type")
    etag: str = Field(..., description="Response ETag for caching")
    next_page_token: Optional[str] = Field(None, alias="nextPageToken")
    prev_page_token: Optional[str] = Field(None, alias="prevPageToken")
    page_info: Optional[Dict[str, int]] = Field(None, alias="pageInfo")
    items: List[Dict[str, Any]] = Field(default_factory=list, description="Response items")
    
    def get_total_results(self) -> int:
        """Get total number of results from pageInfo"""
        if self.page_info and 'totalResults' in self.page_info:
            return self.page_info['totalResults']
        return len(self.items)
    
    def get_results_per_page(self) -> int:
        """Get results per page from pageInfo"""
        if self.page_info and 'resultsPerPage' in self.page_info:
            return self.page_info['resultsPerPage']
        return len(self.items)


class YouTubeChannelResponse(YouTubeAPIResponse):
    """YouTube channels.list API response"""
    items: List[YouTubeChannelInfo] = Field(default_factory=list)


class YouTubeVideoResponse(YouTubeAPIResponse):
    """YouTube videos.list API response"""
    items: List[YouTubeVideoMetadata] = Field(default_factory=list)


class YouTubeCommentResponse(YouTubeAPIResponse):
    """YouTube commentThreads.list API response"""
    items: List[YouTubeCommentThread] = Field(default_factory=list)


class YouTubePlaylistResponse(YouTubeAPIResponse):
    """YouTube playlistItems.list API response"""
    items: List[YouTubePlaylistItem] = Field(default_factory=list)


class YouTubeErrorDetail(BaseModel):
    """YouTube API error detail"""
    model_config = ConfigDict(extra='forbid')
    
    domain: str = Field(..., description="Error domain")
    reason: str = Field(..., description="Error reason code")
    message: str = Field(..., description="Human-readable error message")
    location_type: Optional[str] = Field(None, alias="locationType")
    location: Optional[str] = None


class YouTubeAPIErrorResponse(BaseModel):
    """YouTube API error response"""
    model_config = ConfigDict(extra='forbid')
    
    code: int = Field(..., description="HTTP error code")
    message: str = Field(..., description="Error message")
    errors: List[YouTubeErrorDetail] = Field(default_factory=list)
    
    def is_quota_exceeded(self) -> bool:
        """Check if error is due to quota exceeded"""
        return any(error.reason == 'quotaExceeded' for error in self.errors)
    
    def is_comments_disabled(self) -> bool:
        """Check if error is due to disabled comments"""
        return any(error.reason == 'commentsDisabled' for error in self.errors)
    
    def is_video_not_found(self) -> bool:
        """Check if error is due to video not found"""
        return any(error.reason == 'videoNotFound' for error in self.errors)


# Configuration and validation models

class YouTubeChannelConfig(BaseModel):
    """Configuration for YouTube channel processing"""
    model_config = ConfigDict(extra='forbid')
    
    channel_id: str = Field(..., min_length=24, max_length=24, description="YouTube channel ID")
    channel_name: Optional[str] = Field(None, min_length=1, max_length=100, description="Channel display name")
    max_videos: Optional[int] = Field(None, ge=1, le=10000, description="Maximum videos to process")
    include_comments: bool = Field(default=True, description="Whether to collect comments")
    include_transcripts: bool = Field(default=True, description="Whether to collect transcripts")
    
    @validator('channel_id')
    def validate_channel_id(cls, v):
        if not v.startswith('UC'):
            raise ValueError('Channel ID must start with "UC"')
        return v


class YouTubeAPIConfig(BaseModel):
    """Configuration for YouTube API integration"""
    model_config = ConfigDict(extra='forbid')
    
    api_key: str = Field(..., min_length=32, description="YouTube Data API v3 key")
    daily_quota_limit: int = Field(default=10000, ge=1000, description="Daily API quota limit")
    requests_per_minute: int = Field(default=100, ge=1, le=1000, description="Rate limit per minute")
    retry_attempts: int = Field(default=3, ge=1, le=10, description="Number of retry attempts")
    retry_delay: float = Field(default=1.0, ge=0.1, le=60.0, description="Initial retry delay in seconds")
    channels: List[YouTubeChannelConfig] = Field(default_factory=list, description="Channels to process")
    
    @validator('api_key')
    def validate_api_key(cls, v):
        if not v.strip():
            raise ValueError('API key cannot be empty')
        return v.strip()
    
    @validator('channels')
    def validate_channels(cls, v):
        if not v:
            raise ValueError('At least one channel must be configured')
        
        # Check for duplicate channel IDs
        channel_ids = [channel.channel_id for channel in v]
        if len(channel_ids) != len(set(channel_ids)):
            raise ValueError('Duplicate channel IDs found in configuration')
        
        return v