"""
YouTube Data API collector service with rate limiting and error handling.

This service implements comprehensive YouTube API integration following the PRP patterns:
- Exponential backoff for API failures
- Quota management and tracking
- Batch request optimization
- Graceful handling of disabled comments/private videos
"""

from typing import List, Dict, Any, Optional
from datetime import datetime
import os

from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

from ..models.youtube_api import (
    YouTubeVideoMetadata,
    YouTubeChannelInfo,
    YouTubeComment,
    YouTubeAPIResponse
)
from ..utils.logging_config import get_logger
from ..utils.error_handlers import (
    exponential_backoff_retry,
    YouTubeAPIError,
    QuotaExhaustedError
)
from ..utils.rate_limiter import YouTubeQuotaManager

logger = get_logger(__name__)


class YouTubeCollector:
    """
    YouTube Data API collector with comprehensive error handling and rate limiting.
    
    Features:
    - Quota tracking and management
    - Exponential backoff for API failures
    - Batch optimization for multiple video requests
    - Graceful handling of edge cases (private videos, disabled comments)
    """
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize YouTube collector with API key and rate limiting.
        
        Args:
            api_key: YouTube Data API v3 key (defaults to environment variable)
        """
        self.api_key = api_key or os.getenv('YOUTUBE_API_KEY')
        if not self.api_key:
            raise ValueError("YouTube API key is required")
        
        # Initialize YouTube API client
        self.youtube = build('youtube', 'v3', developerKey=self.api_key)
        
        # Initialize quota manager
        self.quota_manager = YouTubeQuotaManager()
        
        # Track session statistics
        self.session_stats = {
            'videos_processed': 0,
            'comments_collected': 0,
            'api_calls_made': 0,
            'quota_used': 0,
            'errors_encountered': 0,
            'start_time': datetime.now()
        }
        
        logger.info("🚀 YouTube collector initialized with quota management")
    
    @exponential_backoff_retry(max_retries=3, base_delay=1.0)
    async def get_channel_info(self, channel_id: str) -> YouTubeChannelInfo:
        """
        Get comprehensive channel information.
        
        Args:
            channel_id: YouTube channel ID
            
        Returns:
            YouTubeChannelInfo: Validated channel information
            
        Raises:
            YouTubeAPIError: If API request fails
            QuotaExhaustedError: If quota is exhausted
        """
        # Check quota before making request
        if not self.quota_manager.can_make_request(1):  # 1 unit for channel request
            raise QuotaExhaustedError("Insufficient quota for channel info request")
        
        try:
            logger.info(f"🔄 Fetching channel info for: {channel_id}")
            
            request = self.youtube.channels().list(
                part='snippet,statistics,contentDetails,brandingSettings',
                id=channel_id
            )
            response = request.execute()
            
            # Track quota usage
            self.quota_manager.consume_quota(1)
            self.session_stats['api_calls_made'] += 1
            self.session_stats['quota_used'] += 1
            
            if not response.get('items'):
                raise YouTubeAPIError(f"Channel not found: {channel_id}")
            
            channel_data = response['items'][0]
            channel_info = YouTubeChannelInfo(
                channel_id=channel_id,
                title=channel_data['snippet']['title'],
                description=channel_data['snippet']['description'],
                subscriber_count=int(channel_data['statistics'].get('subscriberCount', 0)),
                video_count=int(channel_data['statistics'].get('videoCount', 0)),
                view_count=int(channel_data['statistics'].get('viewCount', 0)),
                upload_playlist_id=channel_data['contentDetails']['relatedPlaylists']['uploads'],
                custom_url=channel_data['snippet'].get('customUrl'),
                country=channel_data['snippet'].get('country'),
                thumbnail_url=channel_data['snippet']['thumbnails']['default']['url']
            )
            
            logger.info(f"✅ Channel info collected: {channel_info.title} ({channel_info.subscriber_count:,} subscribers)")
            return channel_info
            
        except HttpError as e:
            self.session_stats['errors_encountered'] += 1
            if e.resp.status == 403:
                raise QuotaExhaustedError("YouTube API quota exceeded")
            elif e.resp.status == 404:
                raise YouTubeAPIError(f"Channel not found: {channel_id}")
            else:
                raise YouTubeAPIError(f"YouTube API error: {e}")
    
    @exponential_backoff_retry(max_retries=3, base_delay=1.0)
    async def get_channel_videos(
        self, 
        channel_id: str, 
        max_results: int = 50,
        published_after: Optional[datetime] = None
    ) -> List[YouTubeVideoMetadata]:
        """
        Get all videos from a channel with pagination support.
        
        Args:
            channel_id: YouTube channel ID
            max_results: Maximum number of videos to fetch
            published_after: Only fetch videos published after this date
            
        Returns:
            List[YouTubeVideoMetadata]: List of validated video metadata
        """
        # First get channel info to get upload playlist
        channel_info = await self.get_channel_info(channel_id)
        upload_playlist_id = channel_info.upload_playlist_id
        
        videos = []
        next_page_token = None
        collected_count = 0
        
        while collected_count < max_results:
            # Check quota before making request
            if not self.quota_manager.can_make_request(1):  # 1 unit for playlist request
                logger.warning("🟡 Quota limit reached, stopping video collection")
                break
            
            try:
                logger.info(f"🔄 Fetching videos from playlist: {upload_playlist_id} (page {len(videos) // 50 + 1})")
                
                request = self.youtube.playlistItems().list(
                    part='snippet,contentDetails',
                    playlistId=upload_playlist_id,
                    maxResults=min(50, max_results - collected_count),
                    pageToken=next_page_token
                )
                response = request.execute()
                
                # Track quota usage
                self.quota_manager.consume_quota(1)
                self.session_stats['api_calls_made'] += 1
                self.session_stats['quota_used'] += 1
                
                # Extract video IDs for batch metadata request
                video_ids = []
                for item in response.get('items', []):
                    video_id = item['contentDetails']['videoId']
                    published_at = datetime.fromisoformat(
                        item['snippet']['publishedAt'].replace('Z', '+00:00')
                    )
                    
                    # Filter by publish date if specified
                    if published_after and published_at < published_after:
                        continue
                    
                    video_ids.append(video_id)
                
                # Get detailed metadata for batch of videos
                if video_ids:
                    video_batch = await self._get_videos_batch(video_ids)
                    videos.extend(video_batch)
                    collected_count += len(video_batch)
                
                next_page_token = response.get('nextPageToken')
                if not next_page_token:
                    break
                    
            except HttpError as e:
                self.session_stats['errors_encountered'] += 1
                if e.resp.status == 403:
                    raise QuotaExhaustedError("YouTube API quota exceeded")
                else:
                    logger.error(f"❌ Error fetching channel videos: {e}")
                    break
        
        logger.info(f"✅ Collected {len(videos)} videos from channel {channel_id}")
        return videos
    
    async def _get_videos_batch(self, video_ids: List[str]) -> List[YouTubeVideoMetadata]:
        """
        Get detailed metadata for a batch of video IDs.
        
        Args:
            video_ids: List of YouTube video IDs (max 50)
            
        Returns:
            List[YouTubeVideoMetadata]: Validated video metadata
        """
        # Check quota before making request
        if not self.quota_manager.can_make_request(1):  # 1 unit for videos request
            raise QuotaExhaustedError("Insufficient quota for video batch request")
        
        try:
            request = self.youtube.videos().list(
                part='snippet,statistics,contentDetails,status',
                id=','.join(video_ids[:50])  # API limit of 50 IDs per request
            )
            response = request.execute()
            
            # Track quota usage
            self.quota_manager.consume_quota(1)
            self.session_stats['api_calls_made'] += 1
            self.session_stats['quota_used'] += 1
            
            videos = []
            for item in response.get('items', []):
                try:
                    # Parse duration from ISO 8601 format (PT4M13S -> 253 seconds)
                    duration_str = item['contentDetails']['duration']
                    duration_seconds = self._parse_duration(duration_str)
                    
                    video = YouTubeVideoMetadata(
                        video_id=item['id'],
                        title=item['snippet']['title'],
                        description=item['snippet']['description'],
                        channel_id=item['snippet']['channelId'],
                        published_at=datetime.fromisoformat(
                            item['snippet']['publishedAt'].replace('Z', '+00:00')
                        ),
                        duration_seconds=duration_seconds,
                        view_count=int(item['statistics'].get('viewCount', 0)),
                        like_count=int(item['statistics'].get('likeCount', 0)),
                        comment_count=int(item['statistics'].get('commentCount', 0)),
                        thumbnail_url=item['snippet']['thumbnails']['high']['url'],
                        tags=item['snippet'].get('tags', []),
                        category_id=item['snippet'].get('categoryId'),
                        language=item['snippet'].get('defaultLanguage', 'en'),
                        is_comments_disabled=not item['status'].get('publicStatsViewable', True)
                    )
                    videos.append(video)
                    self.session_stats['videos_processed'] += 1
                    
                except Exception as e:
                    logger.warning(f"🟡 Failed to parse video {item.get('id', 'unknown')}: {e}")
                    continue
            
            return videos
            
        except HttpError as e:
            self.session_stats['errors_encountered'] += 1
            if e.resp.status == 403:
                raise QuotaExhaustedError("YouTube API quota exceeded")
            else:
                raise YouTubeAPIError(f"Error fetching video batch: {e}")
    
    @exponential_backoff_retry(max_retries=3, base_delay=1.0)
    async def get_video_comments(
        self, 
        video_id: str, 
        max_comments: int = 100
    ) -> List[YouTubeComment]:
        """
        Get comments for a video with pagination support.
        
        Args:
            video_id: YouTube video ID
            max_comments: Maximum number of comments to fetch
            
        Returns:
            List[YouTubeComment]: List of validated comments
        """
        comments = []
        next_page_token = None
        collected_count = 0
        
        while collected_count < max_comments:
            # Check quota before making request
            if not self.quota_manager.can_make_request(1):  # 1 unit for comments request
                logger.warning("🟡 Quota limit reached, stopping comment collection")
                break
            
            try:
                logger.info(f"🔄 Fetching comments for video: {video_id} (page {len(comments) // 100 + 1})")
                
                request = self.youtube.commentThreads().list(
                    part='snippet,replies',
                    videoId=video_id,
                    maxResults=min(100, max_comments - collected_count),
                    order='relevance',  # Get most relevant comments first
                    pageToken=next_page_token
                )
                response = request.execute()
                
                # Track quota usage
                self.quota_manager.consume_quota(1)
                self.session_stats['api_calls_made'] += 1
                self.session_stats['quota_used'] += 1
                
                for item in response.get('items', []):
                    try:
                        # Process main comment
                        top_comment = item['snippet']['topLevelComment']['snippet']
                        comment = YouTubeComment(
                            comment_id=item['snippet']['topLevelComment']['id'],
                            video_id=video_id,
                            author=top_comment['authorDisplayName'],
                            comment_text=top_comment['textOriginal'],
                            like_count=top_comment.get('likeCount', 0),
                            published_at=datetime.fromisoformat(
                                top_comment['publishedAt'].replace('Z', '+00:00')
                            ),
                            is_reply=False,
                            parent_comment_id=None
                        )
                        comments.append(comment)
                        collected_count += 1
                        self.session_stats['comments_collected'] += 1
                        
                        # Process replies if they exist
                        if 'replies' in item and collected_count < max_comments:
                            replies = item['replies']['comments']
                            for reply_item in replies[:max_comments - collected_count]:
                                reply_data = reply_item['snippet']
                                reply = YouTubeComment(
                                    comment_id=reply_item['id'],
                                    video_id=video_id,
                                    author=reply_data['authorDisplayName'],
                                    comment_text=reply_data['textOriginal'],
                                    like_count=reply_data.get('likeCount', 0),
                                    published_at=datetime.fromisoformat(
                                        reply_data['publishedAt'].replace('Z', '+00:00')
                                    ),
                                    is_reply=True,
                                    parent_comment_id=comment.comment_id
                                )
                                comments.append(reply)
                                collected_count += 1
                                self.session_stats['comments_collected'] += 1
                        
                        if collected_count >= max_comments:
                            break
                            
                    except Exception as e:
                        logger.warning(f"🟡 Failed to parse comment: {e}")
                        continue
                
                next_page_token = response.get('nextPageToken')
                if not next_page_token:
                    break
                    
            except HttpError as e:
                self.session_stats['errors_encountered'] += 1
                if e.resp.status == 403:
                    error_details = e.content.decode('utf-8') if e.content else ""
                    if 'commentsDisabled' in error_details:
                        logger.info(f"🔒 Comments disabled for video: {video_id}")
                        break
                    else:
                        raise QuotaExhaustedError("YouTube API quota exceeded")
                elif e.resp.status == 404:
                    logger.warning(f"🟡 Video not found or private: {video_id}")
                    break
                else:
                    logger.error(f"❌ Error fetching comments: {e}")
                    break
        
        logger.info(f"✅ Collected {len(comments)} comments for video {video_id}")
        return comments
    
    def _parse_duration(self, duration_str: str) -> int:
        """
        Parse YouTube duration format (PT4M13S) to seconds.
        
        Args:
            duration_str: ISO 8601 duration string
            
        Returns:
            int: Duration in seconds
        """
        # Remove PT prefix
        duration = duration_str[2:]
        
        hours = 0
        minutes = 0
        seconds = 0
        
        # Parse hours
        if 'H' in duration:
            hours_str, duration = duration.split('H')
            hours = int(hours_str)
        
        # Parse minutes
        if 'M' in duration:
            minutes_str, duration = duration.split('M')
            minutes = int(minutes_str)
        
        # Parse seconds
        if 'S' in duration:
            seconds_str = duration.replace('S', '')
            seconds = int(seconds_str)
        
        return hours * 3600 + minutes * 60 + seconds
    
    async def get_processing_status(self) -> Dict[str, Any]:
        """
        Get current processing status and statistics.
        
        Returns:
            Dict[str, Any]: Processing statistics and quota information
        """
        runtime = datetime.now() - self.session_stats['start_time']
        
        return {
            'session_stats': self.session_stats.copy(),
            'quota_status': {
                'remaining_quota': self.quota_manager.get_remaining_quota(),
                'quota_reset_time': self.quota_manager.get_reset_time(),
                'requests_per_minute': self.quota_manager.get_current_rpm()
            },
            'runtime_minutes': runtime.total_seconds() / 60,
            'average_videos_per_minute': self.session_stats['videos_processed'] / max(1, runtime.total_seconds() / 60),
            'average_comments_per_minute': self.session_stats['comments_collected'] / max(1, runtime.total_seconds() / 60)
        }
    
    async def cleanup(self):
        """Clean up resources and log final statistics."""
        status = await self.get_processing_status()
        
        logger.info("🏁 YouTube collector session completed:")
        logger.info(f"   📊 Videos processed: {status['session_stats']['videos_processed']}")
        logger.info(f"   💬 Comments collected: {status['session_stats']['comments_collected']}")
        logger.info(f"   🔄 API calls made: {status['session_stats']['api_calls_made']}")
        logger.info(f"   📈 Quota used: {status['session_stats']['quota_used']}")
        logger.info(f"   ⏱️  Runtime: {status['runtime_minutes']:.1f} minutes")
        
        if status['session_stats']['errors_encountered'] > 0:
            logger.warning(f"🟡 Errors encountered: {status['session_stats']['errors_encountered']}")


# Convenience functions for simple use cases
async def collect_channel_data(
    channel_id: str,
    max_videos: int = 50,
    max_comments_per_video: int = 100
) -> YouTubeAPIResponse:
    """
    Convenience function to collect all data for a channel.
    
    Args:
        channel_id: YouTube channel ID
        max_videos: Maximum videos to process
        max_comments_per_video: Maximum comments per video
        
    Returns:
        YouTubeAPIResponse: Complete channel data collection
    """
    collector = YouTubeCollector()
    
    try:
        logger.info(f"🚀 Starting complete data collection for channel: {channel_id}")
        
        # Get channel info
        channel_info = await collector.get_channel_info(channel_id)
        
        # Get channel videos
        videos = await collector.get_channel_videos(channel_id, max_videos)
        
        # Collect comments for each video
        all_comments = []
        for video in videos:
            if not video.is_comments_disabled:
                comments = await collector.get_video_comments(video.video_id, max_comments_per_video)
                all_comments.extend(comments)
        
        # Get final status
        status = await collector.get_processing_status()
        
        return YouTubeAPIResponse(
            channel_info=channel_info,
            videos=videos,
            comments=all_comments,
            total_videos=len(videos),
            total_comments=len(all_comments),
            quota_used=status['quota_status']['remaining_quota'],
            processing_time_minutes=status['runtime_minutes']
        )
        
    finally:
        await collector.cleanup()