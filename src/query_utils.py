"""
User-friendly Python API for querying processed YouTube data.

This module provides simple function interfaces wrapping search service complexity:
- Simple search functions for common use cases
- Advanced query interfaces with filtering options
- Result ranking and formatting utilities
- Status and statistics reporting functions
"""

import asyncio
from typing import List, Dict, Any, Optional
from datetime import datetime

from .services.search_service import SearchService
from .services.database_service import DatabaseService
from .models.search import SearchRequest, SearchResult
from .utils.logging_config import get_logger

logger = get_logger(__name__)


# Initialize shared services
_search_service = None
_db_service = None

def _get_search_service() -> SearchService:
    """Get or create shared search service instance."""
    global _search_service
    if _search_service is None:
        _search_service = SearchService()
    return _search_service

def _get_db_service() -> DatabaseService:
    """Get or create shared database service instance."""
    global _db_service
    if _db_service is None:
        _db_service = DatabaseService()
    return _db_service


# Simple Search Functions
async def search_insights(
    query: str,
    method: str = 'hybrid',
    limit: int = 10,
    confidence_threshold: float = 0.5
) -> List[Dict[str, Any]]:
    """
    Search for insights using natural language query.
    
    Args:
        query: Natural language search query
        method: Search method ('text', 'semantic', or 'hybrid')
        limit: Maximum number of results
        confidence_threshold: Minimum confidence score (0.0-1.0)
        
    Returns:
        List[Dict]: Search results with insight details
        
    Example:
        >>> results = await search_insights("organic farming techniques")
        >>> for result in results:
        ...     print(f"{result['insight_text']} (confidence: {result['confidence_score']})")
    """
    service = _get_search_service()
    
    request = SearchRequest(
        query=query,
        limit=limit,
        confidence_threshold=confidence_threshold
    )
    
    if method == 'text':
        response = await service.search_text(request)
    elif method == 'semantic':
        response = await service.search_semantic(request)
    elif method == 'hybrid':
        response = await service.search_hybrid(request)
    else:
        raise ValueError(f"Invalid search method: {method}. Use 'text', 'semantic', or 'hybrid'")
    
    # Convert to simple dictionary format
    results = []
    for result in response.results:
        results.append({
            'insight_id': result.insight_id,
            'insight_text': result.insight_text,
            'insight_type': result.insight_type,
            'confidence_score': result.confidence_score,
            'search_score': result.search_score,
            'video_title': result.video_title,
            'channel_title': result.channel_title,
            'video_id': result.video_id,
            'source_attribution': result.source_attribution,
            'search_method': result.search_method
        })
    
    return results


async def find_quantitative_data(
    query: Optional[str] = None,
    limit: int = 20,
    confidence_threshold: float = 0.7
) -> List[Dict[str, Any]]:
    """
    Find quantitative insights (prices, yields, measurements).
    
    Args:
        query: Optional search query to filter results
        limit: Maximum number of results
        confidence_threshold: Minimum confidence score
        
    Returns:
        List[Dict]: Quantitative insights
        
    Example:
        >>> prices = await find_quantitative_data("price per pound")
        >>> yields = await find_quantitative_data("yield per acre") 
    """
    service = _get_search_service()
    
    if query:
        # Search with query filter
        request = SearchRequest(
            query=query,
            limit=limit * 2,  # Get more to filter
            confidence_threshold=confidence_threshold
        )
        response = await service.search_hybrid(request)
        # Filter for quantitative only
        results = [r for r in response.results if r.insight_type == 'quantitative'][:limit]
    else:
        # Get all quantitative insights
        results = await service.search_by_type('quantitative', limit, confidence_threshold)
    
    return [_format_result_dict(result) for result in results]


async def find_qualitative_insights(
    query: Optional[str] = None,
    limit: int = 20,
    confidence_threshold: float = 0.6
) -> List[Dict[str, Any]]:
    """
    Find qualitative insights (techniques, opinions, trends).
    
    Args:
        query: Optional search query to filter results
        limit: Maximum number of results  
        confidence_threshold: Minimum confidence score
        
    Returns:
        List[Dict]: Qualitative insights
        
    Example:
        >>> techniques = await find_qualitative_insights("composting methods")
        >>> trends = await find_qualitative_insights("consumer preferences")
    """
    service = _get_search_service()
    
    if query:
        # Search with query filter
        request = SearchRequest(
            query=query,
            limit=limit * 2,  # Get more to filter
            confidence_threshold=confidence_threshold
        )
        response = await service.search_hybrid(request)
        # Filter for qualitative only
        results = [r for r in response.results if r.insight_type == 'qualitative'][:limit]
    else:
        # Get all qualitative insights
        results = await service.search_by_type('qualitative', limit, confidence_threshold)
    
    return [_format_result_dict(result) for result in results]


async def find_similar_insights(
    insight_id: int,
    limit: int = 10
) -> List[Dict[str, Any]]:
    """
    Find insights similar to a given insight using semantic similarity.
    
    Args:
        insight_id: ID of the reference insight
        limit: Maximum number of similar insights
        
    Returns:
        List[Dict]: Similar insights with similarity scores
        
    Example:
        >>> similar = await find_similar_insights(123, limit=5)
        >>> for insight in similar:
        ...     print(f"Similarity: {insight['similarity_score']:.2f} - {insight['insight_text']}")
    """
    service = _get_search_service()
    results = await service.get_related_insights(insight_id, limit)
    
    return [_format_result_dict(result) for result in results]


# Advanced Query Functions
async def search_by_channel(
    channel_name: str,
    query: Optional[str] = None,
    limit: int = 20
) -> List[Dict[str, Any]]:
    """
    Search for insights from a specific channel.
    
    Args:
        channel_name: Name of the YouTube channel
        query: Optional search query to filter results
        limit: Maximum number of results
        
    Returns:
        List[Dict]: Insights from the specified channel
    """
    db_service = _get_db_service()
    
    try:
        with db_service.get_connection() as conn:
            if query:
                # Search with channel filter
                cursor = conn.execute("""
                    SELECT 
                        ai.insight_id, ai.insight_text, ai.insight_type, ai.confidence_score,
                        ai.video_id, ai.source_attribution, v.title as video_title,
                        c.title as channel_title
                    FROM AtomicInsights ai
                    JOIN Videos v ON ai.video_id = v.video_id
                    JOIN Channels c ON v.channel_id = c.channel_id
                    WHERE c.title LIKE ?
                      AND (ai.insight_text LIKE ? OR ai.source_attribution LIKE ?)
                    ORDER BY ai.confidence_score DESC
                    LIMIT ?
                """, (f'%{channel_name}%', f'%{query}%', f'%{query}%', limit))
            else:
                # All insights from channel
                cursor = conn.execute("""
                    SELECT 
                        ai.insight_id, ai.insight_text, ai.insight_type, ai.confidence_score,
                        ai.video_id, ai.source_attribution, v.title as video_title,
                        c.title as channel_title
                    FROM AtomicInsights ai
                    JOIN Videos v ON ai.video_id = v.video_id
                    JOIN Channels c ON v.channel_id = c.channel_id
                    WHERE c.title LIKE ?
                    ORDER BY ai.confidence_score DESC
                    LIMIT ?
                """, (f'%{channel_name}%', limit))
            
            results = []
            for row in cursor.fetchall():
                results.append({
                    'insight_id': row[0],
                    'insight_text': row[1],
                    'insight_type': row[2],
                    'confidence_score': row[3],
                    'video_id': row[4],
                    'source_attribution': row[5],
                    'video_title': row[6],
                    'channel_title': row[7],
                    'search_method': 'channel_filter'
                })
            
            return results
            
    except Exception as e:
        logger.error(f"❌ Channel search failed: {e}")
        return []


async def search_by_date_range(
    start_date: datetime,
    end_date: datetime,
    query: Optional[str] = None,
    limit: int = 20
) -> List[Dict[str, Any]]:
    """
    Search for insights from videos published within a date range.
    
    Args:
        start_date: Start of date range
        end_date: End of date range  
        query: Optional search query
        limit: Maximum number of results
        
    Returns:
        List[Dict]: Insights from videos in date range
    """
    db_service = _get_db_service()
    
    try:
        with db_service.get_connection() as conn:
            if query:
                cursor = conn.execute("""
                    SELECT 
                        ai.insight_id, ai.insight_text, ai.insight_type, ai.confidence_score,
                        ai.video_id, ai.source_attribution, v.title as video_title,
                        c.title as channel_title, v.published_at
                    FROM AtomicInsights ai
                    JOIN Videos v ON ai.video_id = v.video_id
                    JOIN Channels c ON v.channel_id = c.channel_id
                    WHERE v.published_at BETWEEN ? AND ?
                      AND (ai.insight_text LIKE ? OR ai.source_attribution LIKE ?)
                    ORDER BY v.published_at DESC, ai.confidence_score DESC
                    LIMIT ?
                """, (start_date, end_date, f'%{query}%', f'%{query}%', limit))
            else:
                cursor = conn.execute("""
                    SELECT 
                        ai.insight_id, ai.insight_text, ai.insight_type, ai.confidence_score,
                        ai.video_id, ai.source_attribution, v.title as video_title,
                        c.title as channel_title, v.published_at
                    FROM AtomicInsights ai
                    JOIN Videos v ON ai.video_id = v.video_id
                    JOIN Channels c ON v.channel_id = c.channel_id
                    WHERE v.published_at BETWEEN ? AND ?
                    ORDER BY v.published_at DESC, ai.confidence_score DESC
                    LIMIT ?
                """, (start_date, end_date, limit))
            
            results = []
            for row in cursor.fetchall():
                results.append({
                    'insight_id': row[0],
                    'insight_text': row[1],
                    'insight_type': row[2],
                    'confidence_score': row[3],
                    'video_id': row[4],
                    'source_attribution': row[5],
                    'video_title': row[6],
                    'channel_title': row[7],
                    'published_at': row[8],
                    'search_method': 'date_filter'
                })
            
            return results
            
    except Exception as e:
        logger.error(f"❌ Date range search failed: {e}")
        return []


# Status and Statistics Functions  
async def get_video_status(video_id: str) -> Dict[str, Any]:
    """
    Get processing status for a specific video.
    
    Args:
        video_id: YouTube video ID
        
    Returns:
        Dict: Video processing status and statistics
    """
    db_service = _get_db_service()
    
    try:
        with db_service.get_connection() as conn:
            # Get video info and processing status
            video_info = conn.execute("""
                SELECT 
                    v.title, v.description, v.channel_id, v.published_at,
                    v.duration_seconds, v.view_count, v.like_count, v.comment_count,
                    c.title as channel_title,
                    vps.transcript_status, vps.comments_status,
                    vps.stage_1_status, vps.stage_2_status, vps.embedding_status,
                    vps.last_updated
                FROM Videos v
                JOIN Channels c ON v.channel_id = c.channel_id
                LEFT JOIN VideoProcessingStatus vps ON v.video_id = vps.video_id
                WHERE v.video_id = ?
            """, (video_id,)).fetchone()
            
            if not video_info:
                return {'error': f'Video {video_id} not found'}
            
            # Get content statistics
            content_stats = conn.execute("""
                SELECT 
                    COUNT(ts.summary_id) as topic_count,
                    COUNT(ai.insight_id) as insight_count,
                    COUNT(CASE WHEN ai.insight_type = 'quantitative' THEN 1 END) as quantitative_count,
                    COUNT(CASE WHEN ai.insight_type = 'qualitative' THEN 1 END) as qualitative_count,
                    AVG(ai.confidence_score) as avg_confidence
                FROM Videos v
                LEFT JOIN TopicSummaries ts ON v.video_id = ts.video_id
                LEFT JOIN AtomicInsights ai ON v.video_id = ai.video_id
                WHERE v.video_id = ?
                GROUP BY v.video_id
            """, (video_id,)).fetchone()
            
            return {
                'video_id': video_id,
                'title': video_info[0],
                'channel_title': video_info[8],
                'published_at': video_info[3],
                'duration_seconds': video_info[4],
                'view_count': video_info[5],
                'processing_status': {
                    'transcript_status': video_info[9],
                    'comments_status': video_info[10],
                    'stage_1_status': video_info[11],
                    'stage_2_status': video_info[12],
                    'embedding_status': video_info[13],
                    'last_updated': video_info[14]
                },
                'content_statistics': {
                    'topic_count': content_stats[0] if content_stats else 0,
                    'insight_count': content_stats[1] if content_stats else 0,
                    'quantitative_count': content_stats[2] if content_stats else 0,
                    'qualitative_count': content_stats[3] if content_stats else 0,
                    'avg_confidence': content_stats[4] if content_stats else 0
                }
            }
            
    except Exception as e:
        logger.error(f"❌ Failed to get video status: {e}")
        return {'error': str(e)}


async def get_channel_stats(channel_id: Optional[str] = None) -> Dict[str, Any]:
    """
    Get statistics for a specific channel or all channels.
    
    Args:
        channel_id: Optional YouTube channel ID (if None, returns all channels)
        
    Returns:
        Dict: Channel statistics and processing status
    """
    db_service = _get_db_service()
    
    try:
        with db_service.get_connection() as conn:
            if channel_id:
                # Single channel stats
                channel_info = conn.execute("""
                    SELECT 
                        c.title, c.description, c.subscriber_count, c.video_count,
                        c.view_count, c.created_at,
                        COUNT(v.video_id) as videos_in_db,
                        COUNT(CASE WHEN vps.embedding_status = 'complete' THEN 1 END) as videos_fully_processed,
                        COUNT(ts.summary_id) as total_topics,
                        COUNT(ai.insight_id) as total_insights
                    FROM Channels c
                    LEFT JOIN Videos v ON c.channel_id = v.channel_id
                    LEFT JOIN VideoProcessingStatus vps ON v.video_id = vps.video_id
                    LEFT JOIN TopicSummaries ts ON v.video_id = ts.video_id
                    LEFT JOIN AtomicInsights ai ON v.video_id = ai.video_id
                    WHERE c.channel_id = ?
                    GROUP BY c.channel_id
                """, (channel_id,)).fetchone()
                
                if not channel_info:
                    return {'error': f'Channel {channel_id} not found'}
                
                return {
                    'channel_id': channel_id,
                    'title': channel_info[0],
                    'subscriber_count': channel_info[2],
                    'video_count': channel_info[3],
                    'videos_in_database': channel_info[6],
                    'videos_fully_processed': channel_info[7],
                    'processing_rate': channel_info[7] / max(1, channel_info[6]) * 100,
                    'total_topics': channel_info[8],
                    'total_insights': channel_info[9],
                    'added_to_database': channel_info[5]
                }
            else:
                # All channels overview
                overview = conn.execute("""
                    SELECT 
                        COUNT(DISTINCT c.channel_id) as total_channels,
                        COUNT(DISTINCT v.video_id) as total_videos,
                        COUNT(CASE WHEN vps.embedding_status = 'complete' THEN 1 END) as videos_fully_processed,
                        COUNT(ts.summary_id) as total_topics,
                        COUNT(ai.insight_id) as total_insights,
                        SUM(c.subscriber_count) as total_subscribers
                    FROM Channels c
                    LEFT JOIN Videos v ON c.channel_id = v.channel_id
                    LEFT JOIN VideoProcessingStatus vps ON v.video_id = vps.video_id
                    LEFT JOIN TopicSummaries ts ON v.video_id = ts.video_id
                    LEFT JOIN AtomicInsights ai ON v.video_id = ai.video_id
                """).fetchone()
                
                return {
                    'total_channels': overview[0],
                    'total_videos': overview[1],
                    'videos_fully_processed': overview[2],
                    'processing_rate': overview[2] / max(1, overview[1]) * 100,
                    'total_topics': overview[3],
                    'total_insights': overview[4],
                    'total_subscribers': overview[5],
                    'avg_insights_per_video': overview[4] / max(1, overview[2])
                }
                
    except Exception as e:
        logger.error(f"❌ Failed to get channel stats: {e}")
        return {'error': str(e)}


async def filter_by_confidence(
    confidence_min: float,
    confidence_max: float = 1.0,
    insight_type: Optional[str] = None,
    limit: int = 50
) -> List[Dict[str, Any]]:
    """
    Filter insights by confidence score range.
    
    Args:
        confidence_min: Minimum confidence score
        confidence_max: Maximum confidence score
        insight_type: Optional type filter ('quantitative' or 'qualitative')
        limit: Maximum number of results
        
    Returns:
        List[Dict]: Filtered insights
    """
    db_service = _get_db_service()
    
    try:
        with db_service.get_connection() as conn:
            if insight_type:
                cursor = conn.execute("""
                    SELECT 
                        ai.insight_id, ai.insight_text, ai.insight_type, ai.confidence_score,
                        ai.video_id, ai.source_attribution, v.title as video_title,
                        c.title as channel_title
                    FROM AtomicInsights ai
                    JOIN Videos v ON ai.video_id = v.video_id
                    JOIN Channels c ON v.channel_id = c.channel_id
                    WHERE ai.confidence_score BETWEEN ? AND ?
                      AND ai.insight_type = ?
                    ORDER BY ai.confidence_score DESC
                    LIMIT ?
                """, (confidence_min, confidence_max, insight_type, limit))
            else:
                cursor = conn.execute("""
                    SELECT 
                        ai.insight_id, ai.insight_text, ai.insight_type, ai.confidence_score,
                        ai.video_id, ai.source_attribution, v.title as video_title,
                        c.title as channel_title
                    FROM AtomicInsights ai
                    JOIN Videos v ON ai.video_id = v.video_id
                    JOIN Channels c ON v.channel_id = c.channel_id
                    WHERE ai.confidence_score BETWEEN ? AND ?
                    ORDER BY ai.confidence_score DESC
                    LIMIT ?
                """, (confidence_min, confidence_max, limit))
            
            results = []
            for row in cursor.fetchall():
                results.append({
                    'insight_id': row[0],
                    'insight_text': row[1],
                    'insight_type': row[2],
                    'confidence_score': row[3],
                    'video_id': row[4],
                    'source_attribution': row[5],
                    'video_title': row[6],
                    'channel_title': row[7],
                    'search_method': 'confidence_filter'
                })
            
            return results
            
    except Exception as e:
        logger.error(f"❌ Confidence filter failed: {e}")
        return []


# Helper Functions
def _format_result_dict(result: SearchResult) -> Dict[str, Any]:
    """Convert SearchResult to dictionary format."""
    return {
        'insight_id': result.insight_id,
        'insight_text': result.insight_text,
        'insight_type': result.insight_type,
        'confidence_score': result.confidence_score,
        'search_score': result.search_score,
        'video_title': result.video_title,
        'channel_title': result.channel_title,
        'video_id': result.video_id,
        'source_attribution': result.source_attribution,
        'search_method': result.search_method,
        'similarity_score': getattr(result, 'similarity_score', None)
    }


# Convenience wrapper for synchronous usage
def run_async(coro):
    """
    Helper function to run async functions synchronously.
    
    Usage:
        results = run_async(search_insights("farming techniques"))
    """
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    
    return loop.run_until_complete(coro)


# Cleanup function
async def cleanup_services():
    """Clean up shared service instances."""
    global _search_service, _db_service
    
    if _search_service:
        await _search_service.cleanup()
        _search_service = None
    
    if _db_service:
        # Database service doesn't need async cleanup
        _db_service = None
    
    logger.info("✅ Query utilities services cleaned up")