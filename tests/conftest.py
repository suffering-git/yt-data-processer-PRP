"""
Pytest configuration and shared fixtures for YouTube Data Processor tests.

This module provides shared fixtures and configuration following the PRP testing patterns:
- Database fixtures with proper cleanup
- Mock services for external API testing
- Test data factories for consistent test scenarios
- Async test support and utilities
"""

import pytest
import pytest_asyncio
import asyncio
import tempfile
import os
from unittest.mock import Mock, AsyncMock
from pathlib import Path
from typing import Dict, Any, List

# Add src to path for imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from src.services.database_service import DatabaseService
from src.models.database import setup_database
from src.models.youtube_api import YouTubeVideoMetadata, YouTubeChannelInfo, YouTubeComment
from src.models.ai_processing import TopicSummary, AtomicInsight, InsightType


@pytest.fixture(scope="session")
def event_loop():
    """Create an instance of the default event loop for the test session."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest_asyncio.fixture
async def temp_db():
    """Create a temporary test database."""
    with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as tmp:
        db_path = tmp.name
    
    try:
        # Setup database schema
        setup_database(db_path)
        yield db_path
    finally:
        # Cleanup
        if os.path.exists(db_path):
            os.unlink(db_path)


@pytest_asyncio.fixture
async def db_service(temp_db):
    """Create a DatabaseService instance with temporary database."""
    service = DatabaseService(temp_db)
    yield service
    # Cleanup is handled by temp_db fixture


@pytest.fixture
def sample_channel_info():
    """Sample YouTube channel information for testing."""
    return YouTubeChannelInfo(
        id='UC_test_channel_12345678',
        snippet={
            'title': 'Test Farming Channel',
            'description': 'A test channel about sustainable farming practices',
            'publishedAt': '2023-01-15T10:30:00Z',
            'thumbnails': {
                'default': {
                    'url': 'https://example.com/thumbnail.jpg',
                    'width': 88,
                    'height': 88
                }
            }
        },
        statistics={
            'subscriberCount': '15000',
            'videoCount': '250',
            'viewCount': '500000'
        }
    )


@pytest.fixture
def sample_video_metadata():
    """Sample YouTube video metadata for testing."""
    return YouTubeVideoMetadata(
        id='dQw4w9WgXcQ',
        snippet={
            'publishedAt': '2023-01-15T10:30:00Z',
            'channelId': 'UC_test_channel_12345678',
            'title': 'Organic Farming Techniques',
            'description': 'Learn about sustainable organic farming methods',
            'thumbnails': {
                'high': {
                    'url': 'https://example.com/video_thumb.jpg',
                    'width': 480,
                    'height': 360
                }
            },
            'channelTitle': 'Test Farming Channel',
            'tags': ['organic', 'farming', 'sustainable'],
            'categoryId': '27',
            'defaultLanguage': 'en'
        },
        statistics={
            'viewCount': '1500',
            'likeCount': '45',
            'commentCount': '12'
        },
        contentDetails={
            'duration': 'PT7M0S',
            'definition': 'hd',
            'caption': 'false'
        }
    )


@pytest.fixture
def sample_comments():
    """Sample YouTube comments for testing."""
    return [
        YouTubeComment(
            comment_id='comment_1',
            video_id='dQw4w9WgXcQ',
            author_name='FarmingEnthusiast',
            comment_text='Great tips on composting! I get about 20% better yields using these methods.',
            like_count=5,
            published_at='2023-01-16T14:22:00Z'
        ),
        YouTubeComment(
            comment_id='comment_2',
            video_id='dQw4w9WgXcQ',
            author_name='GreenThumb42',
            comment_text='Thanks for sharing! What type of soil pH works best for tomatoes?',
            like_count=2,
            published_at='2023-01-16T15:45:00Z'
        )
    ]


@pytest.fixture
def sample_topic_summaries():
    """Sample topic summaries for AI processing tests."""
    return [
        TopicSummary(
            topic_title='Composting Methods',
            summary_text='Discussion of various composting techniques including hot composting, vermicomposting, and bokashi fermentation. Emphasis on C:N ratios and temperature management.',
            source_type='transcript',
            confidence_score=85,
            key_phrases=['composting', 'hot composting', 'vermicomposting', 'bokashi', 'c:n ratio']
        ),
        TopicSummary(
            topic_title='Soil pH Management',
            summary_text='Information about optimal soil pH ranges for different crops, particularly tomatoes (6.0-6.8 pH). Methods for testing and adjusting soil acidity.',
            source_type='comment',
            confidence_score=78,
            key_phrases=['soil ph', 'tomatoes', 'ph testing', 'soil acidity']
        )
    ]


@pytest.fixture
def sample_stage1_output(sample_topic_summaries):
    """Sample AI Stage 1 output for database tests."""
    from src.models.ai_processing import AIStage1Output
    return AIStage1Output(
        video_id='dQw4w9WgXcQ',
        model_used='gemini-1.5-flash',
        total_topics_found=len(sample_topic_summaries),
        topic_summaries=sample_topic_summaries
    )


@pytest.fixture
def sample_atomic_insights():
    """Sample atomic insights for search tests."""
    return [
        AtomicInsight(
            insight_text='Composting increases yields by approximately 20% compared to conventional methods',
            insight_type=InsightType.QUANTITATIVE,
            confidence_score=88,
            source_attribution='Composting Methods discussion',
            numerical_values=[20.0],
            units='percent'
        ),
        AtomicInsight(
            insight_text='Optimal soil pH for tomatoes ranges from 6.0 to 6.8',
            insight_type=InsightType.QUANTITATIVE,
            confidence_score=92,
            source_attribution='Soil pH Management discussion',
            numerical_values=[6.0, 6.8],
            units='pH'
        ),
        AtomicInsight(
            insight_text='Hot composting requires regular temperature monitoring and turning',
            insight_type=InsightType.QUALITATIVE,
            confidence_score=75,
            source_attribution='Composting Methods discussion'
        )
    ]


@pytest.fixture  
def sample_stage2_output(sample_atomic_insights):
    """Sample AI Stage 2 output for database tests."""
    from src.models.ai_processing import InsightType
    import datetime
    
    quantitative = [insight for insight in sample_atomic_insights if insight.insight_type == InsightType.QUANTITATIVE]
    qualitative = [insight for insight in sample_atomic_insights if insight.insight_type == InsightType.QUALITATIVE]
    
    # Create simple mock object with the attributes the database service needs
    class MockStage2Output:
        def __init__(self):
            self.video_id = 'dQw4w9WgXcQ'
            self.model_used = 'gemini-1.5-pro' 
            self.source_summary_count = 2
            self.total_insights_generated = len(quantitative) + len(qualitative)
            self.quantitative_insights = quantitative
            self.qualitative_insights = qualitative
            self.processing_timestamp = datetime.datetime.utcnow()
    
    return MockStage2Output()


@pytest.fixture
def mock_youtube_api():
    """Mock YouTube API client for testing."""
    mock = Mock()
    
    # Mock channel response
    mock.channels().list().execute.return_value = {
        'items': [{
            'id': 'UC_test_channel_123',
            'snippet': {
                'title': 'Test Farming Channel',
                'description': 'A test channel about sustainable farming',
                'customUrl': 'testfarmingchannel',
                'country': 'US',
                'thumbnails': {'default': {'url': 'https://example.com/thumb.jpg'}}
            },
            'statistics': {
                'subscriberCount': '15000',
                'videoCount': '250',
                'viewCount': '500000'
            },
            'contentDetails': {
                'relatedPlaylists': {'uploads': 'UU_test_channel_123'}
            }
        }]
    }
    
    # Mock video list response
    mock.videos().list().execute.return_value = {
        'items': [{
            'id': 'dQw4w9WgXcQ',
            'snippet': {
                'title': 'Organic Farming Techniques',
                'description': 'Learn about sustainable methods',
                'channelId': 'UC_test_channel_123',
                'publishedAt': '2023-01-15T10:30:00Z',
                'tags': ['organic', 'farming'],
                'categoryId': '27',
                'defaultLanguage': 'en',
                'thumbnails': {'high': {'url': 'https://example.com/video.jpg'}}
            },
            'statistics': {
                'viewCount': '1500',
                'likeCount': '45',
                'commentCount': '12'
            },
            'contentDetails': {
                'duration': 'PT7M0S'
            },
            'status': {
                'publicStatsViewable': True
            }
        }]
    }
    
    return mock


@pytest.fixture
def mock_gemini_api():
    """Mock Gemini API for AI processing tests."""
    mock_model = AsyncMock()
    
    # Mock Stage 1 response
    stage1_response = Mock()
    stage1_response.text = '''
    {
        "video_id": "dQw4w9WgXcQ",
        "processing_metadata": {
            "total_topics": 2,
            "transcript_length": 1500,
            "comments_count": 2,
            "processing_confidence": 85
        },
        "topic_summaries": [
            {
                "topic_title": "Composting Methods",
                "summary_text": "Discussion of various composting techniques",
                "source_type": "transcript",
                "confidence_score": 85
            },
            {
                "topic_title": "Soil pH Management", 
                "summary_text": "Information about optimal soil pH ranges",
                "source_type": "comments",
                "confidence_score": 78
            }
        ]
    }
    '''
    
    # Mock Stage 2 response
    stage2_response = Mock()
    stage2_response.text = '''
    {
        "video_id": "dQw4w9WgXcQ",
        "processing_metadata": {
            "input_topics": 2,
            "total_insights": 3,
            "quantitative_insights": 2,
            "qualitative_insights": 1,
            "processing_confidence": 88
        },
        "atomic_insights": [
            {
                "insight_text": "Composting increases yields by approximately 20%",
                "insight_type": "quantitative", 
                "confidence_score": 88,
                "source_topic_reference": "Composting Methods"
            },
            {
                "insight_text": "Optimal soil pH for tomatoes ranges from 6.0 to 6.8",
                "insight_type": "quantitative",
                "confidence_score": 92, 
                "source_topic_reference": "Soil pH Management"
            },
            {
                "insight_text": "Hot composting requires regular temperature monitoring",
                "insight_type": "qualitative",
                "confidence_score": 75,
                "source_topic_reference": "Composting Methods"
            }
        ]
    }
    '''
    
    mock_model.generate_content.side_effect = [stage1_response, stage2_response]
    
    return mock_model


@pytest.fixture
def mock_transcript_api():
    """Mock YouTube Transcript API for testing."""
    mock = Mock()
    
    # Mock transcript data
    mock_transcript = [
        {'text': 'Welcome to our organic farming tutorial.', 'start': 0.0, 'duration': 3.5},
        {'text': 'Today we will learn about composting methods.', 'start': 3.5, 'duration': 4.0},
        {'text': 'Composting can increase your yields by about 20 percent.', 'start': 7.5, 'duration': 4.5},
        {'text': 'The key is maintaining proper carbon to nitrogen ratios.', 'start': 12.0, 'duration': 4.0}
    ]
    
    # Mock the transcript API response
    transcript_list_mock = Mock()
    transcript_mock = Mock()
    transcript_mock.fetch.return_value = mock_transcript
    transcript_mock.language = 'en'
    transcript_mock.is_generated = False
    
    transcript_list_mock.find_manually_created_transcript.return_value = transcript_mock
    mock.list_transcripts.return_value = transcript_list_mock
    
    return mock


@pytest.fixture
def test_config():
    """Test configuration values."""
    return {
        'max_videos_per_channel': 5,
        'max_comments_per_video': 10,
        'confidence_threshold': 0.5,
        'similarity_threshold': 0.7,
        'test_timeout': 30.0
    }


# Test utilities
class TestDataFactory:
    """Factory for creating test data objects."""
    
    @staticmethod
    def create_video_metadata(video_id: str = 'test_video_id', **kwargs) -> YouTubeVideoMetadata:
        """Create test video metadata with defaults."""
        from src.models.youtube_api import YouTubeVideoSnippet, YouTubeVideoStatistics, YouTubeVideoContentDetails, YouTubeThumbnails, YouTubeThumbnail
        
        defaults = {
            'id': video_id if len(video_id) == 11 else video_id.ljust(11, '0')[:11],
            'snippet': YouTubeVideoSnippet(
                title=kwargs.get('title', 'Test Video'),
                description=kwargs.get('description', 'A test video description'),
                channelId=kwargs.get('channel_id', 'UC_test_channel_123'),
                channelTitle=kwargs.get('channel_title', 'Test Channel'),
                publishedAt=kwargs.get('published_at', '2023-01-15T10:30:00Z'),
                thumbnails=YouTubeThumbnails(
                    high=YouTubeThumbnail(url='https://example.com/thumb.jpg', width=480, height=360)
                ),
                tags=kwargs.get('tags', ['test']),
                categoryId=kwargs.get('category_id', '27'),
                defaultLanguage=kwargs.get('language', 'en')
            ),
            'statistics': YouTubeVideoStatistics(
                viewCount=str(kwargs.get('view_count', 1000)),
                likeCount=str(kwargs.get('like_count', 50)),
                commentCount=str(kwargs.get('comment_count', 10))
            ),
            'contentDetails': YouTubeVideoContentDetails(
                duration=kwargs.get('duration', 'PT5M0S')
            )
        }
        
        # Remove processed kwargs to avoid conflicts
        for key in ['title', 'description', 'channel_id', 'channel_title', 'published_at', 'tags', 'category_id', 'language', 'view_count', 'like_count', 'comment_count', 'duration']:
            kwargs.pop(key, None)
            
        defaults.update(kwargs)
        return YouTubeVideoMetadata(**defaults)
    
    @staticmethod
    def create_channel_info(channel_id: str = 'UC_test_channel', **kwargs) -> YouTubeChannelInfo:
        """Create test channel info with defaults."""
        defaults = {
            'channel_id': channel_id,
            'title': 'Test Channel',
            'description': 'A test channel',
            'subscriber_count': 1000,
            'video_count': 100,
            'view_count': 50000,
            'upload_playlist_id': f'UU{channel_id[2:]}',
            'custom_url': 'testchannel',
            'country': 'US',
            'thumbnail_url': 'https://example.com/thumb.jpg'
        }
        defaults.update(kwargs)
        return YouTubeChannelInfo(**defaults)


# Async test helpers
async def run_async_test(coro, timeout: float = 10.0):
    """Helper to run async tests with timeout."""
    return await asyncio.wait_for(coro, timeout=timeout)


# Mock environment variables for testing
@pytest.fixture(autouse=True)
def mock_env_vars(monkeypatch):
    """Mock environment variables for all tests."""
    monkeypatch.setenv('YOUTUBE_API_KEY', 'test_youtube_key')
    monkeypatch.setenv('GEMINI_API_KEY', 'test_gemini_key')
    monkeypatch.setenv('WEBSHARE_USERNAME', 'test_user')
    monkeypatch.setenv('WEBSHARE_PASSWORD', 'test_pass')
    monkeypatch.setenv('LOG_LEVEL', 'INFO')


# Test markers
pytest.mark.unit = pytest.mark.unit
pytest.mark.integration = pytest.mark.integration
pytest.mark.slow = pytest.mark.slow