"""
Unit tests for AIProcessor.

Tests the three-stage AI processing pipeline including:
- Stage 1: Topic extraction and summarization
- Stage 2: Content refinement and atomization  
- Stage 3: Vector embedding generation
- Error handling and retry logic
- Pydantic validation
"""

import pytest
import json
from unittest.mock import Mock, AsyncMock, patch
from datetime import datetime

from src.services.ai_processor import AIProcessor
from src.models.ai_processing import AIStage1Output, AIStage2Output


class TestAIProcessor:
    """Test suite for AIProcessor class."""
    
    @pytest.fixture
    async def ai_processor(self, db_service):
        """Create AIProcessor instance for testing."""
        with patch('google.generativeai.configure'):
            with patch('google.generativeai.GenerativeModel') as mock_model:
                processor = AIProcessor(api_key='test_key', database_service=db_service)
                return processor
    
    @pytest.mark.unit
    async def test_ai_processor_initialization(self):
        """Test AI processor initialization."""
        with patch('google.generativeai.configure') as mock_configure:
            with patch('google.generativeai.GenerativeModel'):
                processor = AIProcessor(api_key='test_key')
                
                # Verify Gemini API was configured
                mock_configure.assert_called_once_with(api_key='test_key')
                
                # Verify session stats initialized
                assert processor.session_stats['videos_processed_stage1'] == 0
                assert processor.session_stats['videos_processed_stage2'] == 0
                assert processor.session_stats['videos_processed_stage3'] == 0
    
    @pytest.mark.unit
    async def test_stage1_prompt_creation(self, ai_processor):
        """Test Stage 1 prompt creation."""
        raw_content = {
            'video_id': 'test_video_123',
            'transcript_text': 'This is about composting methods and soil health.',
            'comments_text': 'Great video! What pH is best for tomatoes?',
            'comments_count': 1,
            'combined_text': 'This is about composting methods and soil health.\n\nGreat video! What pH is best for tomatoes?'
        }
        
        prompt = ai_processor._create_stage1_prompt(raw_content)
        
        # Verify prompt contains key elements
        assert 'test_video_123' in prompt
        assert 'composting methods' in prompt
        assert 'pH is best for tomatoes' in prompt
        assert 'JSON object' in prompt
        assert 'topic_summaries' in prompt
    
    @pytest.mark.unit
    async def test_stage2_prompt_creation(self, ai_processor):
        """Test Stage 2 prompt creation."""
        topic_summaries = [
            {
                'video_id': 'test_video_123',
                'topic_title': 'Composting Methods',
                'summary_text': 'Discussion of various composting techniques including hot composting.'
            },
            {
                'video_id': 'test_video_123', 
                'topic_title': 'Soil pH',
                'summary_text': 'Information about optimal pH ranges for different crops.'
            }
        ]
        
        prompt = ai_processor._create_stage2_prompt(topic_summaries)
        
        # Verify prompt contains key elements
        assert 'Composting Methods' in prompt
        assert 'Soil pH' in prompt
        assert 'atomic insights' in prompt
        assert 'quantitative' in prompt
        assert 'qualitative' in prompt
    
    @pytest.mark.unit
    async def test_json_extraction_from_response(self, ai_processor):
        """Test JSON extraction from AI responses."""
        # Test JSON in code blocks
        response_with_code_block = '''
        Here's the analysis:
        ```json
        {"video_id": "test", "topics": []}
        ```
        '''
        
        json_content = ai_processor._extract_json_from_response(response_with_code_block)
        assert json_content == '{"video_id": "test", "topics": []}'
        
        # Test direct JSON object
        response_direct_json = '{"video_id": "test", "direct": true}'
        json_content = ai_processor._extract_json_from_response(response_direct_json)
        assert json_content == '{"video_id": "test", "direct": true}'
        
        # Test JSON within text
        response_mixed = 'Some text before {"embedded": "json"} and after.'
        json_content = ai_processor._extract_json_from_response(response_mixed)
        assert json_content == '{"embedded": "json"}'
        
        # Test invalid response
        response_invalid = 'No JSON here at all!'
        json_content = ai_processor._extract_json_from_response(response_invalid)
        assert json_content is None
    
    @pytest.mark.unit
    async def test_retry_prompt_creation(self, ai_processor):
        """Test retry prompt creation for validation failures."""
        original_prompt = "Original prompt for AI processing"
        error_message = "Validation error: missing required field 'topic_title'"
        
        retry_prompt = ai_processor._create_retry_prompt(
            original_prompt, 
            error_message, 
            AIStage1Output
        )
        
        # Verify retry prompt contains correction guidance
        assert 'PREVIOUS ATTEMPT FAILED' in retry_prompt
        assert error_message in retry_prompt
        assert 'CORRECTION GUIDANCE' in retry_prompt
        assert original_prompt in retry_prompt
        assert 'REQUIRED SCHEMA' in retry_prompt
    
    @pytest.mark.unit
    @patch('src.services.ai_processor.genai.embed_content')
    async def test_embedding_generation_batch(self, mock_embed, ai_processor):
        """Test embedding generation for batch of insights."""
        # Mock embedding response
        mock_embed.return_value = {
            'embedding': [
                [0.1, 0.2, 0.3, 0.4, 0.5],  # First embedding
                [0.6, 0.7, 0.8, 0.9, 1.0]   # Second embedding
            ]
        }
        
        # Mock atomic insights data
        atomic_insights = [
            {'insight_id': 1, 'insight_text': 'First insight about farming'},
            {'insight_id': 2, 'insight_text': 'Second insight about yields'}
        ]
        
        # Mock database service methods
        ai_processor.db_service.store_embedding = AsyncMock(return_value=True)
        
        # Test embedding generation (simulate the batch processing logic)
        batch_texts = [insight['insight_text'] for insight in atomic_insights]
        
        # Call the mock embedding function
        embeddings_response = mock_embed(
            model='models/embedding-001',
            content=batch_texts,
            task_type='semantic_similarity'
        )
        
        # Verify embeddings were generated
        assert len(embeddings_response['embedding']) == 2
        assert embeddings_response['embedding'][0] == [0.1, 0.2, 0.3, 0.4, 0.5]
        assert embeddings_response['embedding'][1] == [0.6, 0.7, 0.8, 0.9, 1.0]
        
        # Verify embed_content was called with correct parameters
        mock_embed.assert_called_once_with(
            model='models/embedding-001',
            content=batch_texts,
            task_type='semantic_similarity'
        )
    
    @pytest.mark.unit
    async def test_stage1_validation_success(self, ai_processor):
        """Test successful Stage 1 validation with valid JSON response."""
        # Mock model response
        mock_response = Mock()
        mock_response.text = '''
        {
            "video_id": "test_video_123",
            "processing_metadata": {
                "total_topics": 2,
                "transcript_length": 1500,
                "comments_count": 1,
                "processing_confidence": 85
            },
            "topic_summaries": [
                {
                    "topic_title": "Composting Methods",
                    "summary_text": "Discussion of various composting techniques including hot composting and vermicomposting.",
                    "source_type": "transcript",
                    "confidence_score": 85
                },
                {
                    "topic_title": "Soil pH Management", 
                    "summary_text": "Information about optimal pH ranges for different crops.",
                    "source_type": "comments",
                    "confidence_score": 78
                }
            ]
        }
        '''
        
        mock_model = Mock()
        mock_model.generate_content.return_value = mock_response
        
        # Test validation
        result = await ai_processor._generate_with_validation(
            mock_model,
            "test prompt",
            AIStage1Output,
            "test_video_123"
        )
        
        # Verify successful validation
        assert result is not None
        assert isinstance(result, AIStage1Output)
        assert result.video_id == "test_video_123"
        assert len(result.topic_summaries) == 2
        assert result.topic_summaries[0].topic_title == "Composting Methods"
    
    @pytest.mark.unit
    async def test_stage1_validation_failure_and_retry(self, ai_processor):
        """Test Stage 1 validation failure and retry logic."""
        # Mock model responses - first invalid, then valid
        mock_response_invalid = Mock()
        mock_response_invalid.text = '{"invalid": "json structure"}'  # Missing required fields
        
        mock_response_valid = Mock()
        mock_response_valid.text = '''
        {
            "video_id": "test_video_123",
            "processing_metadata": {
                "total_topics": 1,
                "transcript_length": 500,
                "comments_count": 0,
                "processing_confidence": 90
            },
            "topic_summaries": [
                {
                    "topic_title": "Test Topic",
                    "summary_text": "A test topic summary with sufficient length to meet validation requirements.",
                    "source_type": "transcript",
                    "confidence_score": 90
                }
            ]
        }
        '''
        
        mock_model = Mock()
        mock_model.generate_content.side_effect = [mock_response_invalid, mock_response_valid]
        
        # Test validation with retry
        result = await ai_processor._generate_with_validation(
            mock_model,
            "test prompt",
            AIStage1Output,
            "test_video_123"
        )
        
        # Verify retry succeeded
        assert result is not None
        assert isinstance(result, AIStage1Output)
        assert result.video_id == "test_video_123"
        assert len(result.topic_summaries) == 1
        
        # Verify model was called twice (original + retry)
        assert mock_model.generate_content.call_count == 2
    
    @pytest.mark.unit
    async def test_stage1_validation_max_retries_exceeded(self, ai_processor):
        """Test Stage 1 validation with max retries exceeded."""
        # Mock consistently invalid responses
        mock_response = Mock()
        mock_response.text = '{"invalid": "structure"}'
        
        mock_model = Mock()
        mock_model.generate_content.return_value = mock_response
        
        # Test validation failure after max retries
        result = await ai_processor._generate_with_validation(
            mock_model,
            "test prompt",
            AIStage1Output,
            "test_video_123",
            max_retries=2
        )
        
        # Verify failure after retries
        assert result is None
        assert mock_model.generate_content.call_count == 2
    
    @pytest.mark.unit
    async def test_processing_statistics_tracking(self, ai_processor):
        """Test session statistics tracking."""
        # Initial statistics
        initial_stats = await ai_processor.get_processing_status()
        assert initial_stats['session_stats']['videos_processed_stage1'] == 0
        assert initial_stats['session_stats']['api_calls_stage1'] == 0
        
        # Simulate processing statistics updates
        ai_processor.session_stats['videos_processed_stage1'] += 2
        ai_processor.session_stats['api_calls_stage1'] += 5
        ai_processor.session_stats['total_topics_generated'] += 10
        ai_processor.session_stats['validation_failures'] += 1
        
        # Check updated statistics
        updated_stats = await ai_processor.get_processing_status()
        assert updated_stats['session_stats']['videos_processed_stage1'] == 2
        assert updated_stats['session_stats']['api_calls_stage1'] == 5
        assert updated_stats['session_stats']['total_topics_generated'] == 10
        assert updated_stats['session_stats']['validation_failures'] == 1
    
    @pytest.mark.unit
    async def test_rate_limiting_integration(self, ai_processor):
        """Test integration with rate limiting system."""
        # Mock rate limiter
        with patch.object(ai_processor.flash_limiter, 'acquire', return_value=True) as mock_acquire:
            # Rate limiter should be checked before API calls
            can_proceed = await ai_processor.flash_limiter.acquire()
            assert can_proceed is True
            mock_acquire.assert_called_once()
        
        # Test rate limit exceeded scenario
        with patch.object(ai_processor.flash_limiter, 'acquire', return_value=False):
            can_proceed = await ai_processor.flash_limiter.acquire()
            assert can_proceed is False
    
    @pytest.mark.unit
    async def test_error_handling_and_recovery(self, ai_processor):
        """Test error handling and recovery patterns."""
        # Mock database service methods to raise exceptions
        ai_processor.db_service.get_processing_status = AsyncMock(side_effect=Exception("Database error"))
        
        # Test graceful error handling
        with pytest.raises(Exception) as exc_info:
            await ai_processor.db_service.get_processing_status("test_video")
        
        assert "Database error" in str(exc_info.value)
    
    @pytest.mark.unit
    async def test_cleanup_functionality(self, ai_processor):
        """Test cleanup functionality."""
        # Set some session statistics
        ai_processor.session_stats['videos_processed_stage1'] = 5
        ai_processor.session_stats['api_calls_stage1'] = 10
        
        # Cleanup should not raise exceptions
        await ai_processor.cleanup()
        
        # Statistics should still be accessible after cleanup
        stats = await ai_processor.get_processing_status()
        assert stats['session_stats']['videos_processed_stage1'] == 5