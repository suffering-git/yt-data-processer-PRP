"""
Unit tests for DatabaseService.

Tests the core database operations including:
- Database connection management
- Transaction handling
- CRUD operations
- Processing status management
"""

import pytest
import pytest_asyncio
import sqlite3
from datetime import datetime
from unittest.mock import patch

from src.services.database_service import DatabaseService
from src.models.database import setup_database

# Configure pytest-asyncio
pytestmark = pytest.mark.asyncio


class TestDatabaseService:
    """Test suite for DatabaseService class."""
    
    @pytest.mark.unit
    async def test_database_initialization(self, temp_db):
        """Test database service initialization."""
        service = DatabaseService(temp_db)
        
        # Test connection works
        with service.get_connection() as conn:
            cursor = conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = [row[0] for row in cursor.fetchall()]
        
        # Verify core tables exist
        expected_tables = [
            'Channels', 'Videos', 'VideoProcessingStatus', 
            'RawTranscripts', 'RawComments', 'TopicSummaries', 'AtomicInsights'
        ]
        
        for table in expected_tables:
            assert table in tables, f"Missing table: {table}"
    
    @pytest.mark.unit
    async def test_connection_context_manager(self, db_service):
        """Test database connection context manager."""
        # Test successful connection
        with db_service.get_connection() as conn:
            result = conn.execute("SELECT 1").fetchone()
            assert result[0] == 1
        
        # Connection should be closed after context
        # Note: SQLite connections don't have a simple closed property to check
    
    @pytest.mark.unit
    async def test_transaction_context_manager(self, db_service):
        """Test transaction context manager with rollback."""
        # Test successful transaction
        with db_service.transaction() as conn:
            conn.execute("""
                INSERT INTO Channels 
                (channel_id, channel_name)
                VALUES (?, ?)
            """, ('UC_test', 'Test Channel'))
        
        # Verify data was committed
        with db_service.get_connection() as conn:
            result = conn.execute("SELECT channel_name FROM Channels WHERE channel_id = ?", ('UC_test',)).fetchone()
            assert result[0] == 'Test Channel'
        
        # Test transaction rollback on exception
        with pytest.raises(Exception):  # Catch the wrapped exception
            with db_service.transaction() as conn:
                conn.execute("""
                    INSERT INTO Channels 
                    (channel_id, channel_name)
                    VALUES (?, ?)
                """, ('UC_test2', 'Test Channel 2'))
                raise ValueError("Test rollback")
        
        # Verify rollback worked
        with db_service.get_connection() as conn:
            result = conn.execute("SELECT COUNT(*) FROM Channels WHERE channel_id = ?", ('UC_test2',)).fetchone()
            assert result[0] == 0
    
    @pytest.mark.unit
    async def test_processing_status_operations(self, db_service, sample_channel_info, sample_video_metadata):
        """Test processing status CRUD operations."""
        video_id = sample_video_metadata.video_id
        
        # First create a channel and video record
        db_service.create_channel(sample_channel_info)
        db_service.create_video(sample_video_metadata, sample_channel_info.channel_id)
        
        # Test getting processing status (should have defaults)
        status = db_service.get_processing_status(video_id)
        assert status['transcript_status'] == 'pending'
        assert status['stage_1_status'] == 'pending'
        assert status['embedding_status'] == 'pending'
        
        # Test updating processing status
        success = db_service.update_processing_status(
            video_id,
            transcript_status='downloaded',
            stage_1_status='complete'
        )
        assert success is True
        
        # Verify updates
        status = db_service.get_processing_status(video_id)
        assert status['transcript_status'] == 'downloaded'
        assert status['stage_1_status'] == 'complete'
        assert status['embedding_status'] == 'pending'  # Should remain unchanged
    
    @pytest.mark.unit
    async def test_create_video(self, db_service, sample_channel_info, sample_video_metadata):
        """Test video creation with foreign key constraint."""
        # First create the channel (required for foreign key)
        success = db_service.create_channel(sample_channel_info)
        assert success is True
        
        # Then create the video
        success = db_service.create_video(sample_video_metadata, sample_channel_info.channel_id)
        assert success is True
        
        # Verify video was created
        with db_service.get_connection() as conn:
            result = conn.execute("""
                SELECT video_title, channel_id, view_count 
                FROM Videos WHERE video_id = ?
            """, (sample_video_metadata.video_id,)).fetchone()
            
            assert result[0] == sample_video_metadata.snippet.title
            assert result[1] == sample_channel_info.channel_id
            assert result[2] == sample_video_metadata.statistics.view_count
    
    @pytest.mark.unit
    async def test_create_channel(self, db_service, sample_channel_info):
        """Test channel creation."""
        success = db_service.create_channel(sample_channel_info)
        assert success is True
        
        # Verify channel was created
        with db_service.get_connection() as conn:
            result = conn.execute("""
                SELECT channel_name
                FROM Channels WHERE channel_id = ?
            """, (sample_channel_info.channel_id,)).fetchone()
            
            assert result[0] == sample_channel_info.snippet.title
    
    @pytest.mark.unit
    async def test_bulk_create_videos(self, db_service, sample_channel_info):
        """Test bulk video creation."""
        # Create channel first (sync method)
        db_service.create_channel(sample_channel_info)
        
        # Create multiple videos - convert to tuple format expected by bulk_create_videos
        from tests.conftest import TestDataFactory
        videos = [
            TestDataFactory.create_video_metadata(f'video_{i}_000', channel_id=sample_channel_info.channel_id)
            for i in range(3)
        ]
        
        # Convert to tuple format: (video_id, channel_id, title, published_date, duration, views, likes)
        videos_data = [
            (
                video.video_id,
                video.snippet.channel_id,
                video.snippet.title,
                video.snippet.published_at,
                300,  # duration in seconds
                int(video.statistics.view_count) if video.statistics else 1000,
                int(video.statistics.like_count) if video.statistics else 50
            )
            for video in videos
        ]
        
        created_count = db_service.bulk_create_videos(videos_data)
        assert created_count == 3
        
        # Verify all videos were created
        with db_service.get_connection() as conn:
            count = conn.execute("SELECT COUNT(*) FROM Videos").fetchone()[0]
            assert count == 3
    
    @pytest.mark.unit
    async def test_store_transcript(self, db_service, sample_channel_info, sample_video_metadata):
        """Test transcript storage."""
        # Setup prerequisites (sync methods)
        db_service.create_channel(sample_channel_info)
        db_service.create_video(sample_video_metadata, sample_channel_info.channel_id)
        
        # Store transcript
        transcript_text = "This is a test transcript about organic farming."
        success = db_service.create_transcript(
            sample_video_metadata.video_id,
            original_language='en',
            transcript_text=transcript_text,
            is_translated=False
        )
        assert success is True
        
        # Verify transcript was stored
        with db_service.get_connection() as conn:
            result = conn.execute("""
                SELECT transcript_text, original_language, is_translated
                FROM RawTranscripts WHERE video_id = ?
            """, (sample_video_metadata.video_id,)).fetchone()
            
            assert result[0] == transcript_text
            assert result[1] == 'en'
            assert result[2] == 0  # False stored as 0
    
    @pytest.mark.unit
    async def test_store_comments(self, db_service, sample_channel_info, sample_video_metadata, sample_comments):
        """Test comment storage."""
        # Setup prerequisites (sync methods)
        db_service.create_channel(sample_channel_info)
        db_service.create_video(sample_video_metadata, sample_channel_info.channel_id)
        
        # Store comments - convert to expected tuple format
        comments_data = [
            (c.comment_id, c.video_id, c.author_name, c.comment_text, c.like_count, c.published_at)
            for c in sample_comments
        ]
        stored_count = db_service.bulk_create_comments(comments_data)
        assert stored_count == len(sample_comments)
        
        # Verify comments were stored
        with db_service.get_connection() as conn:
            count = conn.execute("SELECT COUNT(*) FROM RawComments").fetchone()[0]
            assert count == len(sample_comments)
            
            # Check specific comment
            result = conn.execute("""
                SELECT comment_text, author_name, like_count
                FROM RawComments WHERE comment_id = ?
            """, (sample_comments[0].comment_id,)).fetchone()
            
            assert result[0] == sample_comments[0].comment_text
            assert result[1] == sample_comments[0].author_name
            assert result[2] == sample_comments[0].like_count
    
    @pytest.mark.unit
    async def test_store_stage1_results(self, db_service, sample_channel_info, sample_video_metadata, sample_stage1_output):
        """Test Stage 1 AI results storage."""
        # Setup prerequisites
        db_service.create_channel(sample_channel_info)
        db_service.create_video(sample_video_metadata, sample_channel_info.channel_id)
        
        # Store Stage 1 results
        success = db_service.store_stage1_results(sample_stage1_output)
        assert success is True
        
        # Verify results were stored
        with db_service.get_connection() as conn:
            count = conn.execute("SELECT COUNT(*) FROM TopicSummaries").fetchone()[0]
            assert count == len(sample_stage1_output.topic_summaries)
            
            # Check specific topic
            result = conn.execute("""
                SELECT summary_text, source_type
                FROM TopicSummaries WHERE video_id = ? 
                ORDER BY summary_id LIMIT 1
            """, (sample_video_metadata.video_id,)).fetchone()
            
            assert result[0] == sample_stage1_output.topic_summaries[0].summary_text
            assert result[1] == sample_stage1_output.topic_summaries[0].source_type
    
    @pytest.mark.unit
    async def test_store_stage2_results(self, db_service, sample_channel_info, sample_video_metadata, sample_stage1_output, sample_stage2_output):
        """Test Stage 2 AI results storage."""
        # Setup prerequisites
        db_service.create_channel(sample_channel_info)
        db_service.create_video(sample_video_metadata, sample_channel_info.channel_id)
        
        # Need Stage 1 results first since Stage 2 links to topic summaries
        stage1_success = db_service.store_stage1_results(sample_stage1_output)
        assert stage1_success is True
        
        # Store Stage 2 results
        success = db_service.store_stage2_results(sample_stage2_output)
        assert success is True
        
        # Verify results were stored
        all_insights = sample_stage2_output.quantitative_insights + sample_stage2_output.qualitative_insights
        with db_service.get_connection() as conn:
            count = conn.execute("SELECT COUNT(*) FROM AtomicInsights").fetchone()[0]
            assert count == len(all_insights)
            
            # Check specific insight
            result = conn.execute("""
                SELECT insight_text, insight_type, confidence_score
                FROM AtomicInsights WHERE video_id = ?
                ORDER BY insight_id LIMIT 1
            """, (sample_video_metadata.video_id,)).fetchone()
            
            assert result[0] == all_insights[0].insight_text
            assert result[1] == all_insights[0].insight_type
            assert result[2] == all_insights[0].confidence_score
    
    @pytest.mark.unit
    async def test_store_embedding(self, db_service, sample_channel_info, sample_video_metadata, sample_stage2_output):
        """Test embedding storage."""
        # Setup prerequisites (sync methods)
        db_service.create_channel(sample_channel_info)
        db_service.create_video(sample_video_metadata, sample_channel_info.channel_id)
        db_service.store_stage2_results(sample_stage2_output)
        
        # Get insight ID - need to join with TopicSummaries since AtomicInsights links via summary_id
        with db_service.get_connection() as conn:
            insight_id = conn.execute("""
                SELECT ai.insight_id FROM AtomicInsights ai
                JOIN TopicSummaries ts ON ai.summary_id = ts.summary_id
                WHERE ts.video_id = ? LIMIT 1
            """, (sample_video_metadata.video_id,)).fetchone()[0]
        
        # Store embedding - prepare as binary
        import numpy as np
        test_embedding = np.array([0.1, 0.2, 0.3, 0.4, 0.5], dtype=np.float32).tobytes()
        embeddings_data = [(insight_id, test_embedding)]
        success = db_service.store_embeddings(sample_video_metadata.video_id, embeddings_data)
        assert success is True
        
        # Verify embedding was stored
        with db_service.get_connection() as conn:
            result = conn.execute("""
                SELECT embedding_vector FROM AtomicInsights 
                WHERE insight_id = ?
            """, (insight_id,)).fetchone()
            
            assert result[0] is not None  # Embedding should be stored as binary data
    
    @pytest.mark.unit
    async def test_database_connection_error_handling(self):
        """Test database error handling with invalid path."""
        # Test with invalid database path
        with pytest.raises(Exception):
            service = DatabaseService("/invalid/path/database.db")
            with service.get_connection() as conn:
                conn.execute("SELECT 1")
    
    @pytest.mark.unit 
    async def test_foreign_key_constraint(self, db_service, sample_video_metadata):
        """Test foreign key constraint enforcement."""
        # Try to create video without channel (should return False)
        result = db_service.create_video(sample_video_metadata, "non_existent_channel")
        assert result is False
    
    @pytest.mark.unit
    async def test_unique_constraint(self, db_service, sample_channel_info):
        """Test unique constraint on primary keys."""
        # Create channel first time (sync method)
        result1 = db_service.create_channel(sample_channel_info)
        assert result1 is True
        
        # Try to create same channel again (should handle gracefully)
        # The implementation uses INSERT OR REPLACE, so this should succeed
        result2 = db_service.create_channel(sample_channel_info)
        assert result2 is True
        
        # Verify only one record exists
        with db_service.get_connection() as conn:
            count = conn.execute("""
                SELECT COUNT(*) FROM Channels WHERE channel_id = ?
            """, (sample_channel_info.channel_id,)).fetchone()[0]
            assert count == 1