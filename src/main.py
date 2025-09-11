"""
Main YouTube Data Processor pipeline orchestration.

This module implements comprehensive pipeline orchestration following the PRP patterns:
- State machine approach with clear stage dependencies
- Resume capability for interrupted processing
- Graceful shutdown handling with progress persistence
- Comprehensive status reporting and progress tracking
- Error recovery with configurable retry logic
"""

import asyncio
import signal
import sys
from typing import List, Dict, Any, Optional
from datetime import datetime
import json

from .services.youtube_collector import YouTubeCollector
from .services.transcript_fetcher import TranscriptFetcher
from .services.ai_processor import AIProcessor
from .services.database_service import DatabaseService
from .models.database import setup_database
from .utils.logging_config import get_logger
from .utils.error_handlers import ProcessingError

logger = get_logger(__name__)


class ProcessingState:
    """Processing state management for pipeline resume capability."""
    
    def __init__(self, database_service: DatabaseService):
        self.db_service = database_service
        self.current_channel = None
        self.current_stage = None
        self.channels_completed = []
        self.videos_completed = []
        self.processing_start_time = None
        self.last_checkpoint = None
    
    async def save_checkpoint(self, channel_id: str = None, stage: str = None):
        """Save processing checkpoint to database."""
        checkpoint_data = {
            'current_channel': channel_id or self.current_channel,
            'current_stage': stage or self.current_stage,
            'channels_completed': self.channels_completed,
            'videos_completed': self.videos_completed,
            'processing_start_time': self.processing_start_time.isoformat() if self.processing_start_time else None,
            'checkpoint_time': datetime.now().isoformat()
        }
        
        try:
            with self.db_service.transaction() as conn:
                conn.execute("""
                    INSERT OR REPLACE INTO ProcessingCheckpoints 
                    (checkpoint_id, checkpoint_data, created_at)
                    VALUES ('main_pipeline', ?, ?)
                """, (json.dumps(checkpoint_data), datetime.now()))
            
            self.last_checkpoint = datetime.now()
            logger.info(f"✅ Pipeline checkpoint saved: {stage or 'unknown'} stage")
            
        except Exception as e:
            logger.warning(f"🟡 Failed to save checkpoint: {e}")
    
    async def load_checkpoint(self) -> bool:
        """Load processing checkpoint from database."""
        try:
            with self.db_service.get_connection() as conn:
                result = conn.execute("""
                    SELECT checkpoint_data FROM ProcessingCheckpoints 
                    WHERE checkpoint_id = 'main_pipeline'
                    ORDER BY created_at DESC LIMIT 1
                """).fetchone()
            
            if result:
                checkpoint_data = json.loads(result[0])
                self.current_channel = checkpoint_data.get('current_channel')
                self.current_stage = checkpoint_data.get('current_stage')
                self.channels_completed = checkpoint_data.get('channels_completed', [])
                self.videos_completed = checkpoint_data.get('videos_completed', [])
                
                if checkpoint_data.get('processing_start_time'):
                    self.processing_start_time = datetime.fromisoformat(checkpoint_data['processing_start_time'])
                
                logger.info(f"✅ Pipeline checkpoint loaded: resuming from {self.current_stage}")
                return True
            
        except Exception as e:
            logger.warning(f"🟡 Failed to load checkpoint: {e}")
        
        return False
    
    async def clear_checkpoint(self):
        """Clear processing checkpoint."""
        try:
            with self.db_service.transaction() as conn:
                conn.execute("DELETE FROM ProcessingCheckpoints WHERE checkpoint_id = 'main_pipeline'")
            logger.info("✅ Pipeline checkpoint cleared")
        except Exception as e:
            logger.warning(f"🟡 Failed to clear checkpoint: {e}")


class YouTubeDataProcessor:
    """
    Main YouTube data processing pipeline with state management and resume capability.
    
    Pipeline Stages:
    1. Channel discovery and metadata collection
    2. Video metadata and comment collection
    3. Transcript fetching with proxy rotation
    4. Three-stage AI processing pipeline
    5. Search index optimization
    
    Features:
    - State machine with resume capability
    - Graceful shutdown handling
    - Progress tracking and status reporting
    - Error recovery with configurable retries
    - Comprehensive logging and statistics
    """
    
    def __init__(
        self,
        channels: List[str],
        database_path: Optional[str] = None,
        max_videos_per_channel: int = 100,
        max_comments_per_video: int = 50,
        max_concurrent_processing: int = 3
    ):
        """
        Initialize the YouTube data processor.
        
        Args:
            channels: List of YouTube channel IDs to process
            database_path: Path to SQLite database (defaults to youtube_data.db)
            max_videos_per_channel: Maximum videos to process per channel
            max_comments_per_video: Maximum comments to fetch per video
            max_concurrent_processing: Maximum concurrent AI processing
        """
        self.channels = channels
        self.database_path = database_path or 'youtube_data.db'
        self.max_videos_per_channel = max_videos_per_channel
        self.max_comments_per_video = max_comments_per_video
        self.max_concurrent_processing = max_concurrent_processing
        
        # Initialize services
        self.db_service = DatabaseService(self.database_path)
        self.youtube_collector = YouTubeCollector()
        self.transcript_fetcher = TranscriptFetcher()
        self.ai_processor = AIProcessor(database_service=self.db_service)
        
        # Processing state
        self.state = ProcessingState(self.db_service)
        self.is_shutdown_requested = False
        self.current_operation = None
        
        # Session statistics
        self.session_stats = {
            'channels_processed': 0,
            'videos_discovered': 0,
            'videos_fully_processed': 0,
            'transcripts_fetched': 0,
            'comments_collected': 0,
            'ai_processing_completed': 0,
            'errors_encountered': 0,
            'processing_start_time': None,
            'processing_end_time': None
        }
        
        # Setup signal handlers for graceful shutdown
        self._setup_signal_handlers()
        
        logger.info("🚀 YouTube Data Processor initialized:")
        logger.info(f"   📺 Channels to process: {len(channels)}")
        logger.info(f"   🎬 Max videos per channel: {max_videos_per_channel}")
        logger.info(f"   💬 Max comments per video: {max_comments_per_video}")
        logger.info(f"   ⚙️  Max concurrent AI processing: {max_concurrent_processing}")
    
    def _setup_signal_handlers(self):
        """Setup signal handlers for graceful shutdown."""
        def signal_handler(signum, frame):
            logger.info(f"🛑 Shutdown signal received ({signal.Signals(signum).name})")
            self.request_shutdown()
        
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)
    
    def request_shutdown(self):
        """Request graceful shutdown of the pipeline."""
        self.is_shutdown_requested = True
        logger.warning("🟡 Graceful shutdown requested - will stop after current operation")
    
    async def run_pipeline(self, resume: bool = True) -> Dict[str, Any]:
        """
        Run the complete YouTube data processing pipeline.
        
        Args:
            resume: Whether to resume from previous checkpoint
            
        Returns:
            Dict[str, Any]: Complete processing results and statistics
        """
        try:
            logger.info("🚀 Starting YouTube Data Processing Pipeline")
            
            # Initialize database
            await self._initialize_database()
            
            # Load checkpoint if resuming
            if resume:
                await self.state.load_checkpoint()
            
            # Set processing start time
            if not self.state.processing_start_time:
                self.state.processing_start_time = datetime.now()
                self.session_stats['processing_start_time'] = self.state.processing_start_time
            
            # Process each channel
            for channel_id in self.channels:
                if self.is_shutdown_requested:
                    logger.warning("🛑 Shutdown requested - stopping channel processing")
                    break
                
                if channel_id in self.state.channels_completed:
                    logger.info(f"✅ Channel {channel_id} already completed, skipping")
                    continue
                
                await self._process_channel(channel_id)
                
                # Mark channel as completed
                self.state.channels_completed.append(channel_id)
                await self.state.save_checkpoint(channel_id, 'channel_completed')
            
            # Complete processing
            self.session_stats['processing_end_time'] = datetime.now()
            
            # Clear checkpoint if fully completed
            if not self.is_shutdown_requested:
                await self.state.clear_checkpoint()
                logger.info("🏁 Pipeline completed successfully")
            else:
                logger.warning("⚠️ Pipeline stopped due to shutdown request")
            
            # Generate final report
            final_stats = await self.get_processing_status()
            
            return {
                'success': not self.is_shutdown_requested,
                'session_statistics': final_stats,
                'channels_processed': self.session_stats['channels_processed'],
                'videos_fully_processed': self.session_stats['videos_fully_processed'],
                'shutdown_requested': self.is_shutdown_requested
            }
            
        except Exception as e:
            logger.error(f"❌ Pipeline execution failed: {e}")
            self.session_stats['errors_encountered'] += 1
            raise ProcessingError(f"Pipeline execution failed: {e}")
        
        finally:
            await self._cleanup_resources()
    
    async def _process_channel(self, channel_id: str):
        """Process a single YouTube channel through all stages."""
        logger.info(f"🔄 Processing channel: {channel_id}")
        self.state.current_channel = channel_id
        
        try:
            # Stage 1: Channel Discovery and Metadata
            if self.state.current_stage != 'metadata_collected':
                self.current_operation = f"Collecting metadata for channel {channel_id}"
                await self.state.save_checkpoint(channel_id, 'collecting_metadata')
                
                channel_info = await self.youtube_collector.get_channel_info(channel_id)
                videos = await self.youtube_collector.get_channel_videos(
                    channel_id, 
                    self.max_videos_per_channel
                )
                
                # Store channel and video metadata
                await self._store_channel_metadata(channel_info, videos)
                
                self.session_stats['channels_processed'] += 1
                self.session_stats['videos_discovered'] += len(videos)
                
                logger.info(f"✅ Metadata collected: {len(videos)} videos found")
                await self.state.save_checkpoint(channel_id, 'metadata_collected')
            
            # Stage 2: Comment Collection
            if self.state.current_stage != 'comments_collected':
                self.current_operation = f"Collecting comments for channel {channel_id}"
                await self.state.save_checkpoint(channel_id, 'collecting_comments')
                
                await self._collect_channel_comments(channel_id)
                
                logger.info("✅ Comments collection completed")
                await self.state.save_checkpoint(channel_id, 'comments_collected')
            
            # Stage 3: Transcript Fetching
            if self.state.current_stage != 'transcripts_fetched':
                self.current_operation = f"Fetching transcripts for channel {channel_id}"
                await self.state.save_checkpoint(channel_id, 'fetching_transcripts')
                
                await self._fetch_channel_transcripts(channel_id)
                
                logger.info("✅ Transcript fetching completed")
                await self.state.save_checkpoint(channel_id, 'transcripts_fetched')
            
            # Stage 4: AI Processing Pipeline
            if self.state.current_stage != 'ai_processing_complete':
                self.current_operation = f"AI processing for channel {channel_id}"
                await self.state.save_checkpoint(channel_id, 'ai_processing')
                
                await self._process_channel_ai(channel_id)
                
                logger.info("✅ AI processing pipeline completed")
                await self.state.save_checkpoint(channel_id, 'ai_processing_complete')
            
            logger.info(f"✅ Channel {channel_id} processing completed")
            
        except Exception as e:
            logger.error(f"❌ Channel {channel_id} processing failed: {e}")
            self.session_stats['errors_encountered'] += 1
            
            # Don't mark as completed if there was an error
            if not self.is_shutdown_requested:
                raise
    
    async def _store_channel_metadata(self, channel_info, videos):
        """Store channel and video metadata in database."""
        try:
            with self.db_service.transaction() as conn:
                # Store channel info
                conn.execute("""
                    INSERT OR REPLACE INTO Channels 
                    (channel_id, title, description, subscriber_count, video_count, 
                     view_count, custom_url, country, thumbnail_url, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    channel_info.channel_id, channel_info.title, channel_info.description,
                    channel_info.subscriber_count, channel_info.video_count, channel_info.view_count,
                    channel_info.custom_url, channel_info.country, channel_info.thumbnail_url,
                    datetime.now()
                ))
                
                # Store video metadata
                for video in videos:
                    conn.execute("""
                        INSERT OR REPLACE INTO Videos 
                        (video_id, title, description, channel_id, published_at, duration_seconds,
                         view_count, like_count, comment_count, thumbnail_url, tags, category_id,
                         language, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        video.video_id, video.title, video.description, video.channel_id,
                        video.published_at, video.duration_seconds, video.view_count,
                        video.like_count, video.comment_count, video.thumbnail_url,
                        json.dumps(video.tags), video.category_id, video.language,
                        datetime.now()
                    ))
                    
                    # Initialize processing status
                    conn.execute("""
                        INSERT OR REPLACE INTO VideoProcessingStatus
                        (video_id, transcript_status, comments_status, 
                         stage_1_status, stage_2_status, embedding_status, last_updated)
                        VALUES (?, 'pending', 'pending', 'pending', 'pending', 'pending', ?)
                    """, (video.video_id, datetime.now()))
            
        except Exception as e:
            logger.error(f"❌ Failed to store metadata: {e}")
            raise
    
    async def _collect_channel_comments(self, channel_id: str):
        """Collect comments for all videos in a channel."""
        try:
            # Get videos that need comment collection
            with self.db_service.get_connection() as conn:
                videos = conn.execute("""
                    SELECT v.video_id, v.title 
                    FROM Videos v
                    JOIN VideoProcessingStatus vps ON v.video_id = vps.video_id
                    WHERE v.channel_id = ? AND vps.comments_status = 'pending'
                """, (channel_id,)).fetchall()
            
            comment_count = 0
            
            for video_id, video_title in videos:
                if self.is_shutdown_requested:
                    break
                
                try:
                    logger.info(f"🔄 Collecting comments for: {video_title[:50]}...")
                    
                    comments = await self.youtube_collector.get_video_comments(
                        video_id, 
                        self.max_comments_per_video
                    )
                    
                    # Store comments in database
                    if comments:
                        with self.db_service.transaction() as conn:
                            for comment in comments:
                                conn.execute("""
                                    INSERT OR REPLACE INTO RawComments
                                    (comment_id, video_id, author, comment_text, like_count,
                                     published_at, is_reply, parent_comment_id, created_at)
                                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                                """, (
                                    comment.comment_id, comment.video_id, comment.author,
                                    comment.comment_text, comment.like_count, comment.published_at,
                                    comment.is_reply, comment.parent_comment_id, datetime.now()
                                ))
                        
                        comment_count += len(comments)
                    
                    # Update status
                    await self.db_service.update_processing_status(
                        video_id, 
                        comments_status='downloaded'
                    )
                    
                except Exception as e:
                    logger.warning(f"🟡 Failed to collect comments for {video_id}: {e}")
                    await self.db_service.update_processing_status(
                        video_id, 
                        comments_status='failed'
                    )
            
            self.session_stats['comments_collected'] += comment_count
            logger.info(f"✅ Collected {comment_count} comments for channel {channel_id}")
            
        except Exception as e:
            logger.error(f"❌ Comment collection failed for channel {channel_id}: {e}")
            raise
    
    async def _fetch_channel_transcripts(self, channel_id: str):
        """Fetch transcripts for all videos in a channel."""
        try:
            # Get videos that need transcript fetching
            with self.db_service.get_connection() as conn:
                videos = conn.execute("""
                    SELECT v.video_id, v.title 
                    FROM Videos v
                    JOIN VideoProcessingStatus vps ON v.video_id = vps.video_id
                    WHERE v.channel_id = ? AND vps.transcript_status = 'pending'
                """, (channel_id,)).fetchall()
            
            video_ids = [row[0] for row in videos]
            
            if not video_ids:
                logger.info(f"✅ No transcripts needed for channel {channel_id}")
                return
            
            # Bulk fetch transcripts
            transcript_results = await self.transcript_fetcher.bulk_fetch_transcripts(video_ids)
            
            # Store transcript results
            transcript_count = 0
            for result in transcript_results:
                if self.is_shutdown_requested:
                    break
                
                try:
                    if result.status == 'success':
                        with self.db_service.transaction() as conn:
                            conn.execute("""
                                INSERT OR REPLACE INTO RawTranscripts
                                (video_id, transcript_text, language, is_generated, 
                                 fetch_time_seconds, created_at)
                                VALUES (?, ?, ?, ?, ?, ?)
                            """, (
                                result.video_id, result.transcript_text, result.language,
                                result.is_generated, result.fetch_time_seconds, datetime.now()
                            ))
                        
                        await self.db_service.update_processing_status(
                            result.video_id, 
                            transcript_status='downloaded'
                        )
                        transcript_count += 1
                        
                    else:
                        await self.db_service.update_processing_status(
                            result.video_id,
                            transcript_status='unavailable' if result.status == 'no_transcript' else 'failed'
                        )
                        
                except Exception as e:
                    logger.warning(f"🟡 Failed to store transcript for {result.video_id}: {e}")
            
            self.session_stats['transcripts_fetched'] += transcript_count
            logger.info(f"✅ Fetched {transcript_count} transcripts for channel {channel_id}")
            
        except Exception as e:
            logger.error(f"❌ Transcript fetching failed for channel {channel_id}: {e}")
            raise
    
    async def _process_channel_ai(self, channel_id: str):
        """Run AI processing pipeline for all videos in a channel."""
        try:
            # Get videos that need AI processing
            with self.db_service.get_connection() as conn:
                videos = conn.execute("""
                    SELECT v.video_id 
                    FROM Videos v
                    JOIN VideoProcessingStatus vps ON v.video_id = vps.video_id
                    WHERE v.channel_id = ? 
                      AND (vps.transcript_status = 'downloaded' OR vps.comments_status = 'downloaded')
                      AND vps.embedding_status != 'complete'
                """, (channel_id,)).fetchall()
            
            video_ids = [row[0] for row in videos]
            
            if not video_ids:
                logger.info(f"✅ No AI processing needed for channel {channel_id}")
                return
            
            # Process videos through AI pipeline
            results = await self.ai_processor.bulk_process_videos(
                video_ids, 
                self.max_concurrent_processing
            )
            
            # Count successful completions
            fully_processed = sum(1 for r in results if r.get('success', False))
            self.session_stats['ai_processing_completed'] += fully_processed
            self.session_stats['videos_fully_processed'] += fully_processed
            
            logger.info(f"✅ AI processing completed: {fully_processed}/{len(video_ids)} videos successful")
            
        except Exception as e:
            logger.error(f"❌ AI processing failed for channel {channel_id}: {e}")
            raise
    
    async def _initialize_database(self):
        """Initialize database schema and check extensions."""
        try:
            logger.info("🔄 Initializing database schema")
            
            # Setup database schema
            db_path = setup_database(self.database_path)
            
            # Add processing checkpoints table
            with self.db_service.get_connection() as conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS ProcessingCheckpoints (
                        checkpoint_id TEXT PRIMARY KEY,
                        checkpoint_data TEXT NOT NULL,
                        created_at DATETIME NOT NULL
                    )
                """)
            
            logger.info(f"✅ Database initialized: {db_path}")
            
        except Exception as e:
            logger.error(f"❌ Database initialization failed: {e}")
            raise
    
    async def get_processing_status(self) -> Dict[str, Any]:
        """Get comprehensive processing status and statistics."""
        try:
            # Get database statistics
            with self.db_service.get_connection() as conn:
                # Channel statistics
                channel_stats = conn.execute("""
                    SELECT COUNT(*) as total_channels,
                           AVG(video_count) as avg_videos_per_channel,
                           SUM(subscriber_count) as total_subscribers
                    FROM Channels
                """).fetchone()
                
                # Video processing statistics
                video_stats = conn.execute("""
                    SELECT 
                        COUNT(*) as total_videos,
                        SUM(CASE WHEN transcript_status = 'downloaded' THEN 1 ELSE 0 END) as transcripts_available,
                        SUM(CASE WHEN comments_status = 'downloaded' THEN 1 ELSE 0 END) as comments_available,
                        SUM(CASE WHEN stage_1_status = 'complete' THEN 1 ELSE 0 END) as stage1_complete,
                        SUM(CASE WHEN stage_2_status = 'complete' THEN 1 ELSE 0 END) as stage2_complete,
                        SUM(CASE WHEN embedding_status = 'complete' THEN 1 ELSE 0 END) as embeddings_complete
                    FROM VideoProcessingStatus vps
                    JOIN Videos v ON vps.video_id = v.video_id
                """).fetchone()
                
                # Content statistics
                content_stats = conn.execute("""
                    SELECT 
                        COUNT(*) as total_topics,
                        AVG(confidence_score) as avg_topic_confidence
                    FROM TopicSummaries
                """).fetchone()
                
                insight_stats = conn.execute("""
                    SELECT 
                        COUNT(*) as total_insights,
                        SUM(CASE WHEN insight_type = 'quantitative' THEN 1 ELSE 0 END) as quantitative_insights,
                        SUM(CASE WHEN insight_type = 'qualitative' THEN 1 ELSE 0 END) as qualitative_insights,
                        AVG(confidence_score) as avg_insight_confidence
                    FROM AtomicInsights
                """).fetchone()
            
            # Calculate runtime
            runtime = None
            if self.session_stats['processing_start_time']:
                end_time = self.session_stats['processing_end_time'] or datetime.now()
                runtime = end_time - self.session_stats['processing_start_time']
            
            return {
                'session_statistics': self.session_stats.copy(),
                'database_statistics': {
                    'channels': {
                        'total': channel_stats[0] if channel_stats else 0,
                        'avg_videos': channel_stats[1] if channel_stats else 0,
                        'total_subscribers': channel_stats[2] if channel_stats else 0
                    },
                    'videos': {
                        'total': video_stats[0] if video_stats else 0,
                        'transcripts_available': video_stats[1] if video_stats else 0,
                        'comments_available': video_stats[2] if video_stats else 0,
                        'stage1_complete': video_stats[3] if video_stats else 0,
                        'stage2_complete': video_stats[4] if video_stats else 0,
                        'embeddings_complete': video_stats[5] if video_stats else 0
                    },
                    'content': {
                        'total_topics': content_stats[0] if content_stats else 0,
                        'avg_topic_confidence': content_stats[1] if content_stats else 0,
                        'total_insights': insight_stats[0] if insight_stats else 0,
                        'quantitative_insights': insight_stats[1] if insight_stats else 0,
                        'qualitative_insights': insight_stats[2] if insight_stats else 0,
                        'avg_insight_confidence': insight_stats[3] if insight_stats else 0
                    }
                },
                'runtime_info': {
                    'total_runtime_seconds': runtime.total_seconds() if runtime else 0,
                    'current_operation': self.current_operation,
                    'shutdown_requested': self.is_shutdown_requested,
                    'last_checkpoint': self.state.last_checkpoint.isoformat() if self.state.last_checkpoint else None
                }
            }
            
        except Exception as e:
            logger.error(f"❌ Failed to get processing status: {e}")
            return {'error': str(e)}
    
    async def _cleanup_resources(self):
        """Clean up all service resources."""
        try:
            logger.info("🔄 Cleaning up resources")
            
            # Cleanup services
            if hasattr(self.youtube_collector, 'cleanup'):
                await self.youtube_collector.cleanup()
            
            if hasattr(self.transcript_fetcher, 'cleanup'):
                await self.transcript_fetcher.cleanup()
            
            if hasattr(self.ai_processor, 'cleanup'):
                await self.ai_processor.cleanup()
            
            logger.info("✅ Resource cleanup completed")
            
        except Exception as e:
            logger.warning(f"🟡 Resource cleanup had issues: {e}")


# CLI Interface and Entry Point
async def main():
    """Main entry point for the YouTube Data Processor."""
    # Load configuration from config.yaml
    from .config import get_config
    
    try:
        config = get_config()
        logger.info("✅ Configuration loaded successfully")
        logger.info(f"   📺 Channels configured: {len(config.youtube.channels)}")
        logger.info(f"   🤖 AI models: {config.ai_processing.stage_1_model} / {config.ai_processing.stage_2_model}")
        logger.info(f"   🗄️  Database: {config.database.path}")
    except Exception as e:
        logger.error(f"❌ Configuration loading failed: {e}")
        logger.error("   Please check your config.yaml file and environment variables")
        return 1
    
    processor = YouTubeDataProcessor(
        channels=config.youtube.channels,
        database_path=config.database.path,
        max_videos_per_channel=config.youtube.max_videos_per_channel,
        max_comments_per_video=config.youtube.max_comments_per_video,
        max_concurrent_processing=config.ai_processing.max_concurrent_processing
    )
    
    try:
        logger.info("🚀 Starting YouTube Data Processor")
        
        # Run the complete pipeline
        results = await processor.run_pipeline(resume=True)
        
        # Print final statistics
        logger.info("🏁 Processing completed!")
        logger.info(f"   📺 Channels processed: {results['channels_processed']}")
        logger.info(f"   🎬 Videos fully processed: {results['videos_fully_processed']}")
        logger.info(f"   ✅ Success: {results['success']}")
        
        return 0 if results['success'] else 1
        
    except KeyboardInterrupt:
        logger.warning("🛑 Process interrupted by user")
        return 130  # Standard exit code for SIGINT
    
    except Exception as e:
        logger.error(f"❌ Fatal error: {e}")
        return 1


if __name__ == '__main__':
    # Run the async main function
    exit_code = asyncio.run(main())
    sys.exit(exit_code)