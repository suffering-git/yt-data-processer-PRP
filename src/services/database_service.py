"""Database service with transaction management and CRUD operations

Provides:
- Connection management with pooling
- Transaction safety with context managers
- CRUD operations for all tables
- Status tracking for processing pipeline
- Bulk operations for performance
"""

import sqlite3
import os
import threading
import logging
from contextlib import contextmanager
from typing import List, Optional, Dict, Any, Tuple

# Try to import sqlite-vec if available
try:
    import sqlite_vec
    SQLITE_VEC_AVAILABLE = True
except ImportError:
    SQLITE_VEC_AVAILABLE = False

from ..models.database import setup_database
from ..models.youtube_api import YouTubeChannelInfo, YouTubeVideoMetadata
from ..models.ai_processing import (
    AIStage1Output, AIStage2Output
)


logger = logging.getLogger(__name__)


class DatabaseServiceError(Exception):
    """Exception for database service errors"""
    pass


class DatabaseService:
    """Database service with connection pooling and transaction management"""
    
    def __init__(self, db_path: Optional[str] = None, pool_size: int = 5):
        """Initialize database service
        
        Args:
            db_path: Path to SQLite database file
            pool_size: Maximum number of connections in pool
        """
        self.db_path = db_path or os.getenv('DATABASE_PATH', 'youtube_data.db')
        self.pool_size = pool_size
        self.connections: List[sqlite3.Connection] = []
        self.lock = threading.Lock()
        self._local = threading.local()
        
        # Ensure database exists and is set up
        if not os.path.exists(self.db_path):
            setup_database(self.db_path)
        
        # Initialize connection pool
        self._initialize_pool()
        
        logger.info(f"✅ DatabaseService initialized with pool size {pool_size}")
    
    def _initialize_pool(self) -> None:
        """Initialize the connection pool"""
        for _ in range(self.pool_size):
            conn = self._create_connection()
            self.connections.append(conn)
    
    def _create_connection(self) -> sqlite3.Connection:
        """Create a new database connection with proper configuration"""
        conn = sqlite3.connect(
            self.db_path,
            check_same_thread=False,
            timeout=30.0
        )
        
        # Configure connection
        conn.execute('PRAGMA journal_mode=WAL;')
        conn.execute('PRAGMA synchronous=NORMAL;')
        conn.execute('PRAGMA foreign_keys=ON;')
        conn.execute('PRAGMA cache_size=10000;')
        conn.execute('PRAGMA temp_store=MEMORY;')
        
        # Load sqlite-vec extension if available
        if SQLITE_VEC_AVAILABLE:
            try:
                conn.enable_load_extension(True)
                sqlite_vec.load(conn)
                conn.enable_load_extension(False)
            except (sqlite3.Error, AttributeError) as e:
                logger.warning(f"🟡 Failed to load sqlite-vec: {e}")
                logger.warning("Vector search will not be available")
            except Exception as e:
                logger.warning(f"🟡 Extension loading not available: {e}")
                logger.warning("Vector search will not be available")
        
        # Set row factory for easier data access
        conn.row_factory = sqlite3.Row
        
        return conn
    
    @contextmanager
    def get_connection(self):
        """Get a connection from the pool with automatic return"""
        conn = None
        try:
            with self.lock:
                if self.connections:
                    conn = self.connections.pop()
                else:
                    conn = self._create_connection()
            
            yield conn
            
        except Exception as e:
            if conn:
                try:
                    conn.rollback()
                except sqlite3.Error:
                    pass
            raise DatabaseServiceError(f"Database operation failed: {e}") from e
        finally:
            if conn:
                with self.lock:
                    if len(self.connections) < self.pool_size:
                        self.connections.append(conn)
                    else:
                        conn.close()
    
    @contextmanager
    def transaction(self):
        """Database transaction context manager with automatic rollback"""
        with self.get_connection() as conn:
            try:
                conn.execute("BEGIN")
                yield conn
                conn.commit()
                logger.debug("✅ Transaction committed")
            except Exception as e:
                conn.rollback()
                logger.error(f"❌ Transaction rolled back: {e}")
                raise
    
    def close_all_connections(self) -> None:
        """Close all connections in the pool"""
        with self.lock:
            for conn in self.connections:
                conn.close()
            self.connections.clear()
        logger.info("✅ All database connections closed")
    
    # Channel Operations
    
    def create_channel(self, channel_info: YouTubeChannelInfo) -> bool:
        """Create or update a channel record
        
        Args:
            channel_info: Channel information from YouTube API
            
        Returns:
            bool: True if created/updated successfully
        """
        try:
            with self.transaction() as conn:
                conn.execute("""
                    INSERT OR REPLACE INTO Channels (channel_id, channel_name)
                    VALUES (?, ?)
                """, (channel_info.channel_id, channel_info.snippet.title))
                
                logger.debug(f"✅ Channel created/updated: {channel_info.snippet.title}")
                return True
        except Exception as e:
            logger.error(f"❌ Failed to create channel: {e}")
            return False
    
    def get_channel(self, channel_id: str) -> Optional[Dict[str, Any]]:
        """Get channel information by ID
        
        Args:
            channel_id: YouTube channel ID
            
        Returns:
            Channel data or None if not found
        """
        try:
            with self.get_connection() as conn:
                cursor = conn.execute("""
                    SELECT * FROM Channels WHERE channel_id = ?
                """, (channel_id,))
                
                row = cursor.fetchone()
                return dict(row) if row else None
        except Exception as e:
            logger.error(f"❌ Failed to get channel {channel_id}: {e}")
            return None
    
    def list_channels(self) -> List[Dict[str, Any]]:
        """Get all channels
        
        Returns:
            List of channel records
        """
        try:
            with self.get_connection() as conn:
                cursor = conn.execute("SELECT * FROM Channels ORDER BY channel_name")
                return [dict(row) for row in cursor.fetchall()]
        except Exception as e:
            logger.error(f"❌ Failed to list channels: {e}")
            return []
    
    # Video Operations
    
    def create_video(self, video_metadata: YouTubeVideoMetadata, channel_id: str) -> bool:
        """Create a video record with processing status
        
        Args:
            video_metadata: Video metadata from YouTube API
            channel_id: Associated channel ID
            
        Returns:
            bool: True if created successfully
        """
        try:
            with self.transaction() as conn:
                # Create video record
                conn.execute("""
                    INSERT OR REPLACE INTO Videos 
                    (video_id, channel_id, video_title, published_date, duration_seconds, view_count, like_count)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    video_metadata.video_id,
                    channel_id,
                    video_metadata.snippet.title,
                    video_metadata.snippet.published_at,
                    video_metadata.get_duration_seconds(),
                    video_metadata.statistics.view_count if video_metadata.statistics else 0,
                    video_metadata.statistics.like_count if video_metadata.statistics else 0
                ))
                
                # Create processing status record
                conn.execute("""
                    INSERT OR IGNORE INTO VideoProcessingStatus (video_id)
                    VALUES (?)
                """, (video_metadata.video_id,))
                
                logger.debug(f"✅ Video created: {video_metadata.snippet.title}")
                return True
        except Exception as e:
            logger.error(f"❌ Failed to create video {video_metadata.video_id}: {e}")
            return False
    
    def bulk_create_videos(self, videos_data: List[Tuple]) -> int:
        """Bulk create video records for performance
        
        Args:
            videos_data: List of tuples (video_id, channel_id, title, published_date, duration, views, likes)
            
        Returns:
            Number of videos created
        """
        try:
            with self.transaction() as conn:
                # Bulk insert videos
                conn.executemany("""
                    INSERT OR REPLACE INTO Videos 
                    (video_id, channel_id, video_title, published_date, duration_seconds, view_count, like_count)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, videos_data)
                
                # Bulk insert processing status
                status_data = [(video_data[0],) for video_data in videos_data]
                conn.executemany("""
                    INSERT OR IGNORE INTO VideoProcessingStatus (video_id)
                    VALUES (?)
                """, status_data)
                
                created_count = len(videos_data)
                logger.info(f"✅ Bulk created {created_count} videos")
                return created_count
        except Exception as e:
            logger.error(f"❌ Failed to bulk create videos: {e}")
            return 0
    
    def get_video(self, video_id: str) -> Optional[Dict[str, Any]]:
        """Get video information by ID
        
        Args:
            video_id: YouTube video ID
            
        Returns:
            Video data or None if not found
        """
        try:
            with self.get_connection() as conn:
                cursor = conn.execute("""
                    SELECT v.*, c.channel_name 
                    FROM Videos v
                    JOIN Channels c ON v.channel_id = c.channel_id
                    WHERE v.video_id = ?
                """, (video_id,))
                
                row = cursor.fetchone()
                return dict(row) if row else None
        except Exception as e:
            logger.error(f"❌ Failed to get video {video_id}: {e}")
            return None
    
    def get_videos_by_channel(self, channel_id: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """Get videos for a specific channel
        
        Args:
            channel_id: Channel ID to filter by
            limit: Optional limit on number of results
            
        Returns:
            List of video records
        """
        try:
            query = """
                SELECT v.*, c.channel_name 
                FROM Videos v
                JOIN Channels c ON v.channel_id = c.channel_id
                WHERE v.channel_id = ?
                ORDER BY v.published_date DESC
            """
            
            params = (channel_id,)
            if limit:
                query += " LIMIT ?"
                params = (channel_id, limit)
            
            with self.get_connection() as conn:
                cursor = conn.execute(query, params)
                return [dict(row) for row in cursor.fetchall()]
        except Exception as e:
            logger.error(f"❌ Failed to get videos for channel {channel_id}: {e}")
            return []
    
    # Processing Status Operations
    
    def update_processing_status(self, video_id: str, **status_updates) -> bool:
        """Update processing status for a video
        
        Args:
            video_id: Video ID to update
            **status_updates: Status fields to update (transcript_status, stage_1_status, etc.)
            
        Returns:
            bool: True if updated successfully
        """
        if not status_updates:
            return True
        
        try:
            # Build dynamic update query
            set_clauses = []
            params = []
            
            for field, value in status_updates.items():
                if field in ['transcript_status', 'comments_status', 'stage_1_status', 
                           'stage_2_status', 'embedding_status']:
                    set_clauses.append(f"{field} = ?")
                    params.append(value)
            
            if not set_clauses:
                logger.warning(f"🟡 No valid status fields to update for video {video_id}")
                return True
            
            set_clauses.append("last_updated = CURRENT_TIMESTAMP")
            params.append(video_id)
            
            query = f"""
                UPDATE VideoProcessingStatus 
                SET {', '.join(set_clauses)}
                WHERE video_id = ?
            """
            
            with self.transaction() as conn:
                conn.execute(query, params)
                logger.debug(f"✅ Processing status updated for video {video_id}")
                return True
        except Exception as e:
            logger.error(f"❌ Failed to update processing status for {video_id}: {e}")
            return False
    
    def get_processing_status(self, video_id: str) -> Optional[Dict[str, Any]]:
        """Get processing status for a video
        
        Args:
            video_id: Video ID to check
            
        Returns:
            Processing status data or None if not found
        """
        try:
            with self.get_connection() as conn:
                cursor = conn.execute("""
                    SELECT * FROM VideoProcessingStatus WHERE video_id = ?
                """, (video_id,))
                
                row = cursor.fetchone()
                return dict(row) if row else None
        except Exception as e:
            logger.error(f"❌ Failed to get processing status for {video_id}: {e}")
            return None
    
    def get_videos_by_status(self, status_filters: Dict[str, str]) -> List[str]:
        """Get video IDs matching processing status criteria
        
        Args:
            status_filters: Dict of status field -> value pairs
            
        Returns:
            List of video IDs matching criteria
        """
        if not status_filters:
            return []
        
        try:
            where_clauses = []
            params = []
            
            for field, value in status_filters.items():
                if field in ['transcript_status', 'comments_status', 'stage_1_status', 
                           'stage_2_status', 'embedding_status']:
                    where_clauses.append(f"{field} = ?")
                    params.append(value)
            
            if not where_clauses:
                return []
            
            query = f"""
                SELECT video_id FROM VideoProcessingStatus 
                WHERE {' AND '.join(where_clauses)}
                ORDER BY last_updated
            """
            
            with self.get_connection() as conn:
                cursor = conn.execute(query, params)
                return [row[0] for row in cursor.fetchall()]
        except Exception as e:
            logger.error(f"❌ Failed to get videos by status: {e}")
            return []
    
    # Raw Data Operations
    
    def create_transcript(self, video_id: str, original_language: str, 
                         transcript_text: str, is_translated: bool = False) -> bool:
        """Store raw transcript data
        
        Args:
            video_id: Associated video ID
            original_language: Language code of original transcript
            transcript_text: Full transcript text
            is_translated: Whether transcript was auto-translated
            
        Returns:
            bool: True if stored successfully
        """
        try:
            with self.transaction() as conn:
                conn.execute("""
                    INSERT INTO RawTranscripts 
                    (video_id, original_language, transcript_text, is_translated)
                    VALUES (?, ?, ?, ?)
                """, (video_id, original_language, transcript_text, is_translated))
                
                # Update processing status
                conn.execute("""
                    UPDATE VideoProcessingStatus 
                    SET transcript_status = 'downloaded', last_updated = CURRENT_TIMESTAMP
                    WHERE video_id = ?
                """, (video_id,))
                
                logger.debug(f"✅ Transcript stored for video {video_id}")
                return True
        except Exception as e:
            logger.error(f"❌ Failed to store transcript for {video_id}: {e}")
            return False
    
    def bulk_create_comments(self, comments_data: List[Tuple]) -> int:
        """Bulk store comment data for performance
        
        Args:
            comments_data: List of tuples (comment_id, video_id, author, text, likes, published_at)
            
        Returns:
            Number of comments stored
        """
        try:
            with self.transaction() as conn:
                conn.executemany("""
                    INSERT OR REPLACE INTO RawComments 
                    (comment_id, video_id, author_name, comment_text, like_count, published_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, comments_data)
                
                # Update processing status for affected videos
                video_ids = list(set(comment[1] for comment in comments_data))
                for video_id in video_ids:
                    conn.execute("""
                        UPDATE VideoProcessingStatus 
                        SET comments_status = 'downloaded', last_updated = CURRENT_TIMESTAMP
                        WHERE video_id = ?
                    """, (video_id,))
                
                stored_count = len(comments_data)
                logger.info(f"✅ Bulk stored {stored_count} comments")
                return stored_count
        except Exception as e:
            logger.error(f"❌ Failed to bulk store comments: {e}")
            return 0
    
    def get_raw_content_for_processing(self, video_id: str) -> Optional[Dict[str, Any]]:
        """Get raw transcript and comments for AI processing
        
        Args:
            video_id: Video ID to get content for
            
        Returns:
            Dict with transcript and comments data
        """
        try:
            with self.get_connection() as conn:
                # Get transcript
                transcript_cursor = conn.execute("""
                    SELECT transcript_text, original_language, is_translated
                    FROM RawTranscripts 
                    WHERE video_id = ?
                    ORDER BY transcript_id DESC
                    LIMIT 1
                """, (video_id,))
                transcript_row = transcript_cursor.fetchone()
                
                # Get comments
                comments_cursor = conn.execute("""
                    SELECT comment_text, author_name, like_count, published_at
                    FROM RawComments 
                    WHERE video_id = ?
                    ORDER BY like_count DESC, published_at DESC
                """, (video_id,))
                comments_rows = comments_cursor.fetchall()
                
                return {
                    'video_id': video_id,
                    'transcript': dict(transcript_row) if transcript_row else None,
                    'comments': [dict(row) for row in comments_rows]
                }
        except Exception as e:
            logger.error(f"❌ Failed to get raw content for {video_id}: {e}")
            return None
    
    # AI Processing Results Operations
    
    def store_stage1_results(self, stage1_output: AIStage1Output) -> bool:
        """Store Stage 1 AI processing results
        
        Args:
            stage1_output: Stage 1 processing output
            
        Returns:
            bool: True if stored successfully
        """
        try:
            with self.transaction() as conn:
                # Store topic summaries
                for topic in stage1_output.topic_summaries:
                    conn.execute("""
                        INSERT INTO TopicSummaries 
                        (video_id, summary_text, source_type, like_count)
                        VALUES (?, ?, ?, ?)
                    """, (
                        stage1_output.video_id,
                        topic.summary_text,
                        topic.source_type.value,
                        None  # Will be set based on source comments if applicable
                    ))
                
                # Update processing status
                conn.execute("""
                    UPDATE VideoProcessingStatus 
                    SET stage_1_status = 'complete', last_updated = CURRENT_TIMESTAMP
                    WHERE video_id = ?
                """, (stage1_output.video_id,))
                
                logger.debug(f"✅ Stage 1 results stored for video {stage1_output.video_id}")
                return True
        except Exception as e:
            logger.error(f"❌ Failed to store Stage 1 results: {e}")
            return False
    
    def store_stage2_results(self, stage2_output: AIStage2Output) -> bool:
        """Store Stage 2 AI processing results
        
        Args:
            stage2_output: Stage 2 processing output
            
        Returns:
            bool: True if stored successfully
        """
        try:
            with self.transaction() as conn:
                # Get topic summaries for this video to link insights
                cursor = conn.execute("""
                    SELECT summary_id, summary_text FROM TopicSummaries 
                    WHERE video_id = ?
                """, (stage2_output.video_id,))
                summaries = dict(cursor.fetchall())
                
                if not summaries:
                    logger.error(f"❌ No topic summaries found for video {stage2_output.video_id}")
                    return False
                
                # Store atomic insights
                all_insights = stage2_output.get_all_insights()
                for insight in all_insights:
                    # Find matching summary ID (simplified - in real implementation might need better matching)
                    summary_id = list(summaries.keys())[0]  # Using first summary as default
                    
                    conn.execute("""
                        INSERT INTO AtomicInsights 
                        (summary_id, insight_type, confidence_score, insight_text, source_type, like_count)
                        VALUES (?, ?, ?, ?, ?, ?)
                    """, (
                        summary_id,
                        insight.insight_type.value,
                        insight.confidence_score,
                        insight.insight_text,
                        'transcript',  # Will be inherited from topic summary
                        None
                    ))
                
                # Update processing status
                conn.execute("""
                    UPDATE VideoProcessingStatus 
                    SET stage_2_status = 'complete', last_updated = CURRENT_TIMESTAMP
                    WHERE video_id = ?
                """, (stage2_output.video_id,))
                
                logger.debug(f"✅ Stage 2 results stored for video {stage2_output.video_id}")
                return True
        except Exception as e:
            logger.error(f"❌ Failed to store Stage 2 results: {e}")
            return False
    
    def store_embeddings(self, video_id: str, embeddings_data: List[Tuple[int, bytes]]) -> bool:
        """Store embedding vectors for atomic insights
        
        Args:
            video_id: Associated video ID
            embeddings_data: List of tuples (insight_id, embedding_blob)
            
        Returns:
            bool: True if stored successfully
        """
        try:
            with self.transaction() as conn:
                # Update embedding vectors in AtomicInsights table
                conn.executemany("""
                    UPDATE AtomicInsights 
                    SET embedding_vector = ?
                    WHERE insight_id = ?
                """, [(blob, insight_id) for insight_id, blob in embeddings_data])
                
                # Store in vector search table if available
                if SQLITE_VEC_AVAILABLE:
                    try:
                        conn.executemany("""
                            INSERT OR REPLACE INTO AtomicInsights_vec (insight_id, embedding)
                            VALUES (?, ?)
                        """, embeddings_data)
                    except Exception as e:
                        logger.warning(f"🟡 Failed to store in vector table: {e}")
                
                # Update processing status
                conn.execute("""
                    UPDATE VideoProcessingStatus 
                    SET embedding_status = 'complete', last_updated = CURRENT_TIMESTAMP
                    WHERE video_id = ?
                """, (video_id,))
                
                logger.debug(f"✅ Embeddings stored for video {video_id}")
                return True
        except Exception as e:
            logger.error(f"❌ Failed to store embeddings: {e}")
            return False
    
    # Utility Operations
    
    def reset_ai_processing(self, preserve_raw_data: bool = True) -> bool:
        """Reset AI processing results while optionally preserving raw data
        
        Args:
            preserve_raw_data: Whether to keep raw transcripts and comments
            
        Returns:
            bool: True if reset successfully
        """
        try:
            with self.transaction() as conn:
                if preserve_raw_data:
                    # Only reset AI processing results
                    conn.execute("DELETE FROM AtomicInsights")
                    conn.execute("DELETE FROM TopicSummaries")
                    
                    # Reset processing status for AI stages only
                    conn.execute("""
                        UPDATE VideoProcessingStatus 
                        SET stage_1_status = 'pending',
                            stage_2_status = 'pending',
                            embedding_status = 'pending',
                            last_updated = CURRENT_TIMESTAMP
                    """)
                else:
                    # Reset everything including raw data
                    conn.execute("DELETE FROM AtomicInsights")
                    conn.execute("DELETE FROM TopicSummaries")
                    conn.execute("DELETE FROM RawComments")
                    conn.execute("DELETE FROM RawTranscripts")
                    
                    # Reset all processing status
                    conn.execute("""
                        UPDATE VideoProcessingStatus 
                        SET transcript_status = 'pending',
                            comments_status = 'pending',
                            stage_1_status = 'pending',
                            stage_2_status = 'pending',
                            embedding_status = 'pending',
                            last_updated = CURRENT_TIMESTAMP
                    """)
                
                # Clear FTS5 index
                try:
                    conn.execute("DELETE FROM AtomicInsights_fts")
                except sqlite3.Error:
                    pass
                
                # Clear vector index
                if SQLITE_VEC_AVAILABLE:
                    try:
                        conn.execute("DELETE FROM AtomicInsights_vec")
                    except sqlite3.Error:
                        pass
                
                reset_type = "AI processing" if preserve_raw_data else "all data"
                logger.info(f"✅ Database reset completed: {reset_type}")
                return True
        except Exception as e:
            logger.error(f"❌ Failed to reset database: {e}")
            return False
    
    def get_database_statistics(self) -> Dict[str, Any]:
        """Get comprehensive database statistics
        
        Returns:
            Dict with database statistics
        """
        try:
            stats = {}
            
            with self.get_connection() as conn:
                # Table counts
                tables = ['Channels', 'Videos', 'RawTranscripts', 'RawComments', 
                         'TopicSummaries', 'AtomicInsights']
                
                for table in tables:
                    cursor = conn.execute(f"SELECT COUNT(*) FROM {table}")
                    stats[f"{table.lower()}_count"] = cursor.fetchone()[0]
                
                # Processing status breakdown
                cursor = conn.execute("""
                    SELECT 
                        transcript_status,
                        COUNT(*) as count
                    FROM VideoProcessingStatus 
                    GROUP BY transcript_status
                """)
                stats['transcript_status'] = dict(cursor.fetchall())
                
                cursor = conn.execute("""
                    SELECT 
                        stage_1_status,
                        COUNT(*) as count
                    FROM VideoProcessingStatus 
                    GROUP BY stage_1_status
                """)
                stats['stage_1_status'] = dict(cursor.fetchall())
                
                cursor = conn.execute("""
                    SELECT 
                        embedding_status,
                        COUNT(*) as count
                    FROM VideoProcessingStatus 
                    GROUP BY embedding_status
                """)
                stats['embedding_status'] = dict(cursor.fetchall())
                
                # Insight type breakdown
                cursor = conn.execute("""
                    SELECT 
                        insight_type,
                        COUNT(*) as count,
                        AVG(confidence_score) as avg_confidence
                    FROM AtomicInsights 
                    GROUP BY insight_type
                """)
                stats['insight_breakdown'] = [dict(row) for row in cursor.fetchall()]
                
                # Database file size
                stats['database_size_mb'] = round(os.path.getsize(self.db_path) / (1024 * 1024), 2)
                
                return stats
        except Exception as e:
            logger.error(f"❌ Failed to get database statistics: {e}")
            return {}
    
    def optimize_database(self) -> bool:
        """Optimize database performance
        
        Returns:
            bool: True if optimization completed
        """
        try:
            with self.get_connection() as conn:
                # Analyze tables for query optimization
                conn.execute("ANALYZE")
                
                # Optimize FTS5 index
                try:
                    conn.execute("INSERT INTO AtomicInsights_fts(AtomicInsights_fts) VALUES('optimize')")
                except sqlite3.Error:
                    pass
                
                # Vacuum database to reclaim space
                conn.execute("VACUUM")
                
                logger.info("✅ Database optimization completed")
                return True
        except Exception as e:
            logger.error(f"❌ Failed to optimize database: {e}")
            return False