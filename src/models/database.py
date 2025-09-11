"""Database schema and setup for YouTube data processing pipeline

Implements the exact schema from scope.md with:
- SQLite with FTS5 and sqlite-vec extensions
- WAL mode for concurrent access
- Proper foreign key constraints and indexes
- Atomic insights search tables for hybrid search
"""

import sqlite3
import os
import sys
from typing import Optional
from pathlib import Path
import logging

# Try to import sqlite-vec if available
try:
    import sqlite_vec
    SQLITE_VEC_AVAILABLE = True
except ImportError:
    SQLITE_VEC_AVAILABLE = False
    logging.warning("sqlite-vec not available - vector search will be disabled")

logger = logging.getLogger(__name__)


class DatabaseError(Exception):
    """Custom exception for database-related errors"""
    pass


def check_sqlite_extensions() -> dict:
    """Check which SQLite extensions are available"""
    conn = sqlite3.connect(':memory:')
    cursor = conn.cursor()
    
    # Check for FTS5 support
    cursor.execute('pragma compile_options;')
    options = cursor.fetchall()
    fts5_enabled = any('ENABLE_FTS5' in str(option) for option in options)
    
    # Check SQLite version
    sqlite_version = sqlite3.sqlite_version
    version_tuple = tuple(map(int, sqlite_version.split('.')))
    
    conn.close()
    
    return {
        'fts5_enabled': fts5_enabled,
        'sqlite_version': sqlite_version,
        'version_tuple': version_tuple,
        'sqlite_vec_available': SQLITE_VEC_AVAILABLE,
        'minimum_version': version_tuple >= (3, 41, 0)
    }


def setup_database(db_path: Optional[str] = None) -> str:
    """Setup SQLite database with all required tables and extensions
    
    Args:
        db_path: Path to database file. If None, uses DATABASE_PATH env var or default
        
    Returns:
        str: Path to created database file
        
    Raises:
        DatabaseError: If database setup fails
    """
    if db_path is None:
        db_path = os.getenv('DATABASE_PATH', 'youtube_data.db')
    
    # Check extensions availability
    extensions = check_sqlite_extensions()
    if not extensions['fts5_enabled']:
        raise DatabaseError("FTS5 extension not available in SQLite build")
    
    if not extensions['minimum_version']:
        logger.warning(f"SQLite version {extensions['sqlite_version']} detected. "
                      f"Version 3.41+ recommended for full feature support")
    
    try:
        # Create database directory if needed
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Connect and setup database
        conn = sqlite3.connect(db_path)
        
        # Enable WAL mode for better concurrency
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
                logger.info("✅ sqlite-vec extension loaded successfully")
                conn.enable_load_extension(False)
            except (sqlite3.Error, AttributeError) as e:
                logger.warning(f"🟡 Failed to load sqlite-vec extension: {e}")
                logger.warning("Vector search will not be available")
            except Exception as e:
                logger.warning(f"🟡 Extension loading not available: {e}")
                logger.warning("Vector search will not be available")
        
        # Create all tables
        _create_core_tables(conn)
        _create_search_tables(conn)
        _create_indexes(conn)
        
        conn.commit()
        conn.close()
        
        logger.info(f"✅ Database setup complete: {db_path}")
        return db_path
        
    except Exception as e:
        logger.error(f"❌ Database setup failed: {e}")
        raise DatabaseError(f"Failed to setup database: {e}") from e


def _create_core_tables(conn: sqlite3.Connection) -> None:
    """Create core data tables following scope.md schema exactly"""
    
    # Channels table
    conn.execute("""
        CREATE TABLE IF NOT EXISTS Channels (
            channel_id TEXT PRIMARY KEY,
            channel_name TEXT NOT NULL
        )
    """)
    
    # Videos table
    conn.execute("""
        CREATE TABLE IF NOT EXISTS Videos (
            video_id TEXT PRIMARY KEY,
            channel_id TEXT NOT NULL,
            video_title TEXT NOT NULL,
            published_date DATETIME NOT NULL,
            duration_seconds INTEGER NOT NULL,
            view_count INTEGER NOT NULL,
            like_count INTEGER NOT NULL,
            FOREIGN KEY (channel_id) REFERENCES Channels(channel_id)
        )
    """)
    
    # VideoProcessingStatus table - tracks processing state for each video
    conn.execute("""
        CREATE TABLE IF NOT EXISTS VideoProcessingStatus (
            video_id TEXT PRIMARY KEY,
            transcript_status TEXT NOT NULL DEFAULT 'pending',
            comments_status TEXT NOT NULL DEFAULT 'pending', 
            stage_1_status TEXT NOT NULL DEFAULT 'pending',
            stage_2_status TEXT NOT NULL DEFAULT 'pending',
            embedding_status TEXT NOT NULL DEFAULT 'pending',
            last_updated DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (video_id) REFERENCES Videos(video_id),
            CHECK (transcript_status IN ('pending', 'downloaded', 'unavailable', 'failed')),
            CHECK (comments_status IN ('pending', 'downloaded', 'disabled', 'failed')),
            CHECK (stage_1_status IN ('pending', 'complete', 'failed')),
            CHECK (stage_2_status IN ('pending', 'complete', 'failed')),
            CHECK (embedding_status IN ('pending', 'complete', 'failed'))
        )
    """)
    
    # RawTranscripts table
    conn.execute("""
        CREATE TABLE IF NOT EXISTS RawTranscripts (
            transcript_id INTEGER PRIMARY KEY AUTOINCREMENT,
            video_id TEXT NOT NULL,
            original_language TEXT NOT NULL,
            transcript_text TEXT NOT NULL,
            is_translated BOOLEAN NOT NULL DEFAULT 0,
            downloaded_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (video_id) REFERENCES Videos(video_id)
        )
    """)
    
    # RawComments table
    conn.execute("""
        CREATE TABLE IF NOT EXISTS RawComments (
            comment_id TEXT PRIMARY KEY,
            video_id TEXT NOT NULL,
            author_name TEXT NOT NULL,
            comment_text TEXT NOT NULL,
            like_count INTEGER NOT NULL DEFAULT 0,
            published_at DATETIME NOT NULL,
            downloaded_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (video_id) REFERENCES Videos(video_id)
        )
    """)
    
    # TopicSummaries table - Stage 1 AI processing results
    conn.execute("""
        CREATE TABLE IF NOT EXISTS TopicSummaries (
            summary_id INTEGER PRIMARY KEY AUTOINCREMENT,
            video_id TEXT NOT NULL,
            summary_text TEXT NOT NULL,
            source_type TEXT NOT NULL,
            like_count INTEGER,
            FOREIGN KEY (video_id) REFERENCES Videos(video_id),
            CHECK (source_type IN ('transcript', 'comment'))
        )
    """)
    
    # AtomicInsights table - Stage 2 AI processing results with embeddings
    conn.execute("""
        CREATE TABLE IF NOT EXISTS AtomicInsights (
            insight_id INTEGER PRIMARY KEY AUTOINCREMENT,
            summary_id INTEGER NOT NULL,
            insight_type TEXT NOT NULL,
            confidence_score INTEGER NOT NULL,
            insight_text TEXT NOT NULL,
            embedding_vector BLOB,
            source_type TEXT NOT NULL,
            like_count INTEGER,
            FOREIGN KEY (summary_id) REFERENCES TopicSummaries(summary_id),
            CHECK (insight_type IN ('quantitative', 'qualitative')),
            CHECK (confidence_score BETWEEN 1 AND 100),
            CHECK (source_type IN ('transcript', 'comment'))
        )
    """)


def _create_search_tables(conn: sqlite3.Connection) -> None:
    """Create FTS5 and vector search tables"""
    
    # FTS5 virtual table for full-text search on atomic insights
    try:
        conn.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS AtomicInsights_fts USING fts5(
                insight_text,
                content='AtomicInsights',
                content_rowid='insight_id',
                tokenize='porter unicode61'
            )
        """)
        
        # Create triggers to keep FTS5 table in sync
        conn.execute("""
            CREATE TRIGGER IF NOT EXISTS AtomicInsights_ai AFTER INSERT ON AtomicInsights BEGIN
                INSERT INTO AtomicInsights_fts(rowid, insight_text) VALUES (new.insight_id, new.insight_text);
            END
        """)
        
        conn.execute("""
            CREATE TRIGGER IF NOT EXISTS AtomicInsights_ad AFTER DELETE ON AtomicInsights BEGIN
                INSERT INTO AtomicInsights_fts(AtomicInsights_fts, rowid, insight_text) VALUES('delete', old.insight_id, old.insight_text);
            END
        """)
        
        conn.execute("""
            CREATE TRIGGER IF NOT EXISTS AtomicInsights_au AFTER UPDATE ON AtomicInsights BEGIN
                INSERT INTO AtomicInsights_fts(AtomicInsights_fts, rowid, insight_text) VALUES('delete', old.insight_id, old.insight_text);
                INSERT INTO AtomicInsights_fts(rowid, insight_text) VALUES (new.insight_id, new.insight_text);
            END
        """)
        
        logger.info("✅ FTS5 search tables and triggers created")
        
    except Exception as e:
        logger.error(f"❌ Failed to create FTS5 tables: {e}")
        raise DatabaseError(f"FTS5 table creation failed: {e}")
    
    # Vector search table using sqlite-vec (if available)
    if SQLITE_VEC_AVAILABLE:
        try:
            conn.execute("""
                CREATE VIRTUAL TABLE IF NOT EXISTS AtomicInsights_vec USING vec0(
                    insight_id INTEGER PRIMARY KEY,
                    embedding FLOAT[768]
                )
            """)
            logger.info("✅ Vector search table created")
            
        except Exception as e:
            logger.warning(f"🟡 Vector search table creation failed: {e}")
            # Don't raise error - system can work without vector search


def _create_indexes(conn: sqlite3.Connection) -> None:
    """Create database indexes for performance optimization"""
    
    indexes = [
        # Foreign key indexes
        "CREATE INDEX IF NOT EXISTS idx_videos_channel_id ON Videos(channel_id)",
        "CREATE INDEX IF NOT EXISTS idx_video_processing_status_video_id ON VideoProcessingStatus(video_id)",
        "CREATE INDEX IF NOT EXISTS idx_raw_transcripts_video_id ON RawTranscripts(video_id)",
        "CREATE INDEX IF NOT EXISTS idx_raw_comments_video_id ON RawComments(video_id)",
        "CREATE INDEX IF NOT EXISTS idx_topic_summaries_video_id ON TopicSummaries(video_id)",
        "CREATE INDEX IF NOT EXISTS idx_atomic_insights_summary_id ON AtomicInsights(summary_id)",
        
        # Status and type indexes for filtering
        "CREATE INDEX IF NOT EXISTS idx_video_processing_status_transcript ON VideoProcessingStatus(transcript_status)",
        "CREATE INDEX IF NOT EXISTS idx_video_processing_status_comments ON VideoProcessingStatus(comments_status)",
        "CREATE INDEX IF NOT EXISTS idx_video_processing_status_stage1 ON VideoProcessingStatus(stage_1_status)",
        "CREATE INDEX IF NOT EXISTS idx_video_processing_status_stage2 ON VideoProcessingStatus(stage_2_status)",
        "CREATE INDEX IF NOT EXISTS idx_video_processing_status_embedding ON VideoProcessingStatus(embedding_status)",
        "CREATE INDEX IF NOT EXISTS idx_atomic_insights_type ON AtomicInsights(insight_type)",
        "CREATE INDEX IF NOT EXISTS idx_atomic_insights_confidence ON AtomicInsights(confidence_score)",
        "CREATE INDEX IF NOT EXISTS idx_topic_summaries_source_type ON TopicSummaries(source_type)",
        "CREATE INDEX IF NOT EXISTS idx_atomic_insights_source_type ON AtomicInsights(source_type)",
        
        # Timestamp indexes for chronological queries
        "CREATE INDEX IF NOT EXISTS idx_videos_published_date ON Videos(published_date)",
        "CREATE INDEX IF NOT EXISTS idx_raw_transcripts_downloaded_at ON RawTranscripts(downloaded_at)",
        "CREATE INDEX IF NOT EXISTS idx_raw_comments_downloaded_at ON RawComments(downloaded_at)",
        "CREATE INDEX IF NOT EXISTS idx_raw_comments_published_at ON RawComments(published_at)",
        "CREATE INDEX IF NOT EXISTS idx_video_processing_status_last_updated ON VideoProcessingStatus(last_updated)",
    ]
    
    for index_sql in indexes:
        try:
            conn.execute(index_sql)
        except Exception as e:
            logger.warning(f"🟡 Index creation warning: {e}")
    
    logger.info("✅ Database indexes created")


def check_database_integrity(db_path: Optional[str] = None) -> bool:
    """Check database integrity and foreign key constraints
    
    Args:
        db_path: Path to database file
        
    Returns:
        bool: True if all checks pass
    """
    if db_path is None:
        db_path = os.getenv('DATABASE_PATH', 'youtube_data.db')
    
    if not os.path.exists(db_path):
        logger.error(f"❌ Database file not found: {db_path}")
        return False
    
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Check database integrity
        cursor.execute("PRAGMA integrity_check;")
        integrity_result = cursor.fetchone()[0]
        
        if integrity_result != "ok":
            logger.error(f"❌ Database integrity check failed: {integrity_result}")
            return False
        
        # Check foreign key constraints
        cursor.execute("PRAGMA foreign_key_check;")
        fk_violations = cursor.fetchall()
        
        if fk_violations:
            logger.error(f"❌ Foreign key violations found: {fk_violations}")
            return False
        
        # Check for required tables
        required_tables = [
            'Channels', 'Videos', 'VideoProcessingStatus', 'RawTranscripts', 
            'RawComments', 'TopicSummaries', 'AtomicInsights', 'AtomicInsights_fts'
        ]
        
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        existing_tables = [row[0] for row in cursor.fetchall()]
        
        missing_tables = set(required_tables) - set(existing_tables)
        if missing_tables:
            logger.error(f"❌ Missing required tables: {missing_tables}")
            return False
        
        conn.close()
        logger.info("✅ Database integrity check passed")
        return True
        
    except Exception as e:
        logger.error(f"❌ Database integrity check failed: {e}")
        return False


def get_database_stats(db_path: Optional[str] = None) -> dict:
    """Get basic statistics about database contents
    
    Args:
        db_path: Path to database file
        
    Returns:
        dict: Statistics about table row counts and processing status
    """
    if db_path is None:
        db_path = os.getenv('DATABASE_PATH', 'youtube_data.db')
    
    if not os.path.exists(db_path):
        return {}
    
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        stats = {}
        
        # Count rows in each table
        tables = ['Channels', 'Videos', 'RawTranscripts', 'RawComments', 
                 'TopicSummaries', 'AtomicInsights']
        
        for table in tables:
            cursor.execute(f"SELECT COUNT(*) FROM {table}")
            stats[f"{table.lower()}_count"] = cursor.fetchone()[0]
        
        # Processing status breakdown
        cursor.execute("""
            SELECT 
                transcript_status,
                COUNT(*) 
            FROM VideoProcessingStatus 
            GROUP BY transcript_status
        """)
        stats['transcript_status'] = dict(cursor.fetchall())
        
        cursor.execute("""
            SELECT 
                stage_1_status,
                COUNT(*) 
            FROM VideoProcessingStatus 
            GROUP BY stage_1_status
        """)
        stats['stage_1_status'] = dict(cursor.fetchall())
        
        cursor.execute("""
            SELECT 
                embedding_status,
                COUNT(*) 
            FROM VideoProcessingStatus 
            GROUP BY embedding_status
        """)
        stats['embedding_status'] = dict(cursor.fetchall())
        
        conn.close()
        return stats
        
    except Exception as e:
        logger.error(f"❌ Failed to get database stats: {e}")
        return {}


if __name__ == "__main__":
    """Allow running as script for database setup"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Setup YouTube data processor database")
    parser.add_argument("--db-path", help="Database file path")
    parser.add_argument("--check", action="store_true", help="Check database integrity")
    parser.add_argument("--stats", action="store_true", help="Show database statistics")
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    try:
        if args.check:
            if check_database_integrity(args.db_path):
                print("✅ Database integrity check passed")
                sys.exit(0)
            else:
                print("❌ Database integrity check failed")
                sys.exit(1)
        
        elif args.stats:
            stats = get_database_stats(args.db_path)
            print("📊 Database Statistics:")
            for key, value in stats.items():
                print(f"  {key}: {value}")
        
        else:
            db_path = setup_database(args.db_path)
            print(f"✅ Database setup complete: {db_path}")
            
            # Show extensions status
            extensions = check_sqlite_extensions()
            print(f"📋 SQLite version: {extensions['sqlite_version']}")
            print(f"📋 FTS5 enabled: {extensions['fts5_enabled']}")
            print(f"📋 sqlite-vec available: {extensions['sqlite_vec_available']}")
            
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)