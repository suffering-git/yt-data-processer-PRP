# YouTube Data Processor - Implementation PRP

## Goal

**Feature Goal**: Implement a complete YouTube data processing pipeline that transforms raw channel content into structured, searchable market intelligence through automated data collection, three-stage AI processing, and hybrid search capabilities.

**Deliverable**: Production-ready Python application with SQLite database, async data collection, Gemini AI processing pipeline, and hybrid search system (FTS5 + sqlite-vec) capable of processing 1000+ videos with 95%+ success rate.

**Success Definition**: System successfully processes target YouTube channels, extracts actionable business insights through AI analysis, stores data in searchable format, and provides query interface returning relevant results with 90%+ precision in under 2 seconds.

## User Persona

**Target User**: Regenerative agriculture business owner and market researcher

**Use Case**: Automatically analyze YouTube content from farming channels to identify market trends, pricing strategies, consumer preferences, and business opportunities without manual video watching.

**User Journey**: 
1. Configure target YouTube channels in system
2. Run automated data collection and processing pipeline
3. Query processed insights using both keyword and semantic search
4. Extract actionable business intelligence for planning decisions

**Pain Points Addressed**: 
- Manual video analysis is time-consuming and inconsistent
- Current tools lack depth of analysis for business intelligence
- Need structured, searchable format for content insights
- Require both quantitative and qualitative data extraction

## Why

- **Business Value**: Transform hours of manual video analysis into automated insights extraction, enabling faster market research and business decision-making
- **Market Intelligence**: Extract structured data about pricing, techniques, consumer preferences, and industry trends from video content
- **Competitive Advantage**: Process large volumes of content systematically to identify opportunities competitors might miss
- **Scalability**: Handle multiple channels and thousands of videos with consistent analysis quality

## What

A comprehensive data processing system that:

### Success Criteria

- [ ] **Data Collection**: Successfully download transcripts and comments from 95%+ of available videos
- [ ] **AI Processing**: Complete three-stage analysis (extraction → analysis → synthesis) with structured output validation
- [ ] **Search Performance**: Hybrid search returns relevant results in under 2 seconds
- [ ] **Processing Speed**: Complete full pipeline for 1000+ video channel in under 24 hours
- [ ] **Resume Capability**: System recovers gracefully from interruptions without data loss
- [ ] **Data Quality**: Extract quantitative and qualitative insights with 90%+ relevance based on validation
- [ ] **Query Interface**: Provide Python API for both exact keyword and semantic search

## All Needed Context

### Context Completeness Check

_This PRP provides comprehensive implementation guidance including: detailed API integration patterns, async programming approaches, database schema with indexing, AI processing pipelines with state management, error handling for all failure modes, proxy configuration, rate limiting strategies, and production deployment patterns. An implementing agent would have complete technical context for one-pass implementation success._

### Documentation & References

```yaml
# MUST READ - Include these in your context window
- url: https://developers.google.com/youtube/v3/docs/commentThreads/list
  why: Comment collection API with pagination and error handling patterns
  critical: Rate limiting (10K requests/day), quota costs (1 unit per request), error codes for disabled comments

- url: https://ai.google.dev/gemini-api/docs/quickstart
  why: Gemini API authentication, model selection, and rate limiting
  critical: Model costs (Flash vs Pro), batch processing for 50% savings, rate limits (10 RPM free tier)

- url: https://alexgarcia.xyz/blog/2024/sqlite-vec-hybrid-search/index.html
  why: Hybrid search implementation with Reciprocal Rank Fusion algorithm
  critical: RRF algorithm implementation, sqlite-vec setup, performance optimization patterns

- file: PRPs/ai_docs/youtube_transcript_webshare_integration.md
  why: Async transcript collection with proxy rotation patterns
  pattern: ThreadPoolExecutor for sync API in async context, Webshare proxy configuration
  gotcha: YouTubeTranscriptApi is NOT thread-safe, requires separate instances per thread

- docfile: /workspaces/yt-data-processer-PRP/scope.md
  why: Complete technical specification with detailed requirements and data models
  section: Database schema, 3-stage AI pipeline, error handling patterns

- docfile: /workspaces/yt-data-processer-PRP/PRPs/youtube-data-processor-prd.md
  why: Business requirements, architecture overview, and success metrics
  section: System architecture diagrams, data flow, API design patterns

- docfile: /workspaces/yt-data-processer-PRP/gemini_rate_limits.md
  why: Full up to date information about gemini models' rate limits and pricing
```

### Current Codebase Tree

```bash
/workspaces/yt-data-processer-PRP/
├── CLAUDE.md                     # Project framework instructions
├── PRPs/                         # PRP framework and templates
│   ├── ai_docs/                  # Curated implementation docs
│   ├── templates/                # PRP templates
│   └── scripts/                  # PRP runner utilities
├── pyproject.toml               # Python project configuration
├── scope.md                     # Technical specifications
└── .env                         # Environment variables template
```

### Desired Codebase Tree

```bash
youtube_data_processor/
├── src/
│   ├── __init__.py
│   ├── main.py                  # Main application entry point and pipeline orchestration
│   ├── config.py                # Configuration management with validation
│   ├── models/
│   │   ├── __init__.py
│   │   ├── database.py          # SQLite schema and table definitions
│   │   ├── youtube_api.py       # Pydantic models for YouTube API responses
│   │   ├── ai_processing.py     # Pydantic models for AI stage outputs
│   │   └── search.py            # Search request/response models
│   ├── services/
│   │   ├── __init__.py
│   │   ├── youtube_collector.py # YouTube Data API integration with rate limiting
│   │   ├── transcript_fetcher.py # Async transcript collection with Webshare proxies
│   │   ├── ai_processor.py      # Three-stage Gemini AI processing pipeline
│   │   ├── database_service.py  # Database operations with transaction management
│   │   └── search_service.py    # Hybrid search (FTS5 + sqlite-vec) implementation
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── logging_config.py    # Structured logging with emoji indicators
│   │   ├── error_handlers.py    # Comprehensive error handling patterns
│   │   └── rate_limiter.py      # Rate limiting utilities for APIs
│   └── query_utils.py           # User-friendly query interface functions
├── tests/
│   ├── __init__.py
│   ├── conftest.py              # Pytest configuration and fixtures
│   ├── test_youtube_collector.py
│   ├── test_ai_processor.py
│   ├── test_search_service.py
│   └── integration/
│       └── test_full_pipeline.py
├── requirements.txt             # Production dependencies
├── requirements-dev.txt         # Development dependencies
├── reset_processing.py          # Database reset utility script
├── .env.example                 # Environment variables template
├── youtube_data.db             # SQLite database (created at runtime)
└── README.md                   # Setup and usage instructions
```

### Known Gotchas & Library Quirks

```python
# CRITICAL: youtube_transcript_api is NOT thread-safe
# Each thread MUST create its own YouTubeTranscriptApi instance
def get_api_instance_per_thread():
    return YouTubeTranscriptApi(
        proxy_config=WebshareProxyConfig(
            proxy_username=os.getenv('WEBSHARE_USERNAME'),
            proxy_password=os.getenv('WEBSHARE_PASSWORD')
        )
    )

# CRITICAL: YouTube Data API quota is VERY limited (10K requests/day)
# Comments cost 1 unit each, avoid search endpoint (100 units per request)
# Batch video.list requests with comma-separated IDs

# CRITICAL: Gemini API rate limits vary by model
# Refer to gemini_rate_limits.md in project root for all pricing and rate limits
# Use exponential backoff with jitter for 429 errors

# CRITICAL: sqlite-vec requires specific SQLite version and extension loading
# Check for FTS5 support: PRAGMA compile_options; look for ENABLE_FTS5
# Load sqlite-vec extension before creating virtual tables

# CRITICAL: Pydantic validation errors halt processing
# Implement retry logic with modified prompts for malformed AI responses
```

## Implementation Blueprint

### Data Models and Structure

Core data models ensure type safety and validation throughout the pipeline.

```python
# Database Models (SQLite schema)
class VideoProcessingStatus:
    video_id: str (Primary Key)
    transcript_status: str  # 'pending', 'downloaded', 'unavailable'
    comments_status: str   # 'pending', 'downloaded', 'disabled'
    stage_1_status: str    # 'pending', 'complete', 'failed'
    stage_2_status: str    # 'pending', 'complete', 'failed'
    embedding_status: str  # 'pending', 'complete', 'failed'
    last_updated: datetime

# Pydantic Models for API validation
class YouTubeVideoMetadata(BaseModel):
    video_id: str
    title: str
    published_date: datetime
    duration_seconds: int
    view_count: int
    like_count: int

class AIStage1Output(BaseModel):
    summary_text: str = Field(..., min_length=50, max_length=2000)
    source_type: Literal['transcript', 'comment']
    confidence_score: int = Field(..., ge=1, le=100)

class AIStage2Output(BaseModel):
    insight_text: str = Field(..., min_length=10, max_length=500)
    insight_type: Literal['quantitative', 'qualitative']
    confidence_score: int = Field(..., ge=1, le=100)
    source_attribution: str
```

### Implementation Tasks (ordered by dependencies)

```yaml
Task 1: CREATE src/models/database.py
  - IMPLEMENT: SQLite schema creation with FTS5 and sqlite-vec tables
  - PATTERN: Follow scope.md schema exactly - Channels, Videos, VideoProcessingStatus, RawTranscripts, RawComments, TopicSummaries, AtomicInsights
  - NAMING: Exact table/column names from scope.md specification
  - CRITICAL: Enable WAL mode, create proper indexes on foreign keys, setup FTS5 virtual table
  - PLACEMENT: Database models in src/models/

Task 2: CREATE src/models/youtube_api.py and src/models/ai_processing.py
  - IMPLEMENT: Pydantic models for YouTube API responses and AI processing stages
  - FOLLOW pattern: Comprehensive validation with Field constraints and custom validators
  - NAMING: CamelCase classes, snake_case fields matching API responses
  - DEPENDENCIES: Use Pydantic v2 syntax with Field validation
  - PLACEMENT: API models in src/models/

Task 3: CREATE src/services/database_service.py
  - IMPLEMENT: Database connection management, transaction handling, CRUD operations
  - FOLLOW pattern: Context managers for transactions, connection pooling for concurrency
  - NAMING: DatabaseService class with async methods (create_*, get_*, update_*, delete_*)
  - DEPENDENCIES: sqlite3, sqlite-vec extension loading, models from Task 1-2
  - CRITICAL: Implement WAL mode, proper exception handling, foreign key constraints
  - PLACEMENT: Database service in src/services/

Task 4: CREATE src/services/youtube_collector.py
  - IMPLEMENT: YouTube Data API integration with rate limiting and error handling
  - FOLLOW pattern: Research findings on exponential backoff, quota management, batch requests
  - NAMING: YouTubeCollector class with methods (get_channel_videos, get_video_comments, get_video_metadata)
  - DEPENDENCIES: google-api-python-client, Pydantic models, rate limiting utilities
  - CRITICAL: Implement quota tracking, handle disabled comments/private videos gracefully
  - PLACEMENT: YouTube service in src/services/

Task 5: CREATE src/services/transcript_fetcher.py
  - IMPLEMENT: Async transcript collection with Webshare proxy rotation
  - FOLLOW pattern: PRPs/ai_docs/youtube_transcript_webshare_integration.md patterns exactly
  - NAMING: TranscriptFetcher class with async_fetch_transcript, bulk_fetch methods
  - DEPENDENCIES: youtube_transcript_api, asyncio, ThreadPoolExecutor, Webshare proxy config
  - CRITICAL: Separate API instances per thread, comprehensive error handling, language detection
  - PLACEMENT: Transcript service in src/services/

Task 6: CREATE src/services/ai_processor.py
  - IMPLEMENT: Three-stage Gemini AI processing pipeline with state management
  - FOLLOW pattern: Research findings on retry logic, Pydantic validation, cost optimization
  - NAMING: AIProcessor class with process_stage_1, process_stage_2, generate_embeddings methods
  - DEPENDENCIES: google-generativeai, Pydantic models, state management from database
  - CRITICAL: Implement exponential backoff, structured prompts, malformed response handling
  - PLACEMENT: AI processing service in src/services/

Task 7: CREATE src/services/search_service.py
  - IMPLEMENT: Hybrid search combining FTS5 and sqlite-vec with RRF algorithm
  - FOLLOW pattern: Research findings on RRF implementation, vector storage, performance optimization
  - NAMING: SearchService class with search_text, search_semantic, search_hybrid methods
  - DEPENDENCIES: sqlite-vec, numpy for vector operations, embedding generation
  - CRITICAL: Implement proper RRF scoring, handle missing extensions gracefully, query optimization
  - PLACEMENT: Search service in src/services/

Task 8: CREATE src/utils/logging_config.py and src/utils/error_handlers.py
  - IMPLEMENT: Structured logging with emoji indicators and comprehensive error handling
  - FOLLOW pattern: Industry-standard logging patterns with colorama for terminal output
  - NAMING: setup_logging function, error handler decorators
  - DEPENDENCIES: logging, colorama, custom exception classes
  - CRITICAL: Log levels with emoji indicators (✅ success, ❌ error, 🟡 warning, 🔄 progress)
  - PLACEMENT: Utilities in src/utils/

Task 9: CREATE src/main.py
  - IMPLEMENT: Pipeline orchestration with resume capability and status tracking
  - FOLLOW pattern: State machine approach with clear stage dependencies and error recovery
  - NAMING: Main class with run_pipeline, resume_processing, get_status methods
  - DEPENDENCIES: All services from previous tasks, configuration management
  - CRITICAL: Implement graceful shutdown, progress tracking, comprehensive status reporting
  - PLACEMENT: Main application entry point

Task 10: CREATE src/query_utils.py
  - IMPLEMENT: User-friendly Python API for querying processed data
  - FOLLOW pattern: Simple function interfaces wrapping search service complexity
  - NAMING: search_insights, get_video_status, get_channel_stats, filter_by_type functions
  - DEPENDENCIES: Search service, database service, result formatting utilities
  - CRITICAL: Provide both simple and advanced query interfaces, result ranking and formatting
  - PLACEMENT: Query utilities API

Task 11: CREATE reset_processing.py
  - IMPLEMENT: Safe database reset utility preserving raw data
  - FOLLOW pattern: Confirmation prompts, transaction safety, selective data deletion
  - NAMING: reset_ai_processing function with confirmation and logging
  - DEPENDENCIES: Database service, logging configuration
  - CRITICAL: Preserve raw transcripts/comments, reset only AI processing results and status
  - PLACEMENT: Root-level utility script

Task 12: CREATE comprehensive test suite in tests/
  - IMPLEMENT: Unit tests for all services with mocking for external APIs
  - FOLLOW pattern: pytest with fixtures, parametrized tests, integration test scenarios
  - NAMING: test_{service}_{method}_{scenario} pattern
  - DEPENDENCIES: pytest, pytest-asyncio, mock for API responses
  - CRITICAL: Test error scenarios, resume functionality, data integrity, rate limiting
  - PLACEMENT: Tests directory with conftest.py for shared fixtures
```

### Implementation Patterns & Key Details

```python
# Database Transaction Pattern
@contextmanager
async def database_transaction(self):
    try:
        await self.connection.execute("BEGIN")
        yield self.connection
        await self.connection.execute("COMMIT")
    except Exception:
        await self.connection.execute("ROLLBACK")
        raise

# YouTube API Rate Limiting Pattern
@exponential_backoff_retry(max_retries=3, base_delay=2)
async def safe_youtube_api_call(self, api_method, **kwargs):
    try:
        response = api_method(**kwargs).execute()
        self.quota_manager.use_quota(api_method.__name__)
        return response
    except HttpError as e:
        if e.resp.status == 403 and 'quotaExceeded' in str(e):
            raise QuotaExhaustedError("Daily quota exceeded")
        elif e.resp.status == 403 and 'commentsDisabled' in str(e):
            return {'items': [], 'disabled': True}
        raise

# AI Processing with Pydantic Validation Pattern
async def process_with_validation(self, content: str, model_class: Type[BaseModel]) -> Optional[BaseModel]:
    for attempt in range(3):
        prompt = self.create_structured_prompt(content, model_class)
        response = await self.gemini_handler.generate_with_retry("gemini-1.5-flash", prompt)
        
        try:
            data = json.loads(self.extract_json(response))
            return model_class(**data)
        except (json.JSONDecodeError, ValidationError) as e:
            if attempt < 2:
                prompt = self.create_retry_prompt(prompt, str(e), model_class)
                continue
            self.logger.error(f"Validation failed after {attempt + 1} attempts: {e}")
            return None

# Hybrid Search with RRF Pattern
def search_hybrid(self, query: str, query_embedding: List[float], limit: int = 10) -> List[Dict]:
    # FTS5 search
    fts_results = self.cursor.execute("""
        SELECT rowid, rank FROM AtomicInsights_fts 
        WHERE AtomicInsights_fts MATCH ? 
        ORDER BY rank LIMIT ?
    """, (query, limit)).fetchall()
    
    # Vector search
    vec_results = self.cursor.execute("""
        SELECT insight_id, distance FROM AtomicInsights 
        WHERE embedding_vector MATCH ?
        ORDER BY distance LIMIT ?
    """, (serialize_float32(query_embedding), limit)).fetchall()
    
    # Apply RRF algorithm
    return self.apply_reciprocal_rank_fusion(fts_results, vec_results, limit)
```

### Integration Points

```yaml
ENVIRONMENT_VARIABLES:
  - YOUTUBE_API_KEY: YouTube Data API v3 authentication
  - GEMINI_API_KEY: Google Generative AI API authentication
  - WEBSHARE_USERNAME: Webshare proxy service username
  - WEBSHARE_PASSWORD: Webshare proxy service password
  - DATABASE_PATH: SQLite database file location (default: youtube_data.db)
  - LOG_LEVEL: Logging level (DEBUG, INFO, WARNING, ERROR)

CONFIGURATION:
  - add to: src/config.py
  - pattern: "YOUTUBE_CHANNELS = ['UC295-Dw_tDNtZXFeAPAW6Aw', 'UCfz0O9f_Uo7zWuHqeu3pPiw']"
  - validation: Use Pydantic for config validation with environment variable support

EXTERNAL_SERVICES:
  - YouTube Data API: Rate limited to 10,000 units/day, requires API key
  - Gemini API: Rate limit information available in gemini_rate_limits.md
  - Webshare Proxies: Required for transcript collection from cloud environments
```

## Validation Loop

### Level 1: Syntax & Style (Immediate Feedback)

```bash
# Install dependencies first
pip install -r requirements.txt
pip install -r requirements-dev.txt

# Run after each file creation - fix before proceeding
ruff check src/ --fix                    # Auto-format and fix linting issues
mypy src/                               # Type checking with all source files
ruff format src/                        # Ensure consistent formatting

# Expected: Zero errors. If errors exist, READ output and fix before proceeding.
```

### Level 2: Unit Tests (Component Validation)

```bash
# Test each component as it's created
pytest tests/test_youtube_collector.py -v
pytest tests/test_transcript_fetcher.py -v
pytest tests/test_ai_processor.py -v
pytest tests/test_search_service.py -v

# Full test suite for all components
pytest tests/ -v --disable-warnings

# Coverage validation
pytest tests/ --cov=src --cov-report=term-missing --cov-fail-under=80

# Expected: All tests pass with 80%+ coverage. If failing, debug and fix implementation.
```

### Level 3: Integration Testing (System Validation)

```bash
# Database setup validation
python -c "from src.models.database import setup_database; setup_database(); print('✅ Database setup successful')"

# API connectivity validation
python -c "
from src.services.youtube_collector import YouTubeCollector
from src.services.ai_processor import AIProcessor
collector = YouTubeCollector()
ai = AIProcessor()
print('✅ API connections successful') if collector.test_connection() and ai.test_connection() else print('❌ API connection failed')
"

# End-to-end pipeline test with sample data
python -c "
from src.main import YouTubeDataProcessor
processor = YouTubeDataProcessor(test_mode=True)
result = processor.run_pipeline(['UC295-Dw_tDNtZXFeAPAW6Aw'], max_videos=5)
print(f'✅ Pipeline test: {result[\"success_rate\"]:.1%} success rate') if result['success_rate'] > 0.8 else print('❌ Pipeline test failed')
"

# Search functionality validation
python -c "
from src.query_utils import search_insights
results = search_insights('lettuce pricing', limit=5)
print(f'✅ Search test: {len(results)} results returned') if results else print('❌ Search test failed')
"

# Expected: All integrations working, pipeline processes sample data, search returns results
```

### Level 4: Production Readiness Validation

```bash
# Performance test with larger dataset
python -c "
import time
from src.main import YouTubeDataProcessor
processor = YouTubeDataProcessor()
start_time = time.time()
result = processor.run_pipeline(['UC295-Dw_tDNtZXFeAPAW6Aw'], max_videos=50)
elapsed = time.time() - start_time
rate = 50 / elapsed if elapsed > 0 else 0
print(f'✅ Performance: {rate:.1f} videos/minute') if rate > 2 else print(f'🟡 Performance: {rate:.1f} videos/minute (target: >2)')
"

# Database integrity validation
sqlite3 youtube_data.db "PRAGMA integrity_check; PRAGMA foreign_key_check;"

# Reset functionality validation
python reset_processing.py --confirm --test

# Memory usage monitoring during processing
python -c "
import psutil
import os
from src.main import YouTubeDataProcessor
process = psutil.Process(os.getpid())
initial_memory = process.memory_info().rss / 1024 / 1024
processor = YouTubeDataProcessor()
processor.run_pipeline(['UC295-Dw_tDNtZXFeAPAW6Aw'], max_videos=100)
final_memory = process.memory_info().rss / 1024 / 1024
print(f'Memory usage: {final_memory - initial_memory:.1f} MB increase')
"

# Error recovery validation
python -c "
from src.main import YouTubeDataProcessor
processor = YouTubeDataProcessor()
# Simulate interruption and resume
result = processor.resume_processing()
print('✅ Resume capability working') if result['resumed_jobs'] >= 0 else print('❌ Resume failed')
"

# Expected: Performance meets targets, memory usage stable, error recovery works
```

## Final Validation Checklist

### Technical Validation

- [ ] All 4 validation levels completed successfully
- [ ] All tests pass: `pytest tests/ -v`
- [ ] No linting errors: `ruff check src/`
- [ ] No type errors: `mypy src/`
- [ ] No formatting issues: `ruff format src/ --check`

### Feature Validation

- [ ] Successfully processes YouTube channels with 95%+ success rate
- [ ] Three-stage AI processing completes with structured output validation
- [ ] Hybrid search returns relevant results in under 2 seconds
- [ ] Resume functionality works after interruption
- [ ] Database reset preserves raw data while clearing AI results
- [ ] Query interface provides both keyword and semantic search

### Code Quality Validation

- [ ] Follows Python best practices and type hints throughout
- [ ] Comprehensive error handling for all external API failures
- [ ] Proper resource management with connection pooling and cleanup
- [ ] Structured logging with clear progress indicators
- [ ] Configuration validation prevents common setup errors
- [ ] Documentation includes setup instructions and usage examples

### Production Readiness

- [ ] Rate limiting respects API quotas and implements backoff strategies
- [ ] Memory usage remains stable during large dataset processing
- [ ] Database performance optimized with proper indexing
- [ ] Security: No API keys or credentials exposed in logs or code
- [ ] Monitoring: Clear error messages and progress tracking throughout

---

## Anti-Patterns to Avoid

- ❌ Don't ignore rate limits - respect YouTube and Gemini API quotas strictly
- ❌ Don't skip Pydantic validation - malformed AI responses will break pipeline
- ❌ Don't use sync functions in async context - maintain proper async/await patterns
- ❌ Don't hardcode channel IDs or API endpoints - use configuration management
- ❌ Don't catch all exceptions generically - handle specific error types appropriately
- ❌ Don't skip database transactions - ensure data integrity with proper transaction management
- ❌ Don't create separate API instances unnecessarily - optimize for rate limit efficiency
- ❌ Don't ignore proxy configuration - transcript collection will fail from cloud environments