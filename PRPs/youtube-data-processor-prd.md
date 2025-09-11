# YouTube Data Scraper & Processor - Product Requirements Document (PRD)

## Executive Summary

### Problem Statement
Regenerative agriculture and market garden businesses need actionable market intelligence from YouTube content creators who discuss farming techniques, pricing strategies, consumer preferences, and industry trends. Current solutions lack the depth of analysis needed to transform raw video content into structured, searchable business insights.

### Solution Overview
A comprehensive Python-based data processing pipeline that transforms YouTube channel content into structured market intelligence through a 3-stage AI processing system. The solution combines automated data collection, intelligent content analysis, and hybrid search capabilities to deliver actionable insights for business decision-making.

### Success Metrics
- **Data Coverage**: Process 1000+ videos per target channel with 95%+ success rate
- **Processing Efficiency**: Complete full pipeline in under 24 hours for typical channel
- **Search Accuracy**: Hybrid search system returns relevant results with 90%+ precision
- **Business Impact**: Enable users to identify 10+ actionable market opportunities per analysis cycle
- **System Reliability**: 99.9% uptime for processing pipeline with full resume capability

## User Stories & Scenarios

### Primary User Flow

```mermaid
graph LR
    A[Configure Channels] --> B[Run Data Collection]
    B --> C{Processing Complete?}
    C -->|No| D[Monitor Progress]
    D --> C
    C -->|Yes| E[Search Insights]
    E --> F[Extract Business Intelligence]
    F --> G[Make Business Decisions]
    
    H[System Crash] --> I[Auto-Resume Processing]
    I --> C
```

### Core User Stories

#### Epic: Market Research Data Collection
**As a regenerative agriculture business owner**, I want to automatically collect and analyze YouTube content from relevant channels so that I can identify market trends and opportunities without manual video watching.

**Acceptance Criteria:**
- [ ] System downloads transcripts and comments from specified channels
- [ ] Auto-translates non-English content to English
- [ ] Handles rate limits and API restrictions gracefully
- [ ] Preserves all source attribution and metadata

**Edge Cases:**
- Channels with disabled comments or transcripts
- Videos in multiple languages
- Large channels with 10,000+ videos

#### Epic: Intelligent Content Processing
**As a market researcher**, I want raw video content processed into structured insights so that I can quickly identify quantitative data (prices, yields) and qualitative trends (consumer preferences, techniques).

**Acceptance Criteria:**
- [ ] Three-stage AI pipeline processes content automatically
- [ ] Distinguishes between quantitative and qualitative insights
- [ ] Maintains source traceability through processing stages
- [ ] Generates confidence scores for each insight

**Edge Cases:**
- AI model failures or rate limiting
- Conflicting information within single video
- Content with unclear or ambiguous meaning

#### Epic: Hybrid Search & Discovery
**As a business planner**, I want to search collected insights using both exact keywords and semantic concepts so that I can find relevant information regardless of how it was originally phrased.

**Acceptance Criteria:**
- [ ] FTS5 search returns exact keyword matches instantly
- [ ] Vector search finds semantically similar content
- [ ] Combined results ranked by relevance
- [ ] Search performance under 2 seconds for typical queries

**Edge Cases:**
- Queries with no matching results
- Ambiguous search terms
- Very large result sets requiring pagination

### Error Recovery Flow

```mermaid
graph TD
    A[Processing Error] --> B{Error Type}
    B -->|Transient| C[Log & Retry Later]
    B -->|Permanent| D[Mark Failed & Skip]
    B -->|API Limit| E[Wait & Resume]
    
    C --> F[Continue Processing]
    D --> F
    E --> F
    F --> G[Update Status Database]
```

## System Architecture

### High-Level Architecture

```mermaid
graph TB
    subgraph "Data Collection Layer"
        YT[YouTube APIs]
        WS[Webshare Proxies]
        TC[Transcript Collector]
        CC[Comment Collector]
    end
    
    subgraph "Processing Layer"
        S1[Stage 1: Extract & Summarize]
        S2[Stage 2: Refine & Atomize]
        S3[Stage 3: Generate Embeddings]
        AI[Gemini API]
    end
    
    subgraph "Storage Layer"
        DB[(SQLite Database<br/>Raw Data + Processing Results<br/>FTS5 + sqlite-vec)]
    end
    
    subgraph "Search Layer"
        FTS[FTS5 Full-Text Search]
        VEC[Vector Similarity Search]
        HYB[Hybrid Search Engine]
    end
    
    subgraph "Interface Layer"
        QU[Query Utils API]
        LOG[Logging System]
        CFG[Configuration Management]
    end
    
    YT --> TC
    YT --> CC
    TC -.-> WS
    CC --> DB
    TC --> DB
    
    DB --> S1
    S1 --> AI
    S1 --> DB
    S1 --> S2
    S2 --> AI
    S2 --> DB
    S2 --> S3
    S3 --> AI
    S3 --> DB
    
    DB --> FTS
    DB --> VEC
    FTS --> HYB
    VEC --> HYB
    HYB --> QU
    
    LOG -.-> S1
    LOG -.-> S2
    LOG -.-> S3
    CFG -.-> S1
    CFG -.-> S2
    CFG -.-> S3
```

### Component Breakdown

**Data Collection Components:**
- **Transcript Collector**: Async YouTube transcript fetching with proxy rotation
- **Comment Collector**: YouTube Data API v3 integration with rate limiting
- **Translation Service**: Auto-translate non-English content via YouTube API

**Processing Components:**
- **Stage 1 Processor**: Topic extraction and summarization using Gemini Flash
- **Stage 2 Processor**: Content refinement and atomization using Gemini Pro
- **Stage 3 Processor**: Vector embedding generation using Gemini Embedding API

**Storage Components:**
- **Raw Data Store**: Database tables for transcripts and comments with transaction safety
- **SQLite Database**: Normalized schema with FTS5 and sqlite-vec extensions
- **Status Tracker**: Comprehensive processing state management

**Search Components:**
- **FTS5 Engine**: Traditional keyword-based search with ranking
- **Vector Engine**: Semantic similarity search with cosine distance
- **Hybrid Combiner**: RRF (Reciprocal Rank Fusion) result merging

### Data Models & Schema

```mermaid
erDiagram
    Channels {
        TEXT channel_id PK
        TEXT channel_name
    }
    
    Videos {
        TEXT video_id PK
        TEXT channel_id FK
        TEXT video_title
        DATETIME published_date
        INTEGER duration_seconds
        INTEGER view_count
        INTEGER like_count
    }
    
    VideoProcessingStatus {
        TEXT video_id PK
        TEXT transcript_status
        TEXT comments_status
        TEXT stage_1_status
        TEXT stage_2_status
        TEXT embedding_status
        DATETIME last_updated
    }
    
    RawTranscripts {
        INTEGER transcript_id PK
        TEXT video_id FK
        TEXT original_language
        TEXT transcript_text
        BOOLEAN is_translated
        DATETIME downloaded_at
    }
    
    RawComments {
        TEXT comment_id PK
        TEXT video_id FK
        TEXT author_name
        TEXT comment_text
        INTEGER like_count
        DATETIME published_at
        DATETIME downloaded_at
    }
    
    TopicSummaries {
        INTEGER summary_id PK
        TEXT video_id FK
        TEXT summary_text
        TEXT source_type
        INTEGER like_count
    }
    
    AtomicInsights {
        INTEGER insight_id PK
        INTEGER summary_id FK
        TEXT insight_type
        INTEGER confidence_score
        TEXT insight_text
        BLOB embedding_vector
        TEXT source_type
        INTEGER like_count
    }
    
    Channels ||--o{ Videos : contains
    Videos ||--|| VideoProcessingStatus : tracks
    Videos ||--o{ RawTranscripts : stores
    Videos ||--o{ RawComments : stores
    Videos ||--o{ TopicSummaries : generates
    TopicSummaries ||--o{ AtomicInsights : produces
```

## Technical Specifications

### API Design & Data Flow

```mermaid
sequenceDiagram
    participant U as User
    participant M as Main Script
    participant Y as YouTube API
    participant G as Gemini API
    participant D as Database
    
    U->>M: Start Processing
    
    loop For Each Channel
        M->>Y: Get Channel Videos
        Y-->>M: Video List
        
        loop For Each Video
            M->>D: Check Processing Status
            D-->>M: Current Status
            
            alt Transcript Needed
                M->>Y: Get Transcript
                Y-->>M: Transcript Data
                M->>D: Store Raw Transcript
            end
            
            alt Comments Needed
                M->>Y: Get Comments
                Y-->>M: Comments Data
                M->>D: Store Raw Comments
            end
            
            alt Stage 1 Needed
                M->>D: Read Raw Data
                D-->>M: Combined Content
                M->>G: Process with Gemini Flash
                G-->>M: Topic Summaries
                M->>D: Store Summaries
            end
            
            alt Stage 2 Needed
                M->>D: Read Topic Summaries
                D-->>M: Summary Data
                M->>G: Process with Gemini Pro
                G-->>M: Atomic Insights
                M->>D: Store Insights
            end
            
            alt Embeddings Needed
                M->>D: Read Atomic Insights
                D-->>M: Insight Text
                M->>G: Generate Embeddings
                G-->>M: Vector Data
                M->>D: Store Embeddings
            end
            
            M->>D: Update Status
        end
    end
    
    M-->>U: Processing Complete
```

### Core Endpoints (Query Utils)

**Search Functions:**
```python
# Full-text search
search_text(query: str, limit: int = 20) -> List[AtomicInsight]

# Vector similarity search
search_semantic(query: str, threshold: float = 0.8, limit: int = 20) -> List[AtomicInsight]

# Hybrid search with RRF
search_hybrid(query: str, text_weight: float = 0.5, semantic_weight: float = 0.5) -> List[AtomicInsight]

# Filter by type and confidence
filter_insights(insight_type: str = None, min_confidence: int = 70) -> List[AtomicInsight]
```

**Data Retrieval Functions:**
```python
# Get video processing status
get_video_status(video_id: str) -> ProcessingStatus

# Get channel statistics  
get_channel_stats(channel_id: str) -> ChannelStats

# Get insights by source
get_insights_by_source(source_type: str) -> List[AtomicInsight]

# Get raw data for video
get_raw_transcript(video_id: str) -> RawTranscript
get_raw_comments(video_id: str) -> List[RawComment]
```

### Processing Pipeline Flow

```mermaid
flowchart TD
    A[Channel Configuration] --> B{Channel Exists?}
    B -->|No| C[Create Channel Record]
    B -->|Yes| D[Fetch Video List]
    C --> D
    
    D --> E{New Videos?}
    E -->|Yes| F[Create Video Records]
    E -->|No| G[Check Processing Status]
    F --> G
    
    G --> H{Transcript Downloaded?}
    H -->|No| I[Download Transcript]
    H -->|Yes| J{Comments Downloaded?}
    I --> J
    
    J -->|No| K[Download Comments]
    J -->|Yes| L{Stage 1 Complete?}
    K --> L
    
    L -->|No| M[Run Stage 1 Processing]
    L -->|Yes| N{Stage 2 Complete?}
    M --> N
    
    N -->|No| O[Run Stage 2 Processing]
    N -->|Yes| P{Embeddings Generated?}
    O --> P
    
    P -->|No| Q[Generate Embeddings]
    P -->|Yes| R[Processing Complete]
    Q --> R
    
    S[Error Occurred] --> T{Error Type?}
    T -->|Transient| U[Log & Continue]
    T -->|Permanent| V[Mark Failed]
    U --> G
    V --> G
```

## Implementation Strategy

### Development Phases

```mermaid
graph LR
    A[Foundation<br/>Phase 1] --> B[Core Collection<br/>Phase 2]
    B --> C[AI Processing<br/>Phase 3]
    C --> D[Search System<br/>Phase 4]
    D --> E[Polish & Deploy<br/>Phase 5]
    
    A -.- F["• Database Schema<br/>• Configuration System<br/>• Logging Framework<br/>• Error Handling"]
    B -.- G["• YouTube API Integration<br/>• Proxy Management<br/>• Database Storage<br/>• Status Tracking"]
    C -.- H["• Gemini API Integration<br/>• 3-Stage Pipeline<br/>• Pydantic Validation<br/>• Resume Logic"]
    D -.- I["• FTS5 Implementation<br/>• Vector Search Setup<br/>• Hybrid Ranking<br/>• Query Interface"]
    E -.- J["• Performance Optimization<br/>• Testing Suite<br/>• Documentation<br/>• Production Deploy"]
```

### Implementation Priority

1. **Foundation (Week 1-2)**
   - SQLite database schema with proper indexing
   - Configuration management with validation
   - Comprehensive logging system with emoji indicators
   - Basic error handling patterns

2. **Core Data Collection (Week 3-4)**
   - YouTube Data API integration
   - Transcript collection with proxy support
   - Comment collection with rate limiting
   - Database storage with transaction safety

3. **AI Processing Pipeline (Week 5-6)**
   - Gemini API integration for all stages
   - Stage 1: Topic extraction and summarization
   - Stage 2: Content refinement and atomization
   - Stage 3: Vector embedding generation

4. **Search System (Week 7-8)**
   - FTS5 virtual table setup
   - sqlite-vec integration
   - Hybrid search with RRF ranking
   - Query utilities Python interface

5. **Production Ready (Week 9-10)**
   - Comprehensive testing suite
   - Performance optimization
   - Documentation and examples
   - Reset and migration utilities

## Risk Assessment & Mitigations

### Technical Risks

| Risk | Impact | Mitigation |
|------|--------|-----------|
| **YouTube API Rate Limits** | High | Implement intelligent rate limiting, proxy rotation, and backoff strategies |
| **Gemini API Reliability** | High | Build retry logic, fallback models, and processing queues |
| **SQLite Performance at Scale** | Medium | Implement proper indexing, query optimization, and database maintenance |
| **Vector Search Accuracy** | Medium | Use quality embeddings, tune similarity thresholds, test with known datasets |
| **Processing Time for Large Channels** | Medium | Implement parallel processing, optimize AI prompts, batch operations |

### Business Risks

| Risk | Impact | Mitigation |
|------|--------|-----------|
| **Data Quality Issues** | High | Implement Pydantic validation, confidence scoring, manual review processes |
| **Cost of AI Processing** | Medium | Use cost-effective models for Stage 1, optimize prompts, implement usage monitoring |
| **YouTube Terms of Service** | Low | Follow API guidelines, respect rate limits, use official endpoints only |

### Edge Cases & Handling

```yaml
scenarios:
  no_network_connectivity:
    detection: "Connection timeout during API calls"
    handling: "Queue operations for retry, maintain local state"
  
  api_quota_exceeded:
    detection: "HTTP 403 quota exceeded responses"
    handling: "Exponential backoff, switch to daily quota reset"
  
  malformed_ai_responses:
    detection: "Pydantic validation failures"
    handling: "Log error, retry with modified prompt, mark for manual review"
  
  concurrent_processing:
    detection: "Database lock errors"
    handling: "Implement proper SQLite WAL mode, retry with backoff"
  
  large_video_processing:
    detection: "Memory usage monitoring"
    handling: "Chunk processing, streaming operations, cleanup"
```

## Success Criteria & Validation

### Definition of Done

- [ ] **Functionality**: All user stories implemented with acceptance criteria met
- [ ] **Reliability**: System handles errors gracefully and resumes processing
- [ ] **Performance**: Processes 1000+ video channel in under 24 hours
- [ ] **Search Quality**: Hybrid search returns relevant results with 90%+ precision
- [ ] **Code Quality**: Comprehensive error handling, logging, and validation
- [ ] **Documentation**: Complete setup instructions, API documentation, examples

### Measurable Outcomes

- **Processing Success Rate**: >95% of available videos successfully processed
- **Search Response Time**: <2 seconds for typical queries
- **Data Accuracy**: >90% of extracted insights validated as relevant
- **System Uptime**: 99.9% availability during processing cycles
- **User Satisfaction**: Ability to identify 10+ actionable business insights per analysis

### Validation Commands

```bash
# Test database integrity
sqlite3 youtube_data.db "PRAGMA integrity_check;"

# Validate processing status consistency
python validate_processing_status.py

# Test search functionality
python test_search_performance.py

# Check API integration
python test_api_connections.py

# Validate AI processing pipeline
python test_ai_processing.py --sample-data
```

## Market Context & Competitive Analysis

### Market Position

Based on market research, this solution addresses several gaps in existing YouTube analysis tools:

**Competitive Advantages:**
- **Depth of Analysis**: 3-stage AI processing vs surface-level metrics in tools like TubeBuddy/VidIQ
- **Hybrid Search**: Combines exact keyword matching with semantic search capabilities
- **Business Intelligence Focus**: Structured insights for decision-making vs general analytics
- **Self-Hosted Solution**: Complete data ownership vs cloud-dependent tools
- **Resumable Processing**: Robust state management vs fragile batch processing

**Market Differentiation:**
- **TubeBuddy/VidIQ**: Focus on creator optimization, not market intelligence extraction
- **ScraperAPI/Apify**: Provide raw data collection, not intelligent analysis
- **n8n Workflows**: Require manual workflow creation, not turnkey intelligence pipeline
- **HARPA AI**: Browser-based analysis, not comprehensive channel processing

### Technical Innovation

The hybrid search system using FTS5 + sqlite-vec represents cutting-edge approach identified in 2024 research:
- Reciprocal Rank Fusion (RRF) for combining search results
- Binary quantization for vector performance optimization  
- Single SQLite database for both traditional and vector search
- Query-time embedding generation for semantic search

This technical stack provides enterprise-grade capabilities in a self-hosted, cost-effective solution optimized for market research workflows.

## Appendices

### A. Research Sources
- YouTube Data API v3 Documentation
- Gemini API Integration Guides
- SQLite FTS5 and sqlite-vec Documentation
- Market Analysis of YouTube Analytics Tools (2024)
- Hybrid Search Implementation Best Practices

### B. Configuration Examples
```python
# config.py example
CHANNELS = [
    "UC295-Dw_tDNtZXFeAPAW6Aw",  # Regenerative agriculture channel
    "UCfz0O9f_Uo7zWuHqeu3pPiw"   # Market gardening channel
]

AI_MODELS = {
    "stage_1": "gemini-1.5-flash",
    "stage_2": "gemini-1.5-pro", 
    "embedding": "text-embedding-004"
}
```

### C. Database Performance Optimization
- Index strategy for foreign keys
- FTS5 tokenizer configuration
- Vector quantization settings
- WAL mode for concurrent access

### D. API Rate Limiting Strategy
- YouTube Data API: 10,000 requests/day
- Gemini API: Token-based pricing model
- Webshare Proxy: Rotation strategy for transcript collection

---

**Document Status**: Draft v1.0  
**Last Updated**: 2024-01-XX  
**Next Review**: Implementation kickoff meeting

This PRD serves as the foundation for implementation and provides comprehensive guidance for building a production-ready YouTube data intelligence system.