"""
Hybrid search service combining FTS5 and sqlite-vec with RRF algorithm.

This service implements comprehensive search capabilities following the PRP patterns:
- FTS5 full-text search for exact keyword matching
- sqlite-vec semantic similarity search with embeddings  
- Reciprocal Rank Fusion (RRF) for combining search results
- Performance optimization with query caching and timeout handling
- Graceful degradation when extensions are unavailable
"""

import sqlite3
import time
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
import numpy as np

import google.generativeai as genai

from ..models.search import SearchRequest, SearchResult, SearchResponse, SearchConfig
from ..services.database_service import DatabaseService
from ..utils.logging_config import get_logger
from ..utils.error_handlers import SearchError

logger = get_logger(__name__)


class SearchService:
    """
    Hybrid search service with FTS5 and sqlite-vec integration.
    
    Features:
    - Full-text search using SQLite FTS5 virtual tables
    - Semantic search using sqlite-vec embeddings
    - Reciprocal Rank Fusion (RRF) for hybrid search results
    - Query-time embedding generation for semantic search
    - Configurable weighting between search methods
    - Performance optimization with caching and timeouts
    - Graceful degradation when extensions unavailable
    """
    
    def __init__(
        self,
        database_service: Optional[DatabaseService] = None,
        config: Optional[SearchConfig] = None,
        gemini_api_key: Optional[str] = None
    ):
        """
        Initialize search service with configuration.
        
        Args:
            database_service: Database service instance
            config: Search configuration
            gemini_api_key: API key for embedding generation
        """
        self.db_service = database_service or DatabaseService()
        self.config = config or SearchConfig()
        
        # Initialize Gemini for embedding generation
        if gemini_api_key:
            genai.configure(api_key=gemini_api_key)
            self.embedding_enabled = True
        else:
            self.embedding_enabled = False
            logger.warning("🟡 No Gemini API key provided - semantic search disabled")
        
        # Check extension availability
        self.extensions_available = self._check_extensions()
        
        # Query cache for performance
        self.query_cache = {}
        self.cache_ttl = timedelta(minutes=5)
        
        # Session statistics
        self.session_stats = {
            'text_searches': 0,
            'semantic_searches': 0,
            'hybrid_searches': 0,
            'cache_hits': 0,
            'cache_misses': 0,
            'average_search_time': 0.0,
            'total_search_time': 0.0,
            'start_time': datetime.now()
        }
        
        logger.info("🔍 Search service initialized:")
        logger.info(f"   📄 FTS5 available: {self.extensions_available['fts5']}")
        logger.info(f"   🎯 sqlite-vec available: {self.extensions_available['sqlite_vec']}")
        logger.info(f"   🧠 Embedding generation: {self.embedding_enabled}")
    
    def _check_extensions(self) -> Dict[str, bool]:
        """Check availability of required SQLite extensions."""
        extensions = {
            'fts5': False,
            'sqlite_vec': False
        }
        
        try:
            with self.db_service.get_connection() as conn:
                # Check FTS5 support
                try:
                    conn.execute("SELECT 1 FROM AtomicInsights_fts LIMIT 1")
                    extensions['fts5'] = True
                except sqlite3.OperationalError:
                    logger.warning("🟡 FTS5 virtual table not found")
                
                # Check sqlite-vec support
                try:
                    conn.execute("SELECT vec_version()")
                    extensions['sqlite_vec'] = True
                except sqlite3.OperationalError:
                    logger.warning("🟡 sqlite-vec extension not available")
                    
        except Exception as e:
            logger.error(f"❌ Error checking extensions: {e}")
        
        return extensions
    
    async def search_text(self, request: SearchRequest) -> SearchResponse:
        """
        Perform full-text search using FTS5.
        
        Args:
            request: Search request with query and parameters
            
        Returns:
            SearchResponse: Full-text search results
        """
        start_time = time.time()
        
        try:
            logger.info(f"🔄 Performing text search: '{request.query}' (limit: {request.limit})")
            
            # Check cache first
            cache_key = f"text:{request.query}:{request.limit}:{request.confidence_threshold}"
            if cache_key in self.query_cache:
                cached_result, cached_time = self.query_cache[cache_key]
                if datetime.now() - cached_time < self.cache_ttl:
                    self.session_stats['cache_hits'] += 1
                    logger.info("✅ Text search result from cache")
                    return cached_result
            
            if not self.extensions_available['fts5']:
                raise SearchError("FTS5 extension not available")
            
            # Prepare FTS5 query
            fts_query = self._prepare_fts_query(request.query)
            
            with self.db_service.get_connection() as conn:
                # Execute FTS5 search
                cursor = conn.execute("""
                    SELECT 
                        ai.insight_id,
                        ai.insight_text,
                        ai.insight_type,
                        ai.confidence_score,
                        ai.video_id,
                        ai.source_attribution,
                        ai.created_at,
                        v.title as video_title,
                        c.title as channel_title,
                        fts.rank
                    FROM AtomicInsights_fts fts
                    JOIN AtomicInsights ai ON ai.insight_id = fts.insight_id
                    JOIN Videos v ON ai.video_id = v.video_id
                    JOIN Channels c ON v.channel_id = c.channel_id
                    WHERE AtomicInsights_fts MATCH ?
                      AND ai.confidence_score >= ?
                    ORDER BY fts.rank
                    LIMIT ?
                """, (fts_query, request.confidence_threshold, request.limit))
                
                results = cursor.fetchall()
            
            # Convert results to SearchResult objects
            search_results = []
            for row in results:
                result = SearchResult(
                    insight_id=row[0],
                    insight_text=row[1],
                    insight_type=row[2],
                    confidence_score=row[3],
                    video_id=row[4],
                    source_attribution=row[5],
                    video_title=row[7],
                    channel_title=row[8],
                    search_score=1.0 / (1.0 + float(row[9])),  # Convert rank to score
                    search_method='text'
                )
                search_results.append(result)
            
            search_time = time.time() - start_time
            
            # Create response
            response = SearchResponse(
                results=search_results,
                total_results=len(search_results),
                search_time_seconds=search_time,
                search_method='text',
                query=request.query,
                from_cache=False
            )
            
            # Cache result
            self.query_cache[cache_key] = (response, datetime.now())
            self.session_stats['cache_misses'] += 1
            
            # Update statistics
            self.session_stats['text_searches'] += 1
            self.session_stats['total_search_time'] += search_time
            self._update_average_search_time()
            
            logger.info(f"✅ Text search completed: {len(search_results)} results ({search_time:.3f}s)")
            return response
            
        except Exception as e:
            logger.error(f"❌ Text search failed: {e}")
            raise SearchError(f"Text search failed: {e}")
    
    async def search_semantic(self, request: SearchRequest) -> SearchResponse:
        """
        Perform semantic search using sqlite-vec.
        
        Args:
            request: Search request with query and parameters
            
        Returns:
            SearchResponse: Semantic search results
        """
        start_time = time.time()
        
        try:
            logger.info(f"🔄 Performing semantic search: '{request.query}' (limit: {request.limit})")
            
            # Check cache first
            cache_key = f"semantic:{request.query}:{request.limit}:{request.confidence_threshold}:{request.similarity_threshold}"
            if cache_key in self.query_cache:
                cached_result, cached_time = self.query_cache[cache_key]
                if datetime.now() - cached_time < self.cache_ttl:
                    self.session_stats['cache_hits'] += 1
                    logger.info("✅ Semantic search result from cache")
                    return cached_result
            
            if not self.extensions_available['sqlite_vec']:
                raise SearchError("sqlite-vec extension not available")
            
            if not self.embedding_enabled:
                raise SearchError("Embedding generation not available - missing API key")
            
            # Generate query embedding
            logger.info("🧠 Generating query embedding")
            query_embedding = await self._generate_query_embedding(request.query)
            
            # Serialize embedding for sqlite-vec
            embedding_bytes = self._serialize_float32(query_embedding)
            
            with self.db_service.get_connection() as conn:
                # Execute vector search
                cursor = conn.execute("""
                    SELECT 
                        ai.insight_id,
                        ai.insight_text,
                        ai.insight_type,
                        ai.confidence_score,
                        ai.video_id,
                        ai.source_attribution,
                        ai.created_at,
                        v.title as video_title,
                        c.title as channel_title,
                        distance
                    FROM AtomicInsights ai
                    JOIN Videos v ON ai.video_id = v.video_id
                    JOIN Channels c ON v.channel_id = c.channel_id
                    WHERE ai.embedding_vector MATCH ?
                      AND distance < ?
                      AND ai.confidence_score >= ?
                    ORDER BY distance ASC
                    LIMIT ?
                """, (
                    embedding_bytes, 
                    1.0 - request.similarity_threshold,  # Convert similarity to distance
                    request.confidence_threshold, 
                    request.limit
                ))
                
                results = cursor.fetchall()
            
            # Convert results to SearchResult objects
            search_results = []
            for row in results:
                # Convert distance to similarity score
                distance = float(row[9])
                similarity_score = max(0.0, 1.0 - distance)
                
                result = SearchResult(
                    insight_id=row[0],
                    insight_text=row[1],
                    insight_type=row[2],
                    confidence_score=row[3],
                    video_id=row[4],
                    source_attribution=row[5],
                    video_title=row[7],
                    channel_title=row[8],
                    search_score=similarity_score,
                    search_method='semantic',
                    similarity_score=similarity_score
                )
                search_results.append(result)
            
            search_time = time.time() - start_time
            
            # Create response
            response = SearchResponse(
                results=search_results,
                total_results=len(search_results),
                search_time_seconds=search_time,
                search_method='semantic',
                query=request.query,
                from_cache=False
            )
            
            # Cache result
            self.query_cache[cache_key] = (response, datetime.now())
            self.session_stats['cache_misses'] += 1
            
            # Update statistics
            self.session_stats['semantic_searches'] += 1
            self.session_stats['total_search_time'] += search_time
            self._update_average_search_time()
            
            logger.info(f"✅ Semantic search completed: {len(search_results)} results ({search_time:.3f}s)")
            return response
            
        except Exception as e:
            logger.error(f"❌ Semantic search failed: {e}")
            raise SearchError(f"Semantic search failed: {e}")
    
    async def search_hybrid(self, request: SearchRequest) -> SearchResponse:
        """
        Perform hybrid search using RRF to combine FTS5 and sqlite-vec results.
        
        Args:
            request: Search request with hybrid search parameters
            
        Returns:
            SearchResponse: Hybrid search results with RRF ranking
        """
        start_time = time.time()
        
        try:
            logger.info(f"🔄 Performing hybrid search: '{request.query}' (weights: {request.text_weight:.1f}/{request.semantic_weight:.1f})")
            
            # Check cache first
            cache_key = f"hybrid:{request.query}:{request.limit}:{request.text_weight}:{request.semantic_weight}:{request.rrf_constant}"
            if cache_key in self.query_cache:
                cached_result, cached_time = self.query_cache[cache_key]
                if datetime.now() - cached_time < self.cache_ttl:
                    self.session_stats['cache_hits'] += 1
                    logger.info("✅ Hybrid search result from cache")
                    return cached_result
            
            if not (self.extensions_available['fts5'] and self.extensions_available['sqlite_vec']):
                # Fallback to available method
                if self.extensions_available['fts5']:
                    logger.warning("🟡 sqlite-vec unavailable, falling back to text search")
                    return await self.search_text(request)
                elif self.extensions_available['sqlite_vec'] and self.embedding_enabled:
                    logger.warning("🟡 FTS5 unavailable, falling back to semantic search")
                    return await self.search_semantic(request)
                else:
                    raise SearchError("Neither FTS5 nor sqlite-vec extensions available")
            
            if not self.embedding_enabled:
                logger.warning("🟡 Embedding generation unavailable, falling back to text search")
                return await self.search_text(request)
            
            # Generate query embedding for semantic search
            query_embedding = await self._generate_query_embedding(request.query)
            embedding_bytes = self._serialize_float32(query_embedding)
            
            # Prepare FTS5 query
            fts_query = self._prepare_fts_query(request.query)
            
            with self.db_service.get_connection() as conn:
                # Execute hybrid search with RRF using FULL OUTER JOIN
                cursor = conn.execute("""
                    WITH fts_results AS (
                        SELECT 
                            ai.insight_id,
                            ROW_NUMBER() OVER (ORDER BY fts.rank) as rank_number
                        FROM AtomicInsights_fts fts
                        JOIN AtomicInsights ai ON ai.insight_id = fts.insight_id
                        WHERE AtomicInsights_fts MATCH ?
                          AND ai.confidence_score >= ?
                        ORDER BY fts.rank
                        LIMIT ?
                    ),
                    vec_results AS (
                        SELECT 
                            ai.insight_id,
                            ROW_NUMBER() OVER (ORDER BY distance ASC) as rank_number
                        FROM AtomicInsights ai
                        WHERE ai.embedding_vector MATCH ?
                          AND distance < ?
                          AND ai.confidence_score >= ?
                        ORDER BY distance ASC
                        LIMIT ?
                    ),
                    combined_results AS (
                        SELECT 
                            COALESCE(fts.insight_id, vec.insight_id) as insight_id,
                            (
                                COALESCE(1.0 / (? + COALESCE(fts.rank_number, 0)), 0.0) * ? +
                                COALESCE(1.0 / (? + COALESCE(vec.rank_number, 0)), 0.0) * ?
                            ) as rrf_score,
                            fts.rank_number as fts_rank,
                            vec.rank_number as vec_rank
                        FROM fts_results fts
                        FULL OUTER JOIN vec_results vec ON fts.insight_id = vec.insight_id
                    )
                    SELECT 
                        ai.insight_id,
                        ai.insight_text,
                        ai.insight_type,
                        ai.confidence_score,
                        ai.video_id,
                        ai.source_attribution,
                        ai.created_at,
                        v.title as video_title,
                        c.title as channel_title,
                        cr.rrf_score,
                        cr.fts_rank,
                        cr.vec_rank
                    FROM combined_results cr
                    JOIN AtomicInsights ai ON cr.insight_id = ai.insight_id
                    JOIN Videos v ON ai.video_id = v.video_id
                    JOIN Channels c ON v.channel_id = c.channel_id
                    ORDER BY cr.rrf_score DESC
                    LIMIT ?
                """, (
                    fts_query, request.confidence_threshold, request.limit * 2,  # Get more FTS results for better fusion
                    embedding_bytes, 1.0 - request.similarity_threshold, request.confidence_threshold, request.limit * 2,  # Get more vec results
                    request.rrf_constant, request.text_weight,  # RRF parameters for FTS
                    request.rrf_constant, request.semantic_weight,  # RRF parameters for vector
                    request.limit
                ))
                
                results = cursor.fetchall()
            
            # Convert results to SearchResult objects
            search_results = []
            for row in results:
                result = SearchResult(
                    insight_id=row[0],
                    insight_text=row[1],
                    insight_type=row[2],
                    confidence_score=row[3],
                    video_id=row[4],
                    source_attribution=row[5],
                    video_title=row[7],
                    channel_title=row[8],
                    search_score=float(row[9]),  # RRF score
                    search_method='hybrid',
                    fts_rank=row[10],
                    vector_rank=row[11]
                )
                search_results.append(result)
            
            search_time = time.time() - start_time
            
            # Create response
            response = SearchResponse(
                results=search_results,
                total_results=len(search_results),
                search_time_seconds=search_time,
                search_method='hybrid',
                query=request.query,
                from_cache=False,
                rrf_parameters={
                    'text_weight': request.text_weight,
                    'semantic_weight': request.semantic_weight,
                    'rrf_constant': request.rrf_constant
                }
            )
            
            # Cache result
            self.query_cache[cache_key] = (response, datetime.now())
            self.session_stats['cache_misses'] += 1
            
            # Update statistics
            self.session_stats['hybrid_searches'] += 1
            self.session_stats['total_search_time'] += search_time
            self._update_average_search_time()
            
            logger.info(f"✅ Hybrid search completed: {len(search_results)} results ({search_time:.3f}s)")
            return response
            
        except Exception as e:
            logger.error(f"❌ Hybrid search failed: {e}")
            raise SearchError(f"Hybrid search failed: {e}")
    
    async def search_by_type(
        self, 
        insight_type: str, 
        limit: int = 20,
        confidence_threshold: float = 0.5
    ) -> List[SearchResult]:
        """
        Search insights by type (quantitative/qualitative).
        
        Args:
            insight_type: 'quantitative' or 'qualitative'
            limit: Maximum results to return
            confidence_threshold: Minimum confidence score
            
        Returns:
            List[SearchResult]: Filtered search results
        """
        try:
            logger.info(f"🔄 Searching by type: {insight_type} (limit: {limit})")
            
            with self.db_service.get_connection() as conn:
                cursor = conn.execute("""
                    SELECT 
                        ai.insight_id,
                        ai.insight_text,
                        ai.insight_type,
                        ai.confidence_score,
                        ai.video_id,
                        ai.source_attribution,
                        ai.created_at,
                        v.title as video_title,
                        c.title as channel_title
                    FROM AtomicInsights ai
                    JOIN Videos v ON ai.video_id = v.video_id
                    JOIN Channels c ON v.channel_id = c.channel_id
                    WHERE ai.insight_type = ?
                      AND ai.confidence_score >= ?
                    ORDER BY ai.confidence_score DESC, ai.created_at DESC
                    LIMIT ?
                """, (insight_type, confidence_threshold, limit))
                
                results = cursor.fetchall()
            
            # Convert results
            search_results = []
            for row in results:
                result = SearchResult(
                    insight_id=row[0],
                    insight_text=row[1],
                    insight_type=row[2],
                    confidence_score=row[3],
                    video_id=row[4],
                    source_attribution=row[5],
                    video_title=row[7],
                    channel_title=row[8],
                    search_score=row[3] / 100.0,  # Use confidence as score
                    search_method='filter'
                )
                search_results.append(result)
            
            logger.info(f"✅ Type search completed: {len(search_results)} {insight_type} insights")
            return search_results
            
        except Exception as e:
            logger.error(f"❌ Type search failed: {e}")
            raise SearchError(f"Type search failed: {e}")
    
    async def get_related_insights(
        self, 
        insight_id: int, 
        limit: int = 10
    ) -> List[SearchResult]:
        """
        Find insights related to a given insight using semantic similarity.
        
        Args:
            insight_id: ID of the reference insight
            limit: Maximum related insights to return
            
        Returns:
            List[SearchResult]: Related insights sorted by similarity
        """
        try:
            logger.info(f"🔄 Finding insights related to ID: {insight_id}")
            
            if not (self.extensions_available['sqlite_vec'] and self.embedding_enabled):
                raise SearchError("Semantic similarity requires sqlite-vec and embedding generation")
            
            with self.db_service.get_connection() as conn:
                # Get the reference insight's embedding
                ref_result = conn.execute("""
                    SELECT embedding_vector FROM AtomicInsights WHERE insight_id = ?
                """, (insight_id,)).fetchone()
                
                if not ref_result or not ref_result[0]:
                    raise SearchError(f"No embedding found for insight {insight_id}")
                
                # Find similar insights
                cursor = conn.execute("""
                    SELECT 
                        ai.insight_id,
                        ai.insight_text,
                        ai.insight_type,
                        ai.confidence_score,
                        ai.video_id,
                        ai.source_attribution,
                        ai.created_at,
                        v.title as video_title,
                        c.title as channel_title,
                        distance
                    FROM AtomicInsights ai
                    JOIN Videos v ON ai.video_id = v.video_id
                    JOIN Channels c ON v.channel_id = c.channel_id
                    WHERE ai.embedding_vector MATCH ?
                      AND ai.insight_id != ?
                      AND distance < 0.5
                    ORDER BY distance ASC
                    LIMIT ?
                """, (ref_result[0], insight_id, limit))
                
                results = cursor.fetchall()
            
            # Convert results
            search_results = []
            for row in results:
                similarity_score = max(0.0, 1.0 - float(row[9]))
                result = SearchResult(
                    insight_id=row[0],
                    insight_text=row[1],
                    insight_type=row[2],
                    confidence_score=row[3],
                    video_id=row[4],
                    source_attribution=row[5],
                    video_title=row[7],
                    channel_title=row[8],
                    search_score=similarity_score,
                    search_method='similarity',
                    similarity_score=similarity_score
                )
                search_results.append(result)
            
            logger.info(f"✅ Related insights found: {len(search_results)} similar to {insight_id}")
            return search_results
            
        except Exception as e:
            logger.error(f"❌ Related insights search failed: {e}")
            raise SearchError(f"Related insights search failed: {e}")
    
    def clear_cache(self):
        """Clear the query cache."""
        self.query_cache.clear()
        logger.info("✅ Query cache cleared")
    
    async def _generate_query_embedding(self, query: str) -> List[float]:
        """Generate embedding for search query."""
        try:
            response = genai.embed_content(
                model='models/embedding-001',
                content=query,
                task_type='search_query'
            )
            return response['embedding']
        except Exception as e:
            logger.error(f"❌ Embedding generation failed: {e}")
            raise SearchError(f"Embedding generation failed: {e}")
    
    def _prepare_fts_query(self, query: str) -> str:
        """Prepare query string for FTS5 search."""
        # Handle phrase queries and boolean operators
        if '"' in query:
            return query  # Already a phrase query
        
        # Split into terms and create FTS5 query
        terms = query.strip().split()
        if len(terms) == 1:
            return terms[0]
        
        # Create OR query for better recall
        return ' OR '.join(terms)
    
    def _serialize_float32(self, vector: List[float]) -> bytes:
        """Serialize float vector for sqlite-vec."""
        return np.array(vector, dtype=np.float32).tobytes()
    
    def _update_average_search_time(self):
        """Update average search time statistics."""
        total_searches = (
            self.session_stats['text_searches'] +
            self.session_stats['semantic_searches'] +
            self.session_stats['hybrid_searches']
        )
        if total_searches > 0:
            self.session_stats['average_search_time'] = (
                self.session_stats['total_search_time'] / total_searches
            )
    
    async def get_search_statistics(self) -> Dict[str, Any]:
        """Get current search statistics and performance metrics."""
        runtime = datetime.now() - self.session_stats['start_time']
        total_searches = (
            self.session_stats['text_searches'] +
            self.session_stats['semantic_searches'] +
            self.session_stats['hybrid_searches']
        )
        
        return {
            'session_stats': self.session_stats.copy(),
            'runtime_minutes': runtime.total_seconds() / 60,
            'total_searches': total_searches,
            'searches_per_minute': total_searches / max(1, runtime.total_seconds() / 60),
            'cache_hit_rate': (
                self.session_stats['cache_hits'] / 
                max(1, self.session_stats['cache_hits'] + self.session_stats['cache_misses']) * 100
            ),
            'extensions_status': self.extensions_available.copy(),
            'embedding_enabled': self.embedding_enabled,
            'cache_size': len(self.query_cache)
        }
    
    async def cleanup(self):
        """Clean up resources and log final statistics."""
        stats = await self.get_search_statistics()
        
        logger.info("🏁 Search service session completed:")
        logger.info(f"   📄 Text searches: {stats['session_stats']['text_searches']}")
        logger.info(f"   🎯 Semantic searches: {stats['session_stats']['semantic_searches']}")
        logger.info(f"   🔄 Hybrid searches: {stats['session_stats']['hybrid_searches']}")
        logger.info(f"   ⚡ Cache hit rate: {stats['cache_hit_rate']:.1f}%")
        logger.info(f"   ⏱️  Average search time: {stats['session_stats']['average_search_time']:.3f}s")
        logger.info(f"   🏃 Searches per minute: {stats['searches_per_minute']:.1f}")
        
        # Clear cache
        self.clear_cache()


# Convenience functions for simple use cases
async def search_insights(
    query: str,
    method: str = 'hybrid',
    limit: int = 10,
    confidence_threshold: float = 0.5
) -> List[SearchResult]:
    """
    Convenience function for simple insight searching.
    
    Args:
        query: Search query
        method: 'text', 'semantic', or 'hybrid'
        limit: Maximum results
        confidence_threshold: Minimum confidence score
        
    Returns:
        List[SearchResult]: Search results
    """
    service = SearchService()
    
    try:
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
            raise ValueError(f"Invalid search method: {method}")
        
        return response.results
        
    finally:
        await service.cleanup()


async def find_quantitative_insights(
    query: Optional[str] = None,
    limit: int = 20,
    confidence_threshold: float = 0.7
) -> List[SearchResult]:
    """
    Convenience function to find quantitative insights.
    
    Args:
        query: Optional search query (if None, returns all quantitative)
        limit: Maximum results
        confidence_threshold: Minimum confidence score
        
    Returns:
        List[SearchResult]: Quantitative insights
    """
    service = SearchService()
    
    try:
        if query:
            request = SearchRequest(
                query=query,
                limit=limit,
                confidence_threshold=confidence_threshold
            )
            response = await service.search_hybrid(request)
            # Filter for quantitative only
            return [r for r in response.results if r.insight_type == 'quantitative']
        else:
            return await service.search_by_type('quantitative', limit, confidence_threshold)
            
    finally:
        await service.cleanup()


async def find_similar_insights(insight_id: int, limit: int = 10) -> List[SearchResult]:
    """
    Convenience function to find similar insights.
    
    Args:
        insight_id: Reference insight ID
        limit: Maximum similar insights to return
        
    Returns:
        List[SearchResult]: Similar insights
    """
    service = SearchService()
    
    try:
        return await service.get_related_insights(insight_id, limit)
    finally:
        await service.cleanup()