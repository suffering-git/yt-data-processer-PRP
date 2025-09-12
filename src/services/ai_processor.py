"""
Three-stage Gemini AI processing pipeline with state management.

This service implements comprehensive AI processing following the PRP patterns:
- Stage 1: Topic extraction and summarization using Gemini Flash (cost-effective)
- Stage 2: Content refinement and atomization using Gemini Pro (powerful analysis)
- Stage 3: Vector embedding generation using Gemini Embedding API
- Exponential backoff for API failures with structured prompts
- Pydantic validation with retry logic for malformed responses
- Cost optimization through intelligent model selection
"""

import asyncio
import json
import time
import os
from typing import List, Dict, Any, Optional, Type
from datetime import datetime
import re

import google.generativeai as genai
from google.generativeai.types import HarmCategory, HarmBlockThreshold
from pydantic import BaseModel, ValidationError

from ..models.ai_processing import (
    AIStage1Output,
    AIStage2Output
)
from ..services.database_service import DatabaseService
from ..utils.logging_config import get_logger
from ..utils.error_handlers import (
    exponential_backoff_retry,
    AIProcessingError
)
from ..utils.rate_limiter import GeminiRateLimiter
from ..config import get_config

logger = get_logger(__name__)


class AIProcessor:
    """
    Three-stage Gemini AI processing pipeline with comprehensive error handling.
    
    Processing Stages:
    1. Topic Extraction (Gemini Flash): Raw content -> Topic summaries
    2. Content Refinement (Gemini Pro): Topic summaries -> Atomic insights  
    3. Embedding Generation (Gemini Embedding): Atomic insights -> Vector embeddings
    
    Features:
    - State management through database integration
    - Model-specific rate limiting and cost optimization
    - Structured prompts with Pydantic validation
    - Exponential backoff with malformed response handling
    - Comprehensive progress tracking and logging
    """
    
    def __init__(
        self, 
        api_key: Optional[str] = None,
        database_service: Optional[DatabaseService] = None
    ):
        """
        Initialize AI processor with API configuration.
        
        Args:
            api_key: Gemini API key (defaults to environment variable)
            database_service: Database service instance (creates new if None)
        """
        self.api_key = api_key or os.getenv('GEMINI_API_KEY')
        if not self.api_key:
            raise ValueError("Gemini API key is required")
        
        # Configure Gemini API
        genai.configure(api_key=self.api_key)
        
        # Initialize models with safety settings
        self.safety_settings = {
            HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
        }
        
        # Initialize models for each stage
        self.flash_model = genai.GenerativeModel(
            'gemini-2.5-flash',
            safety_settings=self.safety_settings
        )
        self.pro_model = genai.GenerativeModel(
            'gemini-2.5-pro',
            safety_settings=self.safety_settings
        )
        
        # Initialize rate limiters
        self.flash_limiter = GeminiRateLimiter('gemini-2.5-flash')
        self.pro_limiter = GeminiRateLimiter('gemini-2.5-pro')
        self.embedding_limiter = GeminiRateLimiter('gemini-embedding')
        
        # Database service
        self.db_service = database_service or DatabaseService()
        
        # Configuration
        self.config = get_config()
        
        # Session statistics
        self.session_stats = {
            'videos_processed_stage1': 0,
            'videos_processed_stage2': 0,
            'videos_processed_stage3': 0,
            'total_topics_generated': 0,
            'total_insights_generated': 0,
            'total_embeddings_generated': 0,
            'api_calls_stage1': 0,
            'api_calls_stage2': 0,
            'api_calls_stage3': 0,
            'validation_failures': 0,
            'retry_attempts': 0,
            'total_processing_time': 0.0,
            'start_time': datetime.now()
        }
        
        logger.info("🚀 AI processor initialized with three-stage pipeline")
    
    @exponential_backoff_retry(max_retries=3, base_delay=2.0)
    async def process_stage_1(self, video_id: str) -> bool:
        """
        Stage 1: Extract topics and create summaries from raw content.
        
        Uses Gemini Flash (cost-effective) to process raw transcripts and comments
        into structured topic summaries with source attribution.
        
        Args:
            video_id: YouTube video ID to process
            
        Returns:
            bool: True if processing successful, False otherwise
        """
        start_time = time.time()
        
        try:
            logger.info(f"🔄 Starting Stage 1 processing for video: {video_id}")
            
            # Check if already processed
            status = await self.db_service.get_processing_status(video_id)
            if status and status.get('stage_1_status') == 'complete':
                logger.info(f"✅ Stage 1 already complete for video: {video_id}")
                return True
            
            # Get raw content from database
            raw_content = await self._get_raw_content_for_video(video_id)
            if not raw_content:
                logger.warning(f"🟡 No raw content found for video: {video_id}")
                return False
            
            # Check rate limit
            if not await self.flash_limiter.acquire():
                raise AIProcessingError("Gemini Flash rate limit exceeded")
            
            # Generate structured prompt
            prompt = self._create_stage1_prompt(raw_content)
            
            # Process with Gemini Flash
            logger.info(f"🧠 Processing Stage 1 with Gemini Flash (content length: {len(raw_content['combined_text'])} chars)")
            response = await self._generate_with_validation(
                self.flash_model,
                prompt,
                AIStage1Output,
                video_id=video_id
            )
            
            if not response:
                logger.error(f"❌ Stage 1 validation failed for video: {video_id}")
                return False
            
            # Store results in database
            await self._store_stage1_results(video_id, response)
            
            # Update processing status
            await self.db_service.update_processing_status(
                video_id, 
                stage_1_status='complete'
            )
            
            # Update statistics
            processing_time = time.time() - start_time
            self.session_stats['videos_processed_stage1'] += 1
            self.session_stats['total_topics_generated'] += len(response.topic_summaries)
            self.session_stats['api_calls_stage1'] += 1
            self.session_stats['total_processing_time'] += processing_time
            
            logger.info(f"✅ Stage 1 complete for {video_id}: {len(response.topic_summaries)} topics ({processing_time:.1f}s)")
            return True
            
        except Exception as e:
            logger.error(f"❌ Stage 1 processing failed for {video_id}: {e}")
            await self.db_service.update_processing_status(
                video_id,
                stage_1_status='failed'
            )
            return False
    
    @exponential_backoff_retry(max_retries=3, base_delay=2.0)
    async def process_stage_2(self, video_id: str) -> bool:
        """
        Stage 2: Refine topics into atomic insights with classification.
        
        Uses Gemini Pro (powerful analysis) to process topic summaries into
        atomic insights with quantitative/qualitative classification.
        
        Args:
            video_id: YouTube video ID to process
            
        Returns:
            bool: True if processing successful, False otherwise
        """
        start_time = time.time()
        
        try:
            logger.info(f"🔄 Starting Stage 2 processing for video: {video_id}")
            
            # Check if already processed
            status = await self.db_service.get_processing_status(video_id)
            if status and status.get('stage_2_status') == 'complete':
                logger.info(f"✅ Stage 2 already complete for video: {video_id}")
                return True
            
            # Verify Stage 1 completion
            if not status or status.get('stage_1_status') != 'complete':
                logger.warning(f"🟡 Stage 1 not complete for video: {video_id}")
                return False
            
            # Get Stage 1 results from database
            topic_summaries = await self._get_stage1_results(video_id)
            if not topic_summaries:
                logger.warning(f"🟡 No Stage 1 results found for video: {video_id}")
                return False
            
            # Check rate limit
            if not await self.pro_limiter.acquire():
                raise AIProcessingError("Gemini Pro rate limit exceeded")
            
            # Generate structured prompt
            prompt = self._create_stage2_prompt(topic_summaries)
            
            # Process with Gemini Pro
            logger.info(f"🧠 Processing Stage 2 with Gemini Pro ({len(topic_summaries)} topics)")
            response = await self._generate_with_validation(
                self.pro_model,
                prompt,
                AIStage2Output,
                video_id=video_id
            )
            
            if not response:
                logger.error(f"❌ Stage 2 validation failed for video: {video_id}")
                return False
            
            # Store results in database
            await self._store_stage2_results(video_id, response)
            
            # Update processing status
            await self.db_service.update_processing_status(
                video_id,
                stage_2_status='complete'
            )
            
            # Update statistics
            processing_time = time.time() - start_time
            self.session_stats['videos_processed_stage2'] += 1
            self.session_stats['total_insights_generated'] += len(response.atomic_insights)
            self.session_stats['api_calls_stage2'] += 1
            self.session_stats['total_processing_time'] += processing_time
            
            logger.info(f"✅ Stage 2 complete for {video_id}: {len(response.atomic_insights)} insights ({processing_time:.1f}s)")
            return True
            
        except Exception as e:
            logger.error(f"❌ Stage 2 processing failed for {video_id}: {e}")
            await self.db_service.update_processing_status(
                video_id,
                stage_2_status='failed'
            )
            return False
    
    @exponential_backoff_retry(max_retries=3, base_delay=1.0)
    async def generate_embeddings(self, video_id: str) -> bool:
        """
        Stage 3: Generate vector embeddings for atomic insights.
        
        Uses Gemini Embedding API to create vector representations of
        atomic insights for semantic search capabilities.
        
        Args:
            video_id: YouTube video ID to process
            
        Returns:
            bool: True if processing successful, False otherwise
        """
        start_time = time.time()
        
        try:
            logger.info(f"🔄 Starting Stage 3 (embeddings) for video: {video_id}")
            
            # Check if already processed
            status = await self.db_service.get_processing_status(video_id)
            if status and status.get('embedding_status') == 'complete':
                logger.info(f"✅ Stage 3 already complete for video: {video_id}")
                return True
            
            # Verify Stage 2 completion
            if not status or status.get('stage_2_status') != 'complete':
                logger.warning(f"🟡 Stage 2 not complete for video: {video_id}")
                return False
            
            # Get Stage 2 results from database
            atomic_insights = await self._get_stage2_results(video_id)
            if not atomic_insights:
                logger.warning(f"🟡 No Stage 2 results found for video: {video_id}")
                return False
            
            # Process embeddings in batches to respect rate limits
            batch_size = 20  # Conservative batch size for rate limiting
            embedding_count = 0
            
            for i in range(0, len(atomic_insights), batch_size):
                batch = atomic_insights[i:i + batch_size]
                
                # Check rate limit
                if not await self.embedding_limiter.acquire():
                    raise AIProcessingError("Gemini Embedding rate limit exceeded")
                
                # Generate embeddings for batch
                logger.info(f"🧠 Generating embeddings for batch {i//batch_size + 1}/{(len(atomic_insights) + batch_size - 1)//batch_size}")
                
                try:
                    # Prepare batch text
                    batch_texts = [insight['insight_text'] for insight in batch]
                    
                    # Generate embeddings
                    embeddings_response = genai.embed_content(
                        model='models/embedding-001',
                        content=batch_texts,
                        task_type='semantic_similarity'
                    )
                    
                    # Store embeddings
                    for insight, embedding in zip(batch, embeddings_response['embedding']):
                        await self.db_service.store_embedding(
                            insight['insight_id'],
                            embedding
                        )
                        embedding_count += 1
                    
                    self.session_stats['api_calls_stage3'] += 1
                    
                    # Rate limiting delay between batches
                    if i + batch_size < len(atomic_insights):
                        await asyncio.sleep(0.5)
                        
                except Exception as e:
                    logger.error(f"❌ Embedding generation failed for batch: {e}")
                    raise
            
            # Update processing status
            await self.db_service.update_processing_status(
                video_id,
                embedding_status='complete'
            )
            
            # Update statistics
            processing_time = time.time() - start_time
            self.session_stats['videos_processed_stage3'] += 1
            self.session_stats['total_embeddings_generated'] += embedding_count
            self.session_stats['total_processing_time'] += processing_time
            
            logger.info(f"✅ Stage 3 complete for {video_id}: {embedding_count} embeddings ({processing_time:.1f}s)")
            return True
            
        except Exception as e:
            logger.error(f"❌ Stage 3 processing failed for {video_id}: {e}")
            await self.db_service.update_processing_status(
                video_id,
                embedding_status='failed'
            )
            return False
    
    async def process_video_complete(self, video_id: str) -> Dict[str, bool]:
        """
        Process a video through all three stages sequentially.
        
        Args:
            video_id: YouTube video ID to process
            
        Returns:
            Dict[str, bool]: Results for each stage
        """
        logger.info(f"🚀 Starting complete AI processing pipeline for video: {video_id}")
        
        results = {
            'stage_1': False,
            'stage_2': False,
            'stage_3': False
        }
        
        # Stage 1: Topic extraction
        results['stage_1'] = await self.process_stage_1(video_id)
        if not results['stage_1']:
            logger.error(f"❌ Pipeline halted at Stage 1 for video: {video_id}")
            return results
        
        # Stage 2: Content refinement
        results['stage_2'] = await self.process_stage_2(video_id)
        if not results['stage_2']:
            logger.error(f"❌ Pipeline halted at Stage 2 for video: {video_id}")
            return results
        
        # Stage 3: Embedding generation
        results['stage_3'] = await self.generate_embeddings(video_id)
        
        success_count = sum(results.values())
        logger.info(f"✅ Pipeline completed for {video_id}: {success_count}/3 stages successful")
        
        return results
    
    async def bulk_process_videos(
        self,
        video_ids: List[str],
        max_concurrent: int = 3
    ) -> List[Dict[str, Any]]:
        """
        Process multiple videos through the AI pipeline concurrently.
        
        Args:
            video_ids: List of YouTube video IDs
            max_concurrent: Maximum concurrent processing
            
        Returns:
            List[Dict[str, Any]]: Processing results for each video
        """
        logger.info(f"🚀 Starting bulk AI processing for {len(video_ids)} videos")
        
        # Create semaphore for concurrency control
        semaphore = asyncio.Semaphore(max_concurrent)
        
        async def process_with_semaphore(video_id: str) -> Dict[str, Any]:
            async with semaphore:
                results = await self.process_video_complete(video_id)
                return {
                    'video_id': video_id,
                    'results': results,
                    'success': all(results.values())
                }
        
        # Process all videos concurrently
        tasks = [process_with_semaphore(video_id) for video_id in video_ids]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Handle any exceptions
        processed_results = []
        for result in results:
            if isinstance(result, Exception):
                processed_results.append({
                    'video_id': 'unknown',
                    'results': {'stage_1': False, 'stage_2': False, 'stage_3': False},
                    'success': False,
                    'error': str(result)
                })
            else:
                processed_results.append(result)
        
        # Log summary
        successful = sum(1 for r in processed_results if r['success'])
        logger.info(f"✅ Bulk processing completed: {successful}/{len(video_ids)} videos fully processed")
        
        return processed_results
    
    async def _generate_with_validation(
        self,
        model: genai.GenerativeModel,
        prompt: str,
        response_model: Type[BaseModel],
        video_id: str,
        max_retries: int = 3
    ) -> Optional[BaseModel]:
        """
        Generate AI response with Pydantic validation and retry logic.
        
        Args:
            model: Gemini model instance
            prompt: Structured prompt
            response_model: Pydantic model for validation
            video_id: Video ID for logging
            max_retries: Maximum validation retry attempts
            
        Returns:
            Optional[BaseModel]: Validated response or None if failed
        """
        for attempt in range(max_retries):
            try:
                # Generate response
                response = model.generate_content(prompt)
                
                if not response.text:
                    logger.warning(f"🟡 Empty response from AI for {video_id} (attempt {attempt + 1})")
                    continue
                
                # Extract JSON from response
                json_content = self._extract_json_from_response(response.text)
                if not json_content:
                    logger.warning(f"🟡 No JSON found in AI response for {video_id} (attempt {attempt + 1})")
                    if attempt < max_retries - 1:
                        prompt = self._create_retry_prompt(prompt, "No valid JSON found in response", response_model)
                    continue
                
                # Parse and validate with Pydantic
                try:
                    data = json.loads(json_content)
                    validated_response = response_model(**data)
                    logger.info(f"✅ AI response validated for {video_id}")
                    return validated_response
                    
                except (json.JSONDecodeError, ValidationError) as e:
                    self.session_stats['validation_failures'] += 1
                    logger.warning(f"🟡 Validation failed for {video_id} (attempt {attempt + 1}): {e}")
                    
                    if attempt < max_retries - 1:
                        self.session_stats['retry_attempts'] += 1
                        prompt = self._create_retry_prompt(prompt, str(e), response_model)
                        await asyncio.sleep(1)  # Brief delay before retry
                        continue
                    else:
                        logger.error(f"❌ Validation failed after {max_retries} attempts for {video_id}")
                        return None
                        
            except Exception as e:
                logger.error(f"❌ AI generation error for {video_id} (attempt {attempt + 1}): {e}")
                if attempt < max_retries - 1:
                    await asyncio.sleep(2 ** attempt)  # Exponential backoff
                    continue
                else:
                    return None
        
        return None
    
    def _create_stage1_prompt(self, raw_content: Dict[str, Any]) -> str:
        """Create structured prompt for Stage 1 processing."""
        prompt = f"""You are processing YouTube video content for market research analysis. Extract and organize valuable information into topic-based summaries.

INPUT DATA:
Video ID: {raw_content['video_id']}
Transcript: {raw_content.get('transcript_text', 'No transcript available')}
Comments: {raw_content.get('comments_text', 'No comments available')}

INSTRUCTIONS:
1. Identify distinct topics discussed in the content
2. Create paragraph summaries for each valuable topic
3. Clearly indicate source attribution (transcript vs comments)
4. Focus on business-relevant information (prices, techniques, market trends)
5. Ignore irrelevant chatter and off-topic discussions

OUTPUT FORMAT:
Return a JSON object matching this exact structure:

{{
  "video_id": "{raw_content['video_id']}",
  "processing_metadata": {{
    "total_topics": <number>,
    "transcript_length": {len(raw_content.get('transcript_text', ''))},
    "comments_count": {raw_content.get('comments_count', 0)},
    "processing_confidence": <1-100>
  }},
  "topic_summaries": [
    {{
      "topic_title": "Specific Topic Name",
      "summary_text": "Detailed paragraph summary of the topic",
      "source_type": "transcript" or "comments",
      "confidence_score": <1-100>
    }}
  ]
}}

Important: Return ONLY the JSON object, no other text or formatting."""
        
        return prompt
    
    def _create_stage2_prompt(self, topic_summaries: List[Dict[str, Any]]) -> str:
        """Create structured prompt for Stage 2 processing."""
        topics_text = "\n\n".join([
            f"Topic {i+1}: {topic['topic_title']}\n{topic['summary_text']}"
            for i, topic in enumerate(topic_summaries)
        ])
        
        prompt = f"""You are refining topic summaries into atomic business insights. Break down the content into specific, actionable insights.

INPUT TOPICS:
{topics_text}

INSTRUCTIONS:
1. Filter out vague or low-value content
2. Break remaining content into atomic insights (one specific fact per insight)
3. Classify each insight as either "quantitative" (numbers, prices, yields) or "qualitative" (techniques, opinions, trends)
4. Maintain source traceability to original topics
5. Ensure insights are business-relevant and actionable

OUTPUT FORMAT:
Return a JSON object matching this exact structure:

{{
  "video_id": "{topic_summaries[0]['video_id'] if topic_summaries else 'unknown'}",
  "processing_metadata": {{
    "input_topics": {len(topic_summaries)},
    "total_insights": <number>,
    "quantitative_insights": <number>,
    "qualitative_insights": <number>,
    "processing_confidence": <1-100>
  }},
  "atomic_insights": [
    {{
      "insight_text": "Specific, atomic insight",
      "insight_type": "quantitative" or "qualitative",
      "confidence_score": <1-100>,
      "source_topic_reference": "Reference to source topic"
    }}
  ]
}}

Important: Return ONLY the JSON object, no other text or formatting."""
        
        return prompt
    
    def _create_retry_prompt(
        self, 
        original_prompt: str, 
        error_message: str, 
        response_model: Type[BaseModel]
    ) -> str:
        """Create retry prompt with error correction guidance."""
        schema_info = response_model.model_json_schema()
        
        retry_prompt = f"""PREVIOUS ATTEMPT FAILED WITH ERROR: {error_message}

CORRECTION GUIDANCE:
- Ensure response is valid JSON
- Match the exact schema structure
- Include all required fields
- Use appropriate data types

REQUIRED SCHEMA:
{json.dumps(schema_info, indent=2)}

ORIGINAL TASK:
{original_prompt}

Please correct the issue and provide a valid response matching the required schema exactly."""
        
        return retry_prompt
    
    def _extract_json_from_response(self, response_text: str) -> Optional[str]:
        """Extract JSON content from AI response text."""
        # Try to find JSON in code blocks first
        json_match = re.search(r'```(?:json)?\n?(.*?)\n?```', response_text, re.DOTALL)
        if json_match:
            return json_match.group(1).strip()
        
        # Try to find JSON object directly
        json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
        if json_match:
            return json_match.group(0)
        
        # If no JSON structure found, try the whole response
        try:
            json.loads(response_text.strip())
            return response_text.strip()
        except json.JSONDecodeError:
            return None
    
    async def _get_raw_content_for_video(self, video_id: str) -> Optional[Dict[str, Any]]:
        """Get raw transcript and comments content from database."""
        try:
            with self.db_service.get_connection() as conn:
                # Get transcript
                transcript_result = conn.execute(
                    "SELECT transcript_text FROM RawTranscripts WHERE video_id = ?",
                    (video_id,)
                ).fetchone()
                
                # Get comments
                comments_result = conn.execute(
                    "SELECT comment_text FROM RawComments WHERE video_id = ?",
                    (video_id,)
                ).fetchall()
                
                transcript_text = transcript_result[0] if transcript_result else ""
                comments_text = "\n".join([row[0] for row in comments_result]) if comments_result else ""
                
                if not transcript_text and not comments_text:
                    return None
                
                return {
                    'video_id': video_id,
                    'transcript_text': transcript_text,
                    'comments_text': comments_text,
                    'comments_count': len(comments_result) if comments_result else 0,
                    'combined_text': f"{transcript_text}\n\n{comments_text}".strip()
                }
        except Exception as e:
            logger.error(f"❌ Error retrieving raw content for {video_id}: {e}")
            return None
    
    async def _store_stage1_results(self, video_id: str, results: AIStage1Output):
        """Store Stage 1 results in database."""
        try:
            with self.db_service.transaction() as conn:
                for topic in results.topic_summaries:
                    conn.execute("""
                        INSERT INTO TopicSummaries 
                        (video_id, topic_title, summary_text, source_type, confidence_score, created_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                    """, (
                        video_id,
                        topic.topic_title,
                        topic.summary_text,
                        topic.source_type,
                        topic.confidence_score,
                        datetime.now()
                    ))
        except Exception as e:
            logger.error(f"❌ Error storing Stage 1 results for {video_id}: {e}")
            raise
    
    async def _store_stage2_results(self, video_id: str, results: AIStage2Output):
        """Store Stage 2 results in database."""
        try:
            with self.db_service.transaction() as conn:
                for insight in results.atomic_insights:
                    conn.execute("""
                        INSERT INTO AtomicInsights 
                        (video_id, insight_text, insight_type, confidence_score, source_attribution, created_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                    """, (
                        video_id,
                        insight.insight_text,
                        insight.insight_type,
                        insight.confidence_score,
                        insight.source_topic_reference,
                        datetime.now()
                    ))
        except Exception as e:
            logger.error(f"❌ Error storing Stage 2 results for {video_id}: {e}")
            raise
    
    async def _get_stage1_results(self, video_id: str) -> List[Dict[str, Any]]:
        """Get Stage 1 results from database."""
        try:
            with self.db_service.get_connection() as conn:
                results = conn.execute("""
                    SELECT summary_id, topic_title, summary_text, source_type, confidence_score
                    FROM TopicSummaries 
                    WHERE video_id = ?
                """, (video_id,)).fetchall()
                
                return [
                    {
                        'summary_id': row[0],
                        'video_id': video_id,
                        'topic_title': row[1],
                        'summary_text': row[2],
                        'source_type': row[3],
                        'confidence_score': row[4]
                    }
                    for row in results
                ]
        except Exception as e:
            logger.error(f"❌ Error retrieving Stage 1 results for {video_id}: {e}")
            return []
    
    async def _get_stage2_results(self, video_id: str) -> List[Dict[str, Any]]:
        """Get Stage 2 results from database."""
        try:
            with self.db_service.get_connection() as conn:
                results = conn.execute("""
                    SELECT insight_id, insight_text, insight_type, confidence_score, source_attribution
                    FROM AtomicInsights 
                    WHERE video_id = ?
                """, (video_id,)).fetchall()
                
                return [
                    {
                        'insight_id': row[0],
                        'video_id': video_id,
                        'insight_text': row[1],
                        'insight_type': row[2],
                        'confidence_score': row[3],
                        'source_attribution': row[4]
                    }
                    for row in results
                ]
        except Exception as e:
            logger.error(f"❌ Error retrieving Stage 2 results for {video_id}: {e}")
            return []
    
    async def get_processing_status(self) -> Dict[str, Any]:
        """Get current processing status and statistics."""
        runtime = datetime.now() - self.session_stats['start_time']
        
        return {
            'session_stats': self.session_stats.copy(),
            'runtime_minutes': runtime.total_seconds() / 60,
            'videos_per_minute': (
                (self.session_stats['videos_processed_stage1'] + 
                 self.session_stats['videos_processed_stage2'] + 
                 self.session_stats['videos_processed_stage3']) / 
                max(1, runtime.total_seconds() / 60)
            ),
            'average_processing_time_per_video': (
                self.session_stats['total_processing_time'] / 
                max(1, self.session_stats['videos_processed_stage1'])
            ),
            'validation_success_rate': (
                100 - (self.session_stats['validation_failures'] / 
                       max(1, self.session_stats['api_calls_stage1'] + 
                           self.session_stats['api_calls_stage2']) * 100)
            ),
            'rate_limiter_status': {
                'flash_requests_remaining': self.flash_limiter.get_remaining_requests(),
                'pro_requests_remaining': self.pro_limiter.get_remaining_requests(),
                'embedding_requests_remaining': self.embedding_limiter.get_remaining_requests()
            }
        }
    
    async def cleanup(self):
        """Clean up resources and log final statistics."""
        status = await self.get_processing_status()
        
        logger.info("🏁 AI processor session completed:")
        logger.info(f"   🧠 Stage 1 videos: {status['session_stats']['videos_processed_stage1']}")
        logger.info(f"   🔬 Stage 2 videos: {status['session_stats']['videos_processed_stage2']}")
        logger.info(f"   🎯 Stage 3 videos: {status['session_stats']['videos_processed_stage3']}")
        logger.info(f"   📊 Topics generated: {status['session_stats']['total_topics_generated']}")
        logger.info(f"   💎 Insights generated: {status['session_stats']['total_insights_generated']}")
        logger.info(f"   🎪 Embeddings generated: {status['session_stats']['total_embeddings_generated']}")
        logger.info(f"   🔄 API calls: {status['session_stats']['api_calls_stage1'] + status['session_stats']['api_calls_stage2'] + status['session_stats']['api_calls_stage3']}")
        logger.info(f"   ⏱️  Runtime: {status['runtime_minutes']:.1f} minutes")
        logger.info(f"   ✅ Validation success: {status['validation_success_rate']:.1f}%")


# Convenience functions for simple use cases
async def process_single_video_complete(video_id: str) -> Dict[str, bool]:
    """
    Convenience function to process a single video through all stages.
    
    Args:
        video_id: YouTube video ID
        
    Returns:
        Dict[str, bool]: Results for each processing stage
    """
    processor = AIProcessor()
    
    try:
        results = await processor.process_video_complete(video_id)
        return results
    finally:
        await processor.cleanup()


async def bulk_process_with_resume(
    video_ids: List[str],
    max_concurrent: int = 3,
    resume_failed: bool = True
) -> Dict[str, Any]:
    """
    Convenience function for bulk processing with resume capability.
    
    Args:
        video_ids: List of YouTube video IDs
        max_concurrent: Maximum concurrent processing
        resume_failed: Whether to retry previously failed videos
        
    Returns:
        Dict[str, Any]: Complete processing results and statistics
    """
    processor = AIProcessor()
    
    try:
        logger.info(f"🚀 Starting bulk AI processing with resume for {len(video_ids)} videos")
        
        # Filter videos if resume_failed is False
        if not resume_failed:
            # Get videos that haven't been processed yet
            filtered_videos = []
            for video_id in video_ids:
                status = await processor.db_service.get_processing_status(video_id)
                if not status or any(
                    status.get(stage) != 'complete' 
                    for stage in ['stage_1_status', 'stage_2_status', 'embedding_status']
                ):
                    filtered_videos.append(video_id)
            video_ids = filtered_videos
            logger.info(f"📋 Filtered to {len(video_ids)} unprocessed videos")
        
        # Process videos
        results = await processor.bulk_process_videos(video_ids, max_concurrent)
        
        # Get final statistics
        final_stats = await processor.get_processing_status()
        
        return {
            'processing_results': results,
            'session_statistics': final_stats,
            'videos_processed': len(video_ids),
            'fully_successful': sum(1 for r in results if r.get('success', False)),
            'completion_rate': sum(1 for r in results if r.get('success', False)) / max(1, len(video_ids)) * 100
        }
        
    finally:
        await processor.cleanup()