"""
Async transcript collection service with Webshare proxy rotation.

This service implements comprehensive transcript fetching following the PRP patterns:
- Async execution with ThreadPoolExecutor for thread-safe API instances
- Webshare proxy rotation for IP blocking avoidance
- Language priority handling (manual > auto-generated)
- Comprehensive error handling with retry logic
- Bulk processing with concurrency control
"""

import asyncio
import os
import random
import time
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api.proxies import WebshareProxyConfig
try:
    from youtube_transcript_api import (
        TranscriptsDisabled,
        NoTranscriptFound,
        VideoUnavailable,
        RequestBlocked,
        IpBlocked,
        TooManyRequests
    )
except ImportError:
    # Define minimal exception classes if not available in the API version
    class TranscriptsDisabled(Exception):
        pass
    class NoTranscriptFound(Exception):
        pass
    class VideoUnavailable(Exception):
        pass
    class RequestBlocked(Exception):
        pass
    class IpBlocked(Exception):
        pass
    class TooManyRequests(Exception):
        pass

from ..models.youtube_api import YouTubeVideoMetadata
from ..utils.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class TranscriptResult:
    """Result of transcript fetching operation."""
    video_id: str
    status: str  # 'success', 'error', 'no_transcript'
    transcript_text: Optional[str] = None
    language: Optional[str] = None
    is_generated: Optional[bool] = None
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    retryable: bool = False
    fetch_time_seconds: Optional[float] = None


class TranscriptFetcher:
    """
    Async transcript fetcher with Webshare proxy rotation and comprehensive error handling.
    
    Features:
    - Thread-safe API instance creation (separate instance per thread)
    - Webshare proxy rotation to avoid IP blocking
    - Language priority handling (manual transcripts preferred)
    - Exponential backoff for retryable errors
    - Bulk processing with concurrency control
    - Comprehensive error categorization and logging
    """
    
    def __init__(
        self,
        webshare_username: Optional[str] = None,
        webshare_password: Optional[str] = None,
        max_concurrent: int = 5,
        preferred_languages: List[str] = None
    ):
        """
        Initialize transcript fetcher with proxy configuration.
        
        Args:
            webshare_username: Webshare proxy username (defaults to env var)
            webshare_password: Webshare proxy password (defaults to env var)
            max_concurrent: Maximum concurrent transcript fetches
            preferred_languages: Language priority order
        """
        self.webshare_username = webshare_username or os.getenv('WEBSHARE_USERNAME')
        self.webshare_password = webshare_password or os.getenv('WEBSHARE_PASSWORD')
        
        if not (self.webshare_username and self.webshare_password):
            logger.warning("🟡 No Webshare credentials provided - transcript fetching may be limited")
            self.proxy_config = None
        else:
            self.proxy_config = WebshareProxyConfig(
                proxy_username=self.webshare_username,
                proxy_password=self.webshare_password
            )
            logger.info("✅ Webshare proxy configuration initialized")
        
        # Concurrency control
        self.semaphore = asyncio.Semaphore(max_concurrent)
        self.executor = ThreadPoolExecutor(max_workers=max_concurrent, thread_name_prefix="transcript-")
        
        # Language preferences (manual transcripts preferred over auto-generated)
        self.preferred_languages = preferred_languages or ['en', 'en-US', 'en-GB']
        
        # Session statistics
        self.session_stats = {
            'transcripts_fetched': 0,
            'transcripts_failed': 0,
            'transcripts_unavailable': 0,
            'ip_blocks_encountered': 0,
            'retries_performed': 0,
            'total_fetch_time': 0.0,
            'start_time': datetime.now()
        }
        
        logger.info(f"🚀 Transcript fetcher initialized (max_concurrent={max_concurrent})")
    
    async def fetch_transcript(self, video_id: str, languages: List[str] = None) -> TranscriptResult:
        """
        Fetch transcript for a single video with error handling.
        
        Args:
            video_id: YouTube video ID
            languages: Preferred language codes (defaults to instance preferences)
            
        Returns:
            TranscriptResult: Transcript fetch result with metadata
        """
        languages = languages or self.preferred_languages
        start_time = time.time()
        
        async with self.semaphore:
            try:
                logger.info(f"🔄 Fetching transcript for video: {video_id}")
                
                # Run transcript fetch in executor to avoid blocking
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(
                    self.executor,
                    self._fetch_transcript_sync,
                    video_id,
                    languages
                )
                
                fetch_time = time.time() - start_time
                result.fetch_time_seconds = fetch_time
                
                # Update session statistics
                if result.status == 'success':
                    self.session_stats['transcripts_fetched'] += 1
                    logger.info(f"✅ Transcript fetched for {video_id} "
                              f"({result.language}, {'manual' if not result.is_generated else 'auto'}, "
                              f"{fetch_time:.1f}s)")
                elif result.status == 'no_transcript':
                    self.session_stats['transcripts_unavailable'] += 1
                    logger.info(f"📝 No transcript available for {video_id}")
                else:
                    self.session_stats['transcripts_failed'] += 1
                    if result.error_type in ['ip_blocked', 'request_blocked']:
                        self.session_stats['ip_blocks_encountered'] += 1
                    logger.warning(f"🟡 Transcript fetch failed for {video_id}: {result.error_message}")
                
                self.session_stats['total_fetch_time'] += fetch_time
                return result
                
            except Exception as e:
                self.session_stats['transcripts_failed'] += 1
                logger.error(f"❌ Unexpected error fetching transcript for {video_id}: {e}")
                return TranscriptResult(
                    video_id=video_id,
                    status='error',
                    error_type='unexpected_error',
                    error_message=str(e),
                    retryable=False,
                    fetch_time_seconds=time.time() - start_time
                )
    
    def _fetch_transcript_sync(self, video_id: str, languages: List[str]) -> TranscriptResult:
        """
        Synchronous transcript fetch (runs in executor thread).
        
        CRITICAL: Each thread gets its own YouTubeTranscriptApi instance for thread safety.
        
        Args:
            video_id: YouTube video ID
            languages: Language preferences
            
        Returns:
            TranscriptResult: Transcript fetch result
        """
        max_retries = 3
        
        for attempt in range(max_retries):
            try:
                # Create new API instance per thread for thread safety
                ytt_api = YouTubeTranscriptApi(proxy_config=self.proxy_config)
                
                # Get available transcripts
                transcript_list = ytt_api.list_transcripts(video_id)
                
                # Try to find transcript in preferred language order
                transcript = None
                selected_language = None
                
                # First, try to find manual transcripts in preferred languages
                for lang in languages:
                    try:
                        transcript = transcript_list.find_manually_created_transcript([lang])
                        selected_language = lang
                        break
                    except NoTranscriptFound:
                        continue
                
                # If no manual transcript found, try auto-generated
                if not transcript:
                    for lang in languages:
                        try:
                            transcript = transcript_list.find_generated_transcript([lang])
                            selected_language = lang
                            break
                        except NoTranscriptFound:
                            continue
                
                # If still no transcript, try any available transcript
                if not transcript:
                    try:
                        # Get first available transcript
                        available_transcripts = list(transcript_list)
                        if available_transcripts:
                            transcript = available_transcripts[0]
                            selected_language = transcript.language_code
                        else:
                            return TranscriptResult(
                                video_id=video_id,
                                status='no_transcript',
                                error_type='no_transcript_available',
                                error_message='No transcripts available in any language',
                                retryable=False
                            )
                    except Exception:
                        return TranscriptResult(
                            video_id=video_id,
                            status='no_transcript',
                            error_type='no_transcript_available',
                            error_message='No transcripts available',
                            retryable=False
                        )
                
                # Fetch the transcript content
                transcript_data = transcript.fetch()
                
                # Convert transcript to text
                transcript_text = ' '.join([entry['text'] for entry in transcript_data])
                
                return TranscriptResult(
                    video_id=video_id,
                    status='success',
                    transcript_text=transcript_text,
                    language=selected_language,
                    is_generated=transcript.is_generated
                )
                
            except TranscriptsDisabled:
                return TranscriptResult(
                    video_id=video_id,
                    status='no_transcript',
                    error_type='transcripts_disabled',
                    error_message='Transcripts disabled for this video',
                    retryable=False
                )
                
            except VideoUnavailable:
                return TranscriptResult(
                    video_id=video_id,
                    status='error',
                    error_type='video_unavailable',
                    error_message='Video is unavailable or private',
                    retryable=False
                )
                
            except (RequestBlocked, IpBlocked, TooManyRequests) as e:
                if attempt < max_retries - 1:
                    # Exponential backoff with jitter
                    delay = (2 ** attempt) + random.uniform(0, 1)
                    logger.warning(f"🟡 IP/Request blocked for {video_id}, retrying in {delay:.1f}s (attempt {attempt + 1})")
                    time.sleep(delay)  # Use sync sleep since we're in executor
                    self.session_stats['retries_performed'] += 1
                    continue
                else:
                    return TranscriptResult(
                        video_id=video_id,
                        status='error',
                        error_type='ip_blocked' if isinstance(e, IpBlocked) else 'request_blocked',
                        error_message=f'IP/Request blocked after {max_retries} attempts',
                        retryable=True
                    )
                    
            except NoTranscriptFound:
                return TranscriptResult(
                    video_id=video_id,
                    status='no_transcript',
                    error_type='no_transcript_found',
                    error_message=f'No transcript found in languages: {languages}',
                    retryable=False
                )
                
            except Exception as e:
                if attempt < max_retries - 1:
                    # Retry unexpected errors
                    delay = (2 ** attempt) + random.uniform(0, 1)
                    logger.warning(f"🟡 Unexpected error for {video_id}, retrying in {delay:.1f}s: {e}")
                    time.sleep(delay)
                    self.session_stats['retries_performed'] += 1
                    continue
                else:
                    return TranscriptResult(
                        video_id=video_id,
                        status='error',
                        error_type='unexpected_error',
                        error_message=str(e),
                        retryable=False
                    )
        
        # Should not reach here, but just in case
        return TranscriptResult(
            video_id=video_id,
            status='error',
            error_type='max_retries_exceeded',
            error_message=f'Failed after {max_retries} attempts',
            retryable=True
        )
    
    async def bulk_fetch_transcripts(
        self, 
        video_ids: List[str],
        languages: List[str] = None
    ) -> List[TranscriptResult]:
        """
        Fetch transcripts for multiple videos concurrently.
        
        Args:
            video_ids: List of YouTube video IDs
            languages: Preferred language codes
            
        Returns:
            List[TranscriptResult]: Results for all videos
        """
        logger.info(f"🚀 Starting bulk transcript fetch for {len(video_ids)} videos")
        start_time = time.time()
        
        # Create tasks for concurrent execution
        tasks = []
        for video_id in video_ids:
            task = asyncio.create_task(self.fetch_transcript(video_id, languages))
            tasks.append(task)
        
        # Wait for all tasks to complete
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Handle any exceptions that weren't caught
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                processed_results.append(TranscriptResult(
                    video_id=video_ids[i],
                    status='error',
                    error_type='task_exception',
                    error_message=str(result),
                    retryable=False
                ))
            else:
                processed_results.append(result)
        
        # Log bulk processing summary
        total_time = time.time() - start_time
        successful = sum(1 for r in processed_results if r.status == 'success')
        failed = sum(1 for r in processed_results if r.status == 'error')
        unavailable = sum(1 for r in processed_results if r.status == 'no_transcript')
        
        logger.info(f"✅ Bulk transcript fetch completed in {total_time:.1f}s:")
        logger.info(f"   📊 Successful: {successful}")
        logger.info(f"   ❌ Failed: {failed}")
        logger.info(f"   📝 Unavailable: {unavailable}")
        logger.info(f"   ⚡ Average per video: {total_time / len(video_ids):.1f}s")
        
        return processed_results
    
    async def fetch_transcripts_from_videos(
        self,
        videos: List[YouTubeVideoMetadata],
        languages: List[str] = None
    ) -> List[TranscriptResult]:
        """
        Fetch transcripts for a list of video metadata objects.
        
        Args:
            videos: List of YouTube video metadata
            languages: Preferred language codes
            
        Returns:
            List[TranscriptResult]: Results for all videos
        """
        video_ids = [video.video_id for video in videos]
        return await self.bulk_fetch_transcripts(video_ids, languages)
    
    async def get_processing_status(self) -> Dict[str, Any]:
        """
        Get current processing status and statistics.
        
        Returns:
            Dict[str, Any]: Processing statistics
        """
        runtime = datetime.now() - self.session_stats['start_time']
        total_processed = (
            self.session_stats['transcripts_fetched'] + 
            self.session_stats['transcripts_failed'] + 
            self.session_stats['transcripts_unavailable']
        )
        
        return {
            'session_stats': self.session_stats.copy(),
            'runtime_minutes': runtime.total_seconds() / 60,
            'total_videos_processed': total_processed,
            'success_rate': (
                self.session_stats['transcripts_fetched'] / max(1, total_processed) * 100
            ),
            'average_fetch_time_seconds': (
                self.session_stats['total_fetch_time'] / 
                max(1, self.session_stats['transcripts_fetched'])
            ),
            'transcripts_per_minute': (
                self.session_stats['transcripts_fetched'] / 
                max(1, runtime.total_seconds() / 60)
            ),
            'proxy_enabled': self.proxy_config is not None
        }
    
    async def cleanup(self):
        """Clean up resources and log final statistics."""
        status = await self.get_processing_status()
        
        logger.info("🏁 Transcript fetcher session completed:")
        logger.info(f"   📊 Transcripts fetched: {status['session_stats']['transcripts_fetched']}")
        logger.info(f"   ❌ Transcripts failed: {status['session_stats']['transcripts_failed']}")
        logger.info(f"   📝 Transcripts unavailable: {status['session_stats']['transcripts_unavailable']}")
        logger.info(f"   🔄 Retries performed: {status['session_stats']['retries_performed']}")
        logger.info(f"   🚫 IP blocks encountered: {status['session_stats']['ip_blocks_encountered']}")
        logger.info(f"   📈 Success rate: {status['success_rate']:.1f}%")
        logger.info(f"   ⏱️  Runtime: {status['runtime_minutes']:.1f} minutes")
        logger.info(f"   ⚡ Average fetch time: {status['average_fetch_time_seconds']:.1f}s")
        
        # Shutdown executor
        self.executor.shutdown(wait=True)
        logger.info("✅ ThreadPoolExecutor shutdown completed")


# Convenience functions for simple use cases
async def fetch_single_transcript(
    video_id: str,
    languages: List[str] = None,
    use_proxy: bool = True
) -> TranscriptResult:
    """
    Convenience function to fetch a single transcript.
    
    Args:
        video_id: YouTube video ID
        languages: Preferred language codes
        use_proxy: Whether to use Webshare proxy
        
    Returns:
        TranscriptResult: Transcript fetch result
    """
    fetcher = TranscriptFetcher(max_concurrent=1)
    if not use_proxy:
        fetcher.proxy_config = None
    
    try:
        result = await fetcher.fetch_transcript(video_id, languages)
        return result
    finally:
        await fetcher.cleanup()


async def bulk_fetch_with_retry(
    video_ids: List[str],
    languages: List[str] = None,
    max_concurrent: int = 5,
    retry_failed: bool = True
) -> Tuple[List[TranscriptResult], List[TranscriptResult]]:
    """
    Convenience function for bulk transcript fetching with retry logic.
    
    Args:
        video_ids: List of YouTube video IDs
        languages: Preferred language codes
        max_concurrent: Maximum concurrent fetches
        retry_failed: Whether to retry failed transcripts
        
    Returns:
        Tuple[List[TranscriptResult], List[TranscriptResult]]: (successful, failed) results
    """
    fetcher = TranscriptFetcher(max_concurrent=max_concurrent)
    
    try:
        logger.info(f"🚀 Starting bulk fetch with retry for {len(video_ids)} videos")
        
        # First pass
        results = await fetcher.bulk_fetch_transcripts(video_ids, languages)
        
        # Separate results
        successful = [r for r in results if r.status == 'success']
        failed = [r for r in results if r.status == 'error' and r.retryable]
        permanently_failed = [r for r in results if r.status == 'error' and not r.retryable]
        unavailable = [r for r in results if r.status == 'no_transcript']
        
        # Retry failed if requested
        if retry_failed and failed:
            logger.info(f"🔄 Retrying {len(failed)} failed transcripts")
            
            # Wait a bit before retry
            await asyncio.sleep(2)
            
            retry_video_ids = [r.video_id for r in failed]
            retry_results = await fetcher.bulk_fetch_transcripts(retry_video_ids, languages)
            
            # Update results
            retry_successful = [r for r in retry_results if r.status == 'success']
            retry_failed = [r for r in retry_results if r.status != 'success']
            
            successful.extend(retry_successful)
            permanently_failed.extend(retry_failed)
            
            logger.info(f"✅ Retry completed: {len(retry_successful)} additional successes")
        
        all_failed = permanently_failed + unavailable + failed
        
        return successful, all_failed
        
    finally:
        await fetcher.cleanup()