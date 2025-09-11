"""Comprehensive error handling patterns for YouTube data processor

Provides:
- Custom exception classes for different error types
- Exponential backoff retry decorators
- API-specific error handling utilities
- Graceful degradation patterns
"""

import asyncio
import functools
import logging
import random
import time
from typing import Any, Callable, Optional, Type, Union, Dict, List
from enum import Enum


logger = logging.getLogger(__name__)


class ErrorSeverity(str, Enum):
    """Error severity levels"""
    LOW = "low"          # Recoverable, can continue
    MEDIUM = "medium"    # Should retry, may need intervention
    HIGH = "high"        # Requires immediate attention
    CRITICAL = "critical"  # System failure, stop processing


class ProcessingError(Exception):
    """Base exception for processing pipeline errors"""
    
    def __init__(
        self,
        message: str,
        error_code: Optional[str] = None,
        severity: ErrorSeverity = ErrorSeverity.MEDIUM,
        retryable: bool = True,
        context: Optional[Dict[str, Any]] = None
    ):
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.severity = severity
        self.retryable = retryable
        self.context = context or {}
        self.timestamp = time.time()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert error to dictionary for logging/storage"""
        return {
            "error_type": self.__class__.__name__,
            "message": self.message,
            "error_code": self.error_code,
            "severity": self.severity.value,
            "retryable": self.retryable,
            "context": self.context,
            "timestamp": self.timestamp
        }


class YouTubeAPIError(ProcessingError):
    """YouTube API specific errors"""
    
    def __init__(
        self,
        message: str,
        status_code: Optional[int] = None,
        reason: Optional[str] = None,
        **kwargs
    ):
        super().__init__(message, **kwargs)
        self.status_code = status_code
        self.reason = reason
    
    @classmethod
    def from_http_error(cls, http_error) -> "YouTubeAPIError":
        """Create YouTubeAPIError from HTTP error"""
        try:
            status_code = http_error.resp.status
            reason = getattr(http_error, 'error_details', [{}])[0].get('reason', 'unknown')
            
            # Determine if error is retryable
            retryable = status_code in [429, 500, 502, 503, 504]
            
            # Determine severity
            if status_code == 403 and reason == 'quotaExceeded':
                severity = ErrorSeverity.HIGH
            elif status_code in [500, 502, 503, 504]:
                severity = ErrorSeverity.MEDIUM
            elif status_code == 429:
                severity = ErrorSeverity.LOW
            else:
                severity = ErrorSeverity.HIGH
            
            return cls(
                message=f"YouTube API error: {status_code} - {reason}",
                status_code=status_code,
                reason=reason,
                error_code=f"YOUTUBE_API_{status_code}",
                severity=severity,
                retryable=retryable
            )
        except Exception:
            return cls(
                message=f"YouTube API error: {str(http_error)}",
                error_code="YOUTUBE_API_UNKNOWN",
                severity=ErrorSeverity.MEDIUM
            )


class QuotaExhaustedError(YouTubeAPIError):
    """Specific error for API quota exhaustion"""
    
    def __init__(self, daily_limit: int = 10000, **kwargs):
        super().__init__(
            message=f"YouTube API quota exhausted (daily limit: {daily_limit})",
            status_code=403,
            reason="quotaExceeded",
            error_code="QUOTA_EXHAUSTED",
            severity=ErrorSeverity.HIGH,
            retryable=False,
            **kwargs
        )
        self.daily_limit = daily_limit


class TranscriptError(ProcessingError):
    """Transcript-related errors"""
    
    def __init__(self, video_id: str, reason: str, **kwargs):
        super().__init__(
            message=f"Transcript error for video {video_id}: {reason}",
            context={"video_id": video_id, "reason": reason},
            **kwargs
        )
        self.video_id = video_id
        self.reason = reason


class AIProcessingError(ProcessingError):
    """AI processing pipeline errors"""
    
    def __init__(
        self,
        message: str,
        stage: Optional[str] = None,
        model_used: Optional[str] = None,
        **kwargs
    ):
        context = kwargs.get('context', {})
        if stage:
            context['stage'] = stage
        if model_used:
            context['model_used'] = model_used
        
        super().__init__(
            message=message,
            context=context,
            **kwargs
        )
        self.stage = stage
        self.model_used = model_used


class DatabaseError(ProcessingError):
    """Database operation errors"""
    
    def __init__(
        self,
        message: str,
        operation: Optional[str] = None,
        table: Optional[str] = None,
        **kwargs
    ):
        context = kwargs.get('context', {})
        if operation:
            context['operation'] = operation
        if table:
            context['table'] = table
        
        super().__init__(
            message=message,
            error_code="DATABASE_ERROR",
            context=context,
            **kwargs
        )
        self.operation = operation
        self.table = table


class SearchError(ProcessingError):
    """Search system errors"""
    
    def __init__(
        self,
        message: str,
        query: Optional[str] = None,
        search_type: Optional[str] = None,
        **kwargs
    ):
        context = kwargs.get('context', {})
        if query:
            context['query'] = query
        if search_type:
            context['search_type'] = search_type
        
        super().__init__(
            message=message,
            error_code="SEARCH_ERROR",
            context=context,
            **kwargs
        )
        self.query = query
        self.search_type = search_type


# Retry Decorators

def exponential_backoff_retry(
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    jitter: bool = True,
    retry_on: Optional[Union[Type[Exception], tuple]] = None
):
    """Exponential backoff retry decorator
    
    Args:
        max_retries: Maximum number of retry attempts
        base_delay: Initial delay in seconds
        max_delay: Maximum delay between retries
        jitter: Whether to add random jitter to delay
        retry_on: Exception types to retry on (None = all exceptions)
    """
    if retry_on is None:
        retry_on = Exception
    
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs):
            last_exception = None
            
            for attempt in range(max_retries + 1):
                try:
                    if asyncio.iscoroutinefunction(func):
                        return await func(*args, **kwargs)
                    else:
                        return func(*args, **kwargs)
                        
                except retry_on as e:
                    last_exception = e
                    
                    if attempt == max_retries:
                        logger.error(
                            f"❌ {func.__name__} failed after {max_retries} retries: {e}"
                        )
                        break
                    
                    # Calculate delay with exponential backoff
                    delay = min(base_delay * (2 ** attempt), max_delay)
                    
                    # Add jitter to prevent thundering herd
                    if jitter:
                        delay += random.uniform(0, delay * 0.1)
                    
                    logger.warning(
                        f"🟡 {func.__name__} failed (attempt {attempt + 1}), "
                        f"retrying in {delay:.2f}s: {e}"
                    )
                    
                    await asyncio.sleep(delay)
                
                except Exception as e:
                    # Non-retryable exception
                    logger.error(f"❌ {func.__name__} failed with non-retryable error: {e}")
                    raise
            
            # Re-raise the last exception if all retries failed
            if last_exception:
                raise last_exception
        
        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs):
            last_exception = None
            
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                        
                except retry_on as e:
                    last_exception = e
                    
                    if attempt == max_retries:
                        logger.error(
                            f"❌ {func.__name__} failed after {max_retries} retries: {e}"
                        )
                        break
                    
                    # Calculate delay with exponential backoff
                    delay = min(base_delay * (2 ** attempt), max_delay)
                    
                    # Add jitter to prevent thundering herd
                    if jitter:
                        delay += random.uniform(0, delay * 0.1)
                    
                    logger.warning(
                        f"🟡 {func.__name__} failed (attempt {attempt + 1}), "
                        f"retrying in {delay:.2f}s: {e}"
                    )
                    
                    time.sleep(delay)
                
                except Exception as e:
                    # Non-retryable exception
                    logger.error(f"❌ {func.__name__} failed with non-retryable error: {e}")
                    raise
            
            # Re-raise the last exception if all retries failed
            if last_exception:
                raise last_exception
        
        # Return appropriate wrapper based on function type
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        else:
            return sync_wrapper
    
    return decorator


def safe_api_call(
    fallback_value: Any = None,
    log_errors: bool = True,
    reraise_on: Optional[Union[Type[Exception], tuple]] = None
):
    """Decorator for safe API calls with fallback values
    
    Args:
        fallback_value: Value to return on error
        log_errors: Whether to log errors
        reraise_on: Exception types to re-raise instead of returning fallback
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs):
            try:
                if asyncio.iscoroutinefunction(func):
                    return await func(*args, **kwargs)
                else:
                    return func(*args, **kwargs)
                    
            except Exception as e:
                if reraise_on and isinstance(e, reraise_on):
                    raise
                
                if log_errors:
                    logger.error(f"❌ {func.__name__} failed, using fallback: {e}")
                
                return fallback_value
        
        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
                    
            except Exception as e:
                if reraise_on and isinstance(e, reraise_on):
                    raise
                
                if log_errors:
                    logger.error(f"❌ {func.__name__} failed, using fallback: {e}")
                
                return fallback_value
        
        # Return appropriate wrapper based on function type
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        else:
            return sync_wrapper
    
    return decorator


# Error Analysis and Reporting

class ErrorTracker:
    """Track and analyze errors for system monitoring"""
    
    def __init__(self):
        self.errors: List[ProcessingError] = []
        self.error_counts: Dict[str, int] = {}
        self.start_time = time.time()
    
    def record_error(self, error: ProcessingError) -> None:
        """Record an error for tracking"""
        self.errors.append(error)
        
        error_type = error.__class__.__name__
        self.error_counts[error_type] = self.error_counts.get(error_type, 0) + 1
        
        logger.error(f"❌ Error recorded: {error.to_dict()}")
    
    def get_error_summary(self) -> Dict[str, Any]:
        """Get summary of recorded errors"""
        runtime = time.time() - self.start_time
        
        return {
            "total_errors": len(self.errors),
            "error_counts": self.error_counts,
            "runtime_seconds": runtime,
            "error_rate": len(self.errors) / runtime if runtime > 0 else 0,
            "severity_breakdown": self._get_severity_breakdown(),
            "retryable_errors": sum(1 for e in self.errors if e.retryable),
            "non_retryable_errors": sum(1 for e in self.errors if not e.retryable)
        }
    
    def _get_severity_breakdown(self) -> Dict[str, int]:
        """Get breakdown of errors by severity"""
        severity_counts = {}
        for error in self.errors:
            severity = error.severity.value
            severity_counts[severity] = severity_counts.get(severity, 0) + 1
        return severity_counts
    
    def get_recent_errors(self, hours: float = 1.0) -> List[ProcessingError]:
        """Get errors from the last N hours"""
        cutoff_time = time.time() - (hours * 3600)
        return [e for e in self.errors if e.timestamp >= cutoff_time]
    
    def should_stop_processing(self) -> bool:
        """Determine if processing should stop based on error patterns"""
        recent_errors = self.get_recent_errors(hours=0.5)
        
        # Stop if too many recent errors
        if len(recent_errors) > 10:
            logger.critical("🚨 Too many recent errors, stopping processing")
            return True
        
        # Stop if too many critical errors
        critical_errors = [e for e in recent_errors if e.severity == ErrorSeverity.CRITICAL]
        if len(critical_errors) > 3:
            logger.critical("🚨 Too many critical errors, stopping processing")
            return True
        
        return False
    
    def clear_old_errors(self, hours: float = 24.0) -> None:
        """Clear errors older than specified hours"""
        cutoff_time = time.time() - (hours * 3600)
        self.errors = [e for e in self.errors if e.timestamp >= cutoff_time]
        
        # Rebuild error counts
        self.error_counts.clear()
        for error in self.errors:
            error_type = error.__class__.__name__
            self.error_counts[error_type] = self.error_counts.get(error_type, 0) + 1


# Global error tracker instance
global_error_tracker = ErrorTracker()


# Utility functions for common error scenarios

def handle_youtube_api_error(error: Exception) -> Optional[YouTubeAPIError]:
    """Convert various YouTube API errors to standardized format"""
    try:
        # Handle googleapiclient HttpError
        if hasattr(error, 'resp') and hasattr(error, 'error_details'):
            return YouTubeAPIError.from_http_error(error)
        
        # Handle other common errors
        error_str = str(error).lower()
        
        if 'quota' in error_str and 'exceeded' in error_str:
            return QuotaExhaustedError()
        
        if 'comments disabled' in error_str:
            return YouTubeAPIError(
                message="Comments disabled for this video",
                reason="commentsDisabled",
                error_code="COMMENTS_DISABLED",
                severity=ErrorSeverity.LOW,
                retryable=False
            )
        
        if 'video not found' in error_str or 'video unavailable' in error_str:
            return YouTubeAPIError(
                message="Video not found or unavailable",
                reason="videoNotFound",
                error_code="VIDEO_NOT_FOUND",
                severity=ErrorSeverity.LOW,
                retryable=False
            )
        
        # Generic YouTube API error
        return YouTubeAPIError(
            message=str(error),
            error_code="YOUTUBE_API_GENERIC",
            severity=ErrorSeverity.MEDIUM
        )
        
    except Exception:
        return YouTubeAPIError(
            message=f"Unhandled YouTube API error: {str(error)}",
            error_code="YOUTUBE_API_UNHANDLED",
            severity=ErrorSeverity.MEDIUM
        )


def handle_transcript_error(error: Exception, video_id: str) -> TranscriptError:
    """Convert transcript errors to standardized format"""
    error_str = str(error).lower()
    
    if 'transcript' in error_str and 'disabled' in error_str:
        return TranscriptError(
            video_id=video_id,
            reason="transcripts_disabled",
            error_code="TRANSCRIPTS_DISABLED",
            severity=ErrorSeverity.LOW,
            retryable=False
        )
    
    if 'no transcript found' in error_str:
        return TranscriptError(
            video_id=video_id,
            reason="no_transcript_available",
            error_code="NO_TRANSCRIPT_FOUND",
            severity=ErrorSeverity.LOW,
            retryable=False
        )
    
    if 'video unavailable' in error_str:
        return TranscriptError(
            video_id=video_id,
            reason="video_unavailable",
            error_code="VIDEO_UNAVAILABLE",
            severity=ErrorSeverity.LOW,
            retryable=False
        )
    
    if 'blocked' in error_str or 'ip' in error_str:
        return TranscriptError(
            video_id=video_id,
            reason="ip_blocked",
            error_code="IP_BLOCKED",
            severity=ErrorSeverity.HIGH,
            retryable=True
        )
    
    # Generic transcript error
    return TranscriptError(
        video_id=video_id,
        reason=str(error),
        error_code="TRANSCRIPT_GENERIC",
        severity=ErrorSeverity.MEDIUM
    )