"""Rate limiting utilities for API calls

Provides:
- Generic rate limiter with token bucket algorithm
- YouTube API quota management with daily limits
- Gemini API rate limiting with per-model limits
- Async-friendly rate limiting with backoff
"""

import asyncio
import time
import logging
from typing import Dict, Optional, Union
from datetime import datetime
from enum import Enum


logger = logging.getLogger(__name__)


class RateLimitStrategy(str, Enum):
    """Rate limiting strategies"""
    TOKEN_BUCKET = "token_bucket"
    SLIDING_WINDOW = "sliding_window"
    FIXED_WINDOW = "fixed_window"


class RateLimiter:
    """Generic rate limiter using token bucket algorithm"""
    
    def __init__(
        self,
        max_requests: int,
        time_window: float = 60.0,
        burst_size: Optional[int] = None
    ):
        """Initialize rate limiter
        
        Args:
            max_requests: Maximum requests per time window
            time_window: Time window in seconds
            burst_size: Maximum burst size (defaults to max_requests)
        """
        self.max_requests = max_requests
        self.time_window = time_window
        self.burst_size = burst_size or max_requests
        
        # Token bucket state
        self.tokens = float(self.burst_size)
        self.last_update = time.time()
        self.lock = asyncio.Lock()
    
    async def acquire(self, tokens: int = 1) -> bool:
        """Acquire tokens from the bucket
        
        Args:
            tokens: Number of tokens to acquire
            
        Returns:
            True if tokens were acquired, False if rate limited
        """
        async with self.lock:
            now = time.time()
            
            # Add tokens based on elapsed time
            elapsed = now - self.last_update
            self.tokens = min(
                self.burst_size,
                self.tokens + (elapsed * self.max_requests / self.time_window)
            )
            self.last_update = now
            
            # Check if we have enough tokens
            if self.tokens >= tokens:
                self.tokens -= tokens
                return True
            else:
                return False
    
    async def wait_for_capacity(self, tokens: int = 1) -> None:
        """Wait until capacity is available
        
        Args:
            tokens: Number of tokens needed
        """
        while not await self.acquire(tokens):
            # Calculate wait time for next token
            wait_time = self.time_window / self.max_requests
            await asyncio.sleep(wait_time)
    
    def get_available_tokens(self) -> int:
        """Get current number of available tokens"""
        now = time.time()
        elapsed = now - self.last_update
        current_tokens = min(
            self.burst_size,
            self.tokens + (elapsed * self.max_requests / self.time_window)
        )
        return int(current_tokens)
    
    def reset(self) -> None:
        """Reset the rate limiter"""
        self.tokens = float(self.burst_size)
        self.last_update = time.time()


class YouTubeQuotaManager:
    """YouTube API quota management with daily limits"""
    
    def __init__(self, daily_quota: int = 10000):
        """Initialize quota manager
        
        Args:
            daily_quota: Daily API quota limit
        """
        self.daily_quota = daily_quota
        self.quota_used = 0
        self.quota_date = datetime.now().date()
        self.lock = asyncio.Lock()
        
        # API operation costs (units per request)
        self.operation_costs = {
            'channels_list': 1,
            'videos_list': 1,
            'commentThreads_list': 1,
            'playlistItems_list': 1,
            'search_list': 100,  # Very expensive!
            'comments_list': 1
        }
        
        logger.info(f"✅ YouTube quota manager initialized with {daily_quota} daily quota")
    
    async def check_quota(self, operation: str, count: int = 1) -> bool:
        """Check if operation is within quota limits
        
        Args:
            operation: API operation name
            count: Number of operations
            
        Returns:
            True if within quota, False if would exceed
        """
        async with self.lock:
            self._reset_quota_if_new_day()
            
            cost = self.operation_costs.get(operation, 1) * count
            return (self.quota_used + cost) <= self.daily_quota
    
    async def use_quota(self, operation: str, count: int = 1) -> bool:
        """Use quota for an operation
        
        Args:
            operation: API operation name
            count: Number of operations
            
        Returns:
            True if quota was used, False if would exceed limit
        """
        async with self.lock:
            self._reset_quota_if_new_day()
            
            cost = self.operation_costs.get(operation, 1) * count
            
            if (self.quota_used + cost) <= self.daily_quota:
                self.quota_used += cost
                
                remaining = self.daily_quota - self.quota_used
                if remaining < 1000:  # Warn when quota is low
                    logger.warning(
                        f"🟡 YouTube quota running low: {remaining} units remaining"
                    )
                
                logger.debug(f"📊 Used {cost} quota units for {operation} ({count}x)")
                return True
            else:
                logger.error(
                    f"❌ YouTube quota exceeded: need {cost}, have {self.daily_quota - self.quota_used}"
                )
                return False
    
    def _reset_quota_if_new_day(self) -> None:
        """Reset quota usage if it's a new day"""
        current_date = datetime.now().date()
        if current_date > self.quota_date:
            logger.info(f"🔄 Resetting YouTube quota for new day: {current_date}")
            self.quota_used = 0
            self.quota_date = current_date
    
    def get_quota_status(self) -> Dict[str, Union[int, float, str]]:
        """Get current quota status
        
        Returns:
            Dict with quota information
        """
        self._reset_quota_if_new_day()
        
        return {
            'daily_quota': self.daily_quota,
            'quota_used': self.quota_used,
            'quota_remaining': self.daily_quota - self.quota_used,
            'usage_percentage': (self.quota_used / self.daily_quota) * 100,
            'quota_date': str(self.quota_date),
            'operations_remaining': self._estimate_operations_remaining()
        }
    
    def _estimate_operations_remaining(self) -> Dict[str, int]:
        """Estimate remaining operations for each API type"""
        remaining_quota = self.daily_quota - self.quota_used
        
        return {
            operation: remaining_quota // cost
            for operation, cost in self.operation_costs.items()
            if cost <= remaining_quota
        }


class GeminiRateLimiter:
    """Rate limiter for Gemini API with model-specific limits"""
    
    def __init__(self):
        """Initialize Gemini rate limiter with model-specific limits"""
        
        # Rate limits from gemini_rate_limits.md (Tier 1) - Using 80% thresholds
        self.model_limits = {
            'gemini-2.5-pro': {
                'rpm': int(150 * 0.8),      # 80% of 150 RPM = 120 RPM
                'tpm': int(2000000 * 0.8),  # 80% of 2M TPM = 1.6M TPM
                'rpd': int(10000 * 0.8)     # 80% of 10K RPD = 8K RPD
            },
            'gemini-2.5-flash': {
                'rpm': int(1000 * 0.8),     # 80% of 1K RPM = 800 RPM
                'tpm': int(1000000 * 0.8),  # 80% of 1M TPM = 800K TPM
                'rpd': int(10000 * 0.8)     # 80% of 10K RPD = 8K RPD
            },
            'gemini-2.5-flash-lite': {
                'rpm': int(4000 * 0.8),     # 80% of 4K RPM = 3.2K RPM
                'tpm': int(4000000 * 0.8),  # 80% of 4M TPM = 3.2M TPM
                'rpd': None  # No published limit
            },
            'gemini-embedding-001': {
                'rpm': int(3000 * 0.8),     # 80% of 3K RPM = 2.4K RPM
                'tpm': int(1000000 * 0.8),  # 80% of 1M TPM = 800K TPM
                'rpd': None  # No published limit
            }
        }
        
        # Create rate limiters for each model
        self.request_limiters: Dict[str, RateLimiter] = {}
        self.token_limiters: Dict[str, RateLimiter] = {}
        
        for model, limits in self.model_limits.items():
            self.request_limiters[model] = RateLimiter(
                max_requests=limits['rpm'],
                time_window=60.0
            )
            
            if limits['tpm']:
                self.token_limiters[model] = RateLimiter(
                    max_requests=limits['tpm'],
                    time_window=60.0
                )
        
        logger.info("✅ Gemini rate limiter initialized for all models")
    
    async def acquire_request_slot(self, model: str, estimated_tokens: int = 1000) -> bool:
        """Acquire a request slot for a model
        
        Args:
            model: Gemini model name
            estimated_tokens: Estimated token count for the request
            
        Returns:
            True if slot acquired, False if rate limited
        """
        if model not in self.request_limiters:
            logger.warning(f"🟡 Unknown model {model}, using default limits")
            model = 'gemini-2.5-flash'  # Fallback to most common model
        
        # Check request rate limit
        request_limiter = self.request_limiters[model]
        if not await request_limiter.acquire():
            logger.warning(f"🟡 Request rate limit hit for {model}")
            return False
        
        # Check token rate limit if applicable
        if model in self.token_limiters:
            token_limiter = self.token_limiters[model]
            if not await token_limiter.acquire(estimated_tokens):
                logger.warning(f"🟡 Token rate limit hit for {model}")
                # Give back the request slot since we couldn't get tokens
                request_limiter.tokens += 1
                return False
        
        logger.debug(f"📊 Acquired rate limit slot for {model} ({estimated_tokens} tokens)")
        return True
    
    async def wait_for_capacity(self, model: str, estimated_tokens: int = 1000) -> None:
        """Wait until capacity is available for a request
        
        Args:
            model: Gemini model name
            estimated_tokens: Estimated token count for the request
        """
        while not await self.acquire_request_slot(model, estimated_tokens):
            # Wait a bit before retrying
            await asyncio.sleep(1.0)
    
    def get_model_status(self, model: str) -> Dict[str, Union[int, float]]:
        """Get rate limit status for a model
        
        Args:
            model: Gemini model name
            
        Returns:
            Dict with rate limit status
        """
        if model not in self.request_limiters:
            return {'error': f'Unknown model: {model}'}
        
        request_limiter = self.request_limiters[model]
        available_requests = request_limiter.get_available_tokens()
        
        status = {
            'available_requests': available_requests,
            'max_requests_per_minute': self.model_limits[model]['rpm']
        }
        
        if model in self.token_limiters:
            token_limiter = self.token_limiters[model]
            status.update({
                'available_tokens': token_limiter.get_available_tokens(),
                'max_tokens_per_minute': self.model_limits[model]['tpm']
            })
        
        return status
    
    def get_all_model_status(self) -> Dict[str, Dict[str, Union[int, float]]]:
        """Get rate limit status for all models
        
        Returns:
            Dict mapping model names to their status
        """
        return {
            model: self.get_model_status(model)
            for model in self.model_limits.keys()
        }


class AdaptiveRateLimiter:
    """Adaptive rate limiter that adjusts based on success/failure rates"""
    
    def __init__(
        self,
        initial_rate: int,
        min_rate: int = 1,
        max_rate: int = 1000,
        adjustment_factor: float = 0.1
    ):
        """Initialize adaptive rate limiter
        
        Args:
            initial_rate: Initial requests per minute
            min_rate: Minimum requests per minute
            max_rate: Maximum requests per minute
            adjustment_factor: How much to adjust rate on success/failure
        """
        self.min_rate = min_rate
        self.max_rate = max_rate
        self.adjustment_factor = adjustment_factor
        self.current_rate = initial_rate
        
        self.rate_limiter = RateLimiter(initial_rate, 60.0)
        
        # Success/failure tracking
        self.success_count = 0
        self.failure_count = 0
        self.last_adjustment = time.time()
        self.adjustment_interval = 60.0  # Adjust every minute
        
        logger.info(f"✅ Adaptive rate limiter initialized at {initial_rate} RPM")
    
    async def acquire(self) -> bool:
        """Acquire rate limit slot"""
        self._maybe_adjust_rate()
        return await self.rate_limiter.acquire()
    
    async def wait_for_capacity(self) -> None:
        """Wait until capacity is available"""
        await self.rate_limiter.wait_for_capacity()
    
    def record_success(self) -> None:
        """Record a successful operation"""
        self.success_count += 1
    
    def record_failure(self) -> None:
        """Record a failed operation (e.g., rate limit hit)"""
        self.failure_count += 1
    
    def _maybe_adjust_rate(self) -> None:
        """Adjust rate based on recent success/failure ratio"""
        now = time.time()
        if now - self.last_adjustment < self.adjustment_interval:
            return
        
        total_requests = self.success_count + self.failure_count
        if total_requests == 0:
            return
        
        success_rate = self.success_count / total_requests
        
        # Adjust rate based on success rate
        if success_rate > 0.95:  # Very successful, try to increase rate
            new_rate = min(
                self.max_rate,
                int(self.current_rate * (1 + self.adjustment_factor))
            )
        elif success_rate < 0.8:  # Too many failures, decrease rate
            new_rate = max(
                self.min_rate,
                int(self.current_rate * (1 - self.adjustment_factor))
            )
        else:
            new_rate = self.current_rate  # Keep current rate
        
        if new_rate != self.current_rate:
            logger.info(
                f"🔄 Adjusting rate limit: {self.current_rate} -> {new_rate} RPM "
                f"(success rate: {success_rate:.2%})"
            )
            self.current_rate = new_rate
            self.rate_limiter = RateLimiter(new_rate, 60.0)
        
        # Reset counters
        self.success_count = 0
        self.failure_count = 0
        self.last_adjustment = now
    
    def get_status(self) -> Dict[str, Union[int, float]]:
        """Get current rate limiter status"""
        return {
            'current_rate': self.current_rate,
            'available_tokens': self.rate_limiter.get_available_tokens(),
            'success_count': self.success_count,
            'failure_count': self.failure_count,
            'total_requests': self.success_count + self.failure_count
        }