"""
Centralized configuration management for YouTube Data Processor.

Loads configuration from YAML files with environment variable substitution
and provides type-safe access to all configuration options.
"""

import os
import re
import yaml
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
from pydantic import BaseModel, Field, validator
from datetime import datetime

# Configuration Models

class APIKeysConfig(BaseModel):
    """API keys configuration"""
    youtube_api_key: str = Field(..., min_length=32, description="YouTube Data API v3 key")
    gemini_api_key: str = Field(..., min_length=32, description="Google Gemini API key")

class YouTubeConfig(BaseModel):
    """YouTube data collection configuration"""
    channels: List[str] = Field(..., min_items=1, description="List of YouTube channel IDs")
    max_videos_per_channel: Optional[int] = Field(None, ge=1, description="Max videos per channel (null = no limit)")
    max_comments_per_video: Optional[int] = Field(None, ge=0, description="Max comments per video (null = no limit)")
    requests_per_minute: int = Field(100, ge=1, le=1000)
    max_retries: int = Field(3, ge=0, le=10)
    retry_delay_seconds: float = Field(1.0, ge=0.1, le=60.0)
    
    @validator('channels')
    def validate_channel_ids(cls, v):
        """Validate YouTube channel ID format"""
        for channel_id in v:
            if not (channel_id.startswith('UC') and len(channel_id) == 24):
                raise ValueError(f"Invalid YouTube channel ID format: {channel_id}")
        return v

class AIProcessingConfig(BaseModel):
    """AI processing configuration"""
    stage_1_model: str = Field("gemini-2.5-flash")
    stage_2_model: str = Field("gemini-2.5-pro") 
    embedding_model: str = Field("gemini-embedding-001")
    max_concurrent_processing: int = Field(10, ge=1, le=50)
    max_input_tokens: int = Field(1048576, ge=1000, le=2000000)  # 1M tokens
    max_output_tokens: int = Field(65536, ge=500, le=100000)     # 64K tokens
    max_retries: int = Field(3, ge=0, le=10)
    retry_delay_seconds: float = Field(1.0, ge=0.1, le=60.0)
    exponential_backoff: bool = Field(True)
    enable_rate_limiting: bool = Field(True)
    rate_limit_threshold: float = Field(0.8, ge=0.5, le=1.0, description="Back off at this % of API limits")
    temperature: float = Field(0.3, ge=0.0, le=2.0)
    top_p: float = Field(0.9, ge=0.0, le=1.0)
    top_k: int = Field(40, ge=1, le=100)
    safety_threshold: str = Field("BLOCK_MEDIUM_AND_ABOVE")

class SearchConfig(BaseModel):
    """Search configuration"""
    default_text_weight: float = Field(0.7, ge=0.0, le=1.0)
    default_semantic_weight: float = Field(0.3, ge=0.0, le=1.0)
    default_limit: int = Field(20, ge=1, le=1000)
    max_limit: int = Field(100, ge=1, le=1000)
    similarity_threshold: float = Field(0.7, ge=0.0, le=1.0)
    confidence_threshold: float = Field(0.6, ge=0.0, le=1.0)
    
    @validator('default_text_weight', 'default_semantic_weight')
    def validate_weights_sum(cls, v, values):
        """Ensure search weights sum to approximately 1.0"""
        if 'default_text_weight' in values:
            total = v + values['default_text_weight']
            if abs(total - 1.0) > 0.01:  # Allow small floating point errors
                raise ValueError(f"Search weights must sum to 1.0, got {total}")
        return v

class DatabaseConfig(BaseModel):
    """Database configuration"""
    path: str = Field("youtube_data.db")
    pool_size: int = Field(5, ge=1, le=100)
    connection_timeout_seconds: int = Field(30, ge=5, le=300)
    enable_foreign_keys: bool = Field(True)
    enable_wal_mode: bool = Field(True)
    enable_vector_search: bool = Field(True)
    vector_dimension: int = Field(768, ge=128, le=4096)

class TranscriptConfig(BaseModel):
    """Transcript fetching configuration"""
    # Webshare Proxy Configuration (username/password auth)
    enable_proxy_rotation: bool = Field(True)
    webshare_username: Optional[str] = Field(None, description="Webshare proxy service username")
    webshare_password: Optional[str] = Field(None, description="Webshare proxy service password")
    max_concurrent_fetches: int = Field(500, ge=1, le=500, description="Webshare supports up to 500 concurrent requests")
    max_proxy_retries: int = Field(3, ge=0, le=10)
    proxy_timeout_seconds: int = Field(10, ge=1, le=60)
    enable_transcript_rate_limiting: bool = Field(False, description="Disable rate limiting for transcript collection")
    
    # Language and processing settings
    preferred_languages: List[str] = Field(["en", "en-US", "en-GB"])
    accept_auto_generated: bool = Field(True)
    request_timeout_seconds: int = Field(30, ge=5, le=120)
    batch_size_transcripts: int = Field(50, ge=1, le=100, description="Process transcripts in batches")

class LoggingConfig(BaseModel):
    """Logging configuration"""
    level: str = Field("INFO")
    file_path: Optional[str] = Field("youtube_processor.log")
    max_file_size_mb: int = Field(50, ge=1, le=1000)
    backup_count: int = Field(5, ge=0, le=100)
    enable_console: bool = Field(True)
    console_level: str = Field("INFO")
    enable_rich_formatting: bool = Field(True)
    show_timestamp: bool = Field(True)
    show_level: bool = Field(True)
    
    @validator('level', 'console_level')
    def validate_log_levels(cls, v):
        """Validate log level values"""
        valid_levels = ['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL']
        if v.upper() not in valid_levels:
            raise ValueError(f"Invalid log level: {v}. Must be one of {valid_levels}")
        return v.upper()

class PipelineConfig(BaseModel):
    """Processing pipeline configuration"""
    enable_resume: bool = Field(True)
    checkpoint_interval_minutes: int = Field(5, ge=1, le=60)
    shutdown_timeout_seconds: int = Field(300, ge=30, le=3600)
    progress_report_interval_minutes: int = Field(10, ge=1, le=120)
    enable_statistics_logging: bool = Field(True)

class PerformanceConfig(BaseModel):
    """Performance tuning configuration"""
    max_memory_usage_gb: float = Field(4.0, ge=0.5, le=64.0)
    garbage_collection_threshold: int = Field(1000, ge=100, le=10000)
    io_buffer_size_kb: int = Field(64, ge=4, le=1024)
    max_open_files: int = Field(1000, ge=100, le=10000)
    batch_size_videos: int = Field(10, ge=1, le=100)
    batch_size_comments: int = Field(100, ge=10, le=1000)
    batch_size_insights: int = Field(50, ge=10, le=500)

class DevelopmentConfig(BaseModel):
    """Development and debugging configuration"""
    enable_debug_logging: bool = Field(False)
    save_raw_api_responses: bool = Field(False)
    validate_all_models: bool = Field(True)
    mock_api_calls: bool = Field(False)
    use_sample_data: bool = Field(False)
    enable_profiling: bool = Field(False)
    profile_output_path: str = Field("performance_profile.prof")

class GeminiPromptsConfig(BaseModel):
    """Gemini AI prompt templates"""
    stage1_prompt_template: str = Field(..., description="Stage 1 topic extraction prompt")
    stage2_prompt_template: str = Field(..., description="Stage 2 insight atomization prompt")
    retry_prompt_template: str = Field(..., description="Error correction prompt")

class AdvancedConfig(BaseModel):
    """Advanced features configuration"""
    enable_experimental_features: bool = Field(False)
    custom_prompt_directory: str = Field("prompts/")
    enable_external_prompts: bool = Field(False, description="Use external prompt files instead of config")
    enable_plugins: bool = Field(False)
    plugin_directory: str = Field("plugins/")

class AppConfig(BaseModel):
    """Complete application configuration"""
    api_keys: APIKeysConfig
    youtube: YouTubeConfig
    ai_processing: AIProcessingConfig
    search: SearchConfig
    database: DatabaseConfig
    transcripts: TranscriptConfig
    logging: LoggingConfig
    pipeline: PipelineConfig
    performance: PerformanceConfig
    development: DevelopmentConfig
    gemini_prompts: GeminiPromptsConfig
    advanced: AdvancedConfig
    
    class Config:
        extra = "forbid"  # Prevent unknown configuration keys

# Configuration Loader

class ConfigLoader:
    """Load and validate configuration from YAML files with environment variable substitution"""
    
    @staticmethod
    def substitute_env_vars(text: str) -> str:
        """Replace ${VAR_NAME} patterns with environment variables"""
        pattern = re.compile(r'\$\{([^}]+)\}')
        
        def replacer(match):
            var_name = match.group(1)
            env_value = os.getenv(var_name)
            if env_value is None:
                raise ValueError(f"Environment variable '{var_name}' not set")
            return env_value
        
        return pattern.sub(replacer, text)
    
    @staticmethod
    def load_yaml_with_env(file_path: Union[str, Path]) -> Dict[str, Any]:
        """Load YAML file with environment variable substitution"""
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {file_path}")
        
        # Read file content
        content = file_path.read_text(encoding='utf-8')
        
        # Substitute environment variables
        content = ConfigLoader.substitute_env_vars(content)
        
        # Parse YAML
        try:
            return yaml.safe_load(content)
        except yaml.YAMLError as e:
            raise ValueError(f"Invalid YAML in configuration file: {e}")
    
    @staticmethod
    def load_config(config_path: Optional[Union[str, Path]] = None) -> AppConfig:
        """
        Load configuration from YAML file.
        
        Args:
            config_path: Path to configuration file (defaults to config.yaml)
            
        Returns:
            AppConfig: Validated configuration object
        """
        if config_path is None:
            # Look for config.yaml in project root
            project_root = Path(__file__).parent.parent
            config_path = project_root / "config.yaml"
        
        # Load and validate configuration
        config_data = ConfigLoader.load_yaml_with_env(config_path)
        
        try:
            return AppConfig(**config_data)
        except Exception as e:
            raise ValueError(f"Configuration validation failed: {e}")

# Global configuration instance
_config: Optional[AppConfig] = None

def get_config() -> AppConfig:
    """Get the global configuration instance"""
    global _config
    if _config is None:
        _config = ConfigLoader.load_config()
    return _config

def reload_config(config_path: Optional[Union[str, Path]] = None) -> AppConfig:
    """Reload configuration from file"""
    global _config
    _config = ConfigLoader.load_config(config_path)
    return _config

# Convenience functions for accessing specific config sections

def get_api_keys() -> APIKeysConfig:
    """Get API keys configuration"""
    return get_config().api_keys

def get_youtube_config() -> YouTubeConfig:
    """Get YouTube configuration"""
    return get_config().youtube

def get_ai_config() -> AIProcessingConfig:
    """Get AI processing configuration"""
    return get_config().ai_processing

def get_search_config() -> SearchConfig:
    """Get search configuration"""
    return get_config().search

def get_database_config() -> DatabaseConfig:
    """Get database configuration"""
    return get_config().database

def get_logging_config() -> LoggingConfig:
    """Get logging configuration"""
    return get_config().logging

# Example usage:
if __name__ == "__main__":
    # Test configuration loading
    try:
        config = get_config()
        print("✅ Configuration loaded successfully!")
        print(f"   📺 Channels configured: {len(config.youtube.channels)}")
        print(f"   🤖 AI model: {config.ai_processing.stage_1_model}")
        print(f"   🗄️  Database: {config.database.path}")
    except Exception as e:
        print(f"❌ Configuration loading failed: {e}")