"""
Helper utilities for the RAG API and pipeline.

This module provides utilities for:
- File validation and upload (`FileUtils`).
- Generating and persisting vector embeddings to ChromaDB (`EmbeddingUtils`).
- Initializing ChromaDB connections (`init_chroma`).
- Streaming chat responses using LlamaIndex + Ollama (`generate_response`).
"""
import json
import os
import platform
import time
import traceback
import hashlib
from typing import List, Optional, Tuple
from pathlib import Path
from retry import retry
import chromadb
import redis
import torch
from fastapi import UploadFile
from fastapi.responses import JSONResponse, StreamingResponse

# --- LOCAL IMPORTS ---
# REPLACED: llama_index.embeddings.huggingface -> llama_index.embeddings.ollama
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.core.schema import Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core import Settings, VectorStoreIndex, StorageContext
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.vector_stores.chroma import ChromaVectorStore

# Your local modules
from src.models import LLMClient
from src.prompts import DEFAULT_SYSTEM_PROMPT
from src.config import *  # Ensure Config.OLLAMA_BASE_URL is here
from src.loghandler import set_logger, ColorFormatter
from src.exceptions import *

# Initialize logger
API_DIR = Path(__file__).resolve().parent.parent
LOG_FILENAME = str(API_DIR / "logs" / "status_logs.log")
logger = set_logger(
    to_file=True,
    log_file_name=LOG_FILENAME,
    to_console=True,
    custom_formatter=ColorFormatter
)
logger.info(f"Platform: {platform.platform() or 'unknown'}")

# --- CONSTANTS ---
# We force the local embedding model
DEFAULT_EMBED_MODEL = "nomic-embed-text" 
DEFAULT_TEMPERATURE = 0.1

# Initialize Redis pool (Optional)
redis_pool = None
if USE_REDIS_MEMORY and REDIS_URL:
    try:
        redis_pool = redis.ConnectionPool.from_url(REDIS_URL, decode_responses=True)
        logger.info("Redis connection pool initialized.")
    except Exception as e:
        logger.error(f"Failed to initialize Redis pool: {e}")
        redis_pool = None

# Global caches to avoid re-initialization on every request
_embedding_model_cache = None
_index_cache = {}  # Cache by chat_uid
_llm_client_cache = None

# Query response cache - stores (query_hash, chat_uid) -> (response_text, timestamp)
_query_cache = {}  # Format: {(query_hash, chat_uid): (response_text, timestamp)}
_cache_ttl = 3600  # Cache TTL in seconds (1 hour)
_cache_max_size = 1000  # Maximum number of cached queries

# Query response cache - stores (query_hash, chat_uid) -> response
_query_cache = {}  # Format: {(query_hash, chat_uid): (response_text, timestamp)}
_cache_ttl = 3600  # Cache TTL in seconds (1 hour)

def normalize_metadata(metadata: dict) -> dict:
    if not metadata: return {}
    normalized = {}
    for key, value in metadata.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            normalized[key] = value
        else:
            try: normalized[key] = json.dumps(value, ensure_ascii=False)
            except: normalized[key] = str(value)
    return normalized

class FileUtils:
    ALLOWED_FILES: List[str] = ["txt", "csv", "html", "pdf", "json", "docx"]

    def is_allowed_file(self, filename: str) -> bool:
        return "." in filename and filename.rsplit(".", 1)[-1].lower() in self.ALLOWED_FILES

    def run_file_checks(self, files: List[UploadFile]) -> JSONResponse:
        if not files: return JSONResponse(content={"status": "No file found"}, status_code=400)
        for file in files:
            if not self.is_allowed_file(file.filename):
                return JSONResponse(content={"status": "Format not supported"}, status_code=415)
        return JSONResponse(content={"status": "success"}, status_code=200)

    async def upload_files(self, files: List[UploadFile], temp_dir: str) -> JSONResponse:
        self.run_file_checks(files)
        try:
            for file in files:
                filepath = os.path.join(temp_dir, file.filename)
                with open(filepath, "wb") as buffer:
                    buffer.write(await file.read())
            logger.info(f"Uploaded {len(files)} files.")
            return JSONResponse(content={"status": "Uploaded"}, status_code=200)
        except Exception as e:
            raise UploadError(str(e))

@retry(tries=3, delay=1)
def init_chroma(collection_name: str, task: str = "retrieve") -> chromadb.api.models.Collection:
    logger.info(f"Connecting to ChromaDB: {collection_name}")
    logger.info(f"ChromaDB config: host={CHROMADB_HOST}, port={CHROMADB_PORT}, ssl={CHROMADB_SSL}")
    try:
        chroma_client = chromadb.HttpClient(
            host=CHROMADB_HOST, port=CHROMADB_PORT, ssl=CHROMADB_SSL
        )
        return chroma_client.get_or_create_collection(name=collection_name)
    except Exception as e:
        logger.error(f"ChromaDB connection failed: {e}")
        raise ChromaConnectionError(str(e))

class EmbeddingUtils:
    _embed_func = None  # Class-level cache
    
    def __init__(self):
        self.tokenizer = SentenceSplitter()._tokenizer
        self.text_splitter = SentenceSplitter()._split_text
        
        self.embed_model_name = DEFAULT_EMBED_MODEL
        # Use cached embedding model if available
        if EmbeddingUtils._embed_func is None:
            EmbeddingUtils._embed_func = OllamaEmbedding(
                model_name=self.embed_model_name,
                base_url=Config.OLLAMA_BASE_URL,
                ollama_additional_kwargs={"mirostat": 0}
            )
            logger.info(f"Local Embedding model initialized: {self.embed_model_name}")
        self.embed_func = EmbeddingUtils._embed_func

    async def generate_and_store_embeddings(self, chat_uid: str, documents: List[Document]) -> None:
        logger.info(f"Embedding {len(documents)} docs for {chat_uid}")
        try:
            collection_name = f"dsimon-{chat_uid}-embeddings"
            chroma_collection = init_chroma(collection_name, task="create")
            
            # Optimized chunking for faster retrieval
            # Smaller chunks = more precise retrieval, less context to process
            nodes = SentenceSplitter(chunk_size=512, chunk_overlap=50).get_nodes_from_documents(documents)
            
            # Use LlamaIndex abstraction to handle embedding + storage
            vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
            storage_context = StorageContext.from_defaults(vector_store=vector_store)
            
            VectorStoreIndex(
                nodes, 
                storage_context=storage_context, 
                embed_model=self.embed_func
            )
            logger.info(f"Stored embeddings for {collection_name}")
            # Clear caches for this chat_uid since we added new documents
            if chat_uid in _index_cache:
                del _index_cache[chat_uid]
                logger.info(f"Cleared index cache for {chat_uid}")
            # Also clear query cache since documents changed
            clear_query_cache(chat_uid)
        except Exception as e:
            raise EmbeddingError(f"Embedding generation failed: {e}")

    async def retrieve_embeddings(self, chat_uid: str) -> Tuple[VectorStoreIndex, int]:
        # Check cache first
        if chat_uid in _index_cache:
            cached_index, cached_count = _index_cache[chat_uid]
            logger.info(f"Using cached index for {chat_uid}")
            return cached_index, cached_count
        
        try:
            collection_name = f"dsimon-{chat_uid}-embeddings"
            chroma_collection = init_chroma(collection_name)
            count = chroma_collection.count()
            
            if count == 0:
                raise ChromaCollectionError(f"No embeddings found for {chat_uid}")
                
            vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
            # Rehydrate index using local embedding model
            index = VectorStoreIndex.from_vector_store(
                vector_store=vector_store, 
                embed_model=self.embed_func
            )
            # Cache the index
            _index_cache[chat_uid] = (index, count)
            logger.info(f"Cached index for {chat_uid}")
            return index, count
        except Exception as e:
            raise ChromaCollectionError(str(e))

class TempAppState:
    chat_memory: Optional[ChatMemoryBuffer] = None
    chat_uid: Optional[str] = None

def is_simple_conversational_query(query: str) -> bool:
    """Check if query is a simple conversational query that doesn't need RAG."""
    simple_patterns = [
        "hi", "hello", "hey", "good morning", "good afternoon", "good evening",
        "how are you", "what's up", "thanks", "thank you", "bye", "goodbye"
    ]
    query_lower = query.lower().strip()
    # Check if query is just a greeting or very short
    if len(query_lower.split()) <= 3:
        for pattern in simple_patterns:
            if pattern in query_lower:
                return True
    return False

def get_query_hash(query: str, chat_uid: str) -> str:
    """Generate a hash for the query and chat_uid combination."""
    combined = f"{query.lower().strip()}:{chat_uid}"
    return hashlib.md5(combined.encode()).hexdigest()

def get_cached_response(query: str, chat_uid: str) -> Optional[str]:
    """Check if we have a cached response for this query."""
    query_hash = get_query_hash(query, chat_uid)
    cache_key = (query_hash, chat_uid)
    
    if cache_key in _query_cache:
        response_text, timestamp = _query_cache[cache_key]
        # Check if cache is still valid
        if time.time() - timestamp < _cache_ttl:
            logger.info(f"Cache HIT for query: {query[:50]}...")
            return response_text
        else:
            # Cache expired, remove it
            del _query_cache[cache_key]
            logger.debug(f"Cache expired for query: {query[:50]}...")
    
    logger.debug(f"Cache MISS for query: {query[:50]}...")
    return None

def cache_response(query: str, chat_uid: str, response_text: str) -> None:
    """Cache a response for a query."""
    # Clean up old cache entries if we're at max size
    if len(_query_cache) >= _cache_max_size:
        # Remove oldest 10% of entries
        sorted_items = sorted(_query_cache.items(), key=lambda x: x[1][1])
        to_remove = int(_cache_max_size * 0.1)
        for key in [item[0] for item in sorted_items[:to_remove]]:
            del _query_cache[key]
        logger.debug(f"Cleaned up {to_remove} old cache entries")
    
    query_hash = get_query_hash(query, chat_uid)
    cache_key = (query_hash, chat_uid)
    _query_cache[cache_key] = (response_text, time.time())
    logger.info(f"Cached response for query: {query[:50]}...")

def clear_query_cache(chat_uid: Optional[str] = None) -> None:
    """Clear query cache, optionally for a specific chat_uid."""
    if chat_uid:
        # Remove all entries for this chat_uid
        keys_to_remove = [key for key in _query_cache.keys() if key[1] == chat_uid]
        for key in keys_to_remove:
            del _query_cache[key]
        logger.info(f"Cleared cache for chat_uid: {chat_uid} ({len(keys_to_remove)} entries)")
    else:
        _query_cache.clear()
        logger.info("Cleared all query cache")

async def generate_response(
    query: str, chat_uid: str, model: str = "", # model arg is ignored now
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    chatbot_name: str = "", chat_mode: str = "context",
    verbose: bool = False, streaming: bool = True,
    app_state: Optional[TempAppState] = None
) -> StreamingResponse:
    
    try:
        logger.info(f"Processing query: {query[:50]}...")
        
        # 0. Check query cache first (for RAG queries only, not simple conversational)
        if not is_simple_conversational_query(query):
            cached_response = get_cached_response(query, chat_uid)
            if cached_response:
                async def stream_cached():
                    yield cached_response
                return StreamingResponse(stream_cached(), media_type="text/plain")
        
        # 1. Use cached LLM client
        global _llm_client_cache
        if _llm_client_cache is None:
            logger.info("Initializing LLM client...")
            _llm_client_cache = LLMClient.get_client()
            logger.info("LLM client initialized and cached")
        llm = _llm_client_cache
        
        # 2. Check if this is a simple conversational query - bypass RAG
        if is_simple_conversational_query(query):
            logger.info("Simple conversational query detected - using direct LLM (no RAG)")
            async def stream_direct_llm():
                try:
                    # Use LLM directly without RAG - use stream_complete
                    logger.info("Calling llm.stream_complete...")
                    response_stream = llm.stream_complete(query)
                    logger.info("Got response stream, iterating...")
                    accumulated = ""
                    for completion in response_stream:
                        # stream_complete returns CompletionResponse objects
                        token = ""
                        if hasattr(completion, 'delta') and completion.delta:
                            token = str(completion.delta)
                        elif hasattr(completion, 'text') and completion.text:
                            token = str(completion.text)
                        elif isinstance(completion, str):
                            token = completion
                        
                        if token:
                            accumulated += token
                            yield token
                    
                    # Cache the response for simple queries too
                    cache_response(query, chat_uid, accumulated)
                    logger.info("Direct LLM stream completed")
                except Exception as e:
                    logger.error(f"Error in direct LLM streaming: {e}\n{traceback.format_exc()}")
                    yield f"\n\n[Error: {str(e)}]"
            
            return StreamingResponse(stream_direct_llm(), media_type="text/plain")
        
        # 3. RAG path for document-based queries
        logger.info("RAG path: Loading embeddings and index...")
        embed_utils = EmbeddingUtils()
        Settings.embed_model = embed_utils.embed_func
        Settings.llm = llm
        
        # 4. Retrieve Index (cached)
        logger.info(f"Retrieving index for chat_uid: {chat_uid}")
        index, index_size = await embed_utils.retrieve_embeddings(chat_uid)
        logger.info(f"Index retrieved: {index_size} documents")
        
        # 5. Setup Memory (Reduced token limit for faster processing)
        memory = ChatMemoryBuffer.from_defaults(token_limit=1024)  # Reduced from 2048
        if app_state and app_state.chat_memory:
            memory = app_state.chat_memory

        # 6. Create Chat Engine with optimized settings for speed
        logger.info("Creating chat engine...")
        chat_engine = index.as_chat_engine(
            chat_mode=chat_mode,
            system_prompt=system_prompt,
            similarity_top_k=1,  # Reduced from 3 to 1 for faster retrieval
            memory=memory,
            verbose=verbose,
            streaming=streaming,
            # Additional speed optimizations
            max_tokens=300,  # Limit response length for faster generation
        )

        logger.info("Starting stream_chat...")
        response = chat_engine.stream_chat(query)
        logger.info("stream_chat returned, starting token stream...")
        
        async def stream_tokens():
            try:
                token_count = 0
                accumulated_response = ""
                # response.response_gen is a synchronous generator, not async
                for token in response.response_gen:
                    if token is not None:
                        token_str = str(token)
                        accumulated_response += token_str
                        token_count += 1
                        if token_count % 10 == 0:  # Log every 10 tokens
                            logger.debug(f"Streamed {token_count} tokens so far...")
                        yield token_str
                
                # Cache the complete response after streaming
                cache_response(query, chat_uid, accumulated_response)
                logger.info(f"Stream completed: {token_count} tokens total (cached)")
            except StopIteration:
                logger.info("Stream ended normally (StopIteration)")
                pass
            except Exception as e:
                logger.error(f"Error during token streaming: {e}\n{traceback.format_exc()}")
                yield f"\n\n[Error: {str(e)}]"

        return StreamingResponse(stream_tokens(), media_type="text/plain")

    except Exception as e:
        logger.error(f"Error: {e}\n{traceback.format_exc()}")
        raise ChatEngineError(str(e))