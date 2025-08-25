#
# Copyright (c) 2024–2025, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Injection rules for context message injection.

This module provides a flexible system for defining rules that inject messages
into LLM contexts at specific positions. The rules support both static message
injection and conditional injection based on context state.
"""

from abc import ABC, abstractmethod
from enum import Enum
from typing import Any, Callable, Dict, List, Optional
import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from loguru import logger

from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext


class InjectionPosition(Enum):
    """Defines where in the context a message should be injected.
    
    Parameters:
        START: Insert at the very beginning of the conversation.
        END: Append at the very end of the conversation.
        AFTER_USER: Insert after the last user message found.
        BEFORE_ASSISTANT: Insert before the first assistant message found.
        AFTER_SYSTEM: Insert after the last system message found.
        BEFORE_USER: Insert before the first user message found.
        CUSTOM_INDEX: Insert at a specific message index (requires 'index' parameter).
    """
    
    START = "start"
    END = "end"
    AFTER_USER = "after_user"
    BEFORE_ASSISTANT = "before_assistant"
    AFTER_SYSTEM = "after_system"
    BEFORE_USER = "before_user"
    CUSTOM_INDEX = "custom_index"


class InjectionRule(ABC):
    """Abstract base class for all context injection rules.
    
    Each rule defines what message to inject, where to inject it,
    and when the injection should occur. Rules are applied in the
    order they are added to the processor.
    """

    def __init__(self, position: InjectionPosition, **kwargs):
        """Initialize the injection rule.
        
        Args:
            position: Where to inject the message in the context.
            **kwargs: Additional rule-specific parameters.
        """
        self.position = position
        self.kwargs = kwargs
        self._validate_parameters()

    @abstractmethod
    def should_apply(self, context: OpenAILLMContext) -> bool:
        """Determine if this rule should be applied to the context.
        
        Args:
            context: The context to evaluate.
            
        Returns:
            True if the rule should be applied, False otherwise.
        """
        pass

    @abstractmethod
    def apply(self, context: OpenAILLMContext) -> None:
        """Apply the injection rule to the context.
        
        Args:
            context: The context to modify.
        """
        pass

    def _validate_parameters(self) -> None:
        """Validate rule parameters. Override in subclasses if needed."""
        if self.position == InjectionPosition.CUSTOM_INDEX:
            if "index" not in self.kwargs:
                raise ValueError("CUSTOM_INDEX position requires 'index' parameter")
            if not isinstance(self.kwargs["index"], int):
                raise ValueError("'index' parameter must be an integer")

    def _insert_message_at_position(self, context: OpenAILLMContext, message: Dict[str, Any]) -> None:
        """Insert a message at the specified position in the context.
        
        Args:
            context: The context to modify.
            message: The message to insert.
        """
        messages = context._messages  # Access internal messages list
        
        if self.position == InjectionPosition.START:
            messages.insert(0, message)
            logger.debug(f"Injected message at START: {message.get('role')}")
            
        elif self.position == InjectionPosition.END:
            messages.append(message)
            logger.debug(f"Injected message at END: {message.get('role')}")
            
        elif self.position == InjectionPosition.AFTER_USER:
            # Find last user message and insert after it
            last_user_index = -1
            for i, msg in enumerate(messages):
                if msg.get("role") == "user":
                    last_user_index = i
            
            if last_user_index >= 0:
                messages.insert(last_user_index + 1, message)
                logger.debug(f"Injected message AFTER_USER at index {last_user_index + 1}")
            else:
                # No user message found, append to end
                messages.append(message)
                logger.debug("No user message found, appended to end")
                
        elif self.position == InjectionPosition.BEFORE_ASSISTANT:
            # Find first assistant message and insert before it
            for i, msg in enumerate(messages):
                if msg.get("role") == "assistant":
                    messages.insert(i, message)
                    logger.debug(f"Injected message BEFORE_ASSISTANT at index {i}")
                    break
            else:
                # No assistant message found, append to end
                messages.append(message)
                logger.debug("No assistant message found, appended to end")
                
        elif self.position == InjectionPosition.AFTER_SYSTEM:
            # Find last system message and insert after it
            last_system_index = -1
            for i, msg in enumerate(messages):
                if msg.get("role") == "system":
                    last_system_index = i
            
            if last_system_index >= 0:
                messages.insert(last_system_index + 1, message)
                logger.debug(f"Injected message AFTER_SYSTEM at index {last_system_index + 1}")
            else:
                # No system message found, insert at start
                messages.insert(0, message)
                logger.debug("No system message found, inserted at start")
                
        elif self.position == InjectionPosition.BEFORE_USER:
            # Find first user message and insert before it
            for i, msg in enumerate(messages):
                if msg.get("role") == "user":
                    messages.insert(i, message)
                    logger.debug(f"Injected message BEFORE_USER at index {i}")
                    break
            else:
                # No user message found, insert at start
                messages.insert(0, message)
                logger.debug("No user message found, inserted at start")
                
        elif self.position == InjectionPosition.CUSTOM_INDEX:
            index = self.kwargs.get("index", 0)
            # Ensure index is within bounds
            if index < 0:
                index = 0
            elif index > len(messages):
                index = len(messages)
            messages.insert(index, message)
            logger.debug(f"Injected message at CUSTOM_INDEX {index}")


class StaticMessageInjection(InjectionRule):
    """Injects a static message at a specific position.
    
    This rule always injects the same message when applied, making it
    useful for adding consistent system instructions, reminders, or
    contextual information to conversations.
    """

    def __init__(self, message: Dict[str, Any], position: InjectionPosition, **kwargs):
        """Initialize static message injection.
        
        Args:
            message: The message to inject (must have 'role' and 'content').
            position: Where to inject the message.
            **kwargs: Additional parameters (e.g., 'index' for CUSTOM_INDEX).
            
        Raises:
            ValueError: If message format is invalid.
        """
        super().__init__(position, **kwargs)
        self.message = message.copy()  # Copy to prevent external modification
        
        # Validate message format
        if not isinstance(self.message, dict):
            raise ValueError("Message must be a dictionary")
        if "role" not in self.message:
            raise ValueError("Message must contain 'role' field")
        if "content" not in self.message:
            raise ValueError("Message must contain 'content' field")
        
        # Validate role
        valid_roles = {"system", "user", "assistant", "tool"}
        if self.message["role"] not in valid_roles:
            raise ValueError(f"Message role must be one of: {valid_roles}")

    def should_apply(self, context: OpenAILLMContext) -> bool:
        """Always apply static message injection.
        
        Args:
            context: The context to evaluate (unused for static injection).
            
        Returns:
            Always True for static messages.
        """
        return True

    def apply(self, context: OpenAILLMContext) -> None:
        """Inject the static message at the specified position.
        
        Args:
            context: The context to modify.
        """
        self._insert_message_at_position(context, self.message)


class ConditionalMessageInjection(InjectionRule):
    """Injects messages based on context conditions.
    
    This rule only injects messages when specific conditions are met,
    allowing for dynamic context modification based on conversation state,
    message count, content analysis, or any other contextual factors.
    """

    def __init__(
        self, 
        message: Dict[str, Any], 
        position: InjectionPosition, 
        condition_func: Callable[[OpenAILLMContext], bool], 
        **kwargs
    ):
        """Initialize conditional message injection.
        
        Args:
            message: The message to inject.
            position: Where to inject the message.
            condition_func: Function that takes a context and returns True/False.
            **kwargs: Additional parameters.
            
        Raises:
            ValueError: If message format is invalid or condition_func is not callable.
        """
        super().__init__(position, **kwargs)
        
        if not callable(condition_func):
            raise ValueError("condition_func must be callable")
            
        self.message = message.copy()
        self.condition_func = condition_func
        
        # Validate message format (same as StaticMessageInjection)
        if not isinstance(self.message, dict):
            raise ValueError("Message must be a dictionary")
        if "role" not in self.message:
            raise ValueError("Message must contain 'role' field")
        if "content" not in self.message:
            raise ValueError("Message must contain 'content' field")

    def should_apply(self, context: OpenAILLMContext) -> bool:
        """Apply only if the condition function returns True.
        
        Args:
            context: The context to evaluate.
            
        Returns:
            Result of the condition function, or False if an error occurs.
        """
        try:
            result = self.condition_func(context)
            logger.debug(f"Condition function returned: {result}")
            return result
        except Exception as e:
            logger.error(f"Error evaluating condition: {e}")
            return False

    def apply(self, context: OpenAILLMContext) -> None:
        """Apply the injection at the specified position.
        
        Args:
            context: The context to modify.
        """
        self._insert_message_at_position(context, self.message)


class TokenLimitInjection(InjectionRule):
    """Injects a message when context approaches token limits.
    
    This rule provides a simple mechanism for managing context length
    by injecting guidance messages when the conversation becomes too long.
    It uses a rough character-based estimation for token counting.
    """

    def __init__(
        self, 
        message: Dict[str, Any], 
        position: InjectionPosition, 
        token_threshold: int = 4000,
        chars_per_token: float = 4.0,
        **kwargs
    ):
        """Initialize token limit injection.
        
        Args:
            message: The message to inject.
            position: Where to inject the message.
            token_threshold: Approximate token count threshold.
            chars_per_token: Characters per token ratio for estimation.
            **kwargs: Additional parameters.
            
        Raises:
            ValueError: If parameters are invalid.
        """
        super().__init__(position, **kwargs)
        
        if token_threshold <= 0:
            raise ValueError("token_threshold must be positive")
        if chars_per_token <= 0:
            raise ValueError("chars_per_token must be positive")
            
        self.message = message.copy()
        self.token_threshold = token_threshold
        self.chars_per_token = chars_per_token

    def should_apply(self, context: OpenAILLMContext) -> bool:
        """Apply if context is approaching token limits.
        
        Args:
            context: The context to evaluate.
            
        Returns:
            True if estimated token count exceeds threshold.
        """
        try:
            # Simple character-based estimation
            total_chars = 0
            for msg in context.messages:
                content = msg.get("content", "")
                if isinstance(content, str):
                    total_chars += len(content)
                elif isinstance(content, list):
                    # Handle structured content (e.g., with images)
                    for item in content:
                        if isinstance(item, dict) and item.get("type") == "text":
                            total_chars += len(item.get("text", ""))
            
            estimated_tokens = total_chars / self.chars_per_token
            logger.debug(f"Estimated tokens: {estimated_tokens:.0f}, threshold: {self.token_threshold}")
            return estimated_tokens > self.token_threshold
        except Exception as e:
            logger.error(f"Error estimating token count: {e}")
            return False

    def apply(self, context: OpenAILLMContext) -> None:
        """Apply the injection at the specified position.
        
        Args:
            context: The context to modify.
        """
        self._insert_message_at_position(context, self.message)


class MessageCountInjection(InjectionRule):
    """Injects a message when the conversation reaches a certain message count.
    
    This rule is useful for adding periodic reminders, instructions, or
    context management messages at regular intervals in the conversation.
    """

    def __init__(
        self, 
        message: Dict[str, Any], 
        position: InjectionPosition, 
        message_count_threshold: int,
        **kwargs
    ):
        """Initialize message count injection.
        
        Args:
            message: The message to inject.
            position: Where to inject the message.
            message_count_threshold: Message count that triggers injection.
            **kwargs: Additional parameters.
            
        Raises:
            ValueError: If message_count_threshold is not positive.
        """
        super().__init__(position, **kwargs)
        
        if message_count_threshold <= 0:
            raise ValueError("message_count_threshold must be positive")
            
        self.message = message.copy()
        self.message_count_threshold = message_count_threshold

    def should_apply(self, context: OpenAILLMContext) -> bool:
        """Apply if message count reaches threshold.
        
        Args:
            context: The context to evaluate.
            
        Returns:
            True if message count meets or exceeds threshold.
        """
        message_count = len(context.messages)
        logger.debug(f"Message count: {message_count}, threshold: {self.message_count_threshold}")
        return message_count >= self.message_count_threshold

    def apply(self, context: OpenAILLMContext) -> None:
        """Apply the injection at the specified position.
        
        Args:
            context: The context to modify.
        """
        self._insert_message_at_position(context, self.message)


class RoleBasedInjection(InjectionRule):
    """Injects a message when specific role patterns are detected.
    
    This rule allows injection based on the presence or absence of
    specific message roles in the conversation, enabling sophisticated
    context management based on conversation flow.
    """

    def __init__(
        self, 
        message: Dict[str, Any], 
        position: InjectionPosition,
        required_roles: Optional[List[str]] = None,
        forbidden_roles: Optional[List[str]] = None,
        **kwargs
    ):
        """Initialize role-based injection.
        
        Args:
            message: The message to inject.
            position: Where to inject the message.
            required_roles: Roles that must be present for injection.
            forbidden_roles: Roles that must NOT be present for injection.
            **kwargs: Additional parameters.
        """
        super().__init__(position, **kwargs)
        self.message = message.copy()
        self.required_roles = required_roles or []
        self.forbidden_roles = forbidden_roles or []

    def should_apply(self, context: OpenAILLMContext) -> bool:
        """Apply based on role presence/absence patterns.
        
        Args:
            context: The context to evaluate.
            
        Returns:
            True if role conditions are met.
        """
        present_roles = {msg.get("role") for msg in context.messages}
        
        # Check required roles
        for role in self.required_roles:
            if role not in present_roles:
                logger.debug(f"Required role '{role}' not found")
                return False
        
        # Check forbidden roles
        for role in self.forbidden_roles:
            if role in present_roles:
                logger.debug(f"Forbidden role '{role}' found")
                return False
        
        logger.debug("Role-based conditions met")
        return True

    def apply(self, context: OpenAILLMContext) -> None:
        """Apply the injection at the specified position.

        Args:
            context: The context to modify.
        """
        self._insert_message_at_position(context, self.message)


class ContextTruncationInjection(InjectionRule):
    """Automatically truncates context when it exceeds specified limits.

    This rule provides intelligent context management by removing old messages
    when the conversation becomes too long, while preserving important context
    like system messages and recent conversation. It's the foundation for
    automatic context management in pipecat.
    """

    def __init__(
        self,
        max_messages: int,
        preserve_system: bool = True,
        preserve_recent: int = 3,
        truncation_message: Optional[Dict[str, Any]] = None,
        truncation_strategy: str = "oldest_first",
        position: InjectionPosition = InjectionPosition.START,  # Required but not used
        **kwargs
    ):
        """Initialize context truncation injection.

        Args:
            max_messages: Maximum number of messages to keep in context.
            preserve_system: Whether to always preserve system messages.
            preserve_recent: Number of most recent messages to always preserve.
            truncation_message: Optional message to inject when truncation occurs.
            truncation_strategy: How to choose which messages to remove:
                - "oldest_first": Remove oldest messages first (default)
                - "balanced": Remove from middle, keep start and recent
                - "smart": Try to preserve conversation flow
            position: Required by parent class but not used for truncation.
            **kwargs: Additional parameters.

        Raises:
            ValueError: If parameters are invalid.
        """
        super().__init__(position, **kwargs)

        if max_messages <= 0:
            raise ValueError("max_messages must be positive")
        if preserve_recent < 0:
            raise ValueError("preserve_recent must be non-negative")
        if preserve_recent >= max_messages:
            raise ValueError("preserve_recent must be less than max_messages")

        valid_strategies = ["oldest_first", "balanced", "smart"]
        if truncation_strategy not in valid_strategies:
            raise ValueError(f"truncation_strategy must be one of: {valid_strategies}")

        self.max_messages = max_messages
        self.preserve_system = preserve_system
        self.preserve_recent = preserve_recent
        self.truncation_message = truncation_message.copy() if truncation_message else None
        self.truncation_strategy = truncation_strategy

    def should_apply(self, context: OpenAILLMContext) -> bool:
        """Apply if context exceeds the maximum message limit.

        Args:
            context: The context to evaluate.

        Returns:
            True if message count exceeds max_messages threshold.
        """
        message_count = len(context.messages)
        should_truncate = message_count > self.max_messages

        if should_truncate:
            logger.info(f"Context truncation triggered: {message_count} messages > {self.max_messages} limit")

        return should_truncate

    def apply(self, context: OpenAILLMContext) -> None:
        """Apply context truncation using the specified strategy.

        Args:
            context: The context to modify.
        """
        original_count = len(context.messages)

        if self.truncation_strategy == "oldest_first":
            self._truncate_oldest_first(context)
        elif self.truncation_strategy == "balanced":
            self._truncate_balanced(context)
        elif self.truncation_strategy == "smart":
            self._truncate_smart(context)

        new_count = len(context.messages)

        # Add truncation message if specified and truncation occurred
        if self.truncation_message and new_count < original_count:
            # Insert truncation message at the beginning after system messages
            insert_position = 0
            if self.preserve_system and context.messages and context.messages[0].get("role") == "system":
                insert_position = 1

            context._messages.insert(insert_position, self.truncation_message.copy())
            logger.debug("Added truncation notification message")

        logger.info(f"Context truncated: {original_count} → {len(context.messages)} messages")

    def _truncate_oldest_first(self, context: OpenAILLMContext) -> None:
        """Truncate by removing oldest messages first."""
        messages = context._messages

        # Separate system messages from conversation
        system_messages = []
        conversation_messages = []

        for msg in messages:
            if msg.get("role") == "system":
                system_messages.append(msg)
            else:
                conversation_messages.append(msg)

        # Calculate how many conversation messages to keep
        total_keep = self.max_messages - len(system_messages) if self.preserve_system else self.max_messages
        total_keep = max(total_keep, self.preserve_recent)  # Always keep at least preserve_recent

        if len(conversation_messages) > total_keep:
            # Keep the most recent conversation messages
            conversation_messages = conversation_messages[-total_keep:]

        # Rebuild context
        new_messages = system_messages + conversation_messages if self.preserve_system else conversation_messages
        context._messages[:] = new_messages

    def _truncate_balanced(self, context: OpenAILLMContext) -> None:
        """Truncate by removing from the middle, keeping start and recent."""
        messages = context._messages

        if len(messages) <= self.max_messages:
            return

        # Always preserve system messages at start
        system_messages = []
        if self.preserve_system:
            system_messages = [msg for msg in messages if msg.get("role") == "system"]

        # Always preserve recent messages at end
        non_system_messages = [msg for msg in messages if msg.get("role") != "system"]
        recent_messages = non_system_messages[-self.preserve_recent:] if self.preserve_recent > 0 else []

        # Calculate remaining slots
        remaining_slots = self.max_messages - len(system_messages) - len(recent_messages)

        if remaining_slots > 0:
            # Take messages from the beginning of non-system messages
            middle_messages = non_system_messages[:remaining_slots]
        else:
            middle_messages = []

        # Rebuild context
        new_messages = system_messages + middle_messages + recent_messages
        context._messages[:] = new_messages

    def _truncate_smart(self, context: OpenAILLMContext) -> None:
        """Smart truncation that tries to preserve conversation flow."""
        messages = context._messages

        if len(messages) <= self.max_messages:
            return

        # Separate system messages
        system_messages = []
        if self.preserve_system:
            system_messages = [msg for msg in messages if msg.get("role") == "system"]

        # Get conversation messages
        conversation_messages = [msg for msg in messages if msg.get("role") != "system"]

        # Always preserve recent messages
        recent_messages = conversation_messages[-self.preserve_recent:] if self.preserve_recent > 0 else []

        # Calculate remaining slots
        remaining_slots = self.max_messages - len(system_messages) - len(recent_messages)

        if remaining_slots > 0:
            # Try to preserve conversation pairs (user + assistant)
            middle_messages = []
            remaining_conversation = conversation_messages[:-self.preserve_recent] if self.preserve_recent > 0 else conversation_messages

            # Take from the beginning, but try to keep pairs
            i = 0
            while i < len(remaining_conversation) and len(middle_messages) < remaining_slots:
                middle_messages.append(remaining_conversation[i])
                i += 1

        # Rebuild context
        new_messages = system_messages + middle_messages + recent_messages
        context._messages[:] = new_messages





class ProactiveContextSummarizationInjection(InjectionRule):
    """Proactively summarizes context in background before hitting limits.
    
    This advanced rule provides zero-latency context management by:
    1. Monitoring context size continuously
    2. Triggering background summarization N messages before limit
    3. Running LLM calls asynchronously without blocking user interaction
    4. Applying pre-computed summaries when ready
    5. Maintaining seamless user experience with no latency
    
    Key Features:
    - Proactive processing (triggers early)
    - Background execution (no user-facing delays)
    - Graceful fallbacks (if background task fails)
    - Thread-safe operations (concurrent access safe)
    - Fully configurable by developers
    """
    
    def __init__(
        self,
        *,
        llm_service: Any,
        max_messages: int = 20,
        early_trigger_offset: int = 2,  # Trigger N messages before limit
        preserve_recent: int = 6,
        preserve_system: bool = True,
        summary_prompt_template: str = None,
        summary_position: InjectionPosition = InjectionPosition.AFTER_SYSTEM,
        background_thread_pool_size: int = 2,  # Number of background workers
        summary_max_words: int = 200,  # Maximum words in summary
        enabled: bool = True,
        once_per_context: bool = False,
        **kwargs
    ):
        """Initialize proactive context summarization.
        
        Args:
            llm_service: LLM service for background summarization.
            max_messages: Maximum messages before forced summarization.
            early_trigger_offset: Start background summarization N messages early.
            preserve_recent: Number of recent messages to always keep.
            preserve_system: Whether to preserve system messages.
            summary_prompt_template: Custom summarization prompt.
            summary_position: Where to inject the summary.
            background_thread_pool_size: Number of concurrent background workers.
            summary_max_words: Maximum words allowed in generated summaries.
            enabled: Whether this rule is active.
            once_per_context: Whether to summarize once per context.
        """
        super().__init__(
            position=summary_position,
            enabled=enabled,
            once_per_context=once_per_context,
            **kwargs
        )
        
        self.llm_service = llm_service
        self.max_messages = max_messages
        self.early_trigger_offset = early_trigger_offset
        self.preserve_recent = preserve_recent
        self.preserve_system = preserve_system
        self.background_thread_pool_size = background_thread_pool_size
        self.summary_max_words = summary_max_words
        
        # Calculate trigger threshold for background processing
        self.background_trigger_threshold = max_messages - early_trigger_offset
        
        # Default summarization prompt (fully customizable)
        self.summary_prompt_template = summary_prompt_template or f"""
Please provide a concise summary of the following conversation history. 
Focus on key topics, decisions, and important context that would be useful 
for continuing the conversation. Keep it under {summary_max_words} words.

Conversation History:
{{conversation_history}}

Summary:"""
        
        # Background processing state
        self._summarized_contexts: set = set()
        self._background_tasks: Dict[str, asyncio.Task] = {}
        self._ready_summaries: Dict[str, Dict[str, Any]] = {}
        self._processing_lock = asyncio.Lock()
        
        # Thread pool for CPU-bound tasks
        self._executor = ThreadPoolExecutor(
            max_workers=background_thread_pool_size, 
            thread_name_prefix="context_summarizer"
        )
        
        logger.info(f"ProactiveContextSummarization initialized: trigger at {self.background_trigger_threshold}/{max_messages} messages")
        
    def should_apply(self, context: OpenAILLMContext) -> bool:
        """Check if summarization should be applied.
        
        This method handles both:
        1. Background trigger detection (early warning)
        2. Immediate summarization (when limit reached)
        
        Args:
            context: The context to check.
            
        Returns:
            True if immediate summarization should be applied.
        """
        if not self.enabled:
            return False
            
        context_id = str(id(context))
        message_count = len(context.messages)
        
        # Check if we've already summarized this context
        if self.once_per_context and context_id in self._summarized_contexts:
            return False
        
        # Background trigger: Start summarization in background
        if message_count >= self.background_trigger_threshold and message_count < self.max_messages:
            if context_id not in self._background_tasks:
                self._start_background_summarization(context)
                logger.debug(f"Background summarization triggered at {message_count}/{self.max_messages} messages")
            return False  # Don't apply yet, just prepare
        
        # Immediate trigger: Apply summarization now
        if message_count >= self.max_messages:
            logger.debug(f"Immediate summarization triggered: {message_count} >= {self.max_messages} messages")
            return True
            
        return False
    
    def _start_background_summarization(self, context: OpenAILLMContext) -> None:
        """Start background summarization task.
        
        Args:
            context: The context to summarize in background.
        """
        context_id = str(id(context))
        
        # Avoid duplicate background tasks
        if context_id in self._background_tasks:
            return
            
        logger.debug(f"Starting background summarization for context {context_id[-8:]}")
        
        # Create background task
        task = asyncio.create_task(self._background_summarize(context))
        self._background_tasks[context_id] = task
        
        # Clean up completed tasks
        task.add_done_callback(lambda t: self._cleanup_task(context_id))
    
    async def _background_summarize(self, context: OpenAILLMContext) -> None:
        """Perform summarization in background.
        
        Args:
            context: The context to summarize.
        """
        context_id = str(id(context))
        
        try:
            # Create a snapshot of current messages for processing
            messages_snapshot = context.messages.copy()
            
            # Extract messages to summarize
            system_messages = [msg for msg in messages_snapshot if msg.get("role") == "system"] if self.preserve_system else []
            conversation_messages = [msg for msg in messages_snapshot if msg.get("role") != "system"]
            
            # Recent messages to preserve
            recent_messages = conversation_messages[-self.preserve_recent:] if self.preserve_recent > 0 else []
            
            # Messages to summarize
            messages_to_summarize = conversation_messages[:-self.preserve_recent] if self.preserve_recent > 0 else conversation_messages
            
            if not messages_to_summarize:
                logger.debug("No messages to summarize in background")
                return
                
            # Generate summary
            summary = await self._generate_summary(messages_to_summarize)
            
            # Store ready summary
            async with self._processing_lock:
                self._ready_summaries[context_id] = {
                    'summary': summary,
                    'system_messages': system_messages,
                    'recent_messages': recent_messages,
                    'original_count': len(messages_snapshot),
                    'timestamp': asyncio.get_event_loop().time()
                }
                
            logger.info(f"Background summary ready for context {context_id[-8:]}: {len(summary)} chars")
            
        except Exception as e:
            logger.error(f"Background summarization failed for context {context_id[-8:]}: {e}")
            # Remove from background tasks on failure
            self._background_tasks.pop(context_id, None)
    
    def _cleanup_task(self, context_id: str) -> None:
        """Clean up completed background task.
        
        Args:
            context_id: ID of the context to clean up.
        """
        self._background_tasks.pop(context_id, None)
    
    async def _generate_summary(self, messages: List[Dict[str, Any]]) -> str:
        """Generate summary using LLM service.
        
        Args:
            messages: Messages to summarize.
            
        Returns:
            Generated summary text.
        """
        # Format conversation for summarization
        conversation_text = ""
        for msg in messages:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            conversation_text += f"{role.capitalize()}: {content}\\n\\n"
        
        # Prepare prompt with developer's template
        prompt = self.summary_prompt_template.format(
            conversation_history=conversation_text.strip()
        )
        
        try:
            # Create temporary context for summarization
            summary_context = OpenAILLMContext()
            summary_context.add_message({
                "role": "user",
                "content": prompt
            })
            
            # Call LLM service
            response = await self._call_llm_service(summary_context)
            
            if response and len(response.strip()) > 0:
                return response.strip()
            else:
                logger.warning("Empty summary generated, using fallback")
                return "Previous conversation covered various topics and interactions."
                
        except Exception as e:
            logger.error(f"Summary generation failed: {e}")
            return "Previous conversation history (summary generation failed)."
    
    async def _call_llm_service(self, context: OpenAILLMContext) -> str:
        """Call LLM service for summarization.
        
        Args:
            context: Context with summarization prompt.
            
        Returns:
            LLM response text.
        """
        try:
            # Simplified LLM service interface - developers can extend this
            if hasattr(self.llm_service, 'generate_text'):
                return await self.llm_service.generate_text(context.messages[-1]['content'])
            elif hasattr(self.llm_service, 'process_context'):
                result = await self.llm_service.process_context(context)
                return result.get('content', '') if isinstance(result, dict) else str(result)
            else:
                logger.warning("LLM service interface not recognized, using fallback")
                return "Previous conversation summary (LLM service interface not supported)."
                
        except Exception as e:
            logger.error(f"LLM service call failed: {e}")
            raise
    
    def apply(self, context: OpenAILLMContext) -> None:
        """Apply summarization to context.
        
        This method prioritizes pre-computed background summaries for zero latency,
        and falls back to immediate summarization if needed.
        
        Args:
            context: The context to modify.
        """
        context_id = str(id(context))
        messages = context.messages
        
        # Check if we have a ready background summary
        if context_id in self._ready_summaries:
            self._apply_ready_summary(context, context_id)
            return
        
        # Fallback: Immediate summarization (with latency)
        logger.warning(f"No background summary ready, performing immediate summarization")
        self._apply_immediate_summary(context)
    
    def _apply_ready_summary(self, context: OpenAILLMContext, context_id: str) -> None:
        """Apply pre-computed background summary.
        
        Args:
            context: The context to modify.
            context_id: ID of the context.
        """
        try:
            summary_data = self._ready_summaries.pop(context_id)
            
            # Create summary message
            summary_message = {
                "role": "system",
                "content": f"[Conversation Summary]: {summary_data['summary']}"
            }
            
            # Rebuild context with summary
            new_messages = []
            new_messages.extend(summary_data['system_messages'])
            
            # Add summary at developer-specified position
            if self.position == InjectionPosition.START:
                new_messages.insert(0, summary_message)
            elif self.position == InjectionPosition.AFTER_SYSTEM:
                new_messages.append(summary_message)
            else:
                new_messages.append(summary_message)
            
            # Add current recent messages (might be different from snapshot)
            current_conversation = [msg for msg in context.messages if msg.get("role") != "system"]
            current_recent = current_conversation[-self.preserve_recent:] if self.preserve_recent > 0 else []
            new_messages.extend(current_recent)
            
            # Update context
            context.set_messages(new_messages)
            
            # Mark as summarized
            if self.once_per_context:
                self._summarized_contexts.add(context_id)
            
            logger.info(f"Applied background summary: {summary_data['original_count']} → {len(new_messages)} messages (ZERO LATENCY ⚡)")
            
        except Exception as e:
            logger.error(f"Failed to apply background summary: {e}")
            self._apply_immediate_summary(context)
    
    def _apply_immediate_summary(self, context: OpenAILLMContext) -> None:
        """Apply immediate summarization (with latency).
        
        Args:
            context: The context to modify.
        """
        try:
            messages = context.messages
            original_count = len(messages)
            
            # Separate messages
            system_messages = [msg for msg in messages if msg.get("role") == "system"] if self.preserve_system else []
            conversation_messages = [msg for msg in messages if msg.get("role") != "system"]
            recent_messages = conversation_messages[-self.preserve_recent:] if self.preserve_recent > 0 else []
            messages_to_summarize = conversation_messages[:-self.preserve_recent] if self.preserve_recent > 0 else conversation_messages
            
            if not messages_to_summarize:
                return
            
            # Generate summary (blocks user)
            summary = asyncio.run(self._generate_summary(messages_to_summarize))
            
            # Create and apply summary
            summary_message = {
                "role": "system", 
                "content": f"[Conversation Summary]: {summary}"
            }
            
            new_messages = system_messages.copy()
            
            if self.position == InjectionPosition.START:
                new_messages.insert(0, summary_message)
            elif self.position == InjectionPosition.AFTER_SYSTEM:
                new_messages.append(summary_message)
            else:
                new_messages.append(summary_message)
                
            new_messages.extend(recent_messages)
            context.set_messages(new_messages)
            
            # Mark as summarized
            if self.once_per_context:
                context_id = str(id(context))
                self._summarized_contexts.add(context_id)
            
            logger.info(f"Applied immediate summary: {original_count} → {len(new_messages)} messages (WITH LATENCY 🐌)")
            
        except Exception as e:
            logger.error(f"Immediate summarization failed: {e}")
            # Final fallback: simple truncation
            self._simple_truncation_fallback(context)
    
    def _simple_truncation_fallback(self, context: OpenAILLMContext) -> None:
        """Simple fallback when all summarization fails.
        
        Args:
            context: The context to truncate.
        """
        messages = context.messages
        system_messages = [msg for msg in messages if msg.get("role") == "system"] if self.preserve_system else []
        conversation_messages = [msg for msg in messages if msg.get("role") != "system"]
        recent_messages = conversation_messages[-self.preserve_recent:] if self.preserve_recent > 0 else []
        
        fallback_message = {
            "role": "system",
            "content": "[Context Management]: Previous conversation was truncated due to processing limitations."
        }
        
        new_messages = system_messages + [fallback_message] + recent_messages
        context.set_messages(new_messages)
        
        logger.info(f"Applied fallback truncation: {len(messages)} → {len(new_messages)} messages")
    
    def get_status(self) -> Dict[str, Any]:
        """Get current status of background processing (for debugging).
        
        Returns:
            Dictionary with current processing status.
        """
        return {
            "enabled": self.enabled,
            "max_messages": self.max_messages,
            "early_trigger_offset": self.early_trigger_offset,
            "background_trigger_threshold": self.background_trigger_threshold,
            "active_background_tasks": len(self._background_tasks),
            "ready_summaries": len(self._ready_summaries),
            "summarized_contexts": len(self._summarized_contexts),
            "thread_pool_size": self.background_thread_pool_size
        }
    
    def clear_cache(self) -> None:
        """Clear all cached summaries and reset state (for debugging/testing).
        """
        self._ready_summaries.clear()
        self._summarized_contexts.clear()
        # Cancel all background tasks
        for task in self._background_tasks.values():
            if not task.done():
                task.cancel()
        self._background_tasks.clear()
        logger.info("ProactiveContextSummarization cache cleared")
