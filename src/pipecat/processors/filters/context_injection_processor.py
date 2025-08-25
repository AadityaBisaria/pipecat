#
# Copyright (c) 2024–2025, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Context injection processor for injecting messages into LLM contexts."""

from typing import List, Set
from loguru import logger

from pipecat.frames.frames import Frame, LLMMessagesFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.processors.aggregators.openai_llm_context import (
    OpenAILLMContext,
    OpenAILLMContextFrame,
)


class ContextInjectionProcessor(FrameProcessor):
    """Processor that injects messages into LLM contexts based on rules.
    
    This processor intercepts OpenAILLMContextFrame and LLMMessagesFrame objects 
    and applies injection rules to modify the context before passing it downstream.
    It prevents infinite loops by tracking which contexts have been processed.
    
    The processor supports both OpenAI context frames and generic LLM message frames,
    making it compatible with all LLM providers in the pipecat ecosystem.
    """

    def __init__(self, *, injection_rules: List = None, **kwargs):
        """Initialize the context injection processor.
        
        Args:
            injection_rules: List of rules defining what and where to inject.
                           If None, an empty list will be used.
            **kwargs: Additional arguments passed to FrameProcessor.
        """
        super().__init__(**kwargs)
        # Import here to avoid circular imports
        from pipecat.processors.aggregators.context_injection_rules import InjectionRule
        
        self._injection_rules: List[InjectionRule] = injection_rules or []
        self._processed_contexts: Set[int] = set()  # Track processed contexts by ID
        
        logger.info(f"Initialized ContextInjectionProcessor with {len(self._injection_rules)} rules")

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process incoming frames and apply injection rules to contexts.
        
        Args:
            frame: The frame to process.
            direction: The direction of frame flow in the pipeline.
        """
        await super().process_frame(frame, direction)

        # Handle OpenAILLMContextFrame
        if isinstance(frame, OpenAILLMContextFrame):
            context = frame.context
            context_id = id(context)
            
            # Check if we've already processed this context to prevent loops
            if context_id not in self._processed_contexts:
                logger.debug(f"Processing OpenAI context {context_id} with {len(self._injection_rules)} rules")
                self._apply_injection_rules(context)
                self._processed_contexts.add(context_id)
            else:
                logger.debug(f"OpenAI context {context_id} already processed, skipping injection")
            
            # Always pass the context frame through (modified or not)
            await self.push_frame(frame, direction)
            
        # Handle LLMMessagesFrame for broader compatibility
        elif isinstance(frame, LLMMessagesFrame):
            # Convert to OpenAI context, apply injections, then convert back
            context = OpenAILLMContext.from_messages(frame.messages)
            context_id = id(context)
            
            if context_id not in self._processed_contexts:
                logger.debug(f"Processing LLM messages context {context_id} with {len(self._injection_rules)} rules")
                self._apply_injection_rules(context)
                self._processed_contexts.add(context_id)
                
                # Create new LLMMessagesFrame with modified messages
                modified_frame = LLMMessagesFrame(messages=context.get_messages())
                await self.push_frame(modified_frame, direction)
            else:
                logger.debug(f"LLM messages context {context_id} already processed, skipping injection")
                await self.push_frame(frame, direction)
        else:
            # Pass through all other frame types unchanged
            await self.push_frame(frame, direction)

    def _apply_injection_rules(self, context: OpenAILLMContext) -> None:
        """Apply all injection rules to the given context.
        
        Args:
            context: The OpenAILLMContext to modify.
        """
        if not self._injection_rules:
            return
            
        original_message_count = len(context.messages)
        
        for rule in self._injection_rules:
            try:
                if rule.should_apply(context):
                    logger.debug(f"Applying injection rule: {rule.__class__.__name__}")
                    rule.apply(context)
                else:
                    logger.debug(f"Skipping injection rule: {rule.__class__.__name__} (condition not met)")
            except Exception as e:
                logger.error(f"Error applying injection rule {rule.__class__.__name__}: {e}")
        
        new_message_count = len(context.messages)
        if new_message_count > original_message_count:
            logger.info(f"Injected {new_message_count - original_message_count} messages into context")

    def add_injection_rule(self, rule) -> None:
        """Add a new injection rule to the processor.
        
        Args:
            rule: The injection rule to add.
        """
        self._injection_rules.append(rule)
        logger.info(f"Added new injection rule: {rule.__class__.__name__}")

    def remove_injection_rule(self, rule) -> bool:
        """Remove an injection rule from the processor.
        
        Args:
            rule: The injection rule to remove.
            
        Returns:
            True if the rule was found and removed, False otherwise.
        """
        try:
            self._injection_rules.remove(rule)
            logger.info(f"Removed injection rule: {rule.__class__.__name__}")
            return True
        except ValueError:
            logger.warning(f"Injection rule not found: {rule.__class__.__name__}")
            return False

    def clear_injection_rules(self) -> None:
        """Clear all injection rules from the processor."""
        rule_count = len(self._injection_rules)
        self._injection_rules.clear()
        self._processed_contexts.clear()
        logger.info(f"Cleared {rule_count} injection rules and context tracking")

    def get_injection_rules(self) -> List:
        """Get a copy of the current injection rules.
        
        Returns:
            A copy of the injection rules list.
        """
        return self._injection_rules.copy()

    def reset_context_tracking(self) -> None:
        """Reset the context tracking without clearing rules.
        
        This allows rules to be applied again to previously processed contexts.
        Use with caution as it can lead to duplicate injections.
        """
        self._processed_contexts.clear()
        logger.info("Reset context tracking - rules will apply to all contexts again")
