#
# Copyright (c) 2024–2025, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Simple Context Injection Test

This is a simplified test that demonstrates context injection features
without requiring audio services or WebRTC connections.

Run with:
    python examples/test_context_injection_simple.py
"""

import asyncio
import os
from typing import List

from dotenv import load_dotenv
from loguru import logger

# Core pipecat components
from pipecat.frames.frames import LLMMessagesFrame, TextFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineTask
from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.transports.local.tk import TkDialogTransport

# Our new context injection system
from pipecat.processors.filters.context_injection_processor import ContextInjectionProcessor
from pipecat.processors.aggregators.context_injection_rules import (
    InjectionPosition,
    StaticMessageInjection,
    ConditionalMessageInjection,
    MessageCountInjection,
    ProactiveContextSummarizationInjection,
    ContextTruncationInjection,
)

load_dotenv(override=True)


async def test_context_injection():
    """Test context injection with a simulated conversation."""
    
    logger.info("🧪 Starting Context Injection Simple Test")
    
    # Initialize OpenAI LLM service
    llm = OpenAILLMService(
        api_key=os.getenv("OPENAI_API_KEY"),
        model="gpt-3.5-turbo"  # Faster and cheaper for testing
    )
    
    # Create initial context
    messages = [
        {
            "role": "system",
            "content": "You are a helpful AI assistant. Provide detailed responses to help test context management."
        }
    ]
    
    context = OpenAILLMContext(messages)
    context_aggregator = llm.create_context_aggregator(context)
    
    # Create injection rules
    injection_rules = [
        # Static welcome message
        StaticMessageInjection(
            message={
                "role": "system",
                "content": "🤖 Context Injection Test Active: This conversation is being monitored for context management testing."
            },
            position=InjectionPosition.START
        ),
        
        # Conditional reminder
        ConditionalMessageInjection(
            {
                "role": "system", 
                "content": "💡 Reminder: Provide detailed responses for testing purposes."
            },
            InjectionPosition.AFTER_SYSTEM,
            lambda ctx: len(ctx.messages) > 8
        ),
        
        # Message count warning
        MessageCountInjection(
            message={
                "role": "system",
                "content": "📊 Message Count Alert: Conversation is getting lengthy."
            },
            max_messages=12,
            position=InjectionPosition.END
        ),
        
        # **MAIN FEATURE**: Proactive Context Summarization
        ProactiveContextSummarizationInjection(
            llm_service=llm,
            max_messages=15,                    # Trigger summarization at 15 messages
            early_trigger_offset=3,             # Start background work at 12 messages
            preserve_recent=4,                  # Keep last 4 messages
            preserve_system=True,
            summary_prompt_template="""
            Summarize this conversation focusing on:
            - Main topics discussed
            - Key information exchanged
            - Important context for continuation
            
            Conversation:
            {conversation_history}
            
            Summary (max 100 words):
            """,
            summary_position=InjectionPosition.AFTER_SYSTEM,
            summary_max_words=100,
            enabled=True
        ),
        
        # Fallback truncation
        ContextTruncationInjection(
            max_messages=20,
            strategy="smart",
            preserve_recent=5,
            preserve_system=True,
            enabled=True
        )
    ]
    
    # Create context injection processor
    context_processor = ContextInjectionProcessor(injection_rules=injection_rules)
    
    # Test conversation messages
    test_messages = [
        "Hello! Can you help me understand machine learning?",
        "What are neural networks and how do they work?",
        "Can you explain the difference between supervised and unsupervised learning?",
        "What about deep learning? How is it different from traditional ML?",
        "Can you give me examples of real-world ML applications?",
        "How do I get started with machine learning as a beginner?",
        "What programming languages should I learn for ML?",
        "Can you explain what overfitting means and how to prevent it?",
        "What are some popular machine learning frameworks?",
        "How do I choose the right algorithm for my problem?",
        "Can you explain gradient descent in simple terms?",
        "What's the difference between classification and regression?",
        "How important is data preprocessing in machine learning?",
        "Can you explain what feature engineering means?",
        "What are some common evaluation metrics for ML models?",
        "How do I handle missing data in my dataset?",
        "What's the difference between training and validation sets?",
        "Can you explain cross-validation?",
    ]
    
    logger.info(f"📝 Processing {len(test_messages)} test messages...")
    
    # Process each message and show context changes
    for i, user_message in enumerate(test_messages):
        logger.info(f"\\n{'='*50}")
        logger.info(f"🔄 Processing message {i+1}/{len(test_messages)}")
        logger.info(f"👤 User: {user_message}")
        
        # Add user message to context
        context.add_message({"role": "user", "content": user_message})
        
        # Apply context injection rules
        context_frame = context_aggregator.user().get_context_frame()
        
        # Manually apply injection rules for testing
        for rule in injection_rules:
            if rule.should_apply(context):
                logger.info(f"🔧 Applying rule: {rule.__class__.__name__}")
                rule.apply(context)
        
        # Show current context status
        current_messages = len(context.messages)
        logger.info(f"📊 Context Status: {current_messages} messages")
        
        # Show last few messages (for debugging)
        if current_messages > 0:
            last_msg = context.messages[-1]
            logger.info(f"🔍 Last message: {last_msg['role']}: {last_msg['content'][:100]}...")
        
        # Check for summaries
        summaries = [msg for msg in context.messages if "[Conversation Summary]" in msg.get('content', '')]
        if summaries:
            logger.info(f"📋 Summaries found: {len(summaries)}")
            for summary in summaries[-1:]:  # Show latest summary
                logger.info(f"   📝 Latest: {summary['content'][:150]}...")
        
        # Add a simple assistant response for context building
        simple_response = f"I understand your question about '{user_message[:30]}...'. This is a test response to build context."
        context.add_message({"role": "assistant", "content": simple_response})
        
        # Small delay to simulate processing time
        await asyncio.sleep(0.1)
        
        # Show proactive summarization status
        for rule in injection_rules:
            if isinstance(rule, ProactiveContextSummarizationInjection):
                status = rule.get_status()
                if status["active_background_tasks"] > 0 or status["ready_summaries"] > 0:
                    logger.info(f"🚀 Background Summarization: {status['active_background_tasks']} active, {status['ready_summaries']} ready")
                break
    
    # Final summary
    logger.info(f"\\n{'='*60}")
    logger.info("🎉 Context Injection Test Complete!")
    logger.info(f"📊 Final Context Status:")
    logger.info(f"   • Total messages: {len(context.messages)}")
    logger.info(f"   • System messages: {len([m for m in context.messages if m['role'] == 'system'])}")
    logger.info(f"   • User messages: {len([m for m in context.messages if m['role'] == 'user'])}")
    logger.info(f"   • Assistant messages: {len([m for m in context.messages if m['role'] == 'assistant'])}")
    
    # Check for injected messages
    injected_messages = [
        m for m in context.messages 
        if any(keyword in m.get('content', '') for keyword in [
            'Context Injection Test', 'Message Count Alert', 'Conversation Summary'
        ])
    ]
    logger.info(f"   • Injected messages: {len(injected_messages)}")
    
    # Show proactive summarization final status
    for rule in injection_rules:
        if isinstance(rule, ProactiveContextSummarizationInjection):
            final_status = rule.get_status()
            logger.info(f"🚀 Proactive Summarization Final Status:")
            for key, value in final_status.items():
                logger.info(f"   • {key}: {value}")
            break
    
    logger.info("✅ Test completed successfully!")


async def main():
    """Main test function."""
    print("🧪 Context Injection Simple Test")
    print("=" * 50)
    print("Testing all context injection features:")
    print("• Static message injection")
    print("• Conditional message injection") 
    print("• Message count monitoring")
    print("• Proactive context summarization")
    print("• Fallback truncation")
    print("=" * 50)
    
    await test_context_injection()


if __name__ == "__main__":
    asyncio.run(main())
