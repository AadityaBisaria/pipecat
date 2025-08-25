#!/usr/bin/env python3
#
# Copyright (c) 2024–2025, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Minimal Context Injection Test

This is a minimal test that demonstrates context injection features
without requiring any audio, transport, or external service dependencies.

Run with:
    python examples/test_context_injection_minimal.py
"""

import asyncio
from typing import List

from loguru import logger

# Core pipecat components (no external services)
from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext

# Our new context injection system
from pipecat.processors.filters.context_injection_processor import ContextInjectionProcessor
from pipecat.processors.aggregators.context_injection_rules import (
    InjectionPosition,
    StaticMessageInjection,
    ConditionalMessageInjection,
    MessageCountInjection,
    ContextTruncationInjection,
)


def create_test_injection_rules():
    """Create injection rules for testing (no LLM service needed)."""
    
    rules = [
        # 1. Static system message injection
        StaticMessageInjection(
            {
                "role": "system", 
                "content": "🤖 Context Injection Test: Testing the new context management system."
            },
            InjectionPosition.START
        ),
        
        # 2. Conditional reminder injection
        ConditionalMessageInjection(
            {
                "role": "system",
                "content": "💡 Reminder: This is a test conversation for context injection."
            },
            InjectionPosition.AFTER_SYSTEM,
            lambda ctx: len(ctx.messages) > 5
        ),
        
        # 3. Message count monitoring  
        MessageCountInjection(
            {
                "role": "system",
                "content": "📊 Message Count Alert: Conversation is getting lengthy."
            },
            InjectionPosition.END,
            12
        ),
        
        # 4. Context truncation (fallback strategy)
        ContextTruncationInjection(
            max_messages=15,
            strategy="smart",
            preserve_recent=4,
            preserve_system=True,
            truncation_message={
                "role": "system",
                "content": "🔧 Fallback: Context was truncated due to length limits."
            },
            enabled=True
        )
    ]
    
    return rules


async def test_context_injection():
    """Test context injection with simulated conversation."""
    
    logger.info("🧪 Starting Minimal Context Injection Test")
    
    # Create initial context
    messages = [
        {
            "role": "system",
            "content": "You are a helpful AI assistant helping test context management."
        }
    ]
    
    context = OpenAILLMContext(messages)
    
    # Create injection rules
    injection_rules = create_test_injection_rules()
    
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
        logger.info(f"\n{'='*50}")
        logger.info(f"🔄 Processing message {i+1}/{len(test_messages)}")
        logger.info(f"👤 User: {user_message}")
        
        # Add user message to context
        context.add_message({"role": "user", "content": user_message})
        
        # Add a simple assistant response for context building
        simple_response = f"I understand your question about '{user_message[:30]}...'. This is a test response to build context."
        context.add_message({"role": "assistant", "content": simple_response})
        
        # Apply context injection rules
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
        
        # Check for injected messages
        injected_messages = [
            msg for msg in context.messages 
            if any(keyword in msg.get('content', '') for keyword in [
                'Context Injection Test', 'Message Count Alert', 'Context was truncated'
            ])
        ]
        if injected_messages:
            logger.info(f"📋 Injected messages found: {len(injected_messages)}")
            for msg in injected_messages[-1:]:  # Show latest injection
                logger.info(f"   📝 Latest: {msg['content'][:80]}...")
        
        # Small delay to simulate processing time
        await asyncio.sleep(0.1)
    
    # Final summary
    logger.info(f"\n{'='*60}")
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
            'Context Injection Test', 'Message Count Alert', 'Context was truncated'
        ])
    ]
    logger.info(f"   • Injected messages: {len(injected_messages)}")
    
    # Show some examples of injected messages
    if injected_messages:
        logger.info("📋 Examples of injected messages:")
        for i, msg in enumerate(injected_messages[:3]):  # Show first 3
            logger.info(f"   {i+1}. {msg['content'][:100]}...")
    
    logger.info("✅ Test completed successfully!")
    logger.info("\n🚀 This demonstrates:")
    logger.info("   • Static message injection")
    logger.info("   • Conditional message injection")
    logger.info("   • Message count monitoring")
    logger.info("   • Context truncation strategies")
    logger.info("   • Real-time context management")


async def main():
    """Main test function."""
    print("🧪 Context Injection Minimal Test")
    print("=" * 50)
    print("Testing core context injection features:")
    print("• Static message injection")
    print("• Conditional message injection") 
    print("• Message count monitoring")
    print("• Context truncation strategies")
    print("=" * 50)
    
    await test_context_injection()


if __name__ == "__main__":
    asyncio.run(main())
