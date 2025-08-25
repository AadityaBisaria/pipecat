#
# Copyright (c) 2024–2025, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Test Context Injection Features

This example demonstrates the new context injection system with:
1. ProactiveContextSummarizationInjection - Zero-latency background summarization
2. ContextTruncationInjection - Traditional truncation strategies
3. Various injection rules (Static, Conditional, Token-based, etc.)

Run the bot using:
    python examples/test_context_injection.py

The bot will simulate a long conversation to test context management features.
"""

import asyncio
import os
from typing import List

from dotenv import load_dotenv
from loguru import logger

# Load core pipecat components
from pipecat.frames.frames import EndFrame, LLMMessagesFrame, TextFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext
from pipecat.processors.frameworks.rtvi import RTVIConfig, RTVIObserver, RTVIProcessor
from pipecat.runner.types import RunnerArguments
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.transports.network.small_webrtc import SmallWebRTCTransport
from pipecat.audio.vad.silero import SileroVADAnalyzer

# Import our new context injection system
from pipecat.processors.filters.context_injection_processor import ContextInjectionProcessor
from pipecat.processors.aggregators.context_injection_rules import (
    InjectionPosition,
    StaticMessageInjection,
    ConditionalMessageInjection,
    TokenLimitInjection,
    MessageCountInjection,
    ContextTruncationInjection,
    ProactiveContextSummarizationInjection,
)

load_dotenv(override=True)


def create_test_injection_rules(llm_service: OpenAILLMService) -> List:
    """Create a comprehensive set of injection rules to test all features."""
    
    # Custom summarization prompt
    tech_summary_prompt = """
    Analyze this conversation and create a concise technical summary focusing on:
    - Key topics discussed
    - Important decisions made
    - User preferences mentioned
    - Technical context that should be preserved
    
    Conversation History:
    {conversation_history}
    
    Technical Summary (max 150 words):
    """
    
    rules = [
        # 1. Static system message injection
        StaticMessageInjection(
            message={
                "role": "system", 
                "content": "🤖 Context Injection Test: You are testing the new context management system."
            },
            position=InjectionPosition.START
        ),
        
        # 2. Conditional reminder injection
        ConditionalMessageInjection(
            {
                "role": "system",
                "content": "💡 Reminder: Be helpful and detailed in your responses for testing purposes."
            },
            InjectionPosition.AFTER_USER,
            lambda context: len(context.messages) > 5
        ),
        
        # 3. Token limit monitoring
        TokenLimitInjection(
            message={
                "role": "system",
                "content": "⚠️ Token Limit Alert: Conversation is getting lengthy."
            },
            max_tokens=2000,  # Conservative limit for testing
            position=InjectionPosition.END
        ),
        
        # 4. Message count monitoring  
        MessageCountInjection(
            message={
                "role": "system",
                "content": "📊 Message Count Alert: This conversation has many exchanges."
            },
            max_messages=12,  # Trigger when conversation gets substantial
            position=InjectionPosition.AFTER_SYSTEM
        ),
        
        # 5. **MAIN FEATURE**: Proactive Context Summarization (ZERO LATENCY!)
        ProactiveContextSummarizationInjection(
            llm_service=llm_service,
            max_messages=15,                    # Hard limit for testing
            early_trigger_offset=3,             # Start background work 3 messages early (at 12 messages)
            preserve_recent=4,                  # Keep last 4 messages
            preserve_system=True,               # Always keep system messages
            summary_prompt_template=tech_summary_prompt,  # Custom prompt
            summary_position=InjectionPosition.AFTER_SYSTEM,
            background_thread_pool_size=1,      # Single worker for testing
            summary_max_words=150,              # Concise summaries
            enabled=True,
            once_per_context=False              # Allow multiple summarizations
        ),
        
        # 6. Fallback truncation strategy (if summarization fails)
        ContextTruncationInjection(
            max_messages=20,                    # Higher limit as final safety net
            strategy="smart",                   # Use smart truncation strategy
            preserve_recent=5,
            preserve_system=True,
            truncation_message={
                "role": "system",
                "content": "🔧 Fallback: Context was truncated due to processing limitations."
            },
            enabled=True
        )
    ]
    
    return rules


async def simulate_long_conversation(context_aggregator, task, num_exchanges: int = 20):
    """Simulate a long conversation to test context management."""
    
    # Simulate conversation exchanges
    test_messages = [
        "Hello! I'd like to learn about machine learning.",
        "Can you explain neural networks in detail?",
        "What about deep learning architectures?",
        "How do convolutional neural networks work?",
        "What's the difference between supervised and unsupervised learning?",
        "Can you explain backpropagation?",
        "What are some popular ML frameworks?",
        "How do I choose the right model for my problem?",
        "What about overfitting and how to prevent it?",
        "Can you explain gradient descent?",
        "What are transformers in machine learning?",
        "How does attention mechanism work?",
        "What's the difference between LSTM and GRU?",
        "Can you explain reinforcement learning?",
        "What are GANs and how do they work?",
        "How do I evaluate model performance?",
        "What's cross-validation?",
        "Can you explain feature engineering?",
        "What about data preprocessing?",
        "How do I handle imbalanced datasets?"
    ]
    
    logger.info(f"🧪 Starting conversation simulation with {num_exchanges} exchanges...")
    
    for i, user_message in enumerate(test_messages[:num_exchanges]):
        logger.info(f"📝 Exchange {i+1}/{num_exchanges}: {user_message[:50]}...")
        
        # Simulate user message
        await task.queue_frames([
            LLMMessagesFrame([{"role": "user", "content": user_message}])
        ])
        
        # Give time for processing and response
        await asyncio.sleep(2)
        
        # Log context status every 5 exchanges
        if (i + 1) % 5 == 0:
            context = context_aggregator.user()._context
            logger.info(f"📊 Context Status - Messages: {len(context.messages)}, Exchange: {i+1}")


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    """Run the context injection test bot."""
    
    logger.info("🤖 Starting Context Injection Test Bot")
    
    # Initialize AI services
    stt = DeepgramSTTService(api_key=os.getenv("DEEPGRAM_API_KEY"))
    
    tts = CartesiaTTSService(
        api_key=os.getenv("CARTESIA_API_KEY"),
        voice_id="71a7ad14-091c-4e8e-a314-022ece01c121",  # British Reading Lady
    )
    
    llm = OpenAILLMService(
        api_key=os.getenv("OPENAI_API_KEY"),
        model="gpt-4"  # Use GPT-4 for better summarization
    )
    
    # Initial conversation context
    messages = [
        {
            "role": "system",
            "content": """You are an AI assistant helping test a new context management system. 
                       Be conversational and provide detailed responses to help generate a longer conversation 
                       that will trigger the context summarization features. Answer questions thoroughly 
                       and ask follow-up questions when appropriate."""
        }
    ]
    
    context = OpenAILLMContext(messages)
    context_aggregator = llm.create_context_aggregator(context)
    
    # Create our test injection rules
    injection_rules = create_test_injection_rules(llm)
    
    # Create context injection processor with all our rules
    context_injection_processor = ContextInjectionProcessor(
        injection_rules=injection_rules
    )
    
    # RTVI processor for WebRTC compatibility
    rtvi = RTVIProcessor(config=RTVIConfig(config=[]))
    
    # Build the pipeline with context injection
    pipeline = Pipeline([
        transport.input(),                    # User input
        rtvi,                                # RTVI processor
        stt,                                 # Speech-to-text
        context_aggregator.user(),           # User context aggregation
        context_injection_processor,          # 🔥 OUR NEW CONTEXT INJECTION SYSTEM!
        llm,                                 # LLM processing
        tts,                                 # Text-to-speech
        transport.output(),                  # Audio output
        context_aggregator.assistant(),      # Assistant context aggregation
    ])
    
    # Create task with enhanced monitoring
    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
        observers=[RTVIObserver(rtvi)],
    )
    
    # Event handlers
    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("👋 Client connected - Starting context injection test")
        
        # Welcome message
        messages.append({
            "role": "system", 
            "content": """Say hello and explain that you're testing a new context management system. 
                       Ask the user to have a long conversation about machine learning to test 
                       the automatic summarization features."""
        })
        await task.queue_frames([context_aggregator.user().get_context_frame()])
        
        # Optional: Automatically simulate conversation for testing
        if runner_args.auto_simulate:
            await asyncio.sleep(3)  # Wait for initial response
            await simulate_long_conversation(context_aggregator, task, 18)
    
    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("👋 Client disconnected")
        
        # Print final context status
        final_context = context_aggregator.user()._context
        logger.info(f"📊 Final Context Status:")
        logger.info(f"   • Total messages: {len(final_context.messages)}")
        logger.info(f"   • Context injection rules applied successfully!")
        
        # Get status from proactive summarization rule
        for rule in injection_rules:
            if isinstance(rule, ProactiveContextSummarizationInjection):
                status = rule.get_status()
                logger.info(f"🚀 Proactive Summarization Status:")
                for key, value in status.items():
                    logger.info(f"   • {key}: {value}")
                break
        
        await task.cancel()
    
    # Run the pipeline
    runner = PipelineRunner(handle_sigint=runner_args.handle_sigint)
    await runner.run(task)


async def bot(runner_args: RunnerArguments):
    """Main bot entry point."""
    
    logger.info("🧪 Context Injection Test Bot Initializing...")
    
    # WebRTC transport for browser connection
    transport = SmallWebRTCTransport(
        params=TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            vad_analyzer=SileroVADAnalyzer(),
        ),
        webrtc_connection=runner_args.webrtc_connection,
    )
    
    await run_bot(transport, runner_args)


def main():
    """Main entry point with custom test arguments."""
    
    print("🧪 Context Injection Test Bot")
    print("=" * 50)
    print("This bot tests the new context injection system:")
    print("✅ Proactive Context Summarization (zero latency)")
    print("✅ Multiple injection rule types")
    print("✅ Smart truncation fallbacks")
    print("✅ Real-time context monitoring")
    print("")
    print("Connect with your browser and have a long conversation")
    print("about machine learning to see the features in action!")
    print("=" * 50)
    
    # Import and run with custom arguments
    from pipecat.runner.run import main as pipecat_main
    import sys
    
    # Add auto-simulation flag for testing
    if "--auto-simulate" in sys.argv:
        # Custom runner args for automatic testing
        runner_args = RunnerArguments(
            auto_simulate=True,
            handle_sigint=True,
        )
        asyncio.run(bot(runner_args))
    else:
        # Standard pipecat runner
        pipecat_main()


if __name__ == "__main__":
    main()
