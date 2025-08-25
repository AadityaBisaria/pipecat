# Context Injection System Test Guide

This guide explains how to test the new context injection features in Pipecat.

## 🚀 Features Being Tested

### 1. **ProactiveContextSummarizationInjection** (Main Feature)
- **Zero-latency background summarization**
- Triggers 2-3 messages before context limit
- Uses LLM to create intelligent summaries
- Preserves recent conversation and system messages

### 2. **Context Injection Rules**
- `StaticMessageInjection` - Always inject specific messages
- `ConditionalMessageInjection` - Inject based on conditions
- `MessageCountInjection` - Monitor conversation length
- `TokenLimitInjection` - Monitor token usage
- `RoleBasedInjection` - Inject based on message roles

### 3. **Fallback Systems**
- `ContextTruncationInjection` - Smart truncation strategies
- Multiple fallback levels for reliability

## 📋 Test Files

### 1. Simple Test (Recommended for Development)
```bash
python examples/test_context_injection_simple.py
```

**What it does:**
- Simulates 18 conversation exchanges
- Tests all injection rules without audio/WebRTC
- Shows detailed logging of context changes
- Demonstrates proactive summarization in action

**Requirements:**
- OpenAI API key only
- No audio services needed

### 2. Full Voice Agent Test
```bash
python examples/test_context_injection.py
```

**What it does:**
- Full voice bot with WebRTC connection
- Real-time conversation testing
- Audio input/output with speech recognition
- Browser-based interaction

**Requirements:**
- OpenAI API key
- Deepgram API key (STT)
- Cartesia API key (TTS)
- Browser for WebRTC connection

## 🔧 Setup Instructions

### 1. Environment Variables
Create a `.env` file with:
```bash
OPENAI_API_KEY=your_openai_api_key
DEEPGRAM_API_KEY=your_deepgram_key  # For voice test only
CARTESIA_API_KEY=your_cartesia_key  # For voice test only
```

### 2. Install Dependencies
```bash
pip install pipecat-ai
pip install python-dotenv loguru
```

### 3. Run Tests

#### Quick Test (No Audio)
```bash
cd /path/to/pipecat
python examples/test_context_injection_simple.py
```

#### Full Voice Test
```bash
cd /path/to/pipecat
python examples/test_context_injection.py
```

## 📊 What to Look For

### 1. **Background Summarization Logs**
Look for these log messages:
```
🚀 Background summarization triggered at 12/15 messages
🚀 Background summary ready for context abc123: 150 chars
🚀 Applied background summary: 15 → 8 messages (ZERO LATENCY ⚡)
```

### 2. **Context Changes**
Monitor how context size changes:
```
📊 Context Status: 15 messages
🔧 Applying rule: ProactiveContextSummarizationInjection
📊 Context Status: 8 messages  # After summarization
```

### 3. **Injection Rule Triggers**
See different rules activating:
```
🔧 Applying rule: StaticMessageInjection
🔧 Applying rule: MessageCountInjection
🔧 Applying rule: ProactiveContextSummarizationInjection
```

### 4. **Summary Content**
Check generated summaries:
```
📋 Summaries found: 1
   📝 Latest: [Conversation Summary]: The user asked about machine learning...
```

## 🧪 Test Scenarios

### Scenario 1: Normal Operation
- Start conversation
- **At 12 messages**: Background summarization starts
- **At 15 messages**: Summary applied with zero latency
- Conversation continues smoothly

### Scenario 2: Rapid Messages
- Send messages quickly
- Background task should complete before hitting limit
- No user-facing delays

### Scenario 3: LLM Failure
- Simulate LLM service failure
- Should fall back to simple truncation
- Conversation continues with fallback message

## 🔍 Debugging

### Check Proactive Summarization Status
```python
for rule in injection_rules:
    if isinstance(rule, ProactiveContextSummarizationInjection):
        status = rule.get_status()
        print(f"Status: {status}")
```

### Monitor Context Size
```python
print(f"Context size: {len(context.messages)} messages")
```

### View Generated Summaries
```python
summaries = [msg for msg in context.messages if "[Conversation Summary]" in msg.get('content', '')]
for summary in summaries:
    print(f"Summary: {summary['content']}")
```

## 🎯 Expected Results

### ✅ Success Indicators
1. **Zero Latency**: Background summaries applied instantly
2. **Context Preservation**: Important context maintained in summaries
3. **Smooth Operation**: No conversation interruptions
4. **Proper Fallbacks**: Graceful handling of failures
5. **Rule Activation**: All injection rules trigger correctly

### ❌ Issues to Watch For
1. **Latency**: User waits for LLM calls (indicates background processing failed)
2. **Context Loss**: Important information lost in summaries
3. **Rule Conflicts**: Multiple rules interfering with each other
4. **Memory Leaks**: Background tasks not cleaning up properly

## 📝 Customization

### Custom Summarization Prompt
```python
custom_prompt = """
Summarize focusing on:
- Technical details discussed
- User preferences
- Important decisions

Conversation:
{conversation_history}

Summary:
"""

ProactiveContextSummarizationInjection(
    llm_service=llm,
    summary_prompt_template=custom_prompt,
    # ... other parameters
)
```

### Adjust Timing
```python
ProactiveContextSummarizationInjection(
    max_messages=20,        # Higher limit
    early_trigger_offset=5, # Start even earlier
    preserve_recent=8,      # Keep more recent context
)
```

## 🤝 Contributing

If you find issues or want to improve the tests:
1. Check logs for error patterns
2. Add new test scenarios
3. Improve error handling
4. Optimize performance parameters

## 📚 Related Documentation

- [Context Injection Processor](../src/pipecat/processors/filters/context_injection_processor.py)
- [Injection Rules](../src/pipecat/processors/aggregators/context_injection_rules.py)
- [OpenAI LLM Context](../src/pipecat/processors/aggregators/openai_llm_context.py)
