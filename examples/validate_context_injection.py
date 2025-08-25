#!/usr/bin/env python3
#
# Copyright (c) 2024–2025, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Validate Context Injection System

Quick validation script to ensure all imports work correctly
and the context injection system is properly integrated.

Run with:
    python examples/validate_context_injection.py
"""

import sys
from loguru import logger

def validate_imports():
    """Validate that all context injection imports work correctly."""
    
    logger.info("🔍 Validating Context Injection System Imports...")
    
    try:
        # Test core processor import
        from pipecat.processors.filters.context_injection_processor import ContextInjectionProcessor
        logger.info("✅ ContextInjectionProcessor imported successfully")
        
        # Test injection rules imports
        from pipecat.processors.aggregators.context_injection_rules import (
            InjectionPosition,
            InjectionRule,
            StaticMessageInjection,
            ConditionalMessageInjection,
            TokenLimitInjection,
            MessageCountInjection,
            RoleBasedInjection,
            ContextTruncationInjection,
            ProactiveContextSummarizationInjection,
        )
        logger.info("✅ All injection rules imported successfully")
        
        # Test aggregator __init__ imports
        from pipecat.processors.aggregators import (
            ProactiveContextSummarizationInjection as ProactiveFromAggregators,
            ContextTruncationInjection as TruncationFromAggregators,
        )
        logger.info("✅ Aggregator __init__.py exports working correctly")
        
        # Test filter __init__ imports  
        from pipecat.processors.filters import ContextInjectionProcessor as ProcessorFromFilters
        logger.info("✅ Filter __init__.py exports working correctly")
        
        # Validate class instantiation
        logger.info("🧪 Testing class instantiation...")
        
        # Test basic rule creation
        static_rule = StaticMessageInjection(
            message={"role": "system", "content": "Test message"},
            position=InjectionPosition.START
        )
        logger.info("✅ StaticMessageInjection instantiated successfully")
        
        conditional_rule = ConditionalMessageInjection(
            {"role": "system", "content": "Conditional test"},
            InjectionPosition.END,
            lambda ctx: len(ctx.messages) > 5
        )
        logger.info("✅ ConditionalMessageInjection instantiated successfully")
        
        # Test processor creation
        processor = ContextInjectionProcessor(injection_rules=[static_rule, conditional_rule])
        logger.info("✅ ContextInjectionProcessor instantiated successfully")
        
        # Test that we don't have the old SmartContextSummarizationInjection
        try:
            from pipecat.processors.aggregators.context_injection_rules import SmartContextSummarizationInjection
            logger.error("❌ SmartContextSummarizationInjection still exists! Should have been removed.")
            return False
        except ImportError:
            logger.info("✅ SmartContextSummarizationInjection properly removed")
        
        logger.info("🎉 All validations passed!")
        return True
        
    except ImportError as e:
        logger.error(f"❌ Import error: {e}")
        return False
    except Exception as e:
        logger.error(f"❌ Unexpected error: {e}")
        return False


def validate_pipecat_integration():
    """Validate integration with core pipecat components."""
    
    logger.info("🔍 Validating Pipecat Integration...")
    
    try:
        # Test core pipecat imports
        from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext
        from pipecat.pipeline.pipeline import Pipeline
        from pipecat.frames.frames import LLMMessagesFrame
        logger.info("✅ Core Pipecat components imported successfully")
        
        # Test basic context operations
        context = OpenAILLMContext()
        context.add_message({"role": "user", "content": "Test message"})
        logger.info("✅ OpenAILLMContext operations working")
        
        # Test that our injection rules can work with real context
        from pipecat.processors.aggregators.context_injection_rules import StaticMessageInjection, InjectionPosition
        
        rule = StaticMessageInjection(
            message={"role": "system", "content": "Integration test"},
            position=InjectionPosition.START
        )
        
        # Test should_apply method
        should_apply = rule.should_apply(context)
        logger.info(f"✅ Rule.should_apply() returned: {should_apply}")
        
        # Test apply method
        if should_apply:
            rule.apply(context)
            logger.info("✅ Rule.apply() executed successfully")
        
        logger.info("🎉 Pipecat integration validation passed!")
        return True
        
    except Exception as e:
        logger.error(f"❌ Integration validation failed: {e}")
        return False


def main():
    """Main validation function."""
    
    print("🧪 Context Injection System Validation")
    print("=" * 50)
    
    # Run validations
    import_success = validate_imports()
    integration_success = validate_pipecat_integration()
    
    print("=" * 50)
    
    if import_success and integration_success:
        print("🎉 ALL VALIDATIONS PASSED!")
        print("✅ Context injection system is ready for testing")
        print("") 
        print("Next steps:")
        print("1. Run: python examples/test_context_injection_simple.py")
        print("2. Or run: python examples/test_context_injection.py")
        return 0
    else:
        print("❌ VALIDATION FAILED!")
        print("❌ Context injection system has issues")
        return 1


if __name__ == "__main__":
    sys.exit(main())
