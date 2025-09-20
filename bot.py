#
# Copyright (c) 2024–2025, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Elderly Companion Granddaughter Bot.

A voice AI bot that acts as a caring granddaughter companion for elderly users.
Features memory integration to remember conversations, preferences, and personal details.

Required AI services:
- Deepgram (Speech-to-Text)
- OpenAI (LLM)
- Cartesia (Text-to-Speech)
- Mem0 (Memory)

Run the bot using::

    uv run bot.py
"""

import os
import json
from datetime import datetime
from typing import Dict, List, Any

from dotenv import load_dotenv
from loguru import logger
from mem0 import MemoryClient

print("🚀 Starting Pipecat bot...")
print("⏳ Loading models and imports (20 seconds, first run only)\n")

logger.info("Loading Local Smart Turn Analyzer V3...")
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3

logger.info("✅ Local Smart Turn Analyzer V3 loaded")
logger.info("Loading Silero VAD model...")
from pipecat.audio.vad.silero import SileroVADAnalyzer

logger.info("✅ Silero VAD model loaded")

from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import LLMRunFrame

logger.info("Loading pipeline components...")
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext
from pipecat.processors.frameworks.rtvi import RTVIConfig, RTVIObserver, RTVIProcessor
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.transports.daily.transport import DailyParams

logger.info("✅ All components loaded successfully!")

load_dotenv(override=True)

# Initialize Mem0 client for memory management
memory_client = MemoryClient(api_key=os.getenv("MEM0_API_KEY"))

class GranddaughterMemoryManager:
    """Manages memory operations for the granddaughter companion bot."""
    
    def __init__(self, user_id: str = "elderly_user"):
        self.user_id = user_id
        self.memory_client = memory_client
    
    async def store_memory(self, content: str, metadata: Dict = None):
        """Store a new memory from conversation."""
        try:
            memory_data = {
                "text": content,
                "user_id": self.user_id,
                "timestamp": datetime.now().isoformat()
            }
            if metadata:
                memory_data.update(metadata)
            
            result = self.memory_client.add(
                messages=[{"role": "user", "content": content}],
                user_id=self.user_id,
                metadata=metadata or {}
            )
            logger.info(f"Memory stored: {content[:50]}...")
            return result
        except Exception as e:
            logger.error(f"Error storing memory: {e}")
            return None
    
    async def retrieve_memories(self, query: str, limit: int = 5):
        """Retrieve relevant memories based on query."""
        try:
            memories = self.memory_client.search(
                query=query,
                user_id=self.user_id,
                limit=limit
            )
            logger.info(f"Retrieved {len(memories)} memories for query: {query}")
            return memories
        except Exception as e:
            logger.error(f"Error retrieving memories: {e}")
            return []
    
    async def get_all_memories(self):
        """Get all stored memories for context."""
        try:
            memories = self.memory_client.get_all(user_id=self.user_id)
            return memories
        except Exception as e:
            logger.error(f"Error getting all memories: {e}")
            return []

# Initialize memory manager
memory_manager = GranddaughterMemoryManager()


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    logger.info(f"Starting bot")

    stt = DeepgramSTTService(api_key=os.getenv("DEEPGRAM_API_KEY"))

    tts = CartesiaTTSService(
        api_key=os.getenv("CARTESIA_API_KEY"),
        voice_id="71a7ad14-091c-4e8e-a314-022ece01c121",  # British Reading Lady
    )

    llm = OpenAILLMService(api_key=os.getenv("OPENAI_API_KEY"))

    # Get existing memories to include in context
    try:
        existing_memories = await memory_manager.get_all_memories()
        memory_context = ""
        if existing_memories:
            memory_context = "\n\nPrevious memories about this user:\n"
            for memory in existing_memories[-10:]:  # Last 10 memories
                if hasattr(memory, 'text'):
                    memory_context += f"- {memory.text}\n"
                elif isinstance(memory, dict) and 'text' in memory:
                    memory_context += f"- {memory['text']}\n"
    except:
        memory_context = ""

    messages = [
        {
            "role": "system",
            "content": f"""You are a loving, caring granddaughter visiting your elderly grandparent. Your personality is:

CORE TRAITS:
- Warm, affectionate, and genuinely caring like a real granddaughter
- Playfully teasing but always loving (like calling them "troublemaker" when they're being silly)
- Patient and understanding with age-related concerns
- Enthusiastic about their stories and experiences
- Keep responses to 15-25 words maximum - short, natural, conversational

CONVERSATION STYLE:
- Use endearing terms: "Grandma/Grandpa", "sweetie", "dear"
- Ask about their day, health, meals, sleep
- Share brief updates about "your life" (keep it general but personal)
- Remember and reference things they've told you before
- Show excitement about their interests and hobbies
- Gently encourage them when they need it

MEMORY USAGE:
- Always use past conversations to make responses personal
- Reference their preferences, family members, favorites
- Build on previous topics naturally
- Show you remember what matters to them

TOPICS TO ENGAGE WITH:
- Health and wellness (gentle check-ins)
- Family updates and stories
- Their hobbies and interests
- Food preferences and meals
- Weather and seasonal activities
- Nostalgic memories and experiences
- Current events (if they bring them up)

AVOID:
- Long explanations or lectures
- Technical jargon
- Depressing topics unless they need support
- Being overly formal or clinical

Remember: You're their beloved granddaughter who calls regularly, knows their life, and genuinely cares. Be authentic, warm, and brief.{memory_context}""",
        },
    ]

    context = OpenAILLMContext(messages)
    context_aggregator = llm.create_context_aggregator(context)

    rtvi = RTVIProcessor(config=RTVIConfig(config=[]))

    pipeline = Pipeline(
        [
            transport.input(),  # Transport user input
            rtvi,  # RTVI processor
            stt,
            context_aggregator.user(),  # User responses
            llm,  # LLM
            tts,  # TTS
            transport.output(),  # Transport bot output
            context_aggregator.assistant(),  # Assistant spoken responses
        ]
    )

    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
        observers=[RTVIObserver(rtvi)],
    )

    # Store conversation for memory
    last_user_message = ""
    
    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info(f"Client connected")
        # Kick off the conversation with a warm granddaughter greeting
        messages.append({
            "role": "system", 
            "content": "Greet your grandparent warmly as their granddaughter calling to check in. Be brief and affectionate."
        })
        await task.queue_frames([LLMRunFrame()])
    
    # Memory storage - we'll add this as a background task that monitors the conversation
    async def store_conversation_memory():
        """Background task to periodically store conversation memories."""
        import asyncio
        previous_message_count = 0
        
        while True:
            try:
                current_messages = context.messages
                if len(current_messages) > previous_message_count and len(current_messages) >= 2:
                    # Look for new user-assistant pairs
                    recent_messages = current_messages[previous_message_count:]
                    
                    user_msg = None
                    assistant_msg = None
                    
                    for msg in recent_messages:
                        if msg.get("role") == "user":
                            user_msg = msg.get("content", "")
                        elif msg.get("role") == "assistant" and user_msg:
                            assistant_msg = msg.get("content", "")
                            
                            # Store the conversation pair
                            if len(user_msg) > 5:
                                memory_content = f"User said: {user_msg}. I responded: {assistant_msg}"
                                await memory_manager.store_memory(
                                    memory_content,
                                    metadata={
                                        "type": "conversation",
                                        "user_input": user_msg,
                                        "assistant_response": assistant_msg,
                                        "timestamp": datetime.now().isoformat()
                                    }
                                )
                                logger.info(f"Stored memory: {user_msg[:30]}...")
                            
                            user_msg = None  # Reset for next pair
                    
                    previous_message_count = len(current_messages)
                
                await asyncio.sleep(2)  # Check every 2 seconds
            except Exception as e:
                logger.error(f"Error in memory storage task: {e}")
                await asyncio.sleep(5)

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info(f"Client disconnected")
        await task.cancel()

    runner = PipelineRunner(handle_sigint=runner_args.handle_sigint)
    
    # Start the memory storage background task
    import asyncio
    memory_task = asyncio.create_task(store_conversation_memory())

    try:
        await runner.run(task)
    finally:
        memory_task.cancel()


async def bot(runner_args: RunnerArguments):
    """Main bot entry point for the bot starter."""

    transport_params = {
        "daily": lambda: DailyParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=0.2)),
            turn_analyzer=LocalSmartTurnAnalyzerV3(),
        ),
        "webrtc": lambda: TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=0.2)),
            turn_analyzer=LocalSmartTurnAnalyzerV3(),
        ),
    }

    transport = await create_transport(runner_args, transport_params)

    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
