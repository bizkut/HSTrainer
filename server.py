"""
HSTrainer - WebSocket Server for Hearthstone AI Assistance

Listens for Power.log stream from HSTracker and provides AI suggestions.
"""

import asyncio
import json
import logging
from typing import Optional
import websockets

from game_state import GameState
from inference import InferenceEngine

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger('HSTrainer')

# Global state
game_state = GameState()
inference_engine: Optional[InferenceEngine] = None


async def handle_message(websocket, message: str):
    """Handle incoming JSON message from HSTracker."""
    global game_state, inference_engine
    
    try:
        data = json.loads(message)
        msg_type = data.get('type')
        
        if msg_type == 'log':
            # Process Power.log line
            line = data.get('line', '')
            game_state.process_log_line(line)
            
        elif msg_type == 'request_suggestion':
            # Extract context if provided (for Battlegrounds mainly)
            if 'is_battlegrounds' in data:
                game_state.is_battlegrounds = data.get('is_battlegrounds', False)
                game_state.tech_level = data.get('tech_level', 0)
                game_state.gold = data.get('gold', 0)
                game_state.bobs_board = data.get('bobs_board', [])
            
            # Generate AI suggestion
            if inference_engine is None:
                logger.warning("Inference engine not loaded")
                return
            
            suggestion = inference_engine.get_suggestion(game_state)
            response = {
                'type': 'suggestion',
                **suggestion
            }
            await websocket.send(json.dumps(response))
            
        elif msg_type == 'reset':
            # Reset game state
            game_state = GameState()
            logger.info("Game state reset")
            
        else:
            logger.warning(f"Unknown message type: {msg_type}")
            
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON: {e}")
    except Exception as e:
        logger.error(f"Error handling message: {e}")


async def connection_handler(websocket):
    """Handle WebSocket connection lifecycle."""
    client_addr = websocket.remote_address
    logger.info(f"Client connected: {client_addr}")
    
    # Send connection status
    await websocket.send(json.dumps({'type': 'status', 'connected': True}))
    
    try:
        async for message in websocket:
            await handle_message(websocket, message)
    except websockets.exceptions.ConnectionClosed:
        logger.info(f"Client disconnected: {client_addr}")


async def main(host: str = 'localhost', port: int = 9876):
    """Start the WebSocket server."""
    global inference_engine
    
    logger.info("Loading inference engine...")
    inference_engine = InferenceEngine()
    
    logger.info(f"Starting WebSocket server on ws://{host}:{port}")
    async with websockets.serve(connection_handler, host, port):
        await asyncio.Future()  # Run forever


if __name__ == '__main__':
    asyncio.run(main())
