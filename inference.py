"""
Inference Engine - MLX LLM wrapper for generating Hearthstone move suggestions.

Uses Qwen 2.5 7B Instruct with prompt engineering to output valid JSON actions.
"""

import json
import logging
import re
from typing import Optional

logger = logging.getLogger('HSTrainer.Inference')

# Lazy import MLX to avoid loading at module import time
mlx_lm = None
mx = None


def _load_mlx():
    """Lazy load MLX modules."""
    global mlx_lm, mx
    if mlx_lm is None:
        import mlx.core as mx_module
        import mlx_lm as mlx_lm_module
        mlx_lm = mlx_lm_module
        mx = mx_module


# System prompt for Hearthstone AI
SYSTEM_PROMPT = """You are an expert Hearthstone player AI. You analyze the game state and suggest the best action.

You MUST respond with valid JSON in this exact format:
{
  "action": "<action_type>",
  "card_id": "<card_id if playing a card>",
  "card_name": "<card name>",
  "card_index": <hand position 0-indexed>,
  "target_type": "<hero|minion|none>",
  "target_index": <position on board 0-indexed, or -1 for no target>,
  "cards_to_mulligan": [<list of card indices to mulligan, 0-indexed>],
  "win_probability": <0.0-1.0>,
  "reasoning": "<brief explanation>"
}

Valid action types:
- "mulligan": Choose which cards to keep/mulligan at game start
- "play_card": Play a card from hand
- "attack": Attack with a minion
- "hero_power": Use hero power
- "end_turn": End the turn
- "concede": Surrender the game (only when win_probability < 0.05 and situation is hopeless)

Mulligan guidelines:
1. Keep low-cost cards (1-3 mana) for early game tempo
2. Mulligan expensive cards unless they're essential for matchup
3. Keep key combo pieces if deck relies on them
4. Consider matchup - keep removal vs aggro, keep threats vs control

Strategy guidelines:
1. Trade efficiently - remove threats that can kill your minions
2. Develop board when ahead
3. Go face when you have lethal or are behind
4. Play around common board clears (turn 4 Consecration, turn 5 Brawl, etc.)
5. Maximize mana efficiency

Always output ONLY the JSON, no other text."""

BATTLEGROUNDS_SYSTEM_PROMPT = """You are an expert Hearthstone Battlegrounds AI. Analyze the shop and board to suggest the best detailed action.

You MUST respond with valid JSON in this exact format:
{
  "action": "<action_type>",
  "card_id": "<card_id>",
  "target_index": <target position>,
  "reasoning": "<brief strategic explanation>"
}

Valid action types:
- "buy": Buy a minion from the shop (requires 3 Gold)
- "sell": Sell a minion (gains 1 Gold)
- "refresh": Refresh the shop (costs 1 Gold)
- "freeze": Freeze the shop (costs 0 Gold) - only if shop has high value units for next turn
- "upgrade_tavern": Upgrade Tavern Tier (check cost vs gold)
- "reorder": Move a minion to a new position for combat optimization
- "play_card": Play a card from hand (e.g., Blood Gem, Coin, specific Battlecry minion)
- "end_turn": End the turn when no good actions remain

Strategy guidelines:
1. Efficiently spend Gold. Don't waste gold if possible.
2. In early turns (1-3), prioritize buying stats.
3. Look for Triples (3 copies of same minion).
4. Order minions to protect key units and maximize attack value (e.g. Cleave/Divine Shield first).
5. Upgrade tavern aggressively if shop is weak or you are strong.

Always output ONLY the JSON, no other text."""

class InferenceEngine:
    """Wraps MLX LLM for Hearthstone inference."""
    
    def __init__(self, model_name: str = "mlx-community/Qwen2.5-7B-Instruct-4bit"):
        """Initialize the inference engine with a model.
        
        Args:
            model_name: HuggingFace model path or local path
        """
        self.model_name = model_name
        self.model = None
        self.tokenizer = None
        self._load_model()
        
    def _load_model(self):
        """Load the MLX model."""
        _load_mlx()
        
        logger.info(f"Loading model: {self.model_name}")
        try:
            self.model, self.tokenizer = mlx_lm.load(self.model_name)
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
            
    def get_suggestion(self, game_state) -> dict:
        """Generate a move suggestion for the current game state.
        
        Args:
            game_state: GameState object
            
        Returns:
            dict with action suggestion
        """
        if self.model is None:
            return self._fallback_suggestion()
            
        # Build prompt
        state_context = game_state.to_prompt_context()
        
        system_prompt = SYSTEM_PROMPT
        if hasattr(game_state, 'is_battlegrounds') and game_state.is_battlegrounds:
            system_prompt = BATTLEGROUNDS_SYSTEM_PROMPT
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Current game state:\n\n{state_context}\n\nWhat is the best action?"}
        ]
        
        # Apply chat template
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        # Generate response
        try:
            response = mlx_lm.generate(
                self.model,
                self.tokenizer,
                prompt=prompt,
                max_tokens=300,
                verbose=False,
            )
            
            # Parse JSON from response
            suggestion = self._parse_response(response)
            return suggestion
            
        except Exception as e:
            logger.error(f"Generation error: {e}")
            return self._fallback_suggestion()
            
    def _parse_response(self, response: str) -> dict:
        """Parse LLM response to extract JSON action."""
        # Try to find JSON in response
        try:
            # Look for JSON block
            json_match = re.search(r'\{[^{}]*\}', response, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
        except json.JSONDecodeError:
            pass
            
        # Fallback: try parsing entire response
        try:
            return json.loads(response.strip())
        except:
            pass
            
        logger.warning(f"Could not parse response: {response[:200]}")
        return self._fallback_suggestion()
        
    def _fallback_suggestion(self) -> dict:
        """Return a safe fallback suggestion."""
        return {
            "action": "end_turn",
            "card_id": None,
            "card_name": None,
            "card_index": None,
            "target_type": "none",
            "target_index": -1,
            "win_probability": 0.5,
            "reasoning": "Fallback - no valid action determined"
        }


# Simple test
if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    
    print("Testing InferenceEngine...")
    engine = InferenceEngine()
    
    # Mock game state
    class MockGameState:
        def to_prompt_context(self):
            return """
Turn: 3
Your Mana: 3/3

Your Hand (2 cards):
[{"id": 1, "card_id": "EX1_066", "name": "Acidic Swamp Ooze", "cost": 2, "attack": 3, "health": 2, "type": "MINION"}]

Your Board (0 minions):
Empty

Opponent Board (1 minions):
[{"id": 2, "card_id": "CS2_172", "name": "Bloodfen Raptor", "cost": 2, "attack": 3, "health": 2, "type": "MINION"}]
"""
    
    suggestion = engine.get_suggestion(MockGameState())
    print(f"Suggestion: {json.dumps(suggestion, indent=2)}")
