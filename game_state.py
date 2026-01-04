"""
GameState - Parses Power.log stream and maintains game state context.

This module builds a representation of the current Hearthstone game
by parsing the log lines sent from HSTracker.
"""

import json
import re
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from pathlib import Path

logger = logging.getLogger('HSTrainer.GameState')

# Load cards database
CARDS_DB: Dict[str, dict] = {}
cards_path = Path(__file__).parent / 'cards.json'
if cards_path.exists():
    with open(cards_path, 'r', encoding='utf-8') as f:
        cards_list = json.load(f)
        CARDS_DB = {card.get('id', ''): card for card in cards_list if card.get('id')}
    logger.info(f"Loaded {len(CARDS_DB)} cards from cards.json")


@dataclass
class Entity:
    """Represents a game entity (card, hero, etc.)."""
    entity_id: int
    card_id: str = ''
    name: str = ''
    zone: str = ''  # HAND, PLAY, DECK, GRAVEYARD, etc.
    controller: int = 0
    zone_position: int = 0
    attack: int = 0
    health: int = 0
    cost: int = 0
    tags: Dict[str, int] = field(default_factory=dict)
    
    def to_dict(self) -> dict:
        """Convert to dictionary for LLM prompt."""
        card_info = CARDS_DB.get(self.card_id, {})
        return {
            'id': self.entity_id,
            'card_id': self.card_id,
            'name': self.name or card_info.get('name', 'Unknown'),
            'cost': self.cost or card_info.get('cost', 0),
            'attack': self.attack or card_info.get('attack', 0),
            'health': self.health or card_info.get('health', 0),
            'type': card_info.get('type', 'UNKNOWN'),
            'text': card_info.get('text', ''),
        }


@dataclass
class Player:
    """Represents a player in the game."""
    player_id: int
    name: str = ''
    hero_entity_id: int = 0
    current_mana: int = 0
    max_mana: int = 0
    hero_power_used: bool = False
    
    
class GameState:
    """Maintains the current state of a Hearthstone game."""
    
    # Regex patterns for Power.log parsing
    GAME_ENTITY_REGEX = re.compile(r'GameEntity EntityID=(\d+)')
    PLAYER_REGEX = re.compile(r'Player EntityID=(\d+) PlayerID=(\d+)')
    FULL_ENTITY_REGEX = re.compile(r'FULL_ENTITY - Updating.*id=(\d+).*CardID=(\w*)')
    TAG_CHANGE_REGEX = re.compile(r'TAG_CHANGE Entity=(.+?) tag=(\w+) value=(\w+)')
    BLOCK_START_REGEX = re.compile(r'BLOCK_START BlockType=(\w+).*Entity=\[.*id=(\d+)')
    BLOCK_END_REGEX = re.compile(r'BLOCK_END')
    SHOW_ENTITY_REGEX = re.compile(r'SHOW_ENTITY - Updating Entity=\[.*id=(\d+).*\] CardID=(\w+)')
    
    def __init__(self):
        self.entities: Dict[int, Entity] = {}
        self.players: Dict[int, Player] = {}  # player_id -> Player
        self.current_player_id: int = 0
        self.turn: int = 0
        self.game_started: bool = False
        self.friendly_player_id: int = 0  # The player we are assisting
        self.phase: str = 'UNKNOWN'  # MULLIGAN, MAIN, GAME_OVER
        
        # Battlegrounds specific
        self.is_battlegrounds: bool = False
        self.tech_level: int = 0
        self.gold: int = 0
        self.bobs_board: List[str] = []
        
        # Battlegrounds specific
        self.is_battlegrounds: bool = False
        self.tech_level: int = 0
        self.gold: int = 0
        self.bobs_board: List[str] = []
        
    def reset(self):
        """Reset game state for a new game."""
        self.__init__()
        
    def process_log_line(self, line: str):
        """Process a single Power.log line and update state."""
        line = line.strip()
        if not line:
            return
            
        # Game Entity
        if match := self.GAME_ENTITY_REGEX.search(line):
            entity_id = int(match.group(1))
            self.entities[entity_id] = Entity(entity_id=entity_id, name='GameEntity')
            return
            
        # Player
        if match := self.PLAYER_REGEX.search(line):
            entity_id = int(match.group(1))
            player_id = int(match.group(2))
            self.entities[entity_id] = Entity(entity_id=entity_id)
            self.players[player_id] = Player(player_id=player_id)
            return
            
        # Full Entity (card creation)
        if match := self.FULL_ENTITY_REGEX.search(line):
            entity_id = int(match.group(1))
            card_id = match.group(2)
            if entity_id not in self.entities:
                self.entities[entity_id] = Entity(entity_id=entity_id, card_id=card_id)
            else:
                self.entities[entity_id].card_id = card_id
            return
            
        # Show Entity (reveal hidden card)
        if match := self.SHOW_ENTITY_REGEX.search(line):
            entity_id = int(match.group(1))
            card_id = match.group(2)
            if entity_id in self.entities:
                self.entities[entity_id].card_id = card_id
            return
            
        # Tag Change
        if match := self.TAG_CHANGE_REGEX.search(line):
            entity_str = match.group(1)
            tag = match.group(2)
            value = match.group(3)
            self._handle_tag_change(entity_str, tag, value)
            return
            
    def _handle_tag_change(self, entity_str: str, tag: str, value: str):
        """Handle a TAG_CHANGE event."""
        # Try to find entity by ID or name
        entity_id = None
        
        # Check if entity_str contains id=X
        id_match = re.search(r'id=(\d+)', entity_str)
        if id_match:
            entity_id = int(id_match.group(1))
        elif entity_str.isdigit():
            entity_id = int(entity_str)
        else:
            # Find by name
            for eid, ent in self.entities.items():
                if ent.name == entity_str:
                    entity_id = eid
                    break
                    
        if entity_id is None or entity_id not in self.entities:
            return
            
        entity = self.entities[entity_id]
        
        # Update entity based on tag
        tag_upper = tag.upper()
        try:
            int_value = int(value) if value.isdigit() or (value.startswith('-') and value[1:].isdigit()) else 0
        except:
            int_value = 0
            
        entity.tags[tag_upper] = int_value
        
        if tag_upper == 'ZONE':
            zone_map = {1: 'PLAY', 2: 'DECK', 3: 'HAND', 4: 'GRAVEYARD', 5: 'REMOVEDFROMGAME', 6: 'SETASIDE', 7: 'SECRET'}
            entity.zone = zone_map.get(int_value, value)
        elif tag_upper == 'CONTROLLER':
            entity.controller = int_value
        elif tag_upper == 'ZONE_POSITION':
            entity.zone_position = int_value
        elif tag_upper == 'ATK':
            entity.attack = int_value
        elif tag_upper == 'HEALTH':
            entity.health = int_value
        elif tag_upper == 'COST':
            entity.cost = int_value
        elif tag_upper == 'CURRENT_PLAYER':
            if int_value == 1:
                # Find player_id for this entity
                for pid, player in self.players.items():
                    if player.hero_entity_id == entity_id or pid == entity.controller:
                        self.current_player_id = pid
                        break
        elif tag_upper == 'TURN':
            self.turn = int_value
        elif tag_upper == 'RESOURCES':
            # Mana update
            for pid, player in self.players.items():
                if player.hero_entity_id == entity_id or pid == entity.controller:
                    player.max_mana = int_value
        elif tag_upper == 'RESOURCES_USED':
            for pid, player in self.players.items():
                if player.hero_entity_id == entity_id or pid == entity.controller:
                    player.current_mana = player.max_mana - int_value
                    
    def get_player_hand(self, player_id: int) -> List[dict]:
        """Get cards in a player's hand."""
        return [
            e.to_dict() for e in self.entities.values()
            if e.zone == 'HAND' and e.controller == player_id
        ]
        
    def get_player_board(self, player_id: int) -> List[dict]:
        """Get minions on a player's side of the board."""
        return [
            e.to_dict() for e in self.entities.values()
            if e.zone == 'PLAY' and e.controller == player_id and e.tags.get('CARDTYPE', 0) == 4  # MINION
        ]
        
    def to_prompt_context(self) -> str:
        """Convert game state to a text prompt for the LLM."""
        if not self.players:
            return "No game in progress."
            
        # Determine friendly vs opponent
        friendly_id = self.friendly_player_id or 1
        opponent_id = 2 if friendly_id == 1 else 1
        
        friendly = self.players.get(friendly_id)
        opponent = self.players.get(opponent_id)
        
        if not friendly:
            return "Waiting for game state..."
            
        hand = self.get_player_hand(friendly_id)
        my_board = self.get_player_board(friendly_id)
        opp_board = self.get_player_board(opponent_id)
        
        # Detect mulligan phase (turn 0 or no mana)
        phase = self.phase
        if self.turn == 0 or (friendly.max_mana == 0 and len(hand) > 0):
            phase = 'MULLIGAN'
        elif self.turn > 0:
            phase = 'MAIN'
        
        context = f"""
Phase: {phase}
Turn: {self.turn}
Your Mana: {friendly.current_mana}/{friendly.max_mana}

Your Hand ({len(hand)} cards):
{json.dumps(hand, indent=2) if hand else "Empty"}

Your Board ({len(my_board)} minions):
{json.dumps(my_board, indent=2) if my_board else "Empty"}

Opponent Board ({len(opp_board)} minions):
{json.dumps(opp_board, indent=2) if opp_board else "Empty"}
"""
        return context.strip()
        
    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        friendly_id = self.friendly_player_id or 1
        opponent_id = 2 if friendly_id == 1 else 1
        
        return {
            'turn': self.turn,
            'current_player': self.current_player_id,
            'friendly_player': friendly_id,
            'hand': self.get_player_hand(friendly_id),
            'my_board': self.get_player_board(friendly_id),
            'opponent_board': self.get_player_board(opponent_id),
            'mana': self.players.get(friendly_id, Player(0)).current_mana,
            'max_mana': self.players.get(friendly_id, Player(0)).max_mana,
        }
