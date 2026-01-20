import json
import pickle
from dataclasses import dataclass, asdict
from typing import List, Dict, Union, Any

@dataclass
class IntentEntry:
    agent_id: Union[str, int]
    time_step: int
    intent_content: str
    mode: str

class IntentTracker:
    def __init__(self):
        self.sequences: Dict[Union[str, int], List[IntentEntry]] = {}
        self.INTUITION_SYMBOL = "EXPERIENCE_INTENT"

    def process_logs(self, logs: List[Dict[str, Any]]):
        """
        Process a list of simulation logs.
        
        Args:
            logs: List of dictionaries containing log data.
                  Must contain: agent_id, time_step, decision_mode.
                  Optional: reasoning_text (required if decision_mode == 'Reasoning')
        """
        # Sort logs by time_step just in case, though usually they come in order or we process them
        # We assume logs might be mixed, so we group by agent internally.
        # But sorting the input list by time_step first is good practice if not already sorted.
        sorted_logs = sorted(logs, key=lambda x: x.get('time_step', 0))

        for log in sorted_logs:
            agent_id = log['agent_id']
            time_step = log['time_step']
            mode = log['decision_mode']
            
            if agent_id not in self.sequences:
                self.sequences[agent_id] = []

            if mode == 'Intuition':
                content = self.INTUITION_SYMBOL
            elif mode == 'Reasoning':
                content = log.get('reasoning_text', "")
                # Ensure we have text
                if not content:
                    # Fallback or warning? Let's use empty string or a placeholder if missing
                    content = "" 
            else:
                # Unknown mode, treat as raw or skip? Let's keep it generic.
                content = log.get('reasoning_text', str(log))

            entry = IntentEntry(
                agent_id=agent_id,
                time_step=time_step,
                intent_content=content,
                mode=mode
            )
            self.sequences[agent_id].append(entry)

    def get_sequence(self, agent_id: Union[str, int]) -> List[IntentEntry]:
        return self.sequences.get(agent_id, [])

    def get_all_sequences(self) -> Dict[Union[str, int], List[IntentEntry]]:
        return self.sequences

    def save_json(self, filepath: str):
        # Convert dataclasses to dicts for JSON serialization
        data = {
            str(aid): [asdict(entry) for entry in seq]
            for aid, seq in self.sequences.items()
        }
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def load_json(self, filepath: str):
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        self.sequences = {}
        for aid, entries in data.items():
            # agent_id keys in JSON are always strings. Convert back to int if they look like ints?
            # For safety, let's keep as is or try to infer. The user said agent_id.
            # Usually keep as string or cast based on application logic.
            # I will keep as the key provided (string in JSON).
            parsed_entries = []
            for e in entries:
                parsed_entries.append(IntentEntry(**e))
            self.sequences[aid] = parsed_entries

    def save_pickle(self, filepath: str):
        with open(filepath, 'wb') as f:
            pickle.dump(self.sequences, f)

    def load_pickle(self, filepath: str):
        with open(filepath, 'rb') as f:
            self.sequences = pickle.load(f)
